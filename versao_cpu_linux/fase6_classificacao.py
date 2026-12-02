# -*- coding: utf-8 -*-
"""
FASE 6 (Versão Linux 100% CPU) — Classificação FA vs. não-FA
(8 Classificadores Tradicionais Nativos — Regime 1 K-Fold + Regime 2 GridSearchCV, Multi-Core em CPU)

Pesquisa: Detecção de Fibrilação Atrial a Partir de ECG Usando a Decomposição
          Tensorial BTD com Batimentos Representativos

Destaques metodológicos desta versão Linux / CPU:
1. Implementações canônicas oficiais em CPU multi-core:
   - RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
     LogisticRegression e GaussianNB (scikit-learn)
   - XGBClassifier (xgboost CPU hist)
   - LGBMClassifier (lightgbm oficial)
   - KNN com ponderação inversa à distância × peso de classe (estimador compatível
     com scikit-learn Pipeline/GridSearchCV acelerado em PyTorch CPU)
2. Validação Cruzada K-Fold sem Vazamento (Regime 1 e Regime 2):
   - Divisão de teste (20%) mantida estritamente isolada até a avaliação final.
   - Dentro dos 80% de treino, usa StratifiedGroupKFold agrupado por patient_id
     (zero vazamento do mesmo paciente entre dobras) e Pipeline com StandardScaler
     ajustado apenas dentro da dobra de treino para modelos sensíveis a escala.
3. Ajuste Fino de Hiperparâmetros via GridSearchCV (Regime 2):
   - Otimiza hiperparâmetros nos 80% de treino usando StratifiedGroupKFold,
     faz refit no treino completo com os melhores hiperparâmetros e compara
     diretamente Regime 1 (padrão) vs. Regime 2 (GridSearchCV) no conjunto de teste.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from tqdm import tqdm

from config_cpu import (
    configurar_cpu,
    medir_ram_atual_mb,
    medir_ram_pico_mb,
    obter_diretorios,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# PARÂMETROS GERAIS DA FASE 6 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR, PIPE_DIR = obter_diretorios()
FASE5_H5_PATH = PIPE_DIR / "fase5_atributos_estatistica" / "fase5_conjuntos_atributos.hdf5"
OUTPUT_DIR = PIPE_DIR / "fase6_classificacao"

# Balanceamento obrigatório para desbalanceamento ~9,3:1 do CODE-15%
USE_CLASS_WEIGHT = True

# -----------------------------------------------------------------------------
# CONFIGURAÇÃO DO K-FOLD (DENTRO DOS 80% DE TREINO, AGRUPADO POR PACIENTE)
# -----------------------------------------------------------------------------
COMPUTE_CV_IN_REGIME1 = True   # True = calcula K-Fold CV em todas as configs do Regime 1
CV_FOLDS = 5                   # Nº de dobras do StratifiedGroupKFold (ex.: 5 ou 10)

# -----------------------------------------------------------------------------
# CONFIGURAÇÃO DO GRID SEARCH (REGIME 2 — OTIMIZAÇÃO NO TREINO COM K-FOLD)
# -----------------------------------------------------------------------------
ENABLE_GRID_SEARCH = True
GRID_SEARCH_CV_FOLDS = CV_FOLDS
# Métrica usada para escolher best_params_ e refit ("f1", "auc_pr", "auc_roc" ou "acc")
GRID_SEARCH_REFIT_METRIC = "f1"

# Quais configurações de atributos entram no GridSearchCV:
# - "auto_top": seleciona automaticamente as TOP N configurações pelo F1 médio do K-Fold
#               no TREINO (zero vazamento do teste!) + configurações âncora abaixo.
# - "all"     : aplica GridSearchCV em todas as configurações disponíveis no HDF5 da Fase 5.
# - lista     : lista explícita de dataset_keys, ex.: ["metodo_A_svd__k_rri_svd_all_compact"]
GRID_SEARCH_CONFIG_MODE: str | List[str] = "auto_top"
GRID_SEARCH_TOP_N_CONFIGS = 3
GRID_SEARCH_ANCHOR_CONFIGS = [
    "shared__a_rri5",
    "metodo_A_svd__k_rri_svd_all_compact",
    "metodo_B_rapido__c_rri_btd7",
    "metodo_C_fiel__c_rri_btd7",
    "metodo_C_rapido__c_rri_btd7",
]

# Quais classificadores entram no GridSearchCV:
# Por padrão inclui os 7 modelos rápidos/principais em CPU.
# (Para incluir também o GradientBoosting do sklearn, basta adicioná-lo a esta lista;
#  sua grade já está configurada em PARAM_GRIDS abaixo.)
GRID_SEARCH_CLASSIFIERS = [
    "RandomForest",
    "ExtraTrees",
    "XGBoost",
    "LightGBM",
    "KNN",
    "LogisticRegression",
    "NaiveBayes",
]

# Grades de hiperparâmetros do Regime 2 (inspiradas em Braz 2025, Seção 6.2.1 / Tabela 9,
# calibradas para execução rápida e reprodutível em CPU multi-core)
PARAM_GRIDS: Dict[str, Dict[str, List[Any]]] = {
    "RandomForest": {
        "n_estimators": [150, 300],
        "max_depth": [15, 30, None],
        "min_samples_leaf": [1, 3],
    },
    "ExtraTrees": {
        "n_estimators": [150, 300],
        "max_depth": [15, 30, None],
        "min_samples_leaf": [1, 3],
    },
    "GradientBoosting": {
        "n_estimators": [100, 200],
        "learning_rate": [0.05, 0.1],
        "max_depth": [3, 5],
    },
    "XGBoost": {
        "n_estimators": [100, 250],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
    },
    "LightGBM": {
        "n_estimators": [100, 250],
        "num_leaves": [15, 31, 63],
        "learning_rate": [0.05, 0.1, 0.15],
    },
    "KNN": {
        "clf__n_neighbors": [3, 5, 7, 11, 15],
        "clf__p": [1.0, 2.0],
    },
    "LogisticRegression": {
        "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
    },
    "NaiveBayes": {
        "clf__var_smoothing": [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1],
    },
}

# Parâmetros padrão do Regime 1 (modelos baseados em distância / lineares / probabilísticos)
KNN_K = 5
KNN_CHUNK_SIZE = 512
LR_C = 1.0
LR_MAX_ITER = 300
NB_VAR_SMOOTHING = 1e-9

SEED = 42

LISTA_8_CLASSIFICADORES = [
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "XGBoost",
    "LightGBM",
    "KNN",
    "LogisticRegression",
    "NaiveBayes",
]


# =============================================================================
# ESTIMADORES E TRANSFORMADORES COMPATÍVEIS COM SCIKIT-LEARN PIPELINE / GRIDSEARCH
# =============================================================================

def pesos_balanceados_np(y_tr: np.ndarray, use_class_weight: bool) -> np.ndarray:
    """Calcula pesos balanceados n / (2 * n_c) para o conjunto de treino."""
    n = float(len(y_tr))
    if not use_class_weight:
        return np.ones(len(y_tr), dtype=np.float32)
    n_pos = float((y_tr == 1).sum())
    n_neg = max(n - n_pos, 1.0)
    w_pos = n / (2.0 * max(n_pos, 1.0))
    w_neg = n / (2.0 * n_neg)
    return np.where(y_tr == 1, w_pos, w_neg).astype(np.float32)


class ZScoreTrainScaler(BaseEstimator, TransformerMixin):
    """
    Padronização Z-score em float64 ajustada estritamente nos dados de entrada do fit()
    (evita data leakage dentro de cada dobra do K-Fold e do GridSearchCV).
    """

    def __init__(self, clip_value: float | None = None):
        self.clip_value = clip_value

    def fit(self, X: np.ndarray, y: Any = None) -> "ZScoreTrainScaler":
        Xt = np.asarray(X, dtype=np.float64)
        self.mean_ = Xt.mean(axis=0, keepdims=True)
        sd = Xt.std(axis=0, ddof=0, keepdims=True)
        self.scale_ = np.where(sd > 1e-12, sd, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xv = np.asarray(X, dtype=np.float64)
        Xn = (Xv - self.mean_) / self.scale_
        if self.clip_value is not None:
            Xn = np.clip(Xn, -self.clip_value, self.clip_value)
        return Xn


class BalancedDistanceKNNClassifier(BaseEstimator, ClassifierMixin):
    """
    KNN exato acelerado em PyTorch CPU com ponderação (1 / distância) × peso balanceado de classe.
    Compatível nativamente com Pipeline e GridSearchCV do scikit-learn.
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        n_neighbors: int = KNN_K,
        p: float = 2.0,
        use_class_weight: bool = True,
        chunk_size: int = KNN_CHUNK_SIZE,
    ):
        self.n_neighbors = n_neighbors
        self.p = p
        self.use_class_weight = use_class_weight
        self.chunk_size = chunk_size

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BalancedDistanceKNNClassifier":
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.X_tr_ = np.ascontiguousarray(X, dtype=np.float32)
        self.y_tr_ = np.ascontiguousarray(y, dtype=np.float32)
        self.sw_tr_ = pesos_balanceados_np(np.asarray(y, dtype=np.int64), self.use_class_weight)
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_te_t = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        X_tr_t = torch.from_numpy(self.X_tr_)
        y_t = torch.from_numpy(self.y_tr_)
        sw_t = torch.from_numpy(self.sw_tr_)

        n_te = X_te_t.shape[0]
        k_eff = max(1, min(int(self.n_neighbors), X_tr_t.shape[0]))
        probs_pos = torch.empty(n_te, dtype=torch.float32)

        for s0 in range(0, n_te, self.chunk_size):
            s1 = min(s0 + self.chunk_size, n_te)
            dists = torch.cdist(X_te_t[s0:s1], X_tr_t, p=float(self.p))
            d_top, idx_top = torch.topk(dists, k=k_eff, dim=1, largest=False)
            y_nb = y_t[idx_top]
            if self.use_class_weight:
                w_inv = 1.0 / d_top.clamp(min=1e-6)
                w_cls = sw_t[idx_top]
                w_tot = w_inv * w_cls
                probs_pos[s0:s1] = (w_tot * y_nb).sum(dim=1) / w_tot.sum(dim=1).clamp(min=1e-12)
            else:
                probs_pos[s0:s1] = y_nb.mean(dim=1)

        p1 = np.clip(probs_pos.numpy(), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1]).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


class WeightedGradientBoostingClassifier(BaseEstimator, ClassifierMixin):
    """
    Wrapper compatível com GridSearchCV para GradientBoostingClassifier que recalcula
    automaticamente sample_weight balanceado dentro de cada dobra do K-Fold.
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int = 3,
        subsample: float = 1.0,
        use_class_weight: bool = True,
        random_state: int = SEED,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.use_class_weight = use_class_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WeightedGradientBoostingClassifier":
        y_int = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        self.model_ = GradientBoostingClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            random_state=self.random_state,
        )
        sw = pesos_balanceados_np(y_int, self.use_class_weight) if self.use_class_weight else None
        self.model_.fit(X, y_int, sample_weight=sw)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


def construir_estimador_sklearn(
    clf_name: str,
    y_ref: np.ndarray,
    n_threads_model: int,
    seed: int = SEED,
) -> BaseEstimator:
    """
    Constrói o estimador (ou Pipeline com Z-score por dobra) para uso tanto no Regime 1
    quanto no GridSearchCV (Regime 2), garantindo zero vazamento de escala ou de classe.
    """
    cw = "balanced" if USE_CLASS_WEIGHT else None
    n_pos = float((y_ref == 1).sum())
    n_neg = max(float(len(y_ref)) - n_pos, 1.0)
    spw = (n_neg / max(n_pos, 1.0)) if USE_CLASS_WEIGHT else 1.0

    if clf_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=100,
            class_weight=cw,
            n_jobs=n_threads_model,
            random_state=seed,
        )
    if clf_name == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=100,
            class_weight=cw,
            n_jobs=n_threads_model,
            random_state=seed,
        )
    if clf_name == "GradientBoosting":
        return WeightedGradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            use_class_weight=USE_CLASS_WEIGHT,
            random_state=seed,
        )
    if clf_name == "XGBoost":
        return xgb.XGBClassifier(
            n_estimators=100,
            scale_pos_weight=spw,
            device="cpu",
            tree_method="hist",
            n_jobs=n_threads_model,
            eval_metric="logloss",
            random_state=seed,
            verbosity=0,
        )
    if clf_name == "LightGBM":
        return lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.1,
            num_leaves=31,
            class_weight=cw,
            n_jobs=n_threads_model,
            random_state=seed,
            verbose=-1,
        )
    if clf_name == "KNN":
        return Pipeline([
            ("scaler", ZScoreTrainScaler(clip_value=None)),
            ("clf", BalancedDistanceKNNClassifier(
                n_neighbors=KNN_K,
                p=2.0,
                use_class_weight=USE_CLASS_WEIGHT,
                chunk_size=KNN_CHUNK_SIZE,
            )),
        ])
    if clf_name == "LogisticRegression":
        return Pipeline([
            ("scaler", ZScoreTrainScaler(clip_value=20.0)),
            ("clf", LogisticRegression(
                C=LR_C,
                solver="lbfgs",
                max_iter=LR_MAX_ITER,
                class_weight=cw,
                random_state=seed,
            )),
        ])
    if clf_name == "NaiveBayes":
        priors = [0.5, 0.5] if USE_CLASS_WEIGHT else None
        return Pipeline([
            ("scaler", ZScoreTrainScaler(clip_value=None)),
            ("clf", GaussianNB(var_smoothing=NB_VAR_SMOOTHING, priors=priors)),
        ])
    raise ValueError(f"Classificador desconhecido: {clf_name}")


def alocar_threads_grid_e_modelo(clf_name: str, n_threads_total: int) -> Tuple[int, int]:
    """
    Evita oversubscription de threads OpenMP/BLAS no Linux durante o GridSearchCV:
      - KNN (PyTorch CPU): n_jobs_grid=1, PyTorch usa todos os threads internamente sem fork.
      - Modelos single-thread (LogisticRegression, NaiveBayes, GradientBoosting):
        paraleliza todas as dobras/candidatos no GridSearchCV (n_jobs_grid = n_threads_total).
      - Árvores multi-thread (RF, ET, XGBoost, LightGBM):
        divide em até 4 workers paralelos × (n_threads // 4) threads por modelo.
    """
    if clf_name == "KNN":
        return 1, n_threads_total
    if clf_name in ("LogisticRegression", "NaiveBayes", "GradientBoosting"):
        return max(1, n_threads_total), 1
    workers = min(4, max(1, n_threads_total))
    threads_per_model = max(1, n_threads_total // workers)
    return workers, threads_per_model


# =============================================================================
# TEMPOS DE EXTRAÇÃO DAS FASES ANTERIORES
# =============================================================================

def carregar_tempos_extracao() -> Dict[str, float]:
    """Lê os tempos reais de extração salvos nos JSONs das Fases 2, 3, 4b e 4c."""
    t = {
        "f2": float("nan"),
        "f3_beats": float("nan"),
        "f3_hankel": float("nan"),
        "f4b_C_fiel": float("nan"),
        "f4c_B_rapido": float("nan"),
        "f4c_C_rapido": float("nan"),
    }

    p2 = PIPE_DIR / "fase2" / "fase2_resumo.json"
    if p2.exists():
        t["f2"] = float(json.loads(p2.read_text(encoding="utf-8")).get("tempo_total_s", float("nan")))

    p3 = PIPE_DIR / "fase3" / "fase3_resumo.json"
    if p3.exists():
        d3 = json.loads(p3.read_text(encoding="utf-8"))
        t["f3_beats"] = float(d3.get("tempo_passagem1_beat_svd_s", float("nan")))
        t["f3_hankel"] = float(d3.get("tempo_passagem2_hankel_svd_s", float("nan")))

    p4b = PIPE_DIR / "fase4b_btd_fiel" / "fase4b_resumo.json"
    if p4b.exists():
        d4b = json.loads(p4b.read_text(encoding="utf-8"))
        t["f4b_C_fiel"] = float(d4b.get("producao_metodo_C_fiel", {}).get("tempo_total_s", float("nan")))

    p4c = PIPE_DIR / "fase4c_btd_rapido" / "fase4c_resumo.json"
    if p4c.exists():
        d4c = json.loads(p4c.read_text(encoding="utf-8"))
        t["f4c_B_rapido"] = float(d4c.get("producao_metodo_B_rapido", {}).get("tempo_total_s", float("nan")))
        t["f4c_C_rapido"] = float(d4c.get("producao_metodo_C_rapido", {}).get("tempo_total_s", float("nan")))

    return t


def tempo_extracao_config(grupo_h5: str, cfg_name: str, t_map: Dict[str, float]) -> float:
    """Soma estritamente os estágios necessários para produzir cada configuração."""
    f2 = t_map["f2"]
    if not math.isfinite(f2):
        return float("nan")
    if grupo_h5 == "shared":
        return round(f2, 2)
    if grupo_h5 == "metodo_A_svd":
        if cfg_name in ("j_hankel_svd", "k_rri_j"):
            return round(f2 + t_map["f3_hankel"], 2)
        if cfg_name in ("svd_all_compact", "k_rri_svd_all_compact"):
            return round(f2 + t_map["f3_beats"] + t_map["f3_hankel"], 2)
        return round(f2 + t_map["f3_beats"], 2)
    if grupo_h5 == "metodo_B_rapido":
        return round(f2 + t_map["f4c_B_rapido"], 2)
    if grupo_h5 == "metodo_C_fiel":
        return round(f2 + t_map["f3_beats"] + t_map["f4b_C_fiel"], 2)
    if grupo_h5 == "metodo_C_rapido":
        return round(f2 + t_map["f3_beats"] + t_map["f4c_C_rapido"], 2)
    return float("nan")


# =============================================================================
# CÁLCULO EXATO DE TODAS AS MÉTRICAS EM FLOAT64 NA CPU
# =============================================================================

@torch.no_grad()
def calcular_todas_metricas_cpu(
    y_true_np: np.ndarray, y_pred_np: np.ndarray, y_prob_np: np.ndarray
) -> Dict[str, float]:
    """
    Calcula em float64 todas as métricas exigidas na Fase 6:
    VP, VN, FP, FN (absolutos e normalizados), Acurácia, Acurácia Balanceada,
    Sensibilidade, Especificidade, Precisão (VPP), VPN, F1-score, AUC-ROC
    (exata com empates), AUC-PR (Average Precision exata), MCC e Kappa de Cohen.
    """
    yt = torch.as_tensor(y_true_np, dtype=torch.int64)
    yp = torch.as_tensor(y_pred_np, dtype=torch.int64)
    pr = torch.nan_to_num(
        torch.as_tensor(y_prob_np, dtype=torch.float64), nan=0.5, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)

    vp = ((yp == 1) & (yt == 1)).sum().to(torch.float64)
    vn = ((yp == 0) & (yt == 0)).sum().to(torch.float64)
    fp = ((yp == 1) & (yt == 0)).sum().to(torch.float64)
    fn = ((yp == 0) & (yt == 1)).sum().to(torch.float64)

    tot = (vp + vn + fp + fn).clamp(min=1.0)
    tot_pos = (vp + fn).clamp(min=1.0)
    tot_neg = (vn + fp).clamp(min=1.0)

    sens = vp / tot_pos
    esp = vn / tot_neg
    vpp = torch.where((vp + fp) > 0, vp / (vp + fp).clamp(min=1.0), torch.zeros((), dtype=torch.float64))
    vpn = torch.where((vn + fn) > 0, vn / (vn + fn).clamp(min=1.0), torch.zeros((), dtype=torch.float64))
    acc = (vp + vn) / tot
    bacc = 0.5 * (sens + esp)
    f1 = torch.where((2.0 * vp + fp + fn) > 0, 2.0 * vp / (2.0 * vp + fp + fn).clamp(min=1.0), torch.zeros((), dtype=torch.float64))

    mcc_den = torch.sqrt(((vp + fp) * (vp + fn) * (vn + fp) * (vn + fn)).clamp(min=0.0))
    mcc = torch.where(mcc_den > 0, (vp * vn - fp * fn) / mcc_den.clamp(min=1e-30), torch.zeros((), dtype=torch.float64))

    pe = ((vp + fp) * (vp + fn) + (vn + fn) * (vn + fp)) / (tot * tot)
    kappa = torch.where((1.0 - pe).abs() > 1e-12, (acc - pe) / (1.0 - pe).clamp(min=1e-30), torch.zeros((), dtype=torch.float64))

    order = torch.argsort(pr, descending=True, stable=True)
    pr_s = pr[order]
    y_s = yt[order].to(torch.float64)

    tps = torch.cumsum(y_s, dim=0)
    fps = torch.cumsum(1.0 - y_s, dim=0)

    distinct = torch.ones_like(pr_s, dtype=torch.bool)
    distinct[:-1] = pr_s[:-1] != pr_s[1:]
    tp_u = tps[distinct]
    fp_u = fps[distinct]

    zero1 = torch.zeros(1, dtype=torch.float64)
    tpr = torch.cat([zero1, tp_u / tot_pos])
    fpr = torch.cat([zero1, fp_u / tot_neg])
    auc_roc = torch.trapezoid(tpr, fpr)

    rec = tp_u / tot_pos
    prec = tp_u / (tp_u + fp_u).clamp(min=1.0)
    rec_prev = torch.cat([zero1, rec[:-1]])
    auc_pr = ((rec - rec_prev) * prec).sum()

    return {
        "vp": int(vp.item()),
        "vn": int(vn.item()),
        "fp": int(fp.item()),
        "fn": int(fn.item()),
        "vp_norm": round(float((vp / tot_pos).item()), 6),
        "fn_norm": round(float((fn / tot_pos).item()), 6),
        "vn_norm": round(float((vn / tot_neg).item()), 6),
        "fp_norm": round(float((fp / tot_neg).item()), 6),
        "acuracia": round(float(acc.item()), 6),
        "acuracia_balanceada": round(float(bacc.item()), 6),
        "sensibilidade": round(float(sens.item()), 6),
        "especificidade": round(float(esp.item()), 6),
        "precisao_vpp": round(float(vpp.item()), 6),
        "vpn": round(float(vpn.item()), 6),
        "f1_score": round(float(f1.item()), 6),
        "auc_roc": round(float(auc_roc.item()), 6),
        "auc_pr": round(float(auc_pr.item()), 6),
        "mcc": round(float(mcc.item()), 6),
        "kappa": round(float(kappa.item()), 6),
    }


# =============================================================================
# EXECUÇÃO DO REGIME 1 (TREINO PADRÃO + K-FOLD POR PACIENTE) E REGIME 2 (GRIDSEARCH)
# =============================================================================

def executar_modelo_regime1_cpu(
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_threads: int,
    seed: int = SEED,
) -> Tuple[np.ndarray, float, float]:
    """Ajusta o classificador padrão (Regime 1) no treino e prediz probabilidades no teste."""
    est = construir_estimador_sklearn(clf_name, y_tr, n_threads_model=n_threads, seed=seed)
    t0 = time.perf_counter()
    est.fit(X_tr, y_tr)
    t_treino = time.perf_counter() - t0

    t1 = time.perf_counter()
    probs = est.predict_proba(X_te)[:, 1].astype(np.float32)
    t_teste = time.perf_counter() - t1
    return probs, t_treino, t_teste


def _avaliar_uma_dobra_regime1(
    clf_name: str,
    X_f_tr: np.ndarray,
    y_f_tr: np.ndarray,
    X_f_va: np.ndarray,
    y_f_va: np.ndarray,
    n_threads_model: int,
    seed: int,
) -> Dict[str, float]:
    probs_va, _, _ = executar_modelo_regime1_cpu(
        clf_name, X_f_tr, y_f_tr, X_f_va, n_threads=n_threads_model, seed=seed
    )
    preds_va = (probs_va >= 0.5).astype(np.int64)
    return calcular_todas_metricas_cpu(y_f_va, preds_va, probs_va)


def avaliar_kfold_regime1_cpu(
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    patient_tr_np: np.ndarray,
    n_folds: int,
    n_threads: int,
) -> Dict[str, float]:
    """
    Executa StratifiedGroupKFold (agrupado por patient_id) estritamente dentro dos 80% de treino.
    Para estimadores single-thread (ex.: GradientBoosting, LogisticRegression, NaiveBayes),
    paraleliza as K dobras em múltiplos processos via joblib para acelerar até K vezes em CPU.
    """
    n_p_pos = int(np.unique(patient_tr_np[y_tr == 1]).size)
    n_p_neg = int(np.unique(patient_tr_np[y_tr == 0]).size)
    n_folds_eff = max(2, min(n_folds, n_p_pos, n_p_neg))

    sgkf = StratifiedGroupKFold(n_splits=n_folds_eff, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(np.zeros(len(y_tr)), y_tr, patient_tr_np))

    if clf_name in ("GradientBoosting", "LogisticRegression", "NaiveBayes"):
        n_par = min(n_folds_eff, max(1, n_threads))
        fold_metrics = joblib.Parallel(n_jobs=n_par)(
            joblib.delayed(_avaliar_uma_dobra_regime1)(
                clf_name, X_tr[i_tr], y_tr[i_tr], X_tr[i_va], y_tr[i_va], 1, SEED + f_i
            )
            for f_i, (i_tr, i_va) in enumerate(splits)
        )
    else:
        fold_metrics = [
            _avaliar_uma_dobra_regime1(
                clf_name, X_tr[i_tr], y_tr[i_tr], X_tr[i_va], y_tr[i_va], n_threads, SEED + f_i
            )
            for f_i, (i_tr, i_va) in enumerate(splits)
        ]

    def _ms(chave: str) -> Tuple[float, float]:
        arr = np.asarray([m[chave] for m in fold_metrics], dtype=np.float64)
        dp = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        return round(float(arr.mean()), 6), round(dp, 6)

    acc_m, acc_s = _ms("acuracia")
    f1_m, f1_s = _ms("f1_score")
    auc_m, auc_s = _ms("auc_roc")
    apr_m, apr_s = _ms("auc_pr")
    return {
        "cv_folds": n_folds_eff,
        "cv_acc_media": acc_m,
        "cv_acc_dp": acc_s,
        "cv_f1_media": f1_m,
        "cv_f1_dp": f1_s,
        "cv_auc_media": auc_m,
        "cv_auc_dp": auc_s,
        "cv_aucpr_media": apr_m,
        "cv_aucpr_dp": apr_s,
    }


def _scorer_metricas_exatas(estimator: BaseEstimator, X_val: np.ndarray, y_val: np.ndarray) -> Dict[str, float]:
    """Scorer multi-métrica exato (idêntico às métricas da Fase 6) para o GridSearchCV."""
    probs = estimator.predict_proba(X_val)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)
    m = calcular_todas_metricas_cpu(y_val, preds, probs)
    return {
        "f1": m["f1_score"],
        "auc_pr": m["auc_pr"],
        "auc_roc": m["auc_roc"],
        "acc": m["acuracia"],
    }


def executar_gridsearch_kfold_cpu(
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pat_tr_np: np.ndarray,
    X_te: np.ndarray,
    n_folds: int,
    n_threads: int,
    refit_metric: str = GRID_SEARCH_REFIT_METRIC,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, float], float, float]:
    """
    Executa GridSearchCV com StratifiedGroupKFold (agrupado por patient_id) estritamente
    nos 80% de treino, faz refit automático no treino completo com os melhores hiperparâmetros
    e retorna probabilidades no teste (20%), melhores parâmetros e métricas das K dobras.
    """
    n_p_pos = int(np.unique(pat_tr_np[y_tr == 1]).size)
    n_p_neg = int(np.unique(pat_tr_np[y_tr == 0]).size)
    n_folds_eff = max(2, min(n_folds, n_p_pos, n_p_neg))

    n_jobs_grid, n_threads_model = alocar_threads_grid_e_modelo(clf_name, n_threads)
    base_est = construir_estimador_sklearn(clf_name, y_tr, n_threads_model=n_threads_model, seed=SEED)
    param_grid = PARAM_GRIDS[clf_name]
    sgkf = StratifiedGroupKFold(n_splits=n_folds_eff, shuffle=True, random_state=SEED)

    t0 = time.perf_counter()
    grid = GridSearchCV(
        estimator=base_est,
        param_grid=param_grid,
        scoring=_scorer_metricas_exatas,
        refit=refit_metric,
        cv=sgkf,
        n_jobs=n_jobs_grid,
        return_train_score=False,
    )
    grid.fit(X_tr, y_tr, groups=pat_tr_np)
    t_treino_grid = time.perf_counter() - t0

    # Caso o modelo vencedor use menos threads durante a busca paralela, garante uso total na inferência
    best_est = grid.best_estimator_
    if hasattr(best_est, "n_jobs") and clf_name in ("RandomForest", "ExtraTrees", "XGBoost", "LightGBM"):
        best_est.set_params(n_jobs=n_threads)

    t1 = time.perf_counter()
    probs_te = best_est.predict_proba(X_te)[:, 1].astype(np.float32)
    t_teste = time.perf_counter() - t1

    bi = int(grid.best_index_)
    cv_res = grid.cv_results_

    def _extrair_cv(metric_key: str) -> Tuple[float, float]:
        vals = np.asarray(
            [cv_res[f"split{k}_test_{metric_key}"][bi] for k in range(n_folds_eff)],
            dtype=np.float64,
        )
        dp = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        return round(float(vals.mean()), 6), round(dp, 6)

    acc_m, acc_s = _extrair_cv("acc")
    f1_m, f1_s = _extrair_cv("f1")
    auc_m, auc_s = _extrair_cv("auc_roc")
    apr_m, apr_s = _extrair_cv("auc_pr")

    cv_summary = {
        "cv_folds": n_folds_eff,
        "cv_acc_media": acc_m,
        "cv_acc_dp": acc_s,
        "cv_f1_media": f1_m,
        "cv_f1_dp": f1_s,
        "cv_auc_media": auc_m,
        "cv_auc_dp": auc_s,
        "cv_aucpr_media": apr_m,
        "cv_aucpr_dp": apr_s,
    }
    return probs_te, dict(grid.best_params_), cv_summary, t_treino_grid, t_teste


def selecionar_configs_para_gridsearch(
    lista_configs: List[Tuple[str, str, str, str]],
    df_r1: pd.DataFrame,
) -> List[Tuple[str, str, str, str]]:
    """
    Seleciona quais configurações entram no Regime 2 (GridSearchCV) SEM olhar para o teste:
      - Se GRID_SEARCH_CONFIG_MODE == "all": todas as configurações disponíveis.
      - Se GRID_SEARCH_CONFIG_MODE for lista: exatamente as chaves listadas presentes no HDF5.
      - Se GRID_SEARCH_CONFIG_MODE == "auto_top": Top-N pelo F1 médio de K-Fold no TREINO
        (ou AUC-PR de K-Fold como desempate) + configurações âncora definidas no topo.
    """
    mapa_cfgs = {f"{g}__{c}": (g, c, m, b) for (g, c, m, b) in lista_configs}

    if isinstance(GRID_SEARCH_CONFIG_MODE, list):
        return [mapa_cfgs[k] for k in GRID_SEARCH_CONFIG_MODE if k in mapa_cfgs]

    if GRID_SEARCH_CONFIG_MODE == "all":
        return list(lista_configs)

    escolhidas: List[str] = []
    if df_r1["cv_f1_media"].notna().any():
        ranking_cv = (
            df_r1.sort_values(["cv_f1_media", "cv_aucpr_media"], ascending=False)
            .groupby("dataset_key", as_index=False)
            .first()
            .sort_values(["cv_f1_media", "cv_aucpr_media"], ascending=False)
        )
        escolhidas.extend(ranking_cv.head(GRID_SEARCH_TOP_N_CONFIGS)["dataset_key"].tolist())

    for anchor in GRID_SEARCH_ANCHOR_CONFIGS:
        if anchor in mapa_cfgs and anchor not in escolhidas:
            escolhidas.append(anchor)

    if not escolhidas:
        escolhidas = list(mapa_cfgs.keys())[: max(1, GRID_SEARCH_TOP_N_CONFIGS)]

    return [mapa_cfgs[k] for k in escolhidas if k in mapa_cfgs]


# =============================================================================
# IMPRESSÃO DOS QUADROS COMPARATIVOS PRINCIPAIS
# =============================================================================

def imprimir_comparativos(df_all: pd.DataFrame, df_comp_grid: pd.DataFrame | None = None) -> None:
    df_r1 = df_all[df_all["regime"] == "regime1_default_kfold"].copy()
    if len(df_r1) == 0:
        df_r1 = df_all.copy()

    print("\n" + "=" * 126)
    print("QUADRO 1 — MELHOR CLASSIFICADOR POR CONFIGURAÇÃO (REGIME 1: DEFAULT + K-FOLD NO TREINO, ORDENADO POR F1 NO TESTE)")
    print("=" * 126)
    melhores = (
        df_r1.sort_values(["f1_score", "auc_pr", "auc_roc"], ascending=False)
        .groupby("dataset_key", as_index=False)
        .first()
        .sort_values(["f1_score", "auc_pr"], ascending=False)
    )
    cols = [
        "dataset_key", "n_atributos", "classificador",
        "cv_f1_media", "cv_f1_dp", "f1_score", "auc_pr", "auc_roc",
        "sensibilidade", "especificidade", "precisao_vpp", "mcc", "tempo_total_pipeline_s",
    ]
    cols = [c for c in cols if c in melhores.columns]
    print(melhores[cols].to_string(index=False))

    print("\n" + "=" * 126)
    print("QUADRO 2 — DUELO EQUIVALENTE (REGIME 1): Apenas RRIs vs. RRIs+SVD (A) vs. RRIs+BTD (B e C, se disponíveis)")
    print("=" * 126)
    chaves_duelo = [
        "shared__a_rri5",
        "metodo_A_svd__k_rri_h",
        "metodo_A_svd__k_rri_i_morph",
        "metodo_A_svd__k_rri_j",
        "metodo_A_svd__k_rri_l",
        "metodo_A_svd__k_rri_svd_all_compact",
        "metodo_B_rapido__c_rri_btd7",
        "metodo_C_fiel__c_rri_btd7",
        "metodo_C_rapido__c_rri_btd7",
    ]
    sub = df_r1[df_r1["dataset_key"].isin(chaves_duelo)]
    cols_ord = [c for c in chaves_duelo if c in sub["dataset_key"].unique()]
    nomes_curtos = {
        "shared__a_rri5": "RRIs(5)",
        "metodo_A_svd__k_rri_h": "A:RRI+h",
        "metodo_A_svd__k_rri_i_morph": "A:RRI+im",
        "metodo_A_svd__k_rri_j": "A:RRI+j",
        "metodo_A_svd__k_rri_l": "A:RRI+l",
        "metodo_A_svd__k_rri_svd_all_compact": "A:RRI+SVD",
        "metodo_B_rapido__c_rri_btd7": "B:RRI+BTD",
        "metodo_C_fiel__c_rri_btd7": "Cf:RRI+BTD",
        "metodo_C_rapido__c_rri_btd7": "Cr:RRI+BTD",
    }

    if cols_ord:
        for metrica, titulo in [
            ("cv_f1_media", f"F1 K-Fold Treino ({CV_FOLDS} dobras)"),
            ("f1_score", "F1-Score Teste"),
            ("auc_pr", "AUC-PR Teste"),
        ]:
            if metrica not in sub.columns or sub[metrica].isna().all():
                continue
            piv = sub.pivot(index="classificador", columns="dataset_key", values=metrica)[cols_ord]
            piv = piv.rename(columns=nomes_curtos)
            print(f"\n  [{titulo} por classificador]:")
            print(piv.round(4).to_string())

    sub_c = df_r1[df_r1["grupo_h5"].isin(["metodo_C_fiel", "metodo_C_rapido"])]
    if {"metodo_C_fiel", "metodo_C_rapido"}.issubset(set(sub_c["grupo_h5"].unique())):
        print("\n" + "=" * 126)
        print("QUADRO 3 — COMPARATIVO DIRETO MODO FIEL vs. MODO RÁPIDO NO MÉTODO C (MELHOR CLASSIFICADOR POR CONFIG)")
        print("=" * 126)
        mel_c = (
            sub_c.sort_values(["f1_score", "auc_pr"], ascending=False)
            .groupby(["config", "modo_btd"], as_index=False)
            .first()
        )
        piv_c_f1 = mel_c.pivot(index="config", columns="modo_btd", values="f1_score")
        piv_c_auc = mel_c.pivot(index="config", columns="modo_btd", values="auc_roc")
        piv_c_apr = mel_c.pivot(index="config", columns="modo_btd", values="auc_pr")
        comp_c = pd.DataFrame({
            "F1_fiel": piv_c_f1["fiel"],
            "F1_rapido": piv_c_f1["rapido"],
            "dF1_pp": 100.0 * (piv_c_f1["rapido"] - piv_c_f1["fiel"]),
            "AUC_fiel": piv_c_auc["fiel"],
            "AUC_rapido": piv_c_auc["rapido"],
            "AUCPR_fiel": piv_c_apr["fiel"],
            "AUCPR_rapido": piv_c_apr["rapido"],
        })
        print(comp_c.round(4).to_string())

    if df_comp_grid is not None and len(df_comp_grid) > 0:
        print("\n" + "=" * 126)
        print(
            f"QUADRO 4 — REGIME 1 (DEFAULT) vs. REGIME 2 (GRID SEARCH + {GRID_SEARCH_CV_FOLDS}-FOLD StratifiedGroupKFold)"
        )
        print("=" * 126)
        cols_g = [
            "dataset_key", "classificador",
            "cv_f1_r1", "cv_f1_grid",
            "f1_teste_r1", "f1_teste_grid", "delta_f1_teste_pp",
            "auc_pr_r1", "auc_pr_grid", "tempo_grid_s", "best_params",
        ]
        print(
            df_comp_grid.sort_values(["f1_teste_grid", "auc_pr_grid"], ascending=False)[cols_g]
            .to_string(index=False)
        )
    print("=" * 126)


# =============================================================================
# EXECUÇÃO PRINCIPAL DA FASE 6
# =============================================================================

def main() -> None:
    t_ini = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, n_threads = configurar_cpu(
        seed=SEED,
        extra_info=f"XGBoost: {xgb.__version__} | LightGBM: {lgb.__version__}",
    )

    if not FASE5_H5_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo da Fase 5 não encontrado: {FASE5_H5_PATH}\n"
            f"Execute 'python fase5_atributos_analise.py' primeiro."
        )

    t_ext_map = carregar_tempos_extracao()
    print(f"Tempos de extração carregados (s): {t_ext_map}")

    grupos_info = [
        ("shared",          "Shared_Ritmo",     "nao_aplicavel"),
        ("metodo_A_svd",    "A_SVD",            "nao_aplicavel"),
        ("metodo_B_rapido", "B_Hankel_BTD",     "rapido"),
        ("metodo_C_fiel",   "C_SVD_Hankel_BTD", "fiel"),
        ("metodo_C_rapido", "C_SVD_Hankel_BTD", "rapido"),
    ]

    impl_notas = {
        "RandomForest": f"sklearn RandomForestClassifier (n_jobs={n_threads})",
        "ExtraTrees": f"sklearn ExtraTreesClassifier (n_jobs={n_threads})",
        "GradientBoosting": "sklearn GradientBoostingClassifier (sample_weight por dobra)",
        "XGBoost": f"XGBClassifier (CPU hist, scale_pos_weight, n_jobs={n_threads})",
        "LightGBM": f"LGBMClassifier (oficial CPU, balanced, n_jobs={n_threads})",
        "KNN": "Pipeline(ZScore + PyTorch BalancedDistanceKNN)",
        "LogisticRegression": "Pipeline(ZScore + sklearn LogisticRegression L-BFGS)",
        "NaiveBayes": "Pipeline(ZScore + sklearn GaussianNB)",
    }

    with h5py.File(FASE5_H5_PATH, "r") as f5:
        af_np = np.asarray(f5["AF"][:], dtype=np.int64)
        pat_np = np.asarray(f5["patient_id"][:], dtype=np.int64)
        is_test_np = np.asarray(f5["is_test"][:], dtype=np.uint8)
        exam_id_np = np.asarray(f5["exam_id"][:], dtype=np.int64)
        lead_names_svd = json.loads(f5.attrs.get("lead_names_svd", '["DII"]'))

        tr_mask_np = is_test_np == 0
        te_mask_np = is_test_np == 1
        assert len(set(pat_np[tr_mask_np]) & set(pat_np[te_mask_np])) == 0, "Vazamento de paciente detectado!"

        y_tr = af_np[tr_mask_np]
        y_te = af_np[te_mask_np]
        pat_tr_np = pat_np[tr_mask_np]

        lista_configs = []
        for g_h5, met_lbl, modo_btd in grupos_info:
            if g_h5 not in f5:
                continue
            for cfg_name in f5[g_h5].keys():
                lista_configs.append((g_h5, cfg_name, met_lbl, modo_btd))

        total_runs_r1 = len(lista_configs) * len(LISTA_8_CLASSIFICADORES)
        print(
            f"\nDivisão fixa: Treino={int(tr_mask_np.sum()):,} (FA={int(y_tr.sum()):,}) | "
            f"Teste={int(te_mask_np.sum()):,} (FA={int(y_te.sum()):,}) | "
            f"Derivações SVD={lead_names_svd} | Vazamento=0"
        )
        print(
            f"Etapa 1/2 — Regime 1 ({n_threads} threads): {len(lista_configs)} configs × "
            f"{len(LISTA_8_CLASSIFICADORES)} classificadores = {total_runs_r1} modelos | "
            f"K-Fold no treino={COMPUTE_CV_IN_REGIME1} (k={CV_FOLDS})"
        )

        linhas_r1: List[Dict] = []
        probs_teste: Dict[str, np.ndarray] = {
            "y_test": y_te.astype(np.uint8),
            "exam_id_test": exam_id_np[te_mask_np],
            "patient_id_test": pat_np[te_mask_np],
        }

        # ---------------------------------------------------------------------
        # ETAPA 1: REGIME 1 (HIPERPARÂMETROS PADRÃO + K-FOLD CV NO TREINO)
        # ---------------------------------------------------------------------
        with tqdm(total=total_runs_r1, desc="Fase 6 — Regime 1 + K-Fold (CPU)", unit="modelo") as pbar:
            for g_h5, cfg_name, met_lbl, modo_btd in lista_configs:
                ds = f5[g_h5][cfg_name]
                X_np = np.asarray(ds[:], dtype=np.float32)
                origem_cfg = str(ds.attrs.get("origem", ""))
                n_attr = int(X_np.shape[1])
                ds_key = f"{g_h5}__{cfg_name}"
                t_ext = tempo_extracao_config(g_h5, cfg_name, t_ext_map)

                X_tr = np.ascontiguousarray(X_np[tr_mask_np])
                X_te = np.ascontiguousarray(X_np[te_mask_np])

                for clf_name in LISTA_8_CLASSIFICADORES:
                    ram_antes = medir_ram_atual_mb()
                    probs, t_tr, t_te = executar_modelo_regime1_cpu(
                        clf_name, X_tr, y_tr, X_te, n_threads=n_threads, seed=SEED
                    )
                    preds = (probs >= 0.5).astype(np.int64)
                    metricas = calcular_todas_metricas_cpu(y_te, preds, probs)

                    if COMPUTE_CV_IN_REGIME1:
                        cv_m = avaliar_kfold_regime1_cpu(
                            clf_name, X_tr, y_tr, pat_tr_np, CV_FOLDS, n_threads=n_threads
                        )
                    else:
                        cv_m = {
                            "cv_folds": 0,
                            "cv_acc_media": float("nan"), "cv_acc_dp": float("nan"),
                            "cv_f1_media": float("nan"), "cv_f1_dp": float("nan"),
                            "cv_auc_media": float("nan"), "cv_auc_dp": float("nan"),
                            "cv_aucpr_media": float("nan"), "cv_aucpr_dp": float("nan"),
                        }

                    ram_atual_mb = max(ram_antes, medir_ram_atual_mb())
                    t_cls = t_tr + t_te
                    t_tot = (t_ext + t_cls) if math.isfinite(t_ext) else float("nan")

                    linhas_r1.append({
                        "regime": "regime1_default_kfold",
                        "dataset_key": ds_key,
                        "grupo_h5": g_h5,
                        "metodo": met_lbl,
                        "config": cfg_name,
                        "modo_btd": modo_btd,
                        "origem_config": origem_cfg,
                        "n_atributos": n_attr,
                        "classificador": clf_name,
                        "best_params": "default",
                        "implementacao_cpu": impl_notas[clf_name],
                        "dispositivo": f"CPU_LINUX_{n_threads}T",
                        "class_weight": bool(USE_CLASS_WEIGHT),
                        **metricas,
                        **cv_m,
                        "tempo_extracao_s": t_ext,
                        "tempo_treino_s": round(t_tr, 4),
                        "tempo_teste_s": round(t_te, 4),
                        "tempo_classificacao_s": round(t_cls, 4),
                        "tempo_total_pipeline_s": (round(t_tot, 2) if math.isfinite(t_tot) else float("nan")),
                        "cpu_ram_rss_mb": round(ram_atual_mb, 1),
                    })
                    probs_teste[f"r1__{ds_key}__{clf_name}"] = probs.astype(np.float32)
                    pbar.update(1)

        df_r1 = pd.DataFrame(linhas_r1)
        linhas_r2: List[Dict] = []
        linhas_comp_grid: List[Dict] = []

        # ---------------------------------------------------------------------
        # ETAPA 2: REGIME 2 (GRID SEARCH + StratifiedGroupKFold NO TREINO)
        # ---------------------------------------------------------------------
        if ENABLE_GRID_SEARCH:
            configs_grid = selecionar_configs_para_gridsearch(lista_configs, df_r1)
            clfs_grid = [c for c in GRID_SEARCH_CLASSIFIERS if c in PARAM_GRIDS]
            total_runs_r2 = len(configs_grid) * len(clfs_grid)

            print(
                f"\nEtapa 2/2 — Regime 2 GridSearchCV + {GRID_SEARCH_CV_FOLDS}-Fold StratifiedGroupKFold "
                f"(refit='{GRID_SEARCH_REFIT_METRIC}'): "
                f"{len(configs_grid)} configs × {len(clfs_grid)} classificadores = {total_runs_r2} buscas"
            )
            print(f"  Configs selecionadas (via K-Fold no treino): {[f'{g}__{c}' for g, c, _, _ in configs_grid]}")

            mapa_r1 = {
                (row["dataset_key"], row["classificador"]): row
                for row in linhas_r1
            }

            with tqdm(total=total_runs_r2, desc="Fase 6 — Regime 2 GridSearchCV (CPU)", unit="busca") as pbar2:
                for g_h5, cfg_name, met_lbl, modo_btd in configs_grid:
                    ds = f5[g_h5][cfg_name]
                    X_np = np.asarray(ds[:], dtype=np.float32)
                    origem_cfg = str(ds.attrs.get("origem", ""))
                    n_attr = int(X_np.shape[1])
                    ds_key = f"{g_h5}__{cfg_name}"
                    t_ext = tempo_extracao_config(g_h5, cfg_name, t_ext_map)

                    X_tr = np.ascontiguousarray(X_np[tr_mask_np])
                    X_te = np.ascontiguousarray(X_np[te_mask_np])

                    for clf_name in clfs_grid:
                        ram_antes = medir_ram_atual_mb()
                        probs_g, best_params, cv_g, t_tr_g, t_te_g = executar_gridsearch_kfold_cpu(
                            clf_name=clf_name,
                            X_tr=X_tr,
                            y_tr=y_tr,
                            pat_tr_np=pat_tr_np,
                            X_te=X_te,
                            n_folds=GRID_SEARCH_CV_FOLDS,
                            n_threads=n_threads,
                            refit_metric=GRID_SEARCH_REFIT_METRIC,
                        )
                        preds_g = (probs_g >= 0.5).astype(np.int64)
                        metricas_g = calcular_todas_metricas_cpu(y_te, preds_g, probs_g)
                        ram_atual_mb = max(ram_antes, medir_ram_atual_mb())

                        t_cls_g = t_tr_g + t_te_g
                        t_tot_g = (t_ext + t_cls_g) if math.isfinite(t_ext) else float("nan")
                        best_params_str = json.dumps(best_params, ensure_ascii=False)

                        linhas_r2.append({
                            "regime": "regime2_gridsearch_kfold",
                            "dataset_key": ds_key,
                            "grupo_h5": g_h5,
                            "metodo": met_lbl,
                            "config": cfg_name,
                            "modo_btd": modo_btd,
                            "origem_config": origem_cfg,
                            "n_atributos": n_attr,
                            "classificador": clf_name,
                            "best_params": best_params_str,
                            "implementacao_cpu": impl_notas[clf_name] + " [GridSearchCV]",
                            "dispositivo": f"CPU_LINUX_{n_threads}T",
                            "class_weight": bool(USE_CLASS_WEIGHT),
                            **metricas_g,
                            **cv_g,
                            "tempo_extracao_s": t_ext,
                            "tempo_treino_s": round(t_tr_g, 4),
                            "tempo_teste_s": round(t_te_g, 4),
                            "tempo_classificacao_s": round(t_cls_g, 4),
                            "tempo_total_pipeline_s": (round(t_tot_g, 2) if math.isfinite(t_tot_g) else float("nan")),
                            "cpu_ram_rss_mb": round(ram_atual_mb, 1),
                        })
                        probs_teste[f"r2__{ds_key}__{clf_name}"] = probs_g.astype(np.float32)

                        r1_ref = mapa_r1.get((ds_key, clf_name))
                        linhas_comp_grid.append({
                            "dataset_key": ds_key,
                            "classificador": clf_name,
                            "cv_folds": cv_g["cv_folds"],
                            "cv_f1_r1": r1_ref["cv_f1_media"] if r1_ref else float("nan"),
                            "cv_f1_grid": cv_g["cv_f1_media"],
                            "f1_teste_r1": r1_ref["f1_score"] if r1_ref else float("nan"),
                            "f1_teste_grid": metricas_g["f1_score"],
                            "delta_f1_teste_pp": round(
                                100.0 * (metricas_g["f1_score"] - (r1_ref["f1_score"] if r1_ref else 0.0)), 2
                            ),
                            "auc_pr_r1": r1_ref["auc_pr"] if r1_ref else float("nan"),
                            "auc_pr_grid": metricas_g["auc_pr"],
                            "auc_roc_r1": r1_ref["auc_roc"] if r1_ref else float("nan"),
                            "auc_roc_grid": metricas_g["auc_roc"],
                            "tempo_grid_s": round(t_tr_g, 3),
                            "best_params": best_params_str,
                        })
                        pbar2.update(1)

    df_res = pd.DataFrame(linhas_r1 + linhas_r2)
    df_comp_grid = pd.DataFrame(linhas_comp_grid) if linhas_comp_grid else None

    csv_out = OUTPUT_DIR / "fase6_resultados_classificacao.csv"
    grid_csv_out = OUTPUT_DIR / "fase6_gridsearch_comparativo.csv"
    npz_out = OUTPUT_DIR / "fase6_predicoes_teste.npz"

    df_res.to_csv(csv_out, index=False)
    if df_comp_grid is not None and len(df_comp_grid) > 0:
        df_comp_grid.to_csv(grid_csv_out, index=False)
    np.savez_compressed(npz_out, **probs_teste)

    imprimir_comparativos(df_res, df_comp_grid)

    tempo_total_f6 = time.perf_counter() - t_ini
    ram_pico = medir_ram_pico_mb()

    melhor_r1 = (
        df_r1.sort_values(["f1_score", "auc_pr"], ascending=False)
        .iloc[0][["dataset_key", "metodo", "classificador", "cv_f1_media", "f1_score", "auc_pr", "auc_roc", "mcc"]]
        .to_dict()
    )
    melhor_r2 = None
    if linhas_r2:
        df_r2 = pd.DataFrame(linhas_r2)
        melhor_r2 = (
            df_r2.sort_values(["f1_score", "auc_pr"], ascending=False)
            .iloc[0][["dataset_key", "metodo", "classificador", "cv_f1_media", "f1_score", "auc_pr", "auc_roc", "mcc", "best_params"]]
            .to_dict()
        )

    resumo = {
        "regimes_executados": ["regime1_default_kfold"] + (["regime2_gridsearch_kfold"] if ENABLE_GRID_SEARCH else []),
        "backend": "CPU_LINUX",
        "lead_names_svd": lead_names_svd,
        "n_threads_cpu": n_threads,
        "cv_folds": CV_FOLDS if COMPUTE_CV_IN_REGIME1 else 0,
        "enable_grid_search": ENABLE_GRID_SEARCH,
        "grid_search_cv_folds": GRID_SEARCH_CV_FOLDS if ENABLE_GRID_SEARCH else 0,
        "grid_search_refit_metric": GRID_SEARCH_REFIT_METRIC if ENABLE_GRID_SEARCH else None,
        "n_configuracoes_regime1": len(lista_configs),
        "n_modelos_regime1": len(linhas_r1),
        "n_buscas_gridsearch": len(linhas_r2),
        "use_class_weight": USE_CLASS_WEIGHT,
        "tempo_total_fase6_s": round(tempo_total_f6, 2),
        "ram_pico_mb": round(ram_pico, 1),
        "melhor_regime1_f1": melhor_r1,
        "melhor_regime2_gridsearch_f1": melhor_r2,
        "csv_resultados": str(csv_out),
        "csv_gridsearch_comparativo": str(grid_csv_out) if linhas_r2 else None,
        "npz_predicoes": str(npz_out),
    }
    resumo_path = OUTPUT_DIR / "fase6_resumo.json"
    resumo_path.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nCSV consolidado salvo em   : {csv_out} ({len(df_res)} linhas)")
    if linhas_r2:
        print(f"Comparativo GridSearch em  : {grid_csv_out} ({len(linhas_r2)} buscas)")
    print(f"Predições teste salvas em  : {npz_out}")
    print(f"Resumo salvo em            : {resumo_path}")
    print(f"Tempo total da Fase 6 (CPU): {tempo_total_f6:.2f} s | Pico RAM: {ram_pico:.1f} MB")


if __name__ == "__main__":
    main()
