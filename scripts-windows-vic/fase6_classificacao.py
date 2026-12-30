# -*- coding: utf-8 -*-
"""
FASE 6 (Windows, CPU e CUDA) — Classificação FA vs. não-FA
(9 Classificadores incluindo SVM de Geirnaert et al. 2018 — K-Fold + GridSearchCV por paciente)

Destaques metodológicos:
1. Incorporação completa do pipeline de classificação de Geirnaert et al. (2018):
   - Inclui o classificador Support Vector Machine (`SVM`, testando kernels `linear` e `rbf`,
     Seções IV-A e IV-B) ao lado dos 8 classificadores tradicionais (`RandomForest`,
     `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `KNN`, `LogisticRegression`,
     `NaiveBayes`).
   - Para todas as configurações do grupo `geirnaert_2018`, utiliza `GeirnaertFoldFeatureExtractor`
     dentro do `Pipeline`: em cada dobra do `StratifiedGroupKFold` e do `GridSearchCV`, a matriz
     `D_model` (base `B`, `U_time`, `S` e banco `c_tilde_rec`) é reajustada ESTRITAMENTE nos
     pacientes de treino da dobra, e as gravações de validação/teste são projetadas como inéditas
     via `c_rec^(new) = S^-1 U_time^T x_r^(new)` (zero vazamento de subespaço e de similaridade!).
2. Validação Cruzada K-Fold + GridSearchCV sem Vazamento:
   - Teste (15%) reservado para avaliação. Dentro do treino (70%), `StratifiedGroupKFold` agrupado
     por `patient_id` (5 dobras por padrão).
   - Regime 1 (`regime1_default_kfold`) + Regime 2 (`regime2_gridsearch_kfold`).
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple, Union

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
from sklearn.svm import SVC
from tqdm import tqdm

from config_gpu import (
    configurar_execucao, dispositivo, medir_vram_pico_mb, validar_particoes, verificar_xgboost,
    medir_ram_atual_mb,
    medir_ram_pico_mb,
    obter_diretorios,
)
from geirnaert_svd_mlsvd import DEFAULT_TOP_W, GeirnaertFoldFeatureExtractor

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

# Calibração do limiar de decisão τ* estritamente na Validação (zero vazamento no Teste):
# Corrige a subcalibração sob corte fixo 0,50 (especialmente em ExtraTrees, GradientBoosting, SVM e KNN),
# mantendo todas as métricas padrão em τ=0,50 preservadas lado a lado para comparação direta.
ENABLE_THRESHOLD_CALIBRATION_VAL = True
THRESHOLD_GRID_MIN = 0.05
THRESHOLD_GRID_MAX = 0.95
THRESHOLD_GRID_STEPS = 181

# -----------------------------------------------------------------------------
# CONFIGURAÇÃO DO K-FOLD (DENTRO DOS 70% DE TREINO, AGRUPADO POR PACIENTE)
# -----------------------------------------------------------------------------
COMPUTE_CV_IN_REGIME1 = True   # True = calcula K-Fold CV em todas as configs do Regime 1
CV_FOLDS = 5                   # Nº de dobras do StratifiedGroupKFold (ex.: 5 ou 10)

# -----------------------------------------------------------------------------
# CONFIGURAÇÃO DO GRID SEARCH (REGIME 2 — OTIMIZAÇÃO NO TREINO COM K-FOLD)
# -----------------------------------------------------------------------------
ENABLE_GRID_SEARCH = True
GRID_SEARCH_CV_FOLDS = CV_FOLDS
GRID_SEARCH_REFIT_METRIC = "f1"  # Opções: "f1", "auc_pr", "auc_roc" ou "acc"

# Quais configurações de atributos entram no GridSearchCV:
# - "auto_top": seleciona pelo F1 da validação, depois F1 médio da CV, mais as âncoras.
# - "all"     : aplica GridSearchCV em todas as configurações disponíveis.
# - lista     : lista explícita de dataset_keys.
GRID_SEARCH_CONFIG_MODE: Union[str, List[str]] = "auto_top"
GRID_SEARCH_TOP_N_CONFIGS = 3
GRID_SEARCH_ANCHOR_CONFIGS = [
    "shared__a_hrv_geirnaert",
    "geirnaert_2018__g6_hrv_sim_scores",
    "geirnaert_2018__g4_hrv_c_rec",
    "metodo_A_svd__k_rri_svd_all_compact",
    "metodo_B_rapido__c_rri_btd7",
    "metodo_B_rapido__c_btd7_hist30",
    "metodo_C_fiel__c_rri_btd7",
    "metodo_C_fiel__c_btd7_hist30",
    "metodo_C_rapido__c_rri_btd7",
    "metodo_C_rapido__c_btd7_hist30",
]

# Classificadores incluídos no GridSearchCV (todos os 9 classificadores, incluindo SVM de Geirnaert 2018)
GRID_SEARCH_CLASSIFIERS = [
    "SVM",
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "XGBoost",
    "LightGBM",
    "KNN",
    "LogisticRegression",
    "NaiveBayes",
]

ParamGridType = Union[Dict[str, List[Any]], List[Dict[str, List[Any]]]]

# Grades de hiperparâmetros (com prefixo 'clf__' para compatibilidade universal com Pipeline)
PARAM_GRIDS: Dict[str, ParamGridType] = {
    "SVM": [
        # Geirnaert et al. (2018), Seções IV-A e IV-B: testa kernels linear e RBF via CV
        {"clf__kernel": ["linear"], "clf__C": [0.1, 1.0, 10.0]},
        {"clf__kernel": ["rbf"], "clf__C": [0.1, 1.0, 10.0], "clf__gamma": ["scale", "auto"]},
    ],
    "RandomForest": {
        "clf__n_estimators": [150, 300],
        "clf__max_depth": [15, 30, None],
        "clf__min_samples_leaf": [1, 3],
    },
    "ExtraTrees": {
        "clf__n_estimators": [150, 300],
        "clf__max_depth": [15, 30, None],
        "clf__min_samples_leaf": [1, 3],
    },
    "GradientBoosting": {
        "clf__n_estimators": [100, 150],
        "clf__learning_rate": [0.05, 0.1],
        "clf__max_depth": [3],
    },
    "XGBoost": {
        "clf__n_estimators": [100, 250],
        "clf__max_depth": [4, 6],
        "clf__learning_rate": [0.05, 0.1],
        "clf__subsample": [0.8, 1.0],
    },
    "LightGBM": {
        "clf__n_estimators": [100, 250],
        "clf__num_leaves": [15, 31, 63],
        "clf__learning_rate": [0.05, 0.1, 0.15],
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

# Parâmetros padrão do Regime 1
SVM_C_DEFAULT = 1.0
SVM_KERNEL_DEFAULT = "rbf"
KNN_K = 5
KNN_CHUNK_SIZE = 512
LR_C = 1.0
LR_MAX_ITER = 300
NB_VAR_SMOOTHING = 1e-9

SEED = 42

LISTA_CLASSIFICADORES = [
    "SVM",
    "RandomForest",
    "ExtraTrees",
    "GradientBoosting",
    "XGBoost",
    "LightGBM",
    "KNN",
    "LogisticRegression",
    "NaiveBayes",
]

# Mapeamento das configurações dinâmicas do grupo geirnaert_2018 (output_mode, usa_hrv12)
GEIRNAERT_DYNAMIC_MAP: Dict[str, Tuple[str, bool]] = {
    "g1_c_rec": ("c_rec", False),
    "g2_c_tilde_norm": ("c_tilde", False),
    "g3_sim_scores": ("sim_scores", False),
    "g4_hrv_c_rec": ("c_rec", True),
    "g5_hrv_c_tilde": ("c_tilde", True),
    "g6_hrv_sim_scores": ("sim_scores", True),
}


# =============================================================================
# ESTIMADORES E TRANSFORMADORES COMPATÍVEIS COM SCIKIT-LEARN PIPELINE / GRIDSEARCH
# =============================================================================

def pesos_balanceados_np(y_tr: np.ndarray, use_class_weight: bool) -> np.ndarray:
    n = float(len(y_tr))
    if not use_class_weight:
        return np.ones(len(y_tr), dtype=np.float32)
    n_pos = float((y_tr == 1).sum())
    n_neg = max(n - n_pos, 1.0)
    w_pos = n / (2.0 * max(n_pos, 1.0))
    w_neg = n / (2.0 * n_neg)
    return np.where(y_tr == 1, w_pos, w_neg).astype(np.float32)


class ZScoreTrainScaler(BaseEstimator, TransformerMixin):
    """Padronização Z-score em float64 ajustada estritamente nos dados da dobra de treino."""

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


class BalancedMarginSVMClassifier(BaseEstimator, ClassifierMixin):
    """
    Support Vector Machine (SVC) de Geirnaert et al. (2018) com ponderação balanceada de classes.
    Usa a margem contínua `decision_function(X)` mapeada por sigmoide monotônica:
      - O corte `prob >= 0.5` coincide EXATAMENTE com a fronteira `w^T phi(x) + b >= 0` do SVM
        balanceado (Figura 4 do artigo), sem distorção de calibração Platt em base desbalanceada;
      - Preserva AUC-ROC e AUC-PR exatas e acelera o treino em ~5x em CPU.
    """

    _estimator_type = "classifier"

    def __init__(
        self,
        C: float = SVM_C_DEFAULT,
        kernel: str = SVM_KERNEL_DEFAULT,
        gamma: str | float = "scale",
        use_class_weight: bool = True,
        random_state: int = SEED,
    ):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.use_class_weight = use_class_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BalancedMarginSVMClassifier":
        y_int = np.asarray(y, dtype=np.int64)
        self.classes_ = np.array([0, 1], dtype=np.int64)
        cw = "balanced" if self.use_class_weight else None
        self.svc_ = SVC(
            C=float(self.C),
            kernel=self.kernel,
            gamma=self.gamma,
            class_weight=cw,
            probability=False,
            cache_size=500,
            max_iter=5000,
            random_state=self.random_state,
        )
        self.svc_.fit(X, y_int)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        margins = np.asarray(self.svc_.decision_function(X), dtype=np.float64)
        margins_c = np.clip(margins, -40.0, 40.0)
        p1 = 1.0 / (1.0 + np.exp(-margins_c))
        return np.column_stack([1.0 - p1, p1]).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


class BalancedDistanceKNNClassifier(BaseEstimator, ClassifierMixin):
    """KNN exato em PyTorch com ponderação (1 / distância) × peso balanceado de classe."""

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
        device = dispositivo()
        X_te_t = torch.as_tensor(np.ascontiguousarray(X, dtype=np.float32), device=device)
        X_tr_t = torch.as_tensor(self.X_tr_, device=device)
        y_t = torch.as_tensor(self.y_tr_, device=device)
        sw_t = torch.as_tensor(self.sw_tr_, device=device)

        n_te = X_te_t.shape[0]
        k_eff = max(1, min(int(self.n_neighbors), X_tr_t.shape[0]))
        probs_pos = torch.empty(n_te, dtype=torch.float32, device=device)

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

        p1 = np.clip(probs_pos.cpu().numpy(), 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1]).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(np.int64)


class WeightedGradientBoostingClassifier(BaseEstimator, ClassifierMixin):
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


class XGBPorDobra(xgb.XGBClassifier):
    """O GridSearchCV clona o estimador antes de fornecer o y de cada dobra."""

    def fit(self, X, y, **kwargs):
        if USE_CLASS_WEIGHT:
            pos = np.count_nonzero(y == 1)
            self.set_params(scale_pos_weight=(len(y) - pos) / max(pos, 1))
        super().fit(X, y, **kwargs)
        verificar_xgboost(self)
        return self


def construir_pipeline_classificador(
    clf_name: str,
    n_threads_model: int,
    seed: int = SEED,
    geirnaert_step: GeirnaertFoldFeatureExtractor | None = None,
) -> Pipeline:
    """
    Constrói um `sklearn.pipeline.Pipeline` unificado com etapa final nomeada `'clf'`:
      - Se `geirnaert_step` for fornecido (configs `geirnaert_2018`), a 1ª etapa do Pipeline
        riconstrói `D_model` apenas nos exames da dobra de treino atual!
      - Modelos sensíveis a escala (`SVM`, `KNN`, `LogisticRegression`, `NaiveBayes`) incluem
        automaticamente `ZScoreTrainScaler` ajustado por dobra.
    """
    cw = "balanced" if USE_CLASS_WEIGHT else None

    steps: List[Tuple[str, Any]] = []
    if geirnaert_step is not None:
        steps.append(("geirnaert", geirnaert_step))

    if clf_name == "SVM":
        steps.append(("scaler", ZScoreTrainScaler(clip_value=20.0)))
        steps.append(("clf", BalancedMarginSVMClassifier(
            C=SVM_C_DEFAULT,
            kernel=SVM_KERNEL_DEFAULT,
            gamma="scale",
            use_class_weight=USE_CLASS_WEIGHT,
            random_state=seed,
        )))
    elif clf_name == "RandomForest":
        steps.append(("clf", RandomForestClassifier(
            n_estimators=100, class_weight=cw, n_jobs=n_threads_model, random_state=seed
        )))
    elif clf_name == "ExtraTrees":
        steps.append(("clf", ExtraTreesClassifier(
            n_estimators=100, class_weight=cw, n_jobs=n_threads_model, random_state=seed
        )))
    elif clf_name == "GradientBoosting":
        steps.append(("clf", WeightedGradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            use_class_weight=USE_CLASS_WEIGHT, random_state=seed,
        )))
    elif clf_name == "XGBoost":
        steps.append(("clf", XGBPorDobra(
            n_estimators=100, device=dispositivo().type, tree_method="hist",
            n_jobs=n_threads_model, eval_metric="logloss", random_state=seed, verbosity=0,
        )))
    elif clf_name == "LightGBM":
        steps.append(("clf", lgb.LGBMClassifier(
            n_estimators=100, learning_rate=0.1, num_leaves=31, class_weight=cw,
            n_jobs=n_threads_model, random_state=seed, verbose=-1,
        )))
    elif clf_name == "KNN":
        steps.append(("scaler", ZScoreTrainScaler(clip_value=None)))
        steps.append(("clf", BalancedDistanceKNNClassifier(
            n_neighbors=KNN_K, p=2.0, use_class_weight=USE_CLASS_WEIGHT, chunk_size=KNN_CHUNK_SIZE,
        )))
    elif clf_name == "LogisticRegression":
        steps.append(("scaler", ZScoreTrainScaler(clip_value=20.0)))
        steps.append(("clf", LogisticRegression(
            C=LR_C, solver="lbfgs", max_iter=LR_MAX_ITER, class_weight=cw, random_state=seed,
        )))
    elif clf_name == "NaiveBayes":
        priors = [0.5, 0.5] if USE_CLASS_WEIGHT else None
        steps.append(("scaler", ZScoreTrainScaler(clip_value=None)))
        steps.append(("clf", GaussianNB(var_smoothing=NB_VAR_SMOOTHING, priors=priors)))
    else:
        raise ValueError(f"Classificador desconhecido: {clf_name}")

    return Pipeline(steps)


def alocar_threads_grid_e_modelo(clf_name: str, n_threads_total: int) -> Tuple[str, int, int]:
    """Define (backend_joblib, n_jobs_grid, n_threads_model) para o classificador selecionado."""
    # Evita processos concorrentes sobre a mesma GPU no GridSearchCV.
    if clf_name == "KNN" or (clf_name == "XGBoost" and dispositivo().type == "cuda"):
        return "sequential", 1, n_threads_total
    if clf_name in ("LogisticRegression", "NaiveBayes"):
        return "sequential", 1, 1
    if clf_name == "SVM":
        # libsvm em C++ libera o GIL no scikit-learn -> paraleliza candidatos em threads!
        return "threading", min(6, max(1, n_threads_total)), 1
    if clf_name == "GradientBoosting":
        return "loky", max(1, min(8, n_threads_total)), 1
    workers = min(4, max(1, n_threads_total))
    threads_per_model = max(1, n_threads_total // workers)
    return "threading", workers, threads_per_model


# =============================================================================
# TEMPOS DE EXTRAÇÃO DAS FASES ANTERIORES
# =============================================================================

def carregar_tempos_extracao() -> Dict[str, float]:
    t = {
        "f2": float("nan"),
        "f3_beats": float("nan"),
        "f3_hankel": float("nan"),
        "f5_geirnaert": float("nan"),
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
        t["f3_hankel"] = float(d3.get("tempo_passagem2_hankel_svd_s", 0.0))

    metas = {}
    if FASE5_H5_PATH.exists():
        with h5py.File(FASE5_H5_PATH, "r") as f5:
            metas = json.loads(f5.attrs.get("bancos_btd_meta", "{}"))
    for pasta, nome, tags in (
        ("fase4b_btd_fiel", "fase4b_resumo.json", ["C_fiel"]),
        ("fase4c_btd_rapido", "fase4c_resumo.json", ["B_rapido", "C_rapido"]),
    ):
        path = PIPE_DIR / pasta / nome
        try:
            bancos = json.loads(path.read_text(encoding="utf-8"))["bancos"]
        except (OSError, ValueError, KeyError, TypeError):
            bancos = {}
        for tag in tags:
            meta = metas.get(tag, {})
            banco = bancos.get(tag, {})
            # Se a Fase 4 foi refeita após a 5, vale o tempo do banco consolidado.
            tempo = meta.get("tempo_total_amort_s", float("nan"))
            if not meta.get("run_id") or meta["run_id"] == banco.get("run_id"):
                valor = banco.get("tempo_total_s")
                if isinstance(valor, (int, float)) and math.isfinite(valor) and valor >= 0:
                    tempo = valor
            t[("f4b_" if tag == "C_fiel" else "f4c_") + tag] = float(tempo)

    p5 = PIPE_DIR / "fase5_atributos_estatistica" / "fase5_resumo.json"
    if p5.exists():
        d5 = json.loads(p5.read_text(encoding="utf-8"))
        t["f5_geirnaert"] = float(d5.get("geirnaert_subspace", {}).get("tempo_cv_e_projecao_s", 0.0))

    return t


def tempo_extracao_config(grupo_h5: str, cfg_name: str, t_map: Dict[str, float]) -> float:
    f2 = t_map["f2"]
    if not math.isfinite(f2):
        return float("nan")
    if grupo_h5 == "shared":
        return round(f2, 2)
    if grupo_h5 == "metodo_B_rapido":
        return round(f2 + t_map["f4c_B_rapido"], 2)
    if grupo_h5 == "metodo_C_fiel":
        return round(f2 + t_map["f3_beats"] + t_map["f4b_C_fiel"], 2)
    if grupo_h5 == "metodo_C_rapido":
        return round(f2 + t_map["f3_beats"] + t_map["f4c_C_rapido"], 2)
    if grupo_h5 == "geirnaert_2018":
        return round(f2 + t_map["f3_beats"] + t_map["f5_geirnaert"], 2)
    if grupo_h5 == "metodo_A_svd":
        if cfg_name in ("j_hankel_svd", "k_rri_j"):
            return round(f2 + t_map["f3_hankel"], 2)
        if cfg_name in ("svd_all_compact", "k_rri_svd_all_compact") and t_map["f3_hankel"] > 0:
            return round(f2 + t_map["f3_beats"] + t_map["f3_hankel"], 2)
        return round(f2 + t_map["f3_beats"], 2)
    return float("nan")


# =============================================================================
# CÁLCULO EXATO DE TODAS AS MÉTRICAS EM FLOAT64 NA CPU
# =============================================================================

@torch.no_grad()
def calcular_todas_metricas_cpu(
    y_true_np: np.ndarray, y_pred_np: np.ndarray, y_prob_np: np.ndarray
) -> Dict[str, float]:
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
# EXECUÇÃO DO REGIME 1 (K-FOLD POR PACIENTE) E REGIME 2 (GRIDSEARCH + K-FOLD)
# =============================================================================

def _criar_extrator_geirnaert_se_aplicavel(
    g_h5: str,
    cfg_name: str,
    k_svd: int,
    w_beat: int,
    rank_r: int,
    w_top: int,
) -> GeirnaertFoldFeatureExtractor | None:
    if g_h5 != "geirnaert_2018" or cfg_name not in GEIRNAERT_DYNAMIC_MAP:
        return None
    out_mode, usa_hrv = GEIRNAERT_DYNAMIC_MAP[cfg_name]
    return GeirnaertFoldFeatureExtractor(
        n_prefix=12 if usa_hrv else 0,
        n_leads=k_svd,
        n_samples=w_beat,
        rank_r=rank_r,
        w_top=w_top,
        output_mode=out_mode,
        has_pid_col=True,
    )


def executar_modelo_regime1(
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    n_threads: int,
    geirnaert_cfg: Tuple[str, str, int, int, int, int] | None = None,
    seed: int = SEED,
    X_va: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray | None, float, float]:
    geir_step = _criar_extrator_geirnaert_se_aplicavel(*geirnaert_cfg) if geirnaert_cfg else None
    est = construir_pipeline_classificador(
        clf_name, n_threads_model=n_threads, seed=seed, geirnaert_step=geir_step
    )
    t0 = time.perf_counter()
    est.fit(X_tr, y_tr)
    t_treino = time.perf_counter() - t0

    probs_va = (
        est.predict_proba(X_va)[:, 1].astype(np.float32)
        if X_va is not None and len(X_va) > 0
        else None
    )

    t1 = time.perf_counter()
    probs_te = est.predict_proba(X_te)[:, 1].astype(np.float32)
    t_teste = time.perf_counter() - t1
    return probs_te, probs_va, t_treino, t_teste


def _avaliar_uma_dobra_regime1(
    clf_name: str,
    X_f_tr: np.ndarray,
    y_f_tr: np.ndarray,
    X_f_va: np.ndarray,
    y_f_va: np.ndarray,
    n_threads_model: int,
    geirnaert_cfg: Tuple[str, str, int, int, int, int] | None,
    seed: int,
) -> Dict[str, float]:
    probs_va, _, _, _ = executar_modelo_regime1(
        clf_name, X_f_tr, y_f_tr, X_f_va,
        n_threads=n_threads_model, geirnaert_cfg=geirnaert_cfg, seed=seed,
    )
    preds_va = (probs_va >= 0.5).astype(np.int64)
    return calcular_todas_metricas_cpu(y_f_va, preds_va, probs_va)


def avaliar_kfold_regime1(
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    patient_tr_np: np.ndarray,
    n_folds: int,
    n_threads: int,
    geirnaert_cfg: Tuple[str, str, int, int, int, int] | None = None,
) -> Dict[str, float]:
    n_p_pos = int(np.unique(patient_tr_np[y_tr == 1]).size)
    n_p_neg = int(np.unique(patient_tr_np[y_tr == 0]).size)
    n_folds_eff = max(2, min(n_folds, n_p_pos, n_p_neg))

    sgkf = StratifiedGroupKFold(n_splits=n_folds_eff, shuffle=True, random_state=SEED)
    splits = list(sgkf.split(np.zeros(len(y_tr)), y_tr, patient_tr_np))

    if clf_name == "GradientBoosting":
        n_par = min(n_folds_eff, max(1, n_threads))
        fold_metrics = joblib.Parallel(n_jobs=n_par)(
            joblib.delayed(_avaliar_uma_dobra_regime1)(
                clf_name, X_tr[i_tr], y_tr[i_tr], X_tr[i_va], y_tr[i_va], 1, geirnaert_cfg, SEED + f_i
            )
            for f_i, (i_tr, i_va) in enumerate(splits)
        )
    else:
        n_t_mod = 1 if clf_name in ("SVM", "LogisticRegression", "NaiveBayes") else n_threads
        fold_metrics = [
            _avaliar_uma_dobra_regime1(
                clf_name, X_tr[i_tr], y_tr[i_tr], X_tr[i_va], y_tr[i_va], n_t_mod, geirnaert_cfg, SEED + f_i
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
    probs = estimator.predict_proba(X_val)[:, 1]
    preds = (probs >= 0.5).astype(np.int64)
    m = calcular_todas_metricas_cpu(y_val, preds, probs)
    return {
        "f1": m["f1_score"],
        "auc_pr": m["auc_pr"],
        "auc_roc": m["auc_roc"],
        "acc": m["acuracia"],
    }


def executar_gridsearch_kfold(
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pat_tr_np: np.ndarray,
    X_te: np.ndarray,
    n_folds: int,
    n_threads: int,
    geirnaert_cfg: Tuple[str, str, int, int, int, int] | None = None,
    refit_metric: str = GRID_SEARCH_REFIT_METRIC,
    X_va: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray | None, Dict[str, Any], Dict[str, float], float, float]:
    n_p_pos = int(np.unique(pat_tr_np[y_tr == 1]).size)
    n_p_neg = int(np.unique(pat_tr_np[y_tr == 0]).size)
    n_folds_eff = max(2, min(n_folds, n_p_pos, n_p_neg))

    backend_jb, n_jobs_grid, n_threads_model = alocar_threads_grid_e_modelo(clf_name, n_threads)
    geir_step = _criar_extrator_geirnaert_se_aplicavel(*geirnaert_cfg) if geirnaert_cfg else None
    base_est = construir_pipeline_classificador(
        clf_name, n_threads_model=n_threads_model, seed=SEED, geirnaert_step=geir_step
    )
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
    if backend_jb == "sequential" or n_jobs_grid == 1:
        grid.fit(X_tr, y_tr, groups=pat_tr_np)
    else:
        with joblib.parallel_backend(backend_jb, n_jobs=n_jobs_grid):
            grid.fit(X_tr, y_tr, groups=pat_tr_np)
    t_treino_grid = time.perf_counter() - t0

    best_est: Pipeline = grid.best_estimator_
    clf_final = best_est.named_steps["clf"]
    if hasattr(clf_final, "n_jobs") and clf_name in ("RandomForest", "ExtraTrees", "XGBoost", "LightGBM"):
        clf_final.set_params(n_jobs=n_threads)

    probs_va = (
        best_est.predict_proba(X_va)[:, 1].astype(np.float32)
        if X_va is not None and len(X_va) > 0
        else None
    )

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

    clean_params = {k.replace("clf__", ""): v for k, v in grid.best_params_.items()}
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
    return probs_te, probs_va, clean_params, cv_summary, t_treino_grid, t_teste


def ordenar_por_f1(df: pd.DataFrame) -> pd.DataFrame:
    """Desempate estável pela ordem de execução se ambos os F1 coincidirem."""
    keys = [k for k in ("val_f1_score", "cv_f1_media") if k in df and df[k].notna().any()]
    if not keys:
        return df
    return df.sort_values(keys, ascending=False, kind="stable", na_position="last")


def selecionar_configs_para_gridsearch(
    lista_configs: List[Tuple[str, str, str, str]],
    df_r1: pd.DataFrame,
) -> List[Tuple[str, str, str, str]]:
    mapa_cfgs = {f"{g}__{c}": (g, c, m, b) for (g, c, m, b) in lista_configs}

    if isinstance(GRID_SEARCH_CONFIG_MODE, list):
        return [mapa_cfgs[k] for k in GRID_SEARCH_CONFIG_MODE if k in mapa_cfgs]

    if GRID_SEARCH_CONFIG_MODE == "all":
        return list(lista_configs)

    selecao = df_r1.filter(items=["dataset_key", "val_f1_score", "cv_f1_media"])
    ranking = ordenar_por_f1(selecao).drop_duplicates("dataset_key")
    escolhidas = ranking.head(GRID_SEARCH_TOP_N_CONFIGS)["dataset_key"].tolist()

    for anchor in GRID_SEARCH_ANCHOR_CONFIGS:
        if anchor in mapa_cfgs and anchor not in escolhidas:
            escolhidas.append(anchor)

    if not escolhidas:
        escolhidas = list(mapa_cfgs.keys())[: max(1, GRID_SEARCH_TOP_N_CONFIGS)]

    return [mapa_cfgs[k] for k in escolhidas if k in mapa_cfgs]


def _prefixar_metricas_validacao(m_va: Dict[str, float] | None) -> Dict[str, float]:
    chaves = [
        "acuracia", "acuracia_balanceada", "sensibilidade", "especificidade",
        "precisao_vpp", "vpn", "f1_score", "auc_roc", "auc_pr", "mcc", "kappa",
    ]
    if m_va is None:
        return {f"val_{k}": float("nan") for k in chaves}
    return {f"val_{k}": m_va[k] for k in chaves}


def calibrar_limiar_validacao(
    y_va_np: np.ndarray,
    probs_va_np: np.ndarray,
) -> Tuple[float, float]:
    """
    Busca o limiar de decisão τ* ∈ [THRESHOLD_GRID_MIN, THRESHOLD_GRID_MAX] que maximiza
    o F1-Score ESTRITAMENTE no conjunto de validação (zero vazamento no teste).
    """
    yt = np.asarray(y_va_np, dtype=np.int64)
    pr = np.nan_to_num(np.asarray(probs_va_np, dtype=np.float64), nan=0.5, posinf=1.0, neginf=0.0)
    taus = np.linspace(THRESHOLD_GRID_MIN, THRESHOLD_GRID_MAX, THRESHOLD_GRID_STEPS)

    best_tau = 0.5
    yp0 = (pr >= 0.5).astype(np.int64)
    tp0 = int(((yt == 1) & (yp0 == 1)).sum())
    fp0 = int(((yt == 0) & (yp0 == 1)).sum())
    fn0 = int(((yt == 1) & (yp0 == 0)).sum())
    best_f1 = (2.0 * tp0) / (2.0 * tp0 + fp0 + fn0) if (2 * tp0 + fp0 + fn0) > 0 else 0.0

    for tau in taus:
        yp = (pr >= tau).astype(np.int64)
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        den = 2 * tp + fp + fn
        f1 = (2.0 * tp) / den if den > 0 else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_tau = float(tau)
    return round(best_tau, 4), round(float(best_f1), 6)


def calcular_metricas_calibradas_cpu(
    y_va_np: np.ndarray | None,
    probs_va_np: np.ndarray | None,
    y_te_np: np.ndarray,
    probs_te_np: np.ndarray,
    f1_teste_default: float,
) -> Dict[str, float]:
    """Calibra τ* na validação e avalia o corte fixo τ* no conjunto de teste isolado."""
    if (
        not ENABLE_THRESHOLD_CALIBRATION_VAL
        or y_va_np is None
        or probs_va_np is None
        or len(y_va_np) == 0
    ):
        return {
            "threshold_val_otimo": 0.5,
            "val_f1_calibrado": float("nan"),
            "f1_score_calibrado": float("nan"),
            "sensibilidade_calibrada": float("nan"),
            "especificidade_calibrada": float("nan"),
            "precisao_vpp_calibrada": float("nan"),
            "mcc_calibrado": float("nan"),
            "delta_f1_calibracao_pp": float("nan"),
        }

    tau_opt, val_f1_cal = calibrar_limiar_validacao(y_va_np, probs_va_np)
    preds_te_cal = (np.asarray(probs_te_np, dtype=np.float64) >= tau_opt).astype(np.int64)
    m_cal = calcular_todas_metricas_cpu(y_te_np, preds_te_cal, probs_te_np)
    return {
        "threshold_val_otimo": tau_opt,
        "val_f1_calibrado": val_f1_cal,
        "f1_score_calibrado": m_cal["f1_score"],
        "sensibilidade_calibrada": m_cal["sensibilidade"],
        "especificidade_calibrada": m_cal["especificidade"],
        "precisao_vpp_calibrada": m_cal["precisao_vpp"],
        "mcc_calibrado": m_cal["mcc"],
        "delta_f1_calibracao_pp": round(100.0 * (m_cal["f1_score"] - f1_teste_default), 2),
    }


# =============================================================================
# IMPRESSÃO DOS QUADROS COMPARATIVOS PRINCIPAIS
# =============================================================================

def imprimir_comparativos(df_all: pd.DataFrame, df_comp_grid: pd.DataFrame | None = None) -> None:
    df_r1 = df_all[df_all["regime"] == "regime1_default_kfold"].copy()
    if len(df_r1) == 0:
        df_r1 = df_all.copy()

    print("\n" + "=" * 128)
    print("QUADRO 1 — MELHOR CLASSIFICADOR POR CONFIGURAÇÃO (REGIME 1, F1 DE VALIDAÇÃO E CV)")
    print("=" * 128)
    melhores = ordenar_por_f1(df_r1).drop_duplicates("dataset_key")
    cols = [
        "dataset_key", "n_atributos", "classificador",
        "cv_f1_media", "val_f1_score", "f1_score", "auc_pr", "auc_roc",
        "sensibilidade", "especificidade", "precisao_vpp", "mcc", "tempo_total_pipeline_s",
    ]
    cols = [c for c in cols if c in melhores.columns]
    print(melhores[cols].to_string(index=False))

    print("\n" + "=" * 128)
    print("QUADRO 2 — DUELO PRINCIPAL: Ritmo/HRV vs. Geirnaert (2018) [c_rec e Similaridade] vs. SVD Local")
    print("=" * 128)
    chaves_duelo = [
        "shared__a_rri5",
        "shared__a_hrv_geirnaert",
        "geirnaert_2018__g1_c_rec",
        "geirnaert_2018__g3_sim_scores",
        "geirnaert_2018__g4_hrv_c_rec",
        "geirnaert_2018__g6_hrv_sim_scores",
        "metodo_A_svd__k_rri_l",
        "metodo_A_svd__k_rri_svd_all_compact",
    ]
    sub = df_r1[df_r1["dataset_key"].isin(chaves_duelo)]
    cols_ord = [c for c in chaves_duelo if c in sub["dataset_key"].unique()]
    nomes_curtos = {
        "shared__a_rri5": "RRI(5)",
        "shared__a_hrv_geirnaert": "HRV(Tab.I)",
        "geirnaert_2018__g1_c_rec": "G:c_rec",
        "geirnaert_2018__g3_sim_scores": "G:Sim(f)",
        "geirnaert_2018__g4_hrv_c_rec": "G:HRV+c_rec",
        "geirnaert_2018__g6_hrv_sim_scores": "G:HRV+Sim",
        "metodo_A_svd__k_rri_l": "A:RRI+ASVC",
        "metodo_A_svd__k_rri_svd_all_compact": "A:RRI+SVD",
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

    if df_comp_grid is not None and len(df_comp_grid) > 0:
        print("\n" + "=" * 128)
        print(
            f"QUADRO 3 — REGIME 1 (DEFAULT) vs. REGIME 2 (GRID SEARCH + {GRID_SEARCH_CV_FOLDS}-FOLD StratifiedGroupKFold)"
        )
        print("=" * 128)
        cols_g = [
            "dataset_key", "classificador",
            "cv_f1_r1", "cv_f1_grid",
            "val_f1_r1", "val_f1_grid",
            "f1_teste_r1", "f1_teste_grid", "delta_f1_teste_pp",
            "auc_pr_r1", "auc_pr_grid", "tempo_grid_s", "best_params",
        ]
        cols_g = [c for c in cols_g if c in df_comp_grid.columns]
        print(
            df_comp_grid.sort_values(["val_f1_grid", "cv_f1_grid"], ascending=False)[cols_g]
            .to_string(index=False)
        )
    print("=" * 128)


# =============================================================================
# EXECUÇÃO PRINCIPAL DA FASE 6
# =============================================================================

def main() -> None:
    t_ini = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device, n_threads = configurar_execucao(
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
        ("shared",          "Shared_Ritmo_HRV", "nao_aplicavel"),
        ("geirnaert_2018",  "Geirnaert_2018",   "nao_aplicavel"),
        ("metodo_A_svd",    "A_SVD_Local",      "nao_aplicavel"),
        ("metodo_B_rapido", "B_Hankel_BTD",     "rapido"),
        ("metodo_C_fiel",   "C_SVD_Hankel_BTD", "fiel"),
        ("metodo_C_rapido", "C_SVD_Hankel_BTD", "rapido"),
    ]

    impl_notas = {
        "SVM": "Pipeline(ZScore + sklearn SVC balanced [Geirnaert 2018])",
        "RandomForest": f"sklearn RandomForestClassifier (n_jobs={n_threads})",
        "ExtraTrees": f"sklearn ExtraTreesClassifier (n_jobs={n_threads})",
        "GradientBoosting": "sklearn GradientBoostingClassifier (sample_weight por dobra)",
        "XGBoost": f"XGBClassifier ({device.type} hist, scale_pos_weight, n_jobs={n_threads})",
        "LightGBM": f"LGBMClassifier (oficial CPU, balanced, n_jobs={n_threads})",
        "KNN": f"Pipeline(ZScore + PyTorch {device.type} BalancedDistanceKNN)",
        "LogisticRegression": "Pipeline(ZScore + sklearn LogisticRegression L-BFGS)",
        "NaiveBayes": "Pipeline(ZScore + sklearn GaussianNB)",
    }

    with h5py.File(FASE5_H5_PATH, "r") as f5:
        af_np = np.asarray(f5["AF"][:], dtype=np.int64)
        pat_np = np.asarray(f5["patient_id"][:], dtype=np.int64)
        validar_particoes(f5)
        split_code_np = np.asarray(f5["split_code"][:], dtype=np.uint8)

        exam_id_np = np.asarray(f5["exam_id"][:], dtype=np.int64)
        lead_names_svd = json.loads(f5.attrs.get("lead_names_svd", '["DII"]'))
        k_svd = int(f5.attrs.get("k_svd", len(lead_names_svd)))
        w_beat = int(f5.attrs.get("w_beat", 233))
        geir_rank_r = int(f5.attrs.get("geirnaert_rank_r_otimo", 22))
        geir_top_w = int(f5.attrs.get("geirnaert_top_w", DEFAULT_TOP_W))

        has_geir_raw = "geirnaert_raw_inputs" in f5
        if "geirnaert_2018" in f5 and not has_geir_raw:
            raise ValueError("Faltam as entradas para reajustar o subespaço por dobra. Refaça a Fase 5.")
        x_rep_flat_all = (
            np.asarray(f5["geirnaert_raw_inputs"]["x_rep_flat"][:], dtype=np.float64)
            if has_geir_raw else None
        )
        hrv_rri12_all = (
            np.asarray(f5["geirnaert_raw_inputs"]["hrv_rri12"][:], dtype=np.float64)
            if has_geir_raw else None
        )

        tr_mask_np = split_code_np == 0
        va_mask_np = split_code_np == 1
        te_mask_np = split_code_np == 2
        assert len(set(pat_np[tr_mask_np]) & set(pat_np[va_mask_np])) == 0, "Vazamento treino∩validação detectado!"
        assert len(set(pat_np[tr_mask_np]) & set(pat_np[te_mask_np])) == 0, "Vazamento treino∩teste detectado!"
        assert len(set(pat_np[va_mask_np]) & set(pat_np[te_mask_np])) == 0, "Vazamento validação∩teste detectado!"

        y_tr = af_np[tr_mask_np]
        y_va = af_np[va_mask_np]
        y_te = af_np[te_mask_np]
        pat_tr_np = pat_np[tr_mask_np]

        def _preparar_dados_config(
            g_h5: str, cfg_name: str
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, str, Tuple[str, str, int, int, int, int] | None]:
            ds = f5[g_h5][cfg_name]
            origem_cfg = str(ds.attrs.get("origem", ""))
            n_attr_efetivo = int(ds.shape[1])

            if g_h5 == "geirnaert_2018" and has_geir_raw and cfg_name in GEIRNAERT_DYNAMIC_MAP:
                _, usa_hrv = GEIRNAERT_DYNAMIC_MAP[cfg_name]
                pid_col = pat_np[:, None].astype(np.float64)
                if usa_hrv:
                    X_full = np.hstack([pid_col, hrv_rri12_all, x_rep_flat_all])
                else:
                    X_full = np.hstack([pid_col, x_rep_flat_all])
                geir_cfg = (g_h5, cfg_name, k_svd, w_beat, geir_rank_r, geir_top_w)
                return (
                    np.ascontiguousarray(X_full[tr_mask_np]),
                    np.ascontiguousarray(X_full[va_mask_np]),
                    np.ascontiguousarray(X_full[te_mask_np]),
                    n_attr_efetivo,
                    origem_cfg,
                    geir_cfg,
                )

            X_np = np.asarray(ds[:], dtype=np.float32)
            return (
                np.ascontiguousarray(X_np[tr_mask_np]),
                np.ascontiguousarray(X_np[va_mask_np]),
                np.ascontiguousarray(X_np[te_mask_np]),
                n_attr_efetivo,
                origem_cfg,
                None,
            )

        lista_configs = []
        for g_h5, met_lbl, modo_btd in grupos_info:
            if g_h5 not in f5:
                continue
            for cfg_name in f5[g_h5].keys():
                lista_configs.append((g_h5, cfg_name, met_lbl, modo_btd))

        total_runs_r1 = len(lista_configs) * len(LISTA_CLASSIFICADORES)
        print(
            f"\nDivisão fixa (Treino/Validação/Teste): "
            f"Treino={int(tr_mask_np.sum()):,} (FA={int(y_tr.sum()):,}) | "
            f"Validação={int(va_mask_np.sum()):,} (FA={int(y_va.sum()):,}) | "
            f"Teste={int(te_mask_np.sum()):,} (FA={int(y_te.sum()):,}) | "
            f"Derivações SVD={lead_names_svd} (Geirnaert r*={geir_rank_r}) | Vazamento=0"
        )
        print(
            f"Etapa 1/2 — Regime 1 ({n_threads} threads): {len(lista_configs)} configs × "
            f"{len(LISTA_CLASSIFICADORES)} classificadores = {total_runs_r1} modelos | "
            f"K-Fold no treino={COMPUTE_CV_IN_REGIME1} (k={CV_FOLDS})"
        )

        linhas_r1: List[Dict] = []
        probs_validacao: Dict[str, np.ndarray] = {
            "y_val": y_va.astype(np.uint8),
            "exam_id_val": exam_id_np[va_mask_np],
            "patient_id_val": pat_np[va_mask_np],
        }
        probs_teste: Dict[str, np.ndarray] = {
            "y_test": y_te.astype(np.uint8),
            "exam_id_test": exam_id_np[te_mask_np],
            "patient_id_test": pat_np[te_mask_np],
        }

        # ---------------------------------------------------------------------
        # ETAPA 1: REGIME 1 (HIPERPARÂMETROS PADRÃO + K-FOLD CV + VALIDAÇÃO)
        # ---------------------------------------------------------------------
        with tqdm(total=total_runs_r1, desc="Fase 6 — Regime 1 + K-Fold", unit="modelo") as pbar:
            for g_h5, cfg_name, met_lbl, modo_btd in lista_configs:
                X_tr, X_va, X_te, n_attr, origem_cfg, geir_cfg = _preparar_dados_config(g_h5, cfg_name)
                ds_key = f"{g_h5}__{cfg_name}"
                t_ext = tempo_extracao_config(g_h5, cfg_name, t_ext_map)

                for clf_name in LISTA_CLASSIFICADORES:
                    ram_antes = medir_ram_atual_mb()
                    probs, probs_va, t_tr, t_te = executar_modelo_regime1(
                        clf_name, X_tr, y_tr, X_te,
                        n_threads=n_threads, geirnaert_cfg=geir_cfg, seed=SEED, X_va=X_va,
                    )
                    preds = (probs >= 0.5).astype(np.int64)
                    metricas = calcular_todas_metricas_cpu(y_te, preds, probs)

                    if probs_va is not None and len(y_va) > 0:
                        preds_va = (probs_va >= 0.5).astype(np.int64)
                        metricas_va = _prefixar_metricas_validacao(
                            calcular_todas_metricas_cpu(y_va, preds_va, probs_va)
                        )
                        probs_validacao[f"r1__{ds_key}__{clf_name}"] = probs_va.astype(np.float32)
                    else:
                        metricas_va = _prefixar_metricas_validacao(None)
                    metricas_cal = calcular_metricas_calibradas_cpu(
                        y_va, probs_va, y_te, probs, metricas["f1_score"]
                    )

                    if COMPUTE_CV_IN_REGIME1:
                        cv_m = avaliar_kfold_regime1(
                            clf_name, X_tr, y_tr, pat_tr_np, CV_FOLDS,
                            n_threads=n_threads, geirnaert_cfg=geir_cfg,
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
                        "implementacao": impl_notas[clf_name] + (" [D_model por dobra]" if geir_cfg else ""),
                        "dispositivo": device.type if clf_name in ("KNN", "XGBoost") else "cpu",
                        "class_weight": bool(USE_CLASS_WEIGHT),
                        **metricas,
                        **metricas_va,
                        **metricas_cal,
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
        # ETAPA 2: REGIME 2 (GRID SEARCH + StratifiedGroupKFold + VALIDAÇÃO)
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
            print(f"  Configs selecionadas (via Validação/K-Fold, sem teste): {[f'{g}__{c}' for g, c, _, _ in configs_grid]}")

            mapa_r1 = {(row["dataset_key"], row["classificador"]): row for row in linhas_r1}

            with tqdm(total=total_runs_r2, desc="Fase 6 — Regime 2 GridSearchCV", unit="busca") as pbar2:
                for g_h5, cfg_name, met_lbl, modo_btd in configs_grid:
                    X_tr, X_va, X_te, n_attr, origem_cfg, geir_cfg = _preparar_dados_config(g_h5, cfg_name)
                    ds_key = f"{g_h5}__{cfg_name}"
                    t_ext = tempo_extracao_config(g_h5, cfg_name, t_ext_map)

                    for clf_name in clfs_grid:
                        ram_antes = medir_ram_atual_mb()
                        probs_g, probs_va_g, best_params, cv_g, t_tr_g, t_te_g = executar_gridsearch_kfold(
                            clf_name=clf_name,
                            X_tr=X_tr,
                            y_tr=y_tr,
                            pat_tr_np=pat_tr_np,
                            X_te=X_te,
                            n_folds=GRID_SEARCH_CV_FOLDS,
                            n_threads=n_threads,
                            geirnaert_cfg=geir_cfg,
                            refit_metric=GRID_SEARCH_REFIT_METRIC,
                            X_va=X_va,
                        )
                        preds_g = (probs_g >= 0.5).astype(np.int64)
                        metricas_g = calcular_todas_metricas_cpu(y_te, preds_g, probs_g)

                        if probs_va_g is not None and len(y_va) > 0:
                            preds_va_g = (probs_va_g >= 0.5).astype(np.int64)
                            metricas_va_g = _prefixar_metricas_validacao(
                                calcular_todas_metricas_cpu(y_va, preds_va_g, probs_va_g)
                            )
                            probs_validacao[f"r2__{ds_key}__{clf_name}"] = probs_va_g.astype(np.float32)
                        else:
                            metricas_va_g = _prefixar_metricas_validacao(None)
                        metricas_cal_g = calcular_metricas_calibradas_cpu(
                            y_va, probs_va_g, y_te, probs_g, metricas_g["f1_score"]
                        )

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
                            "implementacao": impl_notas[clf_name] + " [GridSearchCV]",
                            "dispositivo": device.type if clf_name in ("KNN", "XGBoost") else "cpu",
                            "class_weight": bool(USE_CLASS_WEIGHT),
                            **metricas_g,
                            **metricas_va_g,
                            **metricas_cal_g,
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
                            "val_f1_r1": r1_ref["val_f1_score"] if r1_ref else float("nan"),
                            "val_f1_grid": metricas_va_g["val_f1_score"],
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
    npz_val_out = OUTPUT_DIR / "fase6_predicoes_validacao.npz"
    npz_out = OUTPUT_DIR / "fase6_predicoes_teste.npz"

    df_res.to_csv(csv_out, index=False)
    if df_comp_grid is not None and len(df_comp_grid) > 0:
        df_comp_grid.to_csv(grid_csv_out, index=False)
    np.savez_compressed(npz_val_out, **probs_validacao)
    np.savez_compressed(npz_out, **probs_teste)

    imprimir_comparativos(df_res, df_comp_grid)

    tempo_total_f6 = time.perf_counter() - t_ini
    ram_pico = medir_ram_pico_mb()

    melhor_r1 = (
        ordenar_por_f1(df_r1)
        .iloc[0][[
            "dataset_key", "metodo", "classificador", "cv_f1_media", "val_f1_score",
            "f1_score", "threshold_val_otimo", "val_f1_calibrado", "f1_score_calibrado",
            "auc_pr", "auc_roc", "mcc",
        ]]
        .to_dict()
    )
    melhor_r2 = None
    if linhas_r2:
        df_r2 = pd.DataFrame(linhas_r2)
        melhor_r2 = (
            ordenar_por_f1(df_r2)
            .iloc[0][[
                "dataset_key", "metodo", "classificador", "cv_f1_media", "val_f1_score",
                "f1_score", "threshold_val_otimo", "val_f1_calibrado", "f1_score_calibrado",
                "auc_pr", "auc_roc", "mcc", "best_params",
            ]]
            .to_dict()
        )

    resumo = {
        "regimes_executados": ["regime1_default_kfold"] + (["regime2_gridsearch_kfold"] if ENABLE_GRID_SEARCH else []),
        "backend": "cuda+cpu" if device.type == "cuda" else "cpu",
        "vram_pico_torch_mb": medir_vram_pico_mb(device),
        "split_mode": "group_stratified_train_val_test",
        "n_train": int(tr_mask_np.sum()),
        "n_val": int(va_mask_np.sum()),
        "n_test": int(te_mask_np.sum()),
        "lead_names_svd": lead_names_svd,
        "geirnaert_rank_r_otimo": geir_rank_r,
        "n_threads_cpu": n_threads,
        "cv_folds": CV_FOLDS if COMPUTE_CV_IN_REGIME1 else 0,
        "enable_grid_search": ENABLE_GRID_SEARCH,
        "grid_search_cv_folds": GRID_SEARCH_CV_FOLDS if ENABLE_GRID_SEARCH else 0,
        "grid_search_refit_metric": GRID_SEARCH_REFIT_METRIC if ENABLE_GRID_SEARCH else None,
        "grid_search_classifiers": clfs_grid if ENABLE_GRID_SEARCH else [],
        "n_configuracoes_regime1": len(lista_configs),
        "n_classificadores": len(LISTA_CLASSIFICADORES),
        "n_modelos_regime1": len(linhas_r1),
        "n_buscas_gridsearch": len(linhas_r2),
        "use_class_weight": USE_CLASS_WEIGHT,
        "tempo_total_fase6_s": round(tempo_total_f6, 2),
        "ram_pico_mb": round(ram_pico, 1),
        "melhor_regime1_por_validacao": melhor_r1,
        "melhor_regime2_gridsearch_por_validacao": melhor_r2,
        "csv_resultados": str(csv_out),
        "csv_gridsearch_comparativo": str(grid_csv_out) if linhas_r2 else None,
        "npz_predicoes_validacao": str(npz_val_out),
        "npz_predicoes": str(npz_out),
    }
    resumo_path = OUTPUT_DIR / "fase6_resumo.json"
    resumo_path.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nCSV consolidado salvo em      : {csv_out} ({len(df_res)} linhas)")
    if linhas_r2:
        print(f"Comparativo GridSearch em     : {grid_csv_out} ({len(linhas_r2)} buscas)")
    print(f"Predições validação salvas em : {npz_val_out}")
    print(f"Predições teste salvas em     : {npz_out}")
    print(f"Resumo salvo em               : {resumo_path}")
    print(f"Tempo total da Fase 6   : {tempo_total_f6:.2f} s | Pico RAM: {ram_pico:.1f} MB")


if __name__ == "__main__":
    main()
