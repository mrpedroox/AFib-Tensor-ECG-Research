# -*- coding: utf-8 -*-
"""
FASE 6 — Classificação FA vs. não-FA (8 Classificadores Tradicionais — Regime 1, 100% GPU)

Pesquisa: Detecção de Fibrilação Atrial a Partir de ECG Usando a Decomposição
          Tensorial BTD com Batimentos Representativos

Rastreabilidade metodológica:
- 8 classificadores tradicionais (RF, ET, GB, XGBoost, LightGBM, KNN, LR, NB):
    * TCC Lucas Braz (2025), Cap. 5, Seção 5.5.1 (5 primeiros também em Silvan, Seção 3.5).
    * Sem redes neurais recorrentes (Bi-LSTM, GRU) nem classificadores de fontes (LDA/QDA/SVM).
- Regime 1 (hiperparâmetros padrão das bibliotecas):
    * TCC Francisco Silvan (2026), Cap. 3, Seção 3.5.
- Adaptações CODE-15% (9,72% FA) e 100% GPU no Windows nativo:
    * Substitutos GPU aprovados via XGBoost CUDA (RF, ET, GB, LGBM-lossguide) e implementações
      exatas em PyTorch CUDA (KNN, Regressão Logística L-BFGS, Naive Bayes Gaussiano).
    * Ponderação balanceada de classes, Z-score ajustado apenas no treino na GPU e cálculo
      exato de todas as métricas (incluindo AUC-ROC e AUC-PR com empates) 100% na GPU.
"""

from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import xgboost as xgb
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# PARÂMETROS GERAIS DA FASE 6 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR = Path(r"D:\Faculdade\bolsa\base de dados")
PIPE_DIR = BASE_DIR / "pipeline_resultados"
FASE5_H5_PATH = PIPE_DIR / "fase5_atributos_estatistica" / "fase5_conjuntos_atributos.hdf5"
OUTPUT_DIR = PIPE_DIR / "fase6_classificacao"

# Regime 1 (hiperparâmetros padrão das bibliotecas — Silvan Seção 3.5)
USE_CLASS_WEIGHT = True        # Balanceamento obrigatório para desbalanceamento 9,27:1 do CODE-15%
COMPUTE_CV_IN_REGIME1 = False  # False = hold-out 80/20 fixo (padrão rápido); True = adiciona CV no treino
CV_FOLDS = 5

# Parâmetros padrão dos modelos PyTorch CUDA
KNN_K = 5
KNN_CHUNK_SIZE = 512           # Processa consultas KNN em chunks para manter VRAM baixa
LR_C = 1.0                     # Regularização L2 equivalente a LogisticRegression(C=1.0)
LR_MAX_ITER = 200
NB_VAR_SMOOTHING = 1e-9        # Equivalente ao GaussianNB(var_smoothing=1e-9)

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
# CONFIGURAÇÃO GPU E TEMPOS DE EXTRAÇÃO DAS FASES ANTERIORES
# =============================================================================

def configurar_gpu() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível. Toda computação numérica deve rodar na GPU.")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(
        f"[GPU ATIVA] {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB "
        f"| PyTorch: {torch.__version__} | XGBoost: {xgb.__version__}"
    )
    return device


def medir_vram_usada_mb(device: torch.device) -> float:
    """Lê VRAM total ocupada no driver CUDA (captura PyTorch + XGBoost CUDA)."""
    free_b, total_b = torch.cuda.mem_get_info(device)
    return float(total_b - free_b) / (1024 ** 2)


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
# CÁLCULO EXATO DE TODAS AS MÉTRICAS 100% NA GPU (ZERO sklearn.metrics EM CPU)
# =============================================================================

@torch.no_grad()
def calcular_todas_metricas_gpu(
    y_true: torch.Tensor, y_pred: torch.Tensor, y_prob: torch.Tensor
) -> Dict[str, float]:
    """
    Calcula 100% na GPU (em float64) todas as métricas exigidas na Fase 6:
    VP, VN, FP, FN (absolutos e normalizados por classe real), Acurácia,
    Acurácia Balanceada, Sensibilidade, Especificidade, Precisão (VPP), VPN,
    F1-score, AUC-ROC (exata com empates), AUC-PR (Average Precision exata),
    MCC e Índice Kappa de Cohen.
    """
    yt = y_true.to(torch.int64)
    yp = y_pred.to(torch.int64)
    pr = torch.nan_to_num(y_prob.to(torch.float64), nan=0.5, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    device = yt.device

    vp = ((yp == 1) & (yt == 1)).sum().to(torch.float64)
    vn = ((yp == 0) & (yt == 0)).sum().to(torch.float64)
    fp = ((yp == 1) & (yt == 0)).sum().to(torch.float64)
    fn = ((yp == 0) & (yt == 1)).sum().to(torch.float64)

    tot = (vp + vn + fp + fn).clamp(min=1.0)
    tot_pos = (vp + fn).clamp(min=1.0)
    tot_neg = (vn + fp).clamp(min=1.0)

    sens = vp / tot_pos
    esp = vn / tot_neg
    vpp = torch.where((vp + fp) > 0, vp / (vp + fp).clamp(min=1.0), torch.zeros((), dtype=torch.float64, device=device))
    vpn = torch.where((vn + fn) > 0, vn / (vn + fn).clamp(min=1.0), torch.zeros((), dtype=torch.float64, device=device))
    acc = (vp + vn) / tot
    bacc = 0.5 * (sens + esp)
    f1 = torch.where((2.0 * vp + fp + fn) > 0, 2.0 * vp / (2.0 * vp + fp + fn).clamp(min=1.0), torch.zeros((), dtype=torch.float64, device=device))

    # MCC
    mcc_den = torch.sqrt(((vp + fp) * (vp + fn) * (vn + fp) * (vn + fn)).clamp(min=0.0))
    mcc = torch.where(mcc_den > 0, (vp * vn - fp * fn) / mcc_den.clamp(min=1e-30), torch.zeros((), dtype=torch.float64, device=device))

    # Índice Kappa de Cohen
    pe = ((vp + fp) * (vp + fn) + (vn + fn) * (vn + fp)) / (tot * tot)
    kappa = torch.where((1.0 - pe).abs() > 1e-12, (acc - pe) / (1.0 - pe).clamp(min=1e-30), torch.zeros((), dtype=torch.float64, device=device))

    # --- Curvas ROC e PR exatas com tratamento de empates (100% GPU) ---
    order = torch.argsort(pr, descending=True, stable=True)
    pr_s = pr[order]
    y_s = yt[order].to(torch.float64)

    tps = torch.cumsum(y_s, dim=0)
    fps = torch.cumsum(1.0 - y_s, dim=0)

    # Mantém apenas o último índice de cada bloco de probabilidades empatadas
    distinct = torch.ones_like(pr_s, dtype=torch.bool)
    distinct[:-1] = pr_s[:-1] != pr_s[1:]
    tp_u = tps[distinct]
    fp_u = fps[distinct]

    zero1 = torch.zeros(1, dtype=torch.float64, device=device)
    tpr = torch.cat([zero1, tp_u / tot_pos])
    fpr = torch.cat([zero1, fp_u / tot_neg])
    auc_roc = torch.trapz(tpr, fpr)

    # Average Precision (AUC-PR exato, idêntico ao average_precision_score)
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
# NORMALIZAÇÃO E 3 CLASSIFICADORES EXATOS EM PYTORCH CUDA (100% GPU)
# =============================================================================

@torch.no_grad()
def padronizar_treino_teste_gpu(
    X_tr: torch.Tensor, X_te: torch.Tensor, dtype: torch.dtype = torch.float64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Z-score ajustado estritamente no treino, 100% na GPU."""
    Xt = X_tr.to(dtype)
    Xv = X_te.to(dtype)
    mu = Xt.mean(dim=0, keepdim=True)
    sd = Xt.std(dim=0, unbiased=False, keepdim=True)
    sd_safe = torch.where(sd > 1e-12, sd, torch.ones_like(sd))
    return (Xt - mu) / sd_safe, (Xv - mu) / sd_safe


@torch.no_grad()
def pesos_balanceados_gpu(y_tr: torch.Tensor, use_class_weight: bool) -> torch.Tensor:
    """Calcula pesos balanceados n / (2 * n_c) 100% na GPU."""
    n = float(y_tr.numel())
    if not use_class_weight:
        return torch.ones(y_tr.numel(), dtype=torch.float32, device=y_tr.device)
    n_pos = float((y_tr == 1).sum().item())
    n_neg = max(n - n_pos, 1.0)
    w_pos = n / (2.0 * max(n_pos, 1.0))
    w_neg = n / (2.0 * n_neg)
    return torch.where(y_tr == 1, torch.full_like(y_tr, w_pos, dtype=torch.float32), torch.full_like(y_tr, w_neg, dtype=torch.float32))


@torch.no_grad()
def rodar_knn_gpu(
    X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, sw_tr: torch.Tensor
) -> Tuple[torch.Tensor, float, float]:
    """KNN exato (distância Euclidiana, k=5) com Z-score no treino, 100% PyTorch CUDA."""
    t0 = time.perf_counter()
    X_tr_n, X_te_n = padronizar_treino_teste_gpu(X_tr, X_te, dtype=torch.float32)
    y_f = y_tr.to(torch.float32)
    torch.cuda.synchronize(X_tr.device)
    t_treino = time.perf_counter() - t0  # Tempo de ajuste da normalização (lazy learner)

    t1 = time.perf_counter()
    n_te = X_te_n.shape[0]
    k_eff = min(KNN_K, X_tr_n.shape[0])
    probs = torch.empty(n_te, dtype=torch.float32, device=X_tr.device)

    for s0 in range(0, n_te, KNN_CHUNK_SIZE):
        s1 = min(s0 + KNN_CHUNK_SIZE, n_te)
        dists = torch.cdist(X_te_n[s0:s1], X_tr_n, p=2.0)  # (chunk, n_tr)
        d_top, idx_top = torch.topk(dists, k=k_eff, dim=1, largest=False)
        y_nb = y_f[idx_top]
        if USE_CLASS_WEIGHT:
            # Distância inversa ponderada por peso de classe balanceado (evita colapso para classe majoritária)
            w_inv = 1.0 / d_top.clamp(min=1e-6)
            w_cls = sw_tr[idx_top]
            w_tot = w_inv * w_cls
            probs[s0:s1] = (w_tot * y_nb).sum(dim=1) / w_tot.sum(dim=1).clamp(min=1e-12)
        else:
            probs[s0:s1] = y_nb.mean(dim=1)

    torch.cuda.synchronize(X_tr.device)
    t_teste = time.perf_counter() - t1
    return probs, t_treino, t_teste


def rodar_logreg_gpu(
    X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, sw_tr: torch.Tensor
) -> Tuple[torch.Tensor, float, float]:
    """Regressão Logística L2 exata (L-BFGS Strong Wolfe em fp64) 100% PyTorch CUDA."""
    device = X_tr.device
    t0 = time.perf_counter()
    with torch.no_grad():
        X_tr_n, X_te_n = padronizar_treino_teste_gpu(X_tr, X_te, dtype=torch.float64)
        # Clipping suave em [-20, 20] protege L-BFGS contra outliers extremos de fval/delta
        X_tr_n = X_tr_n.clamp(-20.0, 20.0)
        X_te_n = X_te_n.clamp(-20.0, 20.0)
        y_f = y_tr.to(torch.float64)
        sw_d = sw_tr.to(torch.float64)
        n_tr, d = X_tr_n.shape
        reg_coef = 0.5 / (float(n_tr) * LR_C)

    w = torch.zeros(d, dtype=torch.float64, device=device, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, device=device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w, b], lr=1.0, max_iter=LR_MAX_ITER, tolerance_grad=1e-7,
        tolerance_change=1e-10, line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        logits = X_tr_n @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y_f, weight=sw_d, reduction="mean")
        loss = loss + reg_coef * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    torch.cuda.synchronize(device)
    t_treino = time.perf_counter() - t0

    t1 = time.perf_counter()
    with torch.no_grad():
        probs = torch.sigmoid(X_te_n @ w + b).to(torch.float32)
    torch.cuda.synchronize(device)
    t_teste = time.perf_counter() - t1
    return probs, t_treino, t_teste


@torch.no_grad()
def rodar_naive_bayes_gpu(
    X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor
) -> Tuple[torch.Tensor, float, float]:
    """Naive Bayes Gaussiano exato (forma fechada em fp64) 100% PyTorch CUDA."""
    device = X_tr.device
    t0 = time.perf_counter()
    X_tr_n, X_te_n = padronizar_treino_teste_gpu(X_tr, X_te, dtype=torch.float64)
    m0 = y_tr == 0
    m1 = y_tr == 1
    X0, X1 = X_tr_n[m0], X_tr_n[m1]

    mu0 = X0.mean(dim=0, keepdim=True)
    mu1 = X1.mean(dim=0, keepdim=True)
    # var_smoothing = 1e-9 * max_var_global (idêntico ao GaussianNB do scikit-learn)
    eps = NB_VAR_SMOOTHING * X_tr_n.var(dim=0, unbiased=False).max().clamp(min=1e-12)
    var0 = X0.var(dim=0, unbiased=False, keepdim=True) + eps
    var1 = X1.var(dim=0, unbiased=False, keepdim=True) + eps

    if USE_CLASS_WEIGHT:
        log_p0 = math.log(0.5)
        log_p1 = math.log(0.5)
    else:
        p1_emp = float(m1.sum().item()) / max(float(y_tr.numel()), 1.0)
        log_p1 = math.log(max(p1_emp, 1e-12))
        log_p0 = math.log(max(1.0 - p1_emp, 1e-12))

    c0 = log_p0 - 0.5 * torch.log(2.0 * math.pi * var0).sum()
    c1 = log_p1 - 0.5 * torch.log(2.0 * math.pi * var1).sum()
    torch.cuda.synchronize(device)
    t_treino = time.perf_counter() - t0

    t1 = time.perf_counter()
    ll0 = c0 - 0.5 * (((X_te_n - mu0) ** 2) / var0).sum(dim=1)
    ll1 = c1 - 0.5 * (((X_te_n - mu1) ** 2) / var1).sum(dim=1)
    # Estabilidade numérica: P(y=1|x) = sigmoid(ll1 - ll0)
    probs = torch.sigmoid((ll1 - ll0).clamp(-60.0, 60.0)).to(torch.float32)
    torch.cuda.synchronize(device)
    t_teste = time.perf_counter() - t1
    return probs, t_treino, t_teste


# =============================================================================
# 5 CLASSIFICADORES DE ÁRVORES 100% GPU (XGBOOST CUDA + SUBSTITUTOS APROVADOS)
# =============================================================================

def construir_modelo_arvore_gpu(nome: str, n_features: int, seed: int = SEED):
    """Instancia os 5 modelos baseados em árvores 100% em CUDA (Windows nativo)."""
    col_sqrt = min(1.0, max(1.0 / max(n_features, 1), math.sqrt(max(n_features, 1)) / max(n_features, 1)))
    base_kw = dict(
        device="cuda",
        tree_method="hist",
        base_score=0.5,
        eval_metric="logloss",
        random_state=seed,
        verbosity=0,
    )

    if nome == "XGBoost":
        return xgb.XGBClassifier(**base_kw)

    if nome == "RandomForest":
        return xgb.XGBRFClassifier(
            n_estimators=100,
            subsample=0.8,
            colsample_bynode=col_sqrt,
            **base_kw,
        )

    if nome == "ExtraTrees":
        # Substituto GPU aprovado no Windows: sem bootstrap + binning grosseiro (16 bins) + sqrt features
        return xgb.XGBRFClassifier(
            n_estimators=100,
            max_bin=16,
            subsample=1.0,
            colsample_bynode=col_sqrt,
            **base_kw,
        )

    if nome == "GradientBoosting":
        # Substituto GPU aprovado: profundidade 3, lr=0.1, sem regularização L1/L2, depthwise
        return xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            reg_lambda=0.0,
            reg_alpha=0.0,
            grow_policy="depthwise",
            **base_kw,
        )

    if nome == "LightGBM":
        # Substituto GPU aprovado no Windows: crescimento leaf-wise (lossguide) com 31 folhas
        return xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            grow_policy="lossguide",
            max_leaves=31,
            max_depth=0,
            **base_kw,
        )

    raise ValueError(f"Modelo de árvore desconhecido: {nome}")


def rodar_arvore_gpu(
    nome: str,
    X_tr_g: torch.Tensor,
    y_tr_g: torch.Tensor,
    X_te_g: torch.Tensor,
    sw_tr_g: torch.Tensor,
    seed: int = SEED,
) -> Tuple[torch.Tensor, float, float]:
    """Treina e prediz qualquer um dos 5 modelos de árvore 100% na GPU via XGBoost CUDA."""
    device = X_tr_g.device
    clf = construir_modelo_arvore_gpu(nome, X_tr_g.shape[1], seed=seed)

    t0 = time.perf_counter()
    try:
        clf.fit(X_tr_g, y_tr_g, sample_weight=sw_tr_g)
        direct_gpu = True
    except Exception:
        direct_gpu = False
        clf.fit(
            X_tr_g.cpu().numpy(),
            y_tr_g.cpu().numpy(),
            sample_weight=sw_tr_g.cpu().numpy(),
        )
    torch.cuda.synchronize(device)
    t_treino = time.perf_counter() - t0

    t1 = time.perf_counter()
    if direct_gpu:
        try:
            probs_out = clf.predict_proba(X_te_g)[:, 1]
        except Exception:
            probs_out = clf.predict_proba(X_te_g.cpu().numpy())[:, 1]
    else:
        probs_out = clf.predict_proba(X_te_g.cpu().numpy())[:, 1]

    probs_g = (
        probs_out.to(device=device, dtype=torch.float32)
        if isinstance(probs_out, torch.Tensor)
        else torch.as_tensor(probs_out, dtype=torch.float32, device=device)
    )
    torch.cuda.synchronize(device)
    t_teste = time.perf_counter() - t1
    return probs_g, t_treino, t_teste


def executar_modelo_gpu(
    clf_name: str,
    X_tr_g: torch.Tensor,
    y_tr_g: torch.Tensor,
    X_te_g: torch.Tensor,
    sw_tr_g: torch.Tensor,
    seed: int = SEED,
) -> Tuple[torch.Tensor, float, float]:
    if clf_name == "KNN":
        return rodar_knn_gpu(X_tr_g, y_tr_g, X_te_g, sw_tr_g)
    if clf_name == "LogisticRegression":
        return rodar_logreg_gpu(X_tr_g, y_tr_g, X_te_g, sw_tr_g)
    if clf_name == "NaiveBayes":
        return rodar_naive_bayes_gpu(X_tr_g, y_tr_g, X_te_g)
    return rodar_arvore_gpu(clf_name, X_tr_g, y_tr_g, X_te_g, sw_tr_g, seed=seed)


# =============================================================================
# VALIDAÇÃO CRUZADA OPCIONAL NO TREINO (100% GPU)
# =============================================================================

def avaliar_cv_gpu(
    clf_name: str,
    X_tr_g: torch.Tensor,
    y_tr_g: torch.Tensor,
    patient_tr_np: np.ndarray,
    n_folds: int,
) -> Dict[str, float]:
    from sklearn.model_selection import StratifiedGroupKFold

    y_np = y_tr_g.cpu().numpy().astype(np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)

    accs, f1s, aucs, aprs = [], [], [], []
    for f_i, (i_tr, i_va) in enumerate(sgkf.split(np.zeros(len(y_np)), y_np, patient_tr_np)):
        tr_t = torch.as_tensor(i_tr, dtype=torch.int64, device=X_tr_g.device)
        va_t = torch.as_tensor(i_va, dtype=torch.int64, device=X_tr_g.device)
        sw_f = pesos_balanceados_gpu(y_tr_g[tr_t], USE_CLASS_WEIGHT)
        pr_va, _, _ = executar_modelo_gpu(
            clf_name, X_tr_g[tr_t], y_tr_g[tr_t], X_tr_g[va_t], sw_f, seed=SEED + f_i
        )
        m = calcular_todas_metricas_gpu(y_tr_g[va_t], (pr_va >= 0.5).to(torch.int64), pr_va)
        accs.append(m["acuracia"])
        f1s.append(m["f1_score"])
        aucs.append(m["auc_roc"])
        aprs.append(m["auc_pr"])

    def _ms(vals: List[float]) -> Tuple[float, float]:
        t = torch.tensor(vals, dtype=torch.float64, device=X_tr_g.device)
        return round(float(t.mean().item()), 6), round(float(t.std(unbiased=True).item()), 6)

    acc_m, acc_s = _ms(accs)
    f1_m, f1_s = _ms(f1s)
    auc_m, auc_s = _ms(aucs)
    apr_m, apr_s = _ms(aprs)
    return {
        "cv_folds": n_folds,
        "cv_acc_media": acc_m, "cv_acc_dp": acc_s,
        "cv_f1_media": f1_m, "cv_f1_dp": f1_s,
        "cv_auc_media": auc_m, "cv_auc_dp": auc_s,
        "cv_aucpr_media": apr_m, "cv_aucpr_dp": apr_s,
    }


# =============================================================================
# IMPRESSÃO DOS QUADROS COMPARATIVOS PRINCIPAIS
# =============================================================================

def imprimir_comparativos(df: pd.DataFrame) -> None:
    print("\n" + "=" * 118)
    print("QUADRO 1 — MELHOR CLASSIFICADOR POR CONFIGURAÇÃO (ORDENADO POR F1-SCORE, REGIME 1 — 100% GPU)")
    print("=" * 118)
    melhores = (
        df.sort_values(["f1_score", "auc_pr", "auc_roc"], ascending=False)
        .groupby("dataset_key", as_index=False)
        .first()
        .sort_values(["f1_score", "auc_pr"], ascending=False)
    )
    cols = [
        "dataset_key", "metodo", "modo_btd", "n_atributos", "classificador",
        "f1_score", "auc_pr", "auc_roc", "sensibilidade", "especificidade",
        "precisao_vpp", "acuracia_balanceada", "mcc", "tempo_total_pipeline_s",
    ]
    print(melhores[cols].to_string(index=False))

    print("\n" + "=" * 118)
    print("QUADRO 2 — DUELO EQUIVALENTE: Apenas RRIs vs. RRIs+SVD (A) vs. RRIs+BTD (B Rápido, C Fiel, C Rápido)")
    print("=" * 118)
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
    sub = df[df["dataset_key"].isin(chaves_duelo)]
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

    for metrica, titulo in [("f1_score", "F1-Score"), ("auc_pr", "AUC-PR"), ("auc_roc", "AUC-ROC")]:
        piv = sub.pivot(index="classificador", columns="dataset_key", values=metrica)[cols_ord]
        piv = piv.rename(columns=nomes_curtos)
        print(f"\n  [{titulo} por classificador]:")
        print(piv.round(4).to_string())

    print("\n" + "=" * 118)
    print("QUADRO 3 — COMPARATIVO DIRETO MODO FIEL vs. MODO RÁPIDO NO MÉTODO C (MELHOR CLASSIFICADOR POR CONFIG)")
    print("=" * 118)
    sub_c = df[df["grupo_h5"].isin(["metodo_C_fiel", "metodo_C_rapido"])]
    mel_c = (
        sub_c.sort_values(["f1_score", "auc_pr"], ascending=False)
        .groupby(["config", "modo_btd"], as_index=False)
        .first()
    )
    piv_c_f1 = mel_c.pivot(index="config", columns="modo_btd", values="f1_score")
    piv_c_auc = mel_c.pivot(index="config", columns="modo_btd", values="auc_roc")
    piv_c_apr = mel_c.pivot(index="config", columns="modo_btd", values="auc_pr")
    comp_c = pd.DataFrame({
        "F1_fiel": piv_c_f1.get("fiel"),
        "F1_rapido": piv_c_f1.get("rapido"),
        "dF1_pp": 100.0 * (piv_c_f1.get("rapido") - piv_c_f1.get("fiel")),
        "AUC_fiel": piv_c_auc.get("fiel"),
        "AUC_rapido": piv_c_auc.get("rapido"),
        "AUCPR_fiel": piv_c_apr.get("fiel"),
        "AUCPR_rapido": piv_c_apr.get("rapido"),
    })
    print(comp_c.round(4).to_string())
    print("=" * 118)


# =============================================================================
# EXECUÇÃO PRINCIPAL DA FASE 6
# =============================================================================

def main() -> None:
    t_ini = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = configurar_gpu()

    if not FASE5_H5_PATH.exists():
        raise FileNotFoundError(f"Arquivo da Fase 5 não encontrado: {FASE5_H5_PATH}")

    t_ext_map = carregar_tempos_extracao()
    print(f"Tempos de extração carregados (s): {t_ext_map}")

    # Mapa de grupos esperados e rótulos padronizados
    grupos_info = [
        ("shared",          "Shared_Ritmo",     "nao_aplicavel"),
        ("metodo_A_svd",    "A_SVD",            "nao_aplicavel"),
        ("metodo_B_rapido", "B_Hankel_BTD",     "rapido"),
        ("metodo_C_fiel",   "C_SVD_Hankel_BTD", "fiel"),
        ("metodo_C_rapido", "C_SVD_Hankel_BTD", "rapido"),
    ]

    with h5py.File(FASE5_H5_PATH, "r") as f5:
        af_np = np.asarray(f5["AF"][:], dtype=np.int64)
        pat_np = np.asarray(f5["patient_id"][:], dtype=np.int64)
        is_test_np = np.asarray(f5["is_test"][:], dtype=np.uint8)
        exam_id_np = np.asarray(f5["exam_id"][:], dtype=np.int64)

        tr_mask_np = is_test_np == 0
        te_mask_np = is_test_np == 1
        assert len(set(pat_np[tr_mask_np]) & set(pat_np[te_mask_np])) == 0, "Vazamento de paciente detectado!"

        y_tr_g = torch.from_numpy(af_np[tr_mask_np]).to(device)
        y_te_g = torch.from_numpy(af_np[te_mask_np]).to(device)
        sw_tr_g = pesos_balanceados_gpu(y_tr_g, USE_CLASS_WEIGHT)
        pat_tr_np = pat_np[tr_mask_np]

        # Lista todas as configurações presentes no HDF5 da Fase 5
        lista_configs = []
        for g_h5, met_lbl, modo_btd in grupos_info:
            if g_h5 not in f5:
                continue
            for cfg_name in f5[g_h5].keys():
                lista_configs.append((g_h5, cfg_name, met_lbl, modo_btd))

        total_runs = len(lista_configs) * len(LISTA_8_CLASSIFICADORES)
        print(
            f"\nDivisão fixa: Treino={int(tr_mask_np.sum()):,} (FA={int(y_tr_g.sum().item()):,}) | "
            f"Teste={int(te_mask_np.sum()):,} (FA={int(y_te_g.sum().item()):,}) | Vazamento=0"
        )
        print(
            f"Executando Regime 1 (100% GPU): {len(lista_configs)} configurações × "
            f"{len(LISTA_8_CLASSIFICADORES)} classificadores = {total_runs} modelos | "
            f"USE_CLASS_WEIGHT={USE_CLASS_WEIGHT}"
        )

        linhas: List[Dict] = []
        probs_teste: Dict[str, np.ndarray] = {
            "y_test": af_np[te_mask_np].astype(np.uint8),
            "exam_id_test": exam_id_np[te_mask_np],
            "patient_id_test": pat_np[te_mask_np],
        }

        with tqdm(total=total_runs, desc="Fase 6 — Regime 1 (100% GPU)", unit="modelo") as pbar:
            for g_h5, cfg_name, met_lbl, modo_btd in lista_configs:
                ds = f5[g_h5][cfg_name]
                X_np = np.asarray(ds[:], dtype=np.float32)
                origem_cfg = str(ds.attrs.get("origem", ""))
                n_attr = int(X_np.shape[1])
                ds_key = f"{g_h5}__{cfg_name}"
                t_ext = tempo_extracao_config(g_h5, cfg_name, t_ext_map)

                # Carrega treino e teste da configuração uma única vez na GPU
                X_tr_g = torch.from_numpy(np.ascontiguousarray(X_np[tr_mask_np])).to(device)
                X_te_g = torch.from_numpy(np.ascontiguousarray(X_np[te_mask_np])).to(device)

                for clf_name in LISTA_8_CLASSIFICADORES:
                    torch.cuda.reset_peak_memory_stats(device)
                    vram_antes = medir_vram_usada_mb(device)

                    probs_g, t_tr, t_te = executar_modelo_gpu(
                        clf_name, X_tr_g, y_tr_g, X_te_g, sw_tr_g, seed=SEED
                    )
                    preds_g = (probs_g >= 0.5).to(torch.int64)
                    metricas = calcular_todas_metricas_gpu(y_te_g, preds_g, probs_g)

                    vram_torch_pico = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    vram_driver_delta = max(0.0, medir_vram_usada_mb(device) - vram_antes)
                    vram_pico_mb = max(vram_torch_pico, vram_driver_delta)

                    if COMPUTE_CV_IN_REGIME1:
                        cv_m = avaliar_cv_gpu(clf_name, X_tr_g, y_tr_g, pat_tr_np, CV_FOLDS)
                    else:
                        cv_m = {
                            "cv_folds": 0,
                            "cv_acc_media": float("nan"), "cv_acc_dp": float("nan"),
                            "cv_f1_media": float("nan"), "cv_f1_dp": float("nan"),
                            "cv_auc_media": float("nan"), "cv_auc_dp": float("nan"),
                            "cv_aucpr_media": float("nan"), "cv_aucpr_dp": float("nan"),
                        }

                    t_cls = t_tr + t_te
                    t_tot = (t_ext + t_cls) if math.isfinite(t_ext) else float("nan")

                    impl_nota = {
                        "XGBoost": "XGBClassifier (CUDA hist)",
                        "RandomForest": "XGBRFClassifier (CUDA hist)",
                        "ExtraTrees": "XGBRFClassifier (CUDA hist, max_bin=16, no-bootstrap)",
                        "GradientBoosting": "XGBClassifier (CUDA depthwise, lr=0.1, depth=3, no-reg)",
                        "LightGBM": "XGBClassifier (CUDA lossguide, 31 leaves)",
                        "KNN": "PyTorch CUDA (cdist + topk, k=5)",
                        "LogisticRegression": "PyTorch CUDA (L-BFGS L2 fp64)",
                        "NaiveBayes": "PyTorch CUDA (GaussianNB fp64)",
                    }[clf_name]

                    linhas.append({
                        "regime": "regime1_default",
                        "dataset_key": ds_key,
                        "grupo_h5": g_h5,
                        "metodo": met_lbl,
                        "config": cfg_name,
                        "modo_btd": modo_btd,
                        "origem_config": origem_cfg,
                        "n_atributos": n_attr,
                        "classificador": clf_name,
                        "implementacao_gpu": impl_nota,
                        "dispositivo": "GPU_CUDA",
                        "class_weight": bool(USE_CLASS_WEIGHT),
                        **metricas,
                        **cv_m,
                        "tempo_extracao_s": t_ext,
                        "tempo_treino_s": round(t_tr, 4),
                        "tempo_teste_s": round(t_te, 4),
                        "tempo_classificacao_s": round(t_cls, 4),
                        "tempo_total_pipeline_s": (round(t_tot, 2) if math.isfinite(t_tot) else float("nan")),
                        "gpu_vram_pico_mb": round(vram_pico_mb, 1),
                    })
                    probs_teste[f"r1__{ds_key}__{clf_name}"] = probs_g.cpu().numpy().astype(np.float32)
                    pbar.update(1)

                del X_tr_g, X_te_g

    df_res = pd.DataFrame(linhas)
    csv_out = OUTPUT_DIR / "fase6_resultados_classificacao.csv"
    npz_out = OUTPUT_DIR / "fase6_predicoes_teste.npz"
    df_res.to_csv(csv_out, index=False)
    np.savez_compressed(npz_out, **probs_teste)

    imprimir_comparativos(df_res)

    tempo_total_f6 = time.perf_counter() - t_ini
    resumo = {
        "regime": "regime1_default",
        "n_configuracoes": len(lista_configs),
        "n_classificadores": len(LISTA_8_CLASSIFICADORES),
        "n_modelos_avaliados": len(df_res),
        "use_class_weight": USE_CLASS_WEIGHT,
        "tempo_total_fase6_s": round(tempo_total_f6, 2),
        "melhor_global_f1": df_res.sort_values(["f1_score", "auc_pr"], ascending=False).iloc[0][
            ["dataset_key", "metodo", "modo_btd", "classificador", "f1_score", "auc_pr", "auc_roc", "mcc", "tempo_total_pipeline_s"]
        ].to_dict(),
        "csv_resultados": str(csv_out),
        "npz_predicoes": str(npz_out),
    }
    resumo_path = OUTPUT_DIR / "fase6_resumo.json"
    resumo_path.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nCSV consolidado salvo em   : {csv_out} ({len(df_res)} linhas)")
    print(f"Predições teste salvas em  : {npz_out}")
    print(f"Resumo salvo em            : {resumo_path}")
    print(f"Tempo total da Fase 6 (GPU): {tempo_total_f6:.2f} s")


if __name__ == "__main__":
    main()