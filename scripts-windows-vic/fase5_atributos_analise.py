# -*- coding: utf-8 -*-
"""
FASE 5 (Windows, CPU e CUDA) — Construção do Modelo de Subespaço de Geirnaert et al. (2018),
Montagem das Configurações de Atributos SVD / HRV e Análise Estatística Multi-Core

Foco atual da pesquisa:
1. Conceitos do artigo Geirnaert et al. (2018) ("Tensor-based ECG Signal Processing Applied
   to Atrial Fibrillation Detection"):
   - Estimação automática do posto truncado r ∈ [2, 30] via StratifiedGroupKFold (por paciente)
     estritamente dentro do conjunto de treino.
   - Construção de D_model ≈ U_hat_time @ S_hat @ U_hat_recording^T (1 lead, Eq. 1) e caso geral
     MLSVD D_model ≈ S_hat ·_1 U_hat_lead ·_2 U_hat_time ·_3 U_hat_recording com
     B = (U_hat_time ⊗ U_hat_lead) @ S_hat_(3)^T (Eq. 2) APENAS no conjunto de treino (zero vazamento).
   - Projeção de novas gravações: c_rec^(new) = S_hat^(-1) @ U_hat_time^T @ x_r^(new) (Subseção II-C)
     e vec(X_r^(new)) ≈ B @ c_rec^(new) (Subseção III-D).
   - Dois modos de representação morfológica (conforme solicitado):
       (a) Vetores projetados diretos (`c_rec` e `c_tilde` normalizado com correção de sinal);
       (b) Scores de similaridade ponderada por classe `f^(new)` sobre os W=15 melhores produtos
           internos (Subseção II-C / IV-A), mascarando o mesmo patient_id no treino.
   - Descritores clássicos de HRV da Tabela I + Distância de Toeplitz (Algoritmo 1).
2. Comparação justa com os blocos locais de SVD por exame (`h`, `i_raw`, `i_morph`, `l`),
   mais sete configurações por banco BTD disponível.
3. Análises estatísticas em precisão dupla (float64):
   - Teste U de Mann-Whitney (α = 1e-2) com tamanho de efeito rank-biserial;
   - Importância de atributos via XGBoost (10-fold StratifiedGroupKFold no treino);
   - Matrizes de correlação de Pearson.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold

from config_gpu import (
    assinatura_protocolo, configurar_execucao, dispositivo, medir_ram_pico_mb,
    medir_vram_pico_mb, obter_diretorios, validar_particoes, verificar_xgboost,
)
from hankel_btd_torch import BTD7, HIST_LEN
from geirnaert_svd_mlsvd import (
    DEFAULT_TOP_W,
    GEIRNAERT_HRV7_NAMES,
    ajustar_modelo_mlsvd,
    ajustar_modelo_svd_1lead,
    calcular_scores_similaridade_geirnaert,
    estimar_posto_otimo_geirnaert_cv,
    extrair_hrv_geirnaert_tabela1,
    projetar_novas_gravacoes,
)

# =============================================================================
# PARÂMETROS GERAIS DA FASE 5 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR, PIPE_DIR = obter_diretorios()
FASE2_H5 = PIPE_DIR / "fase2" / "fase2_janelas_preprocessadas.hdf5"
FASE3_H5 = PIPE_DIR / "fase3" / "fase3_svd_resultados.hdf5"
FASE4B_C_FIEL_H5 = PIPE_DIR / "fase4b_btd_fiel" / "fase4b_btd_fiel_metodo_C.hdf5"
FASE4C_B_RAP_H5 = PIPE_DIR / "fase4c_btd_rapido" / "fase4c_btd_rapido_metodo_B.hdf5"
FASE4C_C_RAP_H5 = PIPE_DIR / "fase4c_btd_rapido" / "fase4c_btd_rapido_metodo_C.hdf5"
OUTPUT_DIR = PIPE_DIR / "fase5_atributos_estatistica"

# Bancos ausentes são opcionais. Bancos incompatíveis invalidam a execução.
ENABLE_BTD = True
EXIGIR_TODOS_BANCOS_BTD = False

# Parâmetros do subespaço SVD/MLSVD de Geirnaert et al. (2018)
GEIRNAERT_R_MIN = 2
GEIRNAERT_R_MAX = 30          # Intervalo [2, 30] avaliado por K-Fold CV no treino (Seção IV-A)
GEIRNAERT_CV_FOLDS = 5        # StratifiedGroupKFold por patient_id para escolher r*
GEIRNAERT_TOP_W = DEFAULT_TOP_W  # W = 15 vizinhos mais similares por classe (Seção IV-A)

# Parâmetros estatísticos
ALPHA_MANN_WHITNEY = 1e-2
N_FOLDS_XGB_IMP = 10
SEED = 42

# Hiperparâmetros XGBoost para importância de atributos
XGB_N_ESTIMATORS = 150
XGB_MAX_DEPTH = 6
XGB_LR = 0.1

BTD7_NAMES = list(BTD7)
RRI5_NAMES = [f"rri_{i}" for i in range(1, 6)]
HIST30_NAMES = [f"rri_hist_bin{i:02d}" for i in range(1, 31)]
SIM3_NAMES = ["geirnaert_sim_f_NaoFA", "geirnaert_sim_f_FA", "geirnaert_sim_diff_FA_NaoFA"]

HDF5_COMPRESSION = "lzf"


# =============================================================================
# FUNÇÕES ESTATÍSTICAS (PRECISÃO DUPLA FLOAT64)
# =============================================================================

@torch.no_grad()
def limpar_tensor_cpu(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Substitui eventuais NaN/Inf por 0 em CPU e retorna contagem de não-finitos."""
    bad = int((~torch.isfinite(x)).sum().item())
    if bad > 0:
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, bad


@torch.no_grad()
def mann_whitney_u_matriz(
    X: torch.Tensor, y: torch.Tensor, feature_names: List[str], grupo: str
) -> pd.DataFrame:
    """
    Executa o Teste U de Mann-Whitney bicaudal com correção exata de empates
    e tamanho de efeito rank-biserial em float64 para cada coluna de X.
    """
    device = dispositivo()
    X = X.to(device=device, dtype=torch.float64)
    N, D = X.shape
    y_b = y.to(device=device, dtype=torch.int64)
    n1 = int((y_b == 1).sum().item())
    n0 = N - n1
    pos_1based = torch.arange(1, N + 1, dtype=torch.float64, device=device)
    ones_N = torch.ones(N, dtype=torch.float64, device=device)
    mu_U = (n1 * n0) / 2.0
    m_fa = y_b == 1
    m_nf = y_b == 0

    rows = []
    for j in range(D):
        col = X[:, j].to(torch.float64)
        x_s, order = torch.sort(col)
        y_s = y_b[order]

        is_new = torch.ones(N, dtype=torch.bool, device=device)
        is_new[1:] = x_s[1:] != x_s[:-1]
        gid = is_new.to(torch.int64).cumsum(dim=0) - 1
        ng = int(gid[-1].item()) + 1

        g_sum = torch.zeros(ng, dtype=torch.float64, device=device).scatter_add_(0, gid, pos_1based)
        g_cnt = torch.zeros(ng, dtype=torch.float64, device=device).scatter_add_(0, gid, ones_N)
        avg_ranks = (g_sum / g_cnt)[gid]

        U1 = avg_ranks[y_s == 1].sum() - (n1 * (n1 + 1)) / 2.0
        tie_term = (g_cnt * g_cnt * g_cnt - g_cnt).sum()
        var_U = (n1 * n0 / 12.0) * ((N + 1.0) - tie_term / max(N * (N - 1), 1))
        sigma_U = torch.sqrt(var_U.clamp(min=1e-30))

        is_const = var_U <= 1e-30
        z = torch.where(is_const, torch.zeros_like(U1), ((U1 - mu_U).abs() - 0.5).clamp(min=0.0) / sigma_U)
        p_val = torch.where(is_const, torch.ones_like(U1), torch.erfc(z / math.sqrt(2.0)))
        r_rb = (2.0 * U1) / max(n1 * n0, 1) - 1.0

        v_fa = col[m_fa]
        v_nf = col[m_nf]
        p_f = float(p_val.item())
        rows.append({
            "grupo": grupo,
            "atributo": feature_names[j],
            "mediana_FA": float(v_fa.median().item()) if n1 > 0 else float("nan"),
            "media_FA": float(v_fa.mean().item()) if n1 > 0 else float("nan"),
            "mediana_NaoFA": float(v_nf.median().item()) if n0 > 0 else float("nan"),
            "media_NaoFA": float(v_nf.mean().item()) if n0 > 0 else float("nan"),
            "U_stat": float(U1.item()),
            "z_stat": round(float(z.item()), 4),
            "p_valor": p_f,
            "H0_rejeitada_0p01": "Rejeitada" if p_f < ALPHA_MANN_WHITNEY else "Não Rejeitada",
            "efeito_rank_biserial": round(float(r_rb.item()), 4),
            "abs_efeito": round(abs(float(r_rb.item())), 4),
        })

    return pd.DataFrame(rows)


@torch.no_grad()
def correlacao_pearson(X: torch.Tensor, feature_names: List[str]) -> pd.DataFrame:
    """Calcula matriz de correlação de Pearson exata em float64."""
    device = dispositivo()
    Xf = X.to(device=device, dtype=torch.float64)
    mu = Xf.mean(dim=0, keepdim=True)
    Xc = Xf - mu
    norms = torch.sqrt((Xc * Xc).sum(dim=0, keepdim=True))
    zero_var = norms <= 1e-30
    Xn = torch.where(zero_var, torch.zeros_like(Xc), Xc / norms.clamp(min=1e-30))
    corr = (Xn.T @ Xn).clamp(-1.0, 1.0)
    diag_idx = torch.arange(X.shape[1], device=device)
    corr[diag_idx, diag_idx] = torch.where(
        zero_var.squeeze(0),
        torch.zeros(X.shape[1], dtype=torch.float64, device=device),
        torch.ones(X.shape[1], dtype=torch.float64, device=device),
    )
    return pd.DataFrame(corr.cpu().numpy(), index=feature_names, columns=feature_names)


def importancia_xgboost_10fold(
    X_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    patient_ids_np: np.ndarray,
    feature_names: List[str],
    nome_conjunto: str,
    n_threads: int,
    n_splits: int = N_FOLDS_XGB_IMP,
) -> pd.DataFrame:
    """
    Calcula importância média ± desvio padrão dos atributos via XGBoost no dispositivo selecionado
    (tree_method='hist', n_jobs=n_threads) com validação cruzada estratificada
    por paciente (StratifiedGroupKFold).
    """
    X_np = X_cpu.numpy()
    y_np = y_cpu.numpy().astype(np.int64)

    n_p_pos = int(np.unique(patient_ids_np[y_np == 1]).size)
    n_p_neg = int(np.unique(patient_ids_np[y_np == 0]).size)
    n_splits_eff = max(2, min(n_splits, n_p_pos, n_p_neg))

    sgkf = StratifiedGroupKFold(n_splits=n_splits_eff, shuffle=True, random_state=SEED)

    D = X_np.shape[1]
    imp_gain_folds = np.zeros((n_splits_eff, D), dtype=np.float64)
    imp_weight_folds = np.zeros((n_splits_eff, D), dtype=np.float64)

    for fold_i, (tr_idx, _) in enumerate(sgkf.split(np.zeros(len(y_np)), y_np, patient_ids_np)):
        y_tr = y_np[tr_idx]
        n_pos = float((y_tr == 1).sum())
        n_neg = float((y_tr == 0).sum())
        spw = n_neg / max(n_pos, 1.0)

        clf = xgb.XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LR,
            scale_pos_weight=spw,
            device=dispositivo().type,
            tree_method="hist",
            n_jobs=n_threads,
            importance_type="gain",
            eval_metric="logloss",
            random_state=SEED + fold_i,
            verbosity=0,
        )
        clf.fit(X_np[tr_idx], y_tr)
        verificar_xgboost(clf)

        g_imp = np.asarray(clf.feature_importances_, dtype=np.float64)
        g_sum = g_imp.sum()
        if g_sum > 0:
            g_imp = g_imp / g_sum
        imp_gain_folds[fold_i] = g_imp

        booster = clf.get_booster()
        w_dict = booster.get_score(importance_type="weight")
        w_vec = np.zeros(D, dtype=np.float64)
        for k_f, v_f in w_dict.items():
            idx_f = int(k_f[1:])
            w_vec[idx_f] = v_f
        w_sum = w_vec.sum()
        if w_sum > 0:
            w_vec = w_vec / w_sum
        imp_weight_folds[fold_i] = w_vec

    gain_mean = imp_gain_folds.mean(axis=0)
    gain_std = imp_gain_folds.std(axis=0, ddof=1)
    wt_mean = imp_weight_folds.mean(axis=0)
    wt_std = imp_weight_folds.std(axis=0, ddof=1)

    df = pd.DataFrame({
        "conjunto": nome_conjunto,
        "atributo": feature_names,
        "gain_media": gain_mean,
        "gain_dp": gain_std,
        "weight_media": wt_mean,
        "weight_dp": wt_std,
    })
    df = df.sort_values("gain_media", ascending=False).reset_index(drop=True)
    df["rank_gain"] = np.arange(1, len(df) + 1)
    return df


# =============================================================================
# CARREGAMENTO OPCIONAL DE BANCOS BTD
# =============================================================================

def carregar_banco_btd_cpu(
    h5_path: Path, exam_id_ref: np.ndarray, leads: List[str], tag: str, protocolo: str
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    with h5py.File(h5_path, "r") as f:
        eids = f["exam_id"][:]
        if not np.array_equal(eids, exam_id_ref):
            raise RuntimeError(f"Desalinhamento de exam_id em {h5_path.name}!")
        if json.loads(f.attrs["lead_names"]) != leads or int(f.attrs["k_leads"]) != len(leads):
            raise ValueError(f"Derivações incompatíveis em {h5_path.name}. Refaça a Fase 4.")
        if f"{f.attrs['metodo']}_{f.attrs['modo']}" != tag:
            raise ValueError(f"Método ou modo incompatível em {h5_path.name}.")
        if "protocolo" in f.attrs and f.attrs["protocolo"] != protocolo:
            raise ValueError(f"Protocolo alterado desde {h5_path.name}. Refaça a Fase 4.")
        n = len(eids)
        for key in BTD7_NAMES + ["seg_amortized_s", "hist_fval", "hist_delta"]:
            shape = (n, HIST_LEN) if key.startswith("hist_") else (n,)
            if f[key].shape != shape:
                raise ValueError(f"Forma inválida para {key} em {h5_path.name}.")
        btd7_np = np.stack([np.asarray(f[k][:], dtype=np.float64) for k in BTD7_NAMES], axis=1)
        hist_fval_np = np.asarray(f["hist_fval"][:], dtype=np.float32)
        hist_delta_np = np.asarray(f["hist_delta"][:], dtype=np.float32)
        times = f["seg_amortized_s"][:]
        it = btd7_np[:, 0]
        padding = np.arange(HIST_LEN)[None, :] >= it[:, None]
        if (not all(np.isfinite(x).all() for x in (btd7_np, hist_fval_np, hist_delta_np, times))
                or (times < 0).any() or (it < 1).any() or (it > f.attrs["max_iter"]).any()
                or (it != np.floor(it)).any() or hist_fval_np[padding].any() or hist_delta_np[padding].any()):
            raise ValueError(f"Valores, iterações ou padding inválidos em {h5_path.name}.")
        meta = {
            "metodo": str(f.attrs.get("metodo", "?")),
            "modo": str(f.attrs.get("modo", "?")),
            "R": int(f.attrs.get("R", -1)),
            "Lr": int(f.attrs.get("Lr", -1)),
            "max_iter": int(f.attrs.get("max_iter", 1000)),
            "tempo_total_amort_s": float(times.sum(dtype=np.float64)),
            "lead_names": leads,
            "run_id": str(f.attrs.get("run_id", "")),
            "device": str(f.attrs["device"]),
            "precision": str(f.attrs.get("precision", "")),
        }
    btd7 = torch.from_numpy(btd7_np)
    return {"btd7": btd7, "hist_fval": torch.from_numpy(hist_fval_np),
            "hist_delta": torch.from_numpy(hist_delta_np), "relerr": btd7[:, -1:]}, meta


def estatisticas_iter(tag, it, y, teto):
    for classe, valores in (("FA", it[y == 1]), ("Não-FA", it[y == 0]), ("Global", it)):
        p05, q1, mediana, q3, p95 = np.percentile(valores, [5, 25, 50, 75, 95])
        yield dict(banco=tag, classe=classe, n=len(valores), media=valores.mean(),
                   dp=valores.std(ddof=1) if len(valores) > 1 else 0., mediana=mediana,
                   iqr=q3 - q1, p05=p05, p95=p95, max_iter=teto,
                   pct_no_teto=100 * np.mean(valores == teto))


# =============================================================================
# EXECUÇÃO PRINCIPAL DA FASE 5
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device, n_threads = configurar_execucao(seed=SEED, extra_info=f"XGBoost: {xgb.__version__}")

    if not FASE2_H5.exists() or not FASE3_H5.exists():
        raise FileNotFoundError(
            f"Arquivos das Fases 2/3 não encontrados:\n"
            f"  - {FASE2_H5}\n"
            f"  - {FASE3_H5}\n"
            f"Execute as Fases 1, 2 e 3 primeiro."
        )

    # 1) Leitura e verificação de alinhamento das Fases 2 e 3
    with h5py.File(FASE2_H5, "r") as f2, h5py.File(FASE3_H5, "r") as f3:
        exam_id = f2["exam_id"][:]
        patient_id = f2["patient_id"][:]
        af = f2["AF"][:]
        is_test = f2["is_test"][:]
        validar_particoes(f2)
        validar_particoes(f3)
        split_code = f2["split_code"][:]
        is_val = f2["is_val"][:]
        is_pilot = f2["is_pilot"][:]
        pilot_code = f2["pilot_code"][:]
        fs_hz = float(f2.attrs.get("fs_hz", 400.0))

        for key in ("exam_id", "patient_id", "AF", "pilot_code", "is_pilot", "is_test"):
            if not np.array_equal(f2[key][:], f3[key][:]):
                raise RuntimeError(f"Desalinhamento de {key} entre Fase 2 e Fase 3!")
        if not np.array_equal(split_code, f3["split_code"][:]):
            raise RuntimeError("Desalinhamento de split_code entre Fase 2 e Fase 3!")

        rri5_np = np.asarray(f2["rri_5_sec"][:], dtype=np.float32)
        r_peaks_rel_np = np.asarray(f2["r_peaks_rel"][:], dtype=np.int32)
        protocolo = assinatura_protocolo(patient_id, split_code, pilot_code, r_peaks_rel_np,
                                          f2.attrs.get("filter_chosen_name"), f3.attrs.get("win_mode_chosen"))
        hist30_np = np.asarray(f2["rri_hist_30"][:], dtype=np.float32)

        feat_h_np = np.asarray(f3["feat_h"][:], dtype=np.float32)
        feat_iraw_np = np.asarray(f3["feat_i_raw"][:], dtype=np.float32)
        feat_imorph_np = np.asarray(f3["feat_i_morph"][:], dtype=np.float32)
        has_feat_j = "feat_j" in f3
        feat_j_np = np.asarray(f3["feat_j"][:], dtype=np.float32) if has_feat_j else None
        feat_l_np = np.asarray(f3["feat_l"][:], dtype=np.float32)

        svd_names = json.loads(f3.attrs["feature_names_json"])
        lead_names_svd = json.loads(f3.attrs.get("lead_names_svd", '["DII"]'))
        if json.loads(f2.attrs["lead_names"]) != lead_names_svd:
            raise ValueError("Derivações das Fases 2 e 3 diferentes ou fora de ordem.")
        k_svd = int(f3.attrs.get("k_svd_chosen", len(lead_names_svd)))
        x_rep_np = np.asarray(f3["x_rep_233"][:], dtype=np.float32)
        if x_rep_np.shape != (len(exam_id), k_svd, 233):
            raise ValueError("x_rep_233 incompatível com os metadados da Fase 3.")

    n_total = len(exam_id)
    w_beat = int(x_rep_np.shape[2])
    tr_mask_np = split_code == 0
    va_mask_np = split_code == 1
    te_mask_np = split_code == 2
    non_tr_mask_np = ~tr_mask_np

    assert len(set(patient_id[tr_mask_np]) & set(patient_id[va_mask_np])) == 0, "Vazamento treino∩val!"
    assert len(set(patient_id[tr_mask_np]) & set(patient_id[te_mask_np])) == 0, "Vazamento treino∩teste!"
    assert len(set(patient_id[va_mask_np]) & set(patient_id[te_mask_np])) == 0, "Vazamento val∩teste!"

    print(
        f"Base consolidada: {n_total:,} exames (Treino={int(tr_mask_np.sum()):,} | "
        f"Validação={int(va_mask_np.sum()):,} | Teste={int(te_mask_np.sum()):,} | "
        f"FA={int(af.sum()):,} [{100*af.mean():.2f}%]) "
        f"| Derivações SVD={lead_names_svd} (K={k_svd}, N={w_beat})"
    )

    # Valide os bancos antes da CV de posto do Geirnaert.
    bancos_btd: Dict[str, Dict[str, torch.Tensor]] = {}
    metas_btd: Dict[str, Dict] = {}
    mapa_btd = [
        ("B_rapido", "metodo_B_rapido", "B (Hankel-BTD Rápido)",     FASE4C_B_RAP_H5),
        ("C_fiel",   "metodo_C_fiel",   "C (SVD-Hankel-BTD Fiel)",   FASE4B_C_FIEL_H5),
        ("C_rapido", "metodo_C_rapido", "C (SVD-Hankel-BTD Rápido)", FASE4C_C_RAP_H5),
    ]
    if ENABLE_BTD:
        for tag, _, _, path_h5 in mapa_btd:
            if not path_h5.exists():
                if EXIGIR_TODOS_BANCOS_BTD:
                    raise FileNotFoundError(f"Arquivo BTD obrigatório não encontrado: {path_h5}")
                continue
            bancos_btd[tag], metas_btd[tag] = carregar_banco_btd_cpu(
                path_h5, exam_id, lead_names_svd, tag, protocolo
            )
    if len({meta["run_id"] for meta in metas_btd.values()}) > 1:
        raise ValueError("Bancos BTD de execuções diferentes. Conclua a Fase 4 antes da Fase 5.")
    tags_btd_ativas = list(bancos_btd.keys())

    y_all_np = af.astype(np.int64)
    y_all = torch.from_numpy(y_all_np)
    tr_mask = torch.from_numpy(tr_mask_np)
    y_tr = y_all[tr_mask]
    y_tr_np = y_all_np[tr_mask_np]
    pat_tr_np = patient_id[tr_mask_np]

    # 2) Atributos de Ritmo / HRV (incluindo Tabela I + Distância de Toeplitz de Geirnaert 2018)
    rri5_c, _ = limpar_tensor_cpu(torch.from_numpy(rri5_np))
    hist30_c, _ = limpar_tensor_cpu(torch.from_numpy(hist30_np))
    hrv7_np = extrair_hrv_geirnaert_tabela1(rri5_np, r_peaks_rel_np, fs_hz=fs_hz)
    hrv7_c, _ = limpar_tensor_cpu(torch.from_numpy(hrv7_np))
    hrv_rri12_c = torch.cat([rri5_c, hrv7_c], dim=1)
    hrv_rri12_names = RRI5_NAMES + GEIRNAERT_HRV7_NAMES

    # =========================================================================
    # 3) SUBESPAÇO DE GEIRNAERT ET AL. (2018): SELEÇÃO DO POSTO r E PROJEÇÃO
    # =========================================================================
    print("\n" + "=" * 96)
    print(
        f"[5.1] MODELO DE SUBESPAÇO GEIRNAERT ET AL. (2018) — SELEÇÃO DO POSTO r ∈ "
        f"[{GEIRNAERT_R_MIN}, {GEIRNAERT_R_MAX}] VIA {GEIRNAERT_CV_FOLDS}-FOLD StratifiedGroupKFold"
    )
    print("=" * 96)

    t_geir_0 = time.perf_counter()
    r_otimo, df_rank_cv = estimar_posto_otimo_geirnaert_cv(
        X_rep_train=x_rep_np[tr_mask_np],
        y_train=y_tr_np,
        patient_ids_train=pat_tr_np,
        r_min=GEIRNAERT_R_MIN,
        r_max=GEIRNAERT_R_MAX,
        n_folds=GEIRNAERT_CV_FOLDS,
        w_top=GEIRNAERT_TOP_W,
        seed=SEED,
    )
    rank_csv_path = OUTPUT_DIR / "fase5_geirnaert_rank_cv.csv"
    df_rank_cv.to_csv(rank_csv_path, index=False)

    print("Top-8 postos candidatos no K-Fold do treino:")
    print(
        df_rank_cv.sort_values(
            ["cv_f1_calibrado_media", "cv_auc_pr_sim_media"], ascending=False
        ).head(8).to_string(index=False)
    )

    # Ajusta D_model ESTRITAMENTE no conjunto de treino (80%) com o posto r* escolhido
    if k_svd == 1:
        sub_model = ajustar_modelo_svd_1lead(
            x_rep_np[tr_mask_np], y_tr_np, pat_tr_np, rank_r=r_otimo
        )
        modo_subespaco = f"SVD 1-Lead (Eq. 1: D_model ≈ U_time @ S @ U_rec^T, r={r_otimo})"
    else:
        sub_model = ajustar_modelo_mlsvd(
            x_rep_np[tr_mask_np], y_tr_np, pat_tr_np,
            r_lead=k_svd, r_time=min(r_otimo, w_beat), r_recording=r_otimo,
        )
        modo_subespaco = (
            f"MLSVD Multi-Lead (Eq. 2: B = (U_time ⊗ U_lead) @ S_(3)^T, "
            f"rank=({sub_model.r_lead},{sub_model.r_time},{sub_model.r_recording}))"
        )

    # Projeta gravações de treino e gravações inéditas (validação e teste) na base B
    # (Em validação/teste, usa c_rec^(new) = S_hat^(-1) @ U_hat_time^T @ x_r^(new) p/ 1 lead, ou B^+ vec(X_r))
    proj_tr = projetar_novas_gravacoes(sub_model, x_rep_np[tr_mask_np])
    proj_non_tr = projetar_novas_gravacoes(sub_model, x_rep_np[non_tr_mask_np])

    # Calcula scores de similaridade ponderada f^(new) (mascarando patient_id no treino!)
    sim_tr = calcular_scores_similaridade_geirnaert(
        sub_model, proj_tr["c_tilde"], query_patient_ids=pat_tr_np, w_top=GEIRNAERT_TOP_W
    )
    sim_non_tr = calcular_scores_similaridade_geirnaert(
        sub_model, proj_non_tr["c_tilde"], query_patient_ids=None, w_top=GEIRNAERT_TOP_W
    )
    tempo_geirnaert_s = time.perf_counter() - t_geir_0

    # Monta tensores completos alinhados aos índices globais (sem qualquer vazamento de val/teste!)
    c_rec_all = np.empty((n_total, r_otimo), dtype=np.float32)
    c_rec_all[tr_mask_np] = proj_tr["c_rec"]
    c_rec_all[non_tr_mask_np] = proj_non_tr["c_rec"]

    c_tilde_err_all = np.empty((n_total, r_otimo + 1), dtype=np.float32)
    c_tilde_err_all[tr_mask_np] = np.hstack([proj_tr["c_tilde"], proj_tr["rel_proj_err"]])
    c_tilde_err_all[non_tr_mask_np] = np.hstack([proj_non_tr["c_tilde"], proj_non_tr["rel_proj_err"]])

    sim_all = np.empty((n_total, 3), dtype=np.float32)
    sim_all[tr_mask_np] = sim_tr
    sim_all[non_tr_mask_np] = sim_non_tr

    c_rec_t, _ = limpar_tensor_cpu(torch.from_numpy(c_rec_all))
    c_tilde_t, _ = limpar_tensor_cpu(torch.from_numpy(c_tilde_err_all))
    sim_t, _ = limpar_tensor_cpu(torch.from_numpy(sim_all))

    c_rec_names = [f"geirnaert_c_rec_{i:02d}" for i in range(1, r_otimo + 1)]
    c_tilde_names = [f"geirnaert_c_tilde_{i:02d}" for i in range(1, r_otimo + 1)] + ["geirnaert_rel_proj_err"]

    print(
        f"\n[DECISÃO GEIRNAERT] {modo_subespaco} | W={GEIRNAERT_TOP_W} | "
        f"Tempo CV + projeção: {tempo_geirnaert_s:.2f} s\n"
        f"  - Base B shape: {sub_model.B_basis.shape} | U_time: {sub_model.U_time.shape} | "
        f"U_recording (treino): {sub_model.U_recording.shape}"
    )

    # 4) Carrega blocos locais do Método A (SVD por exame)
    svd_c: Dict[str, torch.Tensor] = {}
    blocos_svd_compact = ["h", "i_morph", "l"]
    svd_c["h"], _ = limpar_tensor_cpu(torch.from_numpy(feat_h_np))
    svd_c["i_raw"], _ = limpar_tensor_cpu(torch.from_numpy(feat_iraw_np))
    svd_c["i_morph"], _ = limpar_tensor_cpu(torch.from_numpy(feat_imorph_np))
    svd_c["l"], _ = limpar_tensor_cpu(torch.from_numpy(feat_l_np))
    if has_feat_j and feat_j_np is not None:
        svd_c["j"], _ = limpar_tensor_cpu(torch.from_numpy(feat_j_np))
        blocos_svd_compact = ["h", "i_morph", "j", "l"]

    svd_all_compact_c = torch.cat([svd_c[k_b] for k_b in blocos_svd_compact], dim=1)
    svd_all_compact_names: List[str] = []
    for k_b in blocos_svd_compact:
        svd_all_compact_names.extend(svd_names[k_b])

    # =========================================================================
    # 6) MONTAGEM E GRAVAÇÃO DO HDF5 CONSOLIDADO
    # =========================================================================
    print("\n" + "=" * 96)
    print("[5.2] MONTAGEM DAS CONFIGURAÇÕES DE ATRIBUTOS (RITMO + GEIRNAERT 2018 + SVD LOCAL)")
    print("=" * 96)

    out_h5 = OUTPUT_DIR / "fase5_conjuntos_atributos.hdf5"
    catalogo_configs: List[Dict] = []

    def _salvar_cfg(grp_h5, nome_cfg: str, X_t: torch.Tensor, col_names: List[str], metodo: str, origem: str):
        ds = grp_h5.create_dataset(
            nome_cfg,
            data=X_t.numpy().astype(np.float32),
            compression=HDF5_COMPRESSION,
        )
        ds.attrs["feature_names"] = json.dumps(col_names)
        ds.attrs["metodo"] = metodo
        ds.attrs["origem"] = origem
        catalogo_configs.append({
            "metodo": metodo,
            "config": nome_cfg,
            "n_atributos": int(X_t.shape[1]),
            "origem": origem,
        })

    with h5py.File(out_h5, "w") as f_out:
        f_out.create_dataset("exam_id", data=exam_id)
        f_out.create_dataset("patient_id", data=patient_id)
        f_out.create_dataset("AF", data=af)
        f_out.create_dataset("split_code", data=split_code)
        f_out.create_dataset("is_val", data=is_val)
        f_out.create_dataset("is_test", data=is_test)
        f_out.create_dataset("is_pilot", data=is_pilot)
        f_out.create_dataset("pilot_code", data=pilot_code)

        # Entradas brutas para que a Fase 6 reajuste D_model DENTRO de cada dobra do K-Fold/GridSearch!
        g_raw = f_out.create_group("geirnaert_raw_inputs")
        g_raw.create_dataset(
            "x_rep_flat",
            data=x_rep_np.reshape(n_total, k_svd * w_beat).astype(np.float32),
            compression=HDF5_COMPRESSION,
        )
        g_raw.create_dataset(
            "hrv_rri12",
            data=hrv_rri12_c.numpy().astype(np.float32),
            compression=HDF5_COMPRESSION,
        )

        f_out.attrs["seed"] = SEED
        f_out.attrs["lead_names_svd"] = json.dumps(lead_names_svd)
        f_out.attrs["k_svd"] = k_svd
        f_out.attrs["w_beat"] = w_beat
        f_out.attrs["geirnaert_rank_r_otimo"] = r_otimo
        f_out.attrs["geirnaert_top_w"] = GEIRNAERT_TOP_W
        f_out.attrs["geirnaert_tempo_cv_proj_s"] = round(tempo_geirnaert_s, 3)
        f_out.attrs["bancos_btd_meta"] = json.dumps(metas_btd)
        f_out.attrs["compute_backend"] = device.type

        # --- Grupo 1: Atributos de Ritmo / HRV ---
        g_shared = f_out.create_group("shared")
        _salvar_cfg(g_shared, "a_rri5", rri5_c, RRI5_NAMES, "Shared (Ritmo)", "5 RRIs brutos (s)")
        _salvar_cfg(g_shared, "a_hrv_geirnaert", hrv_rri12_c, hrv_rri12_names, "Shared (Geirnaert HRV)", "Geirnaert (2018), Tabela I + Alg. 1 (Toeplitz) + RRIs")
        _salvar_cfg(g_shared, "a_rri_hist30", hist30_c, HIST30_NAMES, "Shared (Hist RRI)", "Histograma 30 bins de RRIs")

        # --- Grupo 2: Método do Artigo Geirnaert et al. (2018) ---
        g_geir = f_out.create_group("geirnaert_2018")
        _salvar_cfg(
            g_geir, "g1_c_rec", c_rec_t, c_rec_names,
            "Geirnaert (2018)", f"Subseções II-B/C & III-B/D: c_rec = S^-1 U_time^T x_r (r={r_otimo})",
        )
        _salvar_cfg(
            g_geir, "g2_c_tilde_norm", c_tilde_t, c_tilde_names,
            "Geirnaert (2018)", f"Subseção II-B: c_tilde normalizado + erro de projeção (r={r_otimo})",
        )
        _salvar_cfg(
            g_geir, "g3_sim_scores", sim_t, SIM3_NAMES,
            "Geirnaert (2018)", f"Subseção II-C: Scores de similaridade f^(new) (W={GEIRNAERT_TOP_W}, r={r_otimo})",
        )
        _salvar_cfg(
            g_geir, "g4_hrv_c_rec", torch.cat([hrv_rri12_c, c_rec_t], dim=1), hrv_rri12_names + c_rec_names,
            "Geirnaert (2018)", f"Seção III-E / V: HRV (Tabela I) + c_rec direto (r={r_otimo})",
        )
        _salvar_cfg(
            g_geir, "g5_hrv_c_tilde", torch.cat([hrv_rri12_c, c_tilde_t], dim=1), hrv_rri12_names + c_tilde_names,
            "Geirnaert (2018)", f"Seção III-E / V: HRV (Tabela I) + c_tilde normalizado (r={r_otimo})",
        )
        _salvar_cfg(
            g_geir, "g6_hrv_sim_scores", torch.cat([hrv_rri12_c, sim_t], dim=1), hrv_rri12_names + SIM3_NAMES,
            "Geirnaert (2018)", f"Tabela III / Seção IV-A: HRV (Tabela I) + Similaridade f^(new) (r={r_otimo})",
        )

        # --- Grupo 3: Método A — Blocos Locais de SVD por Exame (Comparação / Ablação) ---
        g_a = f_out.create_group("metodo_A_svd")
        _salvar_cfg(g_a, "h_svd_svals",   svd_c["h"],       svd_names["h"],       "A (SVD Local)", "Espectro singular dos 6 batimentos")
        _salvar_cfg(g_a, "i_v1_raw",      svd_c["i_raw"],   svd_names["i_raw"],   "A (SVD Local)", "Batimento representativo x_r bruto (233 am.)")
        _salvar_cfg(g_a, "i_v1_morph",    svd_c["i_morph"], svd_names["i_morph"], "A (SVD Local)", "Descritores morfológicos/espectrais de x_r")
        if "j" in svd_c:
            _salvar_cfg(g_a, "j_hankel_svd", svd_c["j"], svd_names["j"], "A (SVD Local)", "Espectro singular da matriz de Hankel")
        _salvar_cfg(g_a, "l_asvc_atrial", svd_c["l"],       svd_names["l"],       "A (SVD Local)", "Cancelamento ventricular ASVC + DF/SC atrial")
        _salvar_cfg(
            g_a, "svd_all_compact", svd_all_compact_c, svd_all_compact_names,
            "A (SVD Local)", f"Combinação ({' + '.join(blocos_svd_compact)})",
        )

        pares_k = [
            ("k_rri_h",       "h",       "RRIs + (h)"),
            ("k_rri_i_raw",   "i_raw",   "RRIs + (i_raw)"),
            ("k_rri_i_morph", "i_morph", "RRIs + (i_morph)"),
            ("k_rri_l",       "l",       "RRIs + (l)"),
        ]
        if "j" in svd_c:
            pares_k.insert(3, ("k_rri_j", "j", "RRIs + (j)"))
        for suf, key_s, orig_s in pares_k:
            X_k = torch.cat([rri5_c, svd_c[key_s]], dim=1)
            _salvar_cfg(g_a, suf, X_k, RRI5_NAMES + svd_names[key_s], "A (SVD Local)", orig_s)

        _salvar_cfg(
            g_a, "k_rri_svd_all_compact",
            torch.cat([rri5_c, svd_all_compact_c], dim=1),
            RRI5_NAMES + svd_all_compact_names,
            "A (SVD Local)", f"RRIs + {' + '.join(blocos_svd_compact)}",
        )

        # --- Métodos B e C (somente se ENABLE_BTD=True e arquivos presentes) ---
        fval150_names = [f"fval_it{i:03d}" for i in range(1, HIST_LEN + 1)]
        delta150_names = [f"delta_it{i:03d}" for i in range(1, HIST_LEN + 1)]
        for tag, g_name, met_lbl, _ in mapa_btd:
            if tag not in bancos_btd:
                continue
            grp = f_out.create_group(g_name)
            bd = bancos_btd[tag]
            _salvar_cfg(grp, "b_btd7", bd["btd7"], BTD7_NAMES, met_lbl, "BTD-7")
            _salvar_cfg(grp, "c_rri_btd7", torch.cat([rri5_c, bd["btd7"]], dim=1), RRI5_NAMES + BTD7_NAMES, met_lbl, "RRIs + BTD-7")
            _salvar_cfg(grp, "c_btd7_hist30", torch.cat([bd["btd7"], hist30_c], dim=1), BTD7_NAMES + HIST30_NAMES, met_lbl, "BTD-7 + Hist30")
            _salvar_cfg(grp, "d_fval150", bd["hist_fval"], fval150_names, met_lbl, "fval(150)")
            _salvar_cfg(grp, "e_fval_delta300", torch.cat([bd["hist_fval"], bd["hist_delta"]], dim=1), fval150_names + delta150_names, met_lbl, "fval+delta(300)")
            _salvar_cfg(grp, "f_fval_delta_rel301", torch.cat([bd["hist_fval"], bd["hist_delta"], bd["relerr"]], dim=1), fval150_names + delta150_names + ["relerr"], met_lbl, "fval+delta+relerr")
            _salvar_cfg(grp, "g_fval_hist180", torch.cat([bd["hist_fval"], hist30_c], dim=1), fval150_names + HIST30_NAMES, met_lbl, "fval+Hist30")

    df_cat = pd.DataFrame(catalogo_configs)
    df_cat.to_csv(OUTPUT_DIR / "fase5_catalogo_configuracoes.csv", index=False)
    print(df_cat.to_string(index=False))
    print(f"\nHDF5 consolidado salvo em: {out_h5} ({out_h5.stat().st_size / (1024**2):.1f} MB)")

    # =========================================================================
    # 7) ANÁLISE ESTATÍSTICA: TESTE U DE MANN-WHITNEY (α = 1e-2, PYTORCH)
    # =========================================================================
    print("\n" + "=" * 96)
    print(f"[5.3] TESTE U DE MANN-WHITNEY ({device}, α = {ALPHA_MANN_WHITNEY})")
    print("=" * 96)
    # Nota: atributos de Geirnaert avaliados estritamente no treino (ou projeção out-of-patient)
    mw_frames = [
        mann_whitney_u_matriz(rri5_c[tr_mask], y_tr, RRI5_NAMES, "Shared_RRI5"),
        mann_whitney_u_matriz(hrv7_c[tr_mask], y_tr, GEIRNAERT_HRV7_NAMES, "Geirnaert_HRV7"),
        mann_whitney_u_matriz(sim_t[tr_mask], y_tr, SIM3_NAMES, "Geirnaert_SimScores_Train"),
        mann_whitney_u_matriz(c_rec_t[tr_mask], y_tr, c_rec_names, "Geirnaert_c_rec_Train"),
        mann_whitney_u_matriz(svd_c["h"][tr_mask], y_tr, svd_names["h"], "A_SVD_h"),
        mann_whitney_u_matriz(svd_c["i_morph"][tr_mask], y_tr, svd_names["i_morph"], "A_SVD_i_morph"),
        mann_whitney_u_matriz(svd_c["l"][tr_mask], y_tr, svd_names["l"], "A_SVD_l"),
    ]
    if "j" in svd_c:
        mw_frames.append(mann_whitney_u_matriz(svd_c["j"][tr_mask], y_tr, svd_names["j"], "A_SVD_j"))
    stats = []
    conjuntos_btd = {}
    for tag, bd in bancos_btd.items():
        btd = bd["btd7"][tr_mask]
        stats.extend(estatisticas_iter(tag, btd[:, 0].numpy(), y_tr_np, metas_btd[tag]["max_iter"]))
        mw_frames.append(mann_whitney_u_matriz(btd, y_tr, BTD7_NAMES, f"{tag}_BTD7"))
        conjuntos_btd[f"{tag}_BTD7"] = (btd, BTD7_NAMES)
        conjuntos_btd[f"{tag}_RRI_BTD7"] = (torch.cat([rri5_c[tr_mask], btd], 1), RRI5_NAMES + BTD7_NAMES)
    if stats:
        pd.DataFrame(stats).to_csv(OUTPUT_DIR / "fase5_btd_iter_estatisticas.csv", index=False)

    df_mw_all = pd.concat(mw_frames, ignore_index=True)
    df_mw_all.to_csv(OUTPUT_DIR / "fase5_mann_whitney_todos.csv", index=False)

    print("\n--- Descritores de HRV + Distância de Toeplitz e Similaridade de Geirnaert (2018) ---")
    sub_geir_mw = df_mw_all[df_mw_all["grupo"].isin(["Geirnaert_HRV7", "Geirnaert_SimScores_Train"])]
    print(
        sub_geir_mw[["grupo", "atributo", "mediana_FA", "mediana_NaoFA", "z_stat", "p_valor", "H0_rejeitada_0p01", "efeito_rank_biserial"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4g}")
    )

    print("\n--- Top-15 Atributos Globais por |efeito rank-biserial| ---")
    sub_top = df_mw_all.sort_values("abs_efeito", ascending=False)
    print(
        sub_top.head(15)[["grupo", "atributo", "mediana_FA", "mediana_NaoFA", "z_stat", "p_valor", "efeito_rank_biserial"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4g}")
    )

    # =========================================================================
    # 8) IMPORTÂNCIA DE ATRIBUTOS VIA XGBOOST (10-FOLD CV NO TREINO)
    # =========================================================================
    print("\n" + "=" * 96)
    print(f"[5.4] IMPORTÂNCIA DE ATRIBUTOS — XGBOOST ({N_FOLDS_XGB_IMP}-FOLD StratifiedGroupKFold NO TREINO)")
    print("=" * 96)

    X_geir_comb_tr = torch.cat([hrv_rri12_c, sim_t, c_rec_t], dim=1)[tr_mask]
    df_imp_geir = importancia_xgboost_10fold(
        X_geir_comb_tr, y_tr, pat_tr_np,
        hrv_rri12_names + SIM3_NAMES + c_rec_names,
        "Geirnaert_HRV_Sim_cRec", n_threads=n_threads,
    )
    print("\n  >>> Geirnaert (HRV + Similaridade + c_rec) — Top-12 atributos por Gain:")
    print(df_imp_geir.head(12)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    df_imp_svd = importancia_xgboost_10fold(
        svd_all_compact_c[tr_mask], y_tr, pat_tr_np, svd_all_compact_names, "A_SVD_all_compact", n_threads=n_threads
    )
    X_rri_svd_tr = torch.cat([rri5_c, svd_all_compact_c], dim=1)[tr_mask]
    df_imp_rri_svd = importancia_xgboost_10fold(
        X_rri_svd_tr, y_tr, pat_tr_np, RRI5_NAMES + svd_all_compact_names, "A_RRI_SVD_compact", n_threads=n_threads
    )
    print("\n  >>> A_RRI_SVD_compact — Top-12 atributos por Gain:")
    print(df_imp_rri_svd.head(12)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    imp_frames = [df_imp_geir, df_imp_svd, df_imp_rri_svd]
    for nome, (x, colunas) in conjuntos_btd.items():
        imp_frames.append(importancia_xgboost_10fold(x, y_tr, pat_tr_np, colunas, nome, n_threads))
    df_imp_all = pd.concat(imp_frames, ignore_index=True)
    df_imp_all.to_csv(OUTPUT_DIR / "fase5_xgboost_importancia_10fold.csv", index=False)

    # =========================================================================
    # 9) MATRIZES DE CORRELAÇÃO DE PEARSON (PYTORCH)
    # =========================================================================
    corr_dir = OUTPUT_DIR / "correlacoes_pearson"
    corr_dir.mkdir(parents=True, exist_ok=True)

    correlacao_pearson(
        torch.cat([hrv_rri12_c, sim_t], dim=1)[tr_mask], hrv_rri12_names + SIM3_NAMES
    ).to_csv(corr_dir / "pearson_Geirnaert_HRV_Sim.csv")

    for nome, (x, colunas) in conjuntos_btd.items():
        correlacao_pearson(x, colunas).to_csv(corr_dir / f"pearson_{nome}.csv")
    for k_s in blocos_svd_compact:
        correlacao_pearson(svd_c[k_s][tr_mask], svd_names[k_s]).to_csv(corr_dir / f"pearson_A_SVD_{k_s}.csv")

    top15_svd_names = df_imp_svd.head(min(15, len(df_imp_svd)))["atributo"].tolist()
    top15_svd_idx = [svd_all_compact_names.index(n) for n in top15_svd_names]
    correlacao_pearson(svd_all_compact_c[tr_mask][:, top15_svd_idx], top15_svd_names).to_csv(
        corr_dir / "pearson_A_SVD_top15.csv"
    )

    tempo_s = time.perf_counter() - t0
    ram_mb = medir_ram_pico_mb()

    resumo = {
        "n_exames_total": int(n_total),
        "n_treino": int(tr_mask_np.sum()),
        "n_teste": int(te_mask_np.sum()),
        "lead_names_svd": lead_names_svd,
        "k_svd": k_svd,
        "geirnaert_subspace": {
            "modo": modo_subespaco,
            "rank_r_otimo": r_otimo,
            "r_search_interval": [GEIRNAERT_R_MIN, GEIRNAERT_R_MAX],
            "cv_folds_rank": GEIRNAERT_CV_FOLDS,
            "top_w_similarity": GEIRNAERT_TOP_W,
            "tempo_cv_e_projecao_s": round(tempo_geirnaert_s, 3),
            "rank_cv_csv": str(rank_csv_path),
        },
        "n_configuracoes_salvas": len(catalogo_configs),
        "bancos_btd_carregados": tags_btd_ativas,
        "tempo_total_s": round(tempo_s, 2),
        "pico_ram_mb": round(ram_mb, 1),
        "arquivo_hdf5": str(out_h5),
        "backend": device.type,
        "vram_pico_torch_mb": medir_vram_pico_mb(device),
    }
    resumo_path = OUTPUT_DIR / "fase5_resumo.json"
    with open(resumo_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print(f"FASE 5 CONCLUÍDA em {tempo_s:.2f} s | Pico RAM: {ram_mb:.1f} MB | Saídas em: {OUTPUT_DIR}")
    print("=" * 96)


if __name__ == "__main__":
    main()
