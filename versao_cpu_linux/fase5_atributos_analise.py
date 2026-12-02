# -*- coding: utf-8 -*-
"""
FASE 5 (Versão Linux 100% CPU) — Montagem das Configurações de Atributos (a a l)
e Análise Estatística em CPU Multi-Core

Pesquisa: Detecção de Fibrilação Atrial a Partir de ECG Usando a Decomposição
          Tensorial BTD com Batimentos Representativos

Adaptação Linux / CPU:
- Teste U de Mann-Whitney (com correção exata de empates), correlação de Pearson
  e estatísticas de iterações executados em precisão dupla (float64) em CPU.
- Importância de atributos via XGBoost nativo em CPU (device='cpu', tree_method='hist',
  n_jobs=CPU_THREADS) com StratifiedGroupKFold por paciente.
- Tolerância flexível aos bancos da Fase 4 (EXIGIR_TODOS_BANCOS_BTD = False por padrão):
  se os HDF5 da Fase 4 já existirem, monta todas as 35 configurações; caso contrário,
  emite aviso claro e processa integralmente Shared + Método A (SVD) sem travar.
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

from config_cpu import configurar_cpu, medir_ram_pico_mb, obter_diretorios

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

# Se True, interrompe caso algum arquivo HDF5 da Fase 4 (BTD) não exista.
# Se False (padrão amigável), processa todos os bancos BTD encontrados e segue normalmente
# com Shared + Método A caso a Fase 4 ainda não tenha sido gerada.
EXIGIR_TODOS_BANCOS_BTD = False

# Parâmetros estatísticos (Braz, Seção 6.1)
ALPHA_MANN_WHITNEY = 1e-2
N_FOLDS_XGB_IMP = 10
HIST_LEN = 150
SEED = 42

# Hiperparâmetros XGBoost CPU para importância de atributos
XGB_N_ESTIMATORS = 150
XGB_MAX_DEPTH = 6
XGB_LR = 0.1

# Ordem oficial dos 7 indicadores escalares BTD (Silvan Seção 3.4 / Braz Seção 5.3)
BTD7_NAMES = ["iter", "relfval", "fval", "relstep", "delta", "rho", "relerr"]
RRI5_NAMES = [f"rri_{i}" for i in range(1, 6)]
HIST30_NAMES = [f"rri_hist_bin{i:02d}" for i in range(1, 31)]

HDF5_COMPRESSION = "lzf"


# =============================================================================
# FUNÇÕES ESTATÍSTICAS EM CPU (PRECISÃO DUPLA FLOAT64)
# =============================================================================

@torch.no_grad()
def limpar_tensor_cpu(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Substitui eventuais NaN/Inf por 0 em CPU e retorna contagem de não-finitos."""
    bad = int((~torch.isfinite(x)).sum().item())
    if bad > 0:
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, bad


@torch.no_grad()
def mann_whitney_u_matriz_cpu(
    X: torch.Tensor, y: torch.Tensor, feature_names: List[str], grupo: str
) -> pd.DataFrame:
    """
    Executa o Teste U de Mann-Whitney bicaudal com correção exata de empates
    e tamanho de efeito rank-biserial em float64 na CPU para cada coluna de X.
    """
    N, D = X.shape
    y_b = y.to(torch.int64)
    n1 = int((y_b == 1).sum().item())
    n0 = N - n1
    pos_1based = torch.arange(1, N + 1, dtype=torch.float64)
    ones_N = torch.ones(N, dtype=torch.float64)
    mu_U = (n1 * n0) / 2.0
    m_fa = y_b == 1
    m_nf = y_b == 0

    rows = []
    for j in range(D):
        col = X[:, j].to(torch.float64)
        x_s, order = torch.sort(col)
        y_s = y_b[order]

        is_new = torch.ones(N, dtype=torch.bool)
        is_new[1:] = x_s[1:] != x_s[:-1]
        gid = is_new.to(torch.int64).cumsum(dim=0) - 1
        ng = int(gid[-1].item()) + 1

        g_sum = torch.zeros(ng, dtype=torch.float64).scatter_add_(0, gid, pos_1based)
        g_cnt = torch.zeros(ng, dtype=torch.float64).scatter_add_(0, gid, ones_N)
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
def correlacao_pearson_cpu(X: torch.Tensor, feature_names: List[str]) -> pd.DataFrame:
    """Calcula matriz de correlação de Pearson exata em float64 na CPU."""
    Xf = X.to(torch.float64)
    mu = Xf.mean(dim=0, keepdim=True)
    Xc = Xf - mu
    norms = torch.sqrt((Xc * Xc).sum(dim=0, keepdim=True))
    zero_var = norms <= 1e-30
    Xn = torch.where(zero_var, torch.zeros_like(Xc), Xc / norms.clamp(min=1e-30))
    corr = (Xn.T @ Xn).clamp(-1.0, 1.0)
    diag_idx = torch.arange(X.shape[1])
    corr[diag_idx, diag_idx] = torch.where(
        zero_var.squeeze(0),
        torch.zeros(X.shape[1], dtype=torch.float64),
        torch.ones(X.shape[1], dtype=torch.float64),
    )
    return pd.DataFrame(corr.numpy(), index=feature_names, columns=feature_names)


@torch.no_grad()
def estatisticas_iteracoes_por_classe_cpu(
    iter_vec: torch.Tensor, y: torch.Tensor, max_iter_teto: int, nome_banco: str
) -> List[Dict]:
    """Estatísticas descritivas detalhadas do número de iterações por classe em CPU."""
    qs = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], dtype=torch.float64)
    rows = []
    for classe_lbl, mask in [("FA", y == 1), ("Nao-FA", y == 0), ("Global", torch.ones_like(y, dtype=torch.bool))]:
        v = iter_vec[mask].to(torch.float64)
        if v.numel() == 0:
            continue
        qv = torch.quantile(v, qs).tolist()
        pct_teto = 100.0 * float((v >= max_iter_teto).float().mean().item())
        rows.append({
            "banco_btd": nome_banco,
            "classe": classe_lbl,
            "n": int(v.numel()),
            "media": round(float(v.mean().item()), 2),
            "dp": round(float(v.std(unbiased=v.numel() > 1).item()), 2),
            "min": int(v.min().item()),
            "p05": round(qv[0], 1),
            "q25": round(qv[1], 1),
            "mediana": round(qv[2], 1),
            "q75": round(qv[3], 1),
            "iqr": round(qv[3] - qv[1], 1),
            "p95": round(qv[4], 1),
            "max": int(v.max().item()),
            "pct_no_teto": round(pct_teto, 2),
        })
    return rows


def importancia_xgboost_10fold_cpu(
    X_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    patient_ids_np: np.ndarray,
    feature_names: List[str],
    nome_conjunto: str,
    n_threads: int,
    n_splits: int = N_FOLDS_XGB_IMP,
) -> pd.DataFrame:
    """
    Calcula importância média ± desvio padrão dos atributos via XGBoost em CPU multi-core
    (device='cpu', tree_method='hist', n_jobs=n_threads) com validação cruzada estratificada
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
            device="cpu",
            tree_method="hist",
            n_jobs=n_threads,
            importance_type="gain",
            eval_metric="logloss",
            random_state=SEED + fold_i,
            verbosity=0,
        )
        clf.fit(X_np[tr_idx], y_tr)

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
# CARREGAMENTO DE BANCOS BTD E MONTAGEM DAS CONFIGURAÇÕES (a) A (l)
# =============================================================================

def carregar_banco_btd_cpu(
    h5_path: Path, exam_id_ref: np.ndarray
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """Lê um arquivo HDF5 de saída da BTD (4b/4c), valida alinhamento por exam_id e limpa NaN/Inf."""
    with h5py.File(h5_path, "r") as f:
        eids = f["exam_id"][:]
        if not np.array_equal(eids, exam_id_ref):
            raise RuntimeError(f"Desalinhamento de exam_id em {h5_path.name}!")
        n_done = int(np.sum(f["done"][:]))
        if n_done != len(exam_id_ref):
            raise RuntimeError(f"Arquivo incompleto {h5_path.name}: {n_done}/{len(exam_id_ref)} concluídos.")

        btd7_np = np.stack([np.asarray(f[k][:], dtype=np.float32) for k in BTD7_NAMES], axis=1)
        hist_fval_np = np.asarray(f["hist_fval"][:], dtype=np.float32)
        hist_delta_np = np.asarray(f["hist_delta"][:], dtype=np.float32)
        relerr_np = np.asarray(f["relerr"][:], dtype=np.float32)[:, None]

        meta = {
            "metodo": str(f.attrs.get("metodo", "?")),
            "modo": str(f.attrs.get("modo", "?")),
            "R": int(f.attrs.get("R", -1)),
            "Lr": int(f.attrs.get("Lr", -1)),
            "max_iter": int(f.attrs.get("max_iter", 1000)),
            "cid": str(f.attrs.get("cid", f.attrs.get("modo", ""))),
            "tempo_total_amort_s": float(np.sum(f["seg_amortized_s"][:])),
        }

    btd7_c, bad1 = limpar_tensor_cpu(torch.from_numpy(btd7_np))
    hf_c, bad2 = limpar_tensor_cpu(torch.from_numpy(hist_fval_np))
    hd_c, bad3 = limpar_tensor_cpu(torch.from_numpy(hist_delta_np))
    re_c, bad4 = limpar_tensor_cpu(torch.from_numpy(relerr_np))
    meta["n_nan_inf_corrigidos"] = bad1 + bad2 + bad3 + bad4

    return {"btd7": btd7_c, "hist_fval": hf_c, "hist_delta": hd_c, "relerr": re_c}, meta


# =============================================================================
# EXECUÇÃO PRINCIPAL DA FASE 5
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _, n_threads = configurar_cpu(seed=SEED, extra_info=f"XGBoost: {xgb.__version__}")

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
        is_pilot = f2["is_pilot"][:]
        pilot_code = f2["pilot_code"][:]

        if not np.array_equal(exam_id, f3["exam_id"][:]):
            raise RuntimeError("Desalinhamento de exam_id entre Fase 2 e Fase 3!")

        rri5_np = np.asarray(f2["rri_5_sec"][:], dtype=np.float32)
        hist30_np = np.asarray(f2["rri_hist_30"][:], dtype=np.float32)

        feat_h_np = np.asarray(f3["feat_h"][:], dtype=np.float32)
        feat_iraw_np = np.asarray(f3["feat_i_raw"][:], dtype=np.float32)
        feat_imorph_np = np.asarray(f3["feat_i_morph"][:], dtype=np.float32)
        feat_j_np = np.asarray(f3["feat_j"][:], dtype=np.float32)
        feat_l_np = np.asarray(f3["feat_l"][:], dtype=np.float32)
        svd_names = json.loads(f3.attrs["feature_names_json"])
        lead_names_svd = json.loads(f3.attrs.get("lead_names_svd", '["DII"]'))

    n_total = len(exam_id)
    tr_mask_np = is_test == 0
    print(
        f"Base consolidada: {n_total:,} exames (Treino={int(tr_mask_np.sum()):,} | "
        f"Teste={int((~tr_mask_np).sum()):,} | FA={int(af.sum()):,} [{100*af.mean():.2f}%]) "
        f"| Derivações SVD={lead_names_svd}"
    )

    y_all = torch.from_numpy(af.astype(np.int64))
    tr_mask = torch.from_numpy(tr_mask_np)
    y_tr = y_all[tr_mask]
    pat_tr_np = patient_id[tr_mask_np]

    rri5_c, _ = limpar_tensor_cpu(torch.from_numpy(rri5_np))
    hist30_c, _ = limpar_tensor_cpu(torch.from_numpy(hist30_np))

    svd_c = {}
    for k_s, arr_s in [
        ("h", feat_h_np), ("i_raw", feat_iraw_np), ("i_morph", feat_imorph_np),
        ("j", feat_j_np), ("l", feat_l_np),
    ]:
        svd_c[k_s], _ = limpar_tensor_cpu(torch.from_numpy(arr_s))

    svd_all_compact_c = torch.cat([svd_c["h"], svd_c["i_morph"], svd_c["j"], svd_c["l"]], dim=1)
    svd_all_compact_names = svd_names["h"] + svd_names["i_morph"] + svd_names["j"] + svd_names["l"]

    # 2) Carrega os bancos BTD disponíveis (Método B Rápido, Método C Fiel, Método C Rápido)
    bancos_btd: Dict[str, Dict[str, torch.Tensor]] = {}
    metas_btd: Dict[str, Dict] = {}
    mapa_btd = [
        ("B_rapido", "metodo_B_rapido", "B (Hankel-BTD Rápido)",      FASE4C_B_RAP_H5),
        ("C_fiel",   "metodo_C_fiel",   "C (SVD-Hankel-BTD Fiel)",    FASE4B_C_FIEL_H5),
        ("C_rapido", "metodo_C_rapido", "C (SVD-Hankel-BTD Rápido)",  FASE4C_C_RAP_H5),
    ]
    for tag, _, _, path_h5 in mapa_btd:
        if not path_h5.exists():
            if EXIGIR_TODOS_BANCOS_BTD:
                raise FileNotFoundError(f"Arquivo BTD obrigatório não encontrado: {path_h5}")
            print(f"  [AVISO] Banco BTD '{tag}' não encontrado ({path_h5}); seguindo sem ele.")
            continue
        bancos_btd[tag], metas_btd[tag] = carregar_banco_btd_cpu(path_h5, exam_id)
        print(
            f"  [BTD OK] {tag:8s} | R={metas_btd[tag]['R']}, Lr={metas_btd[tag]['Lr']} "
            f"| max_iter={metas_btd[tag]['max_iter']} | NaN/Inf corrigidos={metas_btd[tag]['n_nan_inf_corrigidos']}"
        )

    tags_btd_ativas = list(bancos_btd.keys())

    # =========================================================================
    # 3) MONTAGEM E GRAVAÇÃO DO HDF5 CONSOLIDADO (CONFIGURAÇÕES a A l)
    # =========================================================================
    print("\n" + "=" * 96)
    print("[5.1] MONTAGEM DAS CONFIGURAÇÕES DE ATRIBUTOS (a a l) EM HDF5 CONSOLIDADO (100% CPU)")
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

    fval150_names = [f"fval_it{i:03d}" for i in range(1, HIST_LEN + 1)]
    delta150_names = [f"delta_it{i:03d}" for i in range(1, HIST_LEN + 1)]

    with h5py.File(out_h5, "w") as f_out:
        f_out.create_dataset("exam_id", data=exam_id)
        f_out.create_dataset("patient_id", data=patient_id)
        f_out.create_dataset("AF", data=af)
        f_out.create_dataset("is_test", data=is_test)
        f_out.create_dataset("is_pilot", data=is_pilot)
        f_out.create_dataset("pilot_code", data=pilot_code)
        f_out.attrs["seed"] = SEED
        f_out.attrs["lead_names_svd"] = json.dumps(lead_names_svd)
        f_out.attrs["bancos_btd_meta"] = json.dumps(metas_btd)
        f_out.attrs["compute_backend"] = "CPU_LINUX"

        # --- Compartilhadas (Ritmo) ---
        g_shared = f_out.create_group("shared")
        _salvar_cfg(g_shared, "a_rri5", rri5_c, RRI5_NAMES, "Shared (A/B/C)", "Silvan (2026), Seção 3.5")
        _salvar_cfg(g_shared, "a_rri_hist30", hist30_c, HIST30_NAMES, "Shared (Braz)", "Braz (2025), Seção 5.2 / Tabela 7")

        # --- Método A (SVD): configurações h, i_raw, i_morph, j, l, svd_all + combinações k com RRIs ---
        g_a = f_out.create_group("metodo_A_svd")
        _salvar_cfg(g_a, "h_svd_svals",      svd_c["h"],        svd_names["h"],        "A (SVD)", "Proposta (Silvan 3.3 / Geirnaert)")
        _salvar_cfg(g_a, "i_v1_raw",         svd_c["i_raw"],    svd_names["i_raw"],    "A (SVD)", "Proposta (Silvan 3.3, v1_tilde)")
        _salvar_cfg(g_a, "i_v1_morph",       svd_c["i_morph"],  svd_names["i_morph"],  "A (SVD)", "Proposta (descritores de v1_tilde)")
        _salvar_cfg(g_a, "j_hankel_svd",     svd_c["j"],        svd_names["j"],        "A (SVD)", "Proposta (contraparte matricial BTD)")
        _salvar_cfg(g_a, "l_asvc_atrial",    svd_c["l"],        svd_names["l"],        "A (SVD)", "Proposta (Oliveira Seções 3.5 e 5.2)")
        _salvar_cfg(g_a, "svd_all_compact",  svd_all_compact_c, svd_all_compact_names, "A (SVD)", "Proposta (h + i_morph + j + l)")

        for suf, key_s, orig_s in [
            ("k_rri_h",          "h",       "RRIs + (h)"),
            ("k_rri_i_raw",      "i_raw",   "RRIs + (i_raw)"),
            ("k_rri_i_morph",    "i_morph", "RRIs + (i_morph)"),
            ("k_rri_j",          "j",       "RRIs + (j)"),
            ("k_rri_l",          "l",       "RRIs + (l)"),
        ]:
            X_k = torch.cat([rri5_c, svd_c[key_s]], dim=1)
            _salvar_cfg(g_a, suf, X_k, RRI5_NAMES + svd_names[key_s], "A (SVD)", f"Proposta ({orig_s})")

        _salvar_cfg(
            g_a, "k_rri_svd_all_compact",
            torch.cat([rri5_c, svd_all_compact_c], dim=1),
            RRI5_NAMES + svd_all_compact_names,
            "A (SVD)", "Proposta (RRIs + h + i_morph + j + l)",
        )

        # --- Métodos B e C (se disponíveis) ---
        for tag, g_name, met_lbl, _ in mapa_btd:
            if tag not in bancos_btd:
                continue
            grp = f_out.create_group(g_name)
            bd = bancos_btd[tag]
            _salvar_cfg(grp, "b_btd7",              bd["btd7"], BTD7_NAMES, met_lbl, "Silvan (2026) / Braz (2025)")
            _salvar_cfg(grp, "c_rri_btd7",          torch.cat([rri5_c, bd["btd7"]], dim=1), RRI5_NAMES + BTD7_NAMES, met_lbl, "Silvan (2026), Seção 3.5")
            _salvar_cfg(grp, "c_btd7_hist30",       torch.cat([bd["btd7"], hist30_c], dim=1), BTD7_NAMES + HIST30_NAMES, met_lbl, "Braz (2025), Tabela 8")
            _salvar_cfg(grp, "d_fval150",           bd["hist_fval"], fval150_names, met_lbl, "Braz (2025), Seção 5.3")
            _salvar_cfg(grp, "e_fval_delta300",     torch.cat([bd["hist_fval"], bd["hist_delta"]], dim=1), fval150_names + delta150_names, met_lbl, "Braz (2025), Seção 5.3")
            _salvar_cfg(grp, "f_fval_delta_rel301", torch.cat([bd["hist_fval"], bd["hist_delta"], bd["relerr"]], dim=1), fval150_names + delta150_names + ["relerr"], met_lbl, "Braz (2025), Seção 5.3")
            _salvar_cfg(grp, "g_fval_hist180",      torch.cat([bd["hist_fval"], hist30_c], dim=1), fval150_names + HIST30_NAMES, met_lbl, "Braz (2025), Seção 5.3")

    df_cat = pd.DataFrame(catalogo_configs)
    df_cat.to_csv(OUTPUT_DIR / "fase5_catalogo_configuracoes.csv", index=False)
    print(df_cat.to_string(index=False))
    print(f"\nHDF5 consolidado salvo em: {out_h5} ({out_h5.stat().st_size / (1024**2):.1f} MB)")

    # =========================================================================
    # 4) ANÁLISE ESTATÍSTICA 1: ESTATÍSTICAS DE ITERAÇÕES POR CLASSE (CPU)
    # =========================================================================
    if tags_btd_ativas:
        print("\n" + "=" * 96)
        print("[5.2] ESTATÍSTICAS DO NÚMERO DE ITERAÇÕES POR CLASSE (100% CPU)")
        print("=" * 96)
        iter_rows = []
        for tag in tags_btd_ativas:
            iter_rows.extend(
                estatisticas_iteracoes_por_classe_cpu(
                    bancos_btd[tag]["btd7"][:, 0], y_all, metas_btd[tag]["max_iter"], tag
                )
            )
        df_iter = pd.DataFrame(iter_rows)
        print(df_iter.to_string(index=False))
        df_iter.to_csv(OUTPUT_DIR / "fase5_iteracoes_por_classe.csv", index=False)

    # =========================================================================
    # 5) ANÁLISE ESTATÍSTICA 2: TESTE U DE MANN-WHITNEY (α = 1e-2, 100% CPU)
    # =========================================================================
    print("\n" + "=" * 96)
    print(f"[5.3] TESTE U DE MANN-WHITNEY (100% CPU, α = {ALPHA_MANN_WHITNEY} — Braz, Seção 6.1)")
    print("=" * 96)
    mw_frames = [mann_whitney_u_matriz_cpu(rri5_c, y_all, RRI5_NAMES, "Shared_RRI5")]
    for tag in tags_btd_ativas:
        mw_frames.append(mann_whitney_u_matriz_cpu(bancos_btd[tag]["btd7"], y_all, BTD7_NAMES, f"{tag}_BTD7"))
    mw_frames.extend([
        mann_whitney_u_matriz_cpu(svd_c["h"],       y_all, svd_names["h"],       "A_SVD_h"),
        mann_whitney_u_matriz_cpu(svd_c["i_morph"], y_all, svd_names["i_morph"], "A_SVD_i_morph"),
        mann_whitney_u_matriz_cpu(svd_c["j"],       y_all, svd_names["j"],       "A_SVD_j"),
        mann_whitney_u_matriz_cpu(svd_c["l"],       y_all, svd_names["l"],       "A_SVD_l"),
    ])
    df_mw_all = pd.concat(mw_frames, ignore_index=True)
    df_mw_all.to_csv(OUTPUT_DIR / "fase5_mann_whitney_todos.csv", index=False)

    print("\n--- Indicadores BTD-7 (se presentes) e RRIs ---")
    sub_btd_rri = df_mw_all[~df_mw_all["grupo"].str.startswith("A_SVD_")]
    print(
        sub_btd_rri[["grupo", "atributo", "mediana_FA", "mediana_NaoFA", "z_stat", "p_valor", "H0_rejeitada_0p01", "efeito_rank_biserial"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4g}")
    )

    print("\n--- Top-15 Atributos do Método A (SVD) por |efeito rank-biserial| ---")
    sub_svd = df_mw_all[df_mw_all["grupo"].str.startswith("A_SVD_")].sort_values("abs_efeito", ascending=False)
    n_svd_tot = len(sub_svd)
    n_svd_rej = int((sub_svd["H0_rejeitada_0p01"] == "Rejeitada").sum())
    print(f"Resumo Método A (SVD): {n_svd_rej}/{n_svd_tot} atributos rejeitaram H0 (p < {ALPHA_MANN_WHITNEY}).")
    print(
        sub_svd.head(15)[["grupo", "atributo", "mediana_FA", "mediana_NaoFA", "z_stat", "p_valor", "H0_rejeitada_0p01", "efeito_rank_biserial"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4g}")
    )

    # =========================================================================
    # 6) ANÁLISE ESTATÍSTICA 3: IMPORTÂNCIA VIA XGBOOST CPU (10-FOLD CV TREINO)
    # =========================================================================
    print("\n" + "=" * 96)
    print(f"[5.4] IMPORTÂNCIA DE ATRIBUTOS — XGBOOST CPU ({N_FOLDS_XGB_IMP}-FOLD StratifiedGroupKFold NO TREINO)")
    print("=" * 96)

    imp_frames = []
    for tag in tags_btd_ativas:
        df_i = importancia_xgboost_10fold_cpu(
            bancos_btd[tag]["btd7"][tr_mask], y_tr, pat_tr_np, BTD7_NAMES, f"{tag}_BTD7", n_threads=n_threads
        )
        imp_frames.append(df_i)
        print(f"\n  >>> {tag}_BTD7 (Gain normalizado — média ± dp):")
        print(df_i[["rank_gain", "atributo", "gain_media", "gain_dp", "weight_media"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    for tag in tags_btd_ativas:
        X_12 = torch.cat([rri5_c, bancos_btd[tag]["btd7"]], dim=1)[tr_mask]
        df_i = importancia_xgboost_10fold_cpu(
            X_12, y_tr, pat_tr_np, RRI5_NAMES + BTD7_NAMES, f"{tag}_RRI_BTD12", n_threads=n_threads
        )
        imp_frames.append(df_i)
        print(f"\n  >>> {tag}_RRI_BTD12 (Top-8 por Gain):")
        print(df_i.head(8)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    df_imp_svd = importancia_xgboost_10fold_cpu(
        svd_all_compact_c[tr_mask], y_tr, pat_tr_np, svd_all_compact_names, "A_SVD_all_compact", n_threads=n_threads
    )
    imp_frames.append(df_imp_svd)
    print("\n  >>> A_SVD_all_compact (Top-15 atributos por Gain):")
    print(df_imp_svd.head(15)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    X_rri_svd_tr = torch.cat([rri5_c, svd_all_compact_c], dim=1)[tr_mask]
    df_imp_rri_svd = importancia_xgboost_10fold_cpu(
        X_rri_svd_tr, y_tr, pat_tr_np, RRI5_NAMES + svd_all_compact_names, "A_RRI_SVD_compact", n_threads=n_threads
    )
    imp_frames.append(df_imp_rri_svd)
    print("\n  >>> A_RRI_SVD_compact (Top-15 atributos por Gain):")
    print(df_imp_rri_svd.head(15)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    df_imp_all = pd.concat(imp_frames, ignore_index=True)
    df_imp_all.to_csv(OUTPUT_DIR / "fase5_xgboost_importancia_10fold.csv", index=False)

    # =========================================================================
    # 7) ANÁLISE ESTATÍSTICA 4: MATRIZES DE CORRELAÇÃO DE PEARSON (100% CPU)
    # =========================================================================
    print("\n" + "=" * 96)
    print("[5.5] MATRIZES DE CORRELAÇÃO DE PEARSON (100% CPU — Braz, Figura 9)")
    print("=" * 96)
    corr_dir = OUTPUT_DIR / "correlacoes_pearson"
    corr_dir.mkdir(parents=True, exist_ok=True)

    for tag in tags_btd_ativas:
        df_c7 = correlacao_pearson_cpu(bancos_btd[tag]["btd7"], BTD7_NAMES)
        df_c7.to_csv(corr_dir / f"pearson_{tag}_BTD7.csv")
        df_c12 = correlacao_pearson_cpu(torch.cat([rri5_c, bancos_btd[tag]["btd7"]], dim=1), RRI5_NAMES + BTD7_NAMES)
        df_c12.to_csv(corr_dir / f"pearson_{tag}_RRI_BTD12.csv")
        print(f"\n  >>> Correlação de Pearson — {tag}_BTD7:")
        print(df_c7.to_string(float_format=lambda v: f"{v:+.3f}"))

    for k_s in ["h", "i_morph", "j", "l"]:
        df_cs = correlacao_pearson_cpu(svd_c[k_s], svd_names[k_s])
        df_cs.to_csv(corr_dir / f"pearson_A_SVD_{k_s}.csv")

    top15_svd_names = df_imp_svd.head(min(15, len(df_imp_svd)))["atributo"].tolist()
    top15_svd_idx = [svd_all_compact_names.index(n) for n in top15_svd_names]
    df_c_top15 = correlacao_pearson_cpu(svd_all_compact_c[:, top15_svd_idx], top15_svd_names)
    df_c_top15.to_csv(corr_dir / "pearson_A_SVD_top15.csv")

    if tags_btd_ativas:
        print("\n  >>> Pares com |r| >= 0,70 nos indicadores BTD-7:")
        for tag in tags_btd_ativas:
            df_c7 = pd.read_csv(corr_dir / f"pearson_{tag}_BTD7.csv", index_col=0)
            pares = []
            for i in range(len(BTD7_NAMES)):
                for j in range(i + 1, len(BTD7_NAMES)):
                    val = float(df_c7.iloc[i, j])
                    if abs(val) >= 0.70:
                        pares.append(f"{BTD7_NAMES[i]}×{BTD7_NAMES[j]} ({val:+.3f})")
            print(f"    {tag:8s}: {', '.join(pares) if pares else 'Nenhum par com |r| >= 0,70'}")

    tempo_s = time.perf_counter() - t0
    ram_mb = medir_ram_pico_mb()

    resumo = {
        "n_exames_total": int(n_total),
        "n_treino": int(tr_mask_np.sum()),
        "n_teste": int((~tr_mask_np).sum()),
        "lead_names_svd": lead_names_svd,
        "n_configuracoes_salvas": len(catalogo_configs),
        "bancos_btd_carregados": tags_btd_ativas,
        "tempo_total_s": round(tempo_s, 2),
        "pico_ram_mb": round(ram_mb, 1),
        "arquivo_hdf5": str(out_h5),
        "bancos_btd": metas_btd,
        "backend": "CPU_LINUX",
    }
    resumo_path = OUTPUT_DIR / "fase5_resumo.json"
    with open(resumo_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print(f"FASE 5 CONCLUÍDA em {tempo_s:.2f} s | Pico RAM: {ram_mb:.1f} MB | Saídas em: {OUTPUT_DIR}")
    print("=" * 96)


if __name__ == "__main__":
    main()
