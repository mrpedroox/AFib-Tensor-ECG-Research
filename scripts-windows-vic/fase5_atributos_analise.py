# -*- coding: utf-8 -*-
"""
FASE 5 — Montagem das Configurações de Atributos (a a l) e Análise Estatística 100% GPU

Pesquisa: Detecção de Fibrilação Atrial a Partir de ECG Usando a Decomposição
          Tensorial BTD com Batimentos Representativos

Rastreabilidade metodológica:
- Configurações tabulares (a) RRIs, (b) BTD-7, (c) RRIs+BTD:
    * TCC Francisco Silvan (2026), Seção 3.5.
- Configurações vetoriais 150 pontos (d) fval, (e) fval+delta, (f) fval+delta+relerr,
  (g) fval+histograma 30 bins, além de (a_hist) e (c_hist); Teste U de Mann-Whitney
  (α=1e-2), importância via XGBoost 10-fold CV, matriz de correlação de Pearson e
  estatísticas do número de iterações por classe:
    * TCC Lucas Braz (2025), Seções 5.2, 5.3, 6.1 e 6.2.
- Configurações do Método A (SVD): (h), (i_raw), (i_morph), (j), (l), (svd_all) e
  combinações (k) com RRIs:
    * Propostas próprias fundamentadas em Silvan (Seção 3.3), Geirnaert et al. (2018)
      e Oliveira (2020, Seções 3.5, 4.6 e 5.2).
- Adaptações CODE-15%: StratifiedGroupKFold por patient_id (zero vazamento),
  scale_pos_weight para desbalanceamento ~9,3:1 e execução 100% na GPU.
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

# =============================================================================
# PARÂMETROS GERAIS DA FASE 5 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR = Path(r"D:\Faculdade\bolsa\base de dados")
FASE2_H5 = BASE_DIR / "pipeline_resultados" / "fase2" / "fase2_janelas_preprocessadas.hdf5"
FASE3_H5 = BASE_DIR / "pipeline_resultados" / "fase3" / "fase3_svd_resultados.hdf5"
FASE4B_C_FIEL_H5 = BASE_DIR / "pipeline_resultados" / "fase4b_btd_fiel" / "fase4b_btd_fiel_metodo_C.hdf5"
FASE4C_B_RAP_H5 = BASE_DIR / "pipeline_resultados" / "fase4c_btd_rapido" / "fase4c_btd_rapido_metodo_B.hdf5"
FASE4C_C_RAP_H5 = BASE_DIR / "pipeline_resultados" / "fase4c_btd_rapido" / "fase4c_btd_rapido_metodo_C.hdf5"
OUTPUT_DIR = BASE_DIR / "pipeline_resultados" / "fase5_atributos_estatistica"

# Parâmetros estatísticos (Braz, Seção 6.1)
ALPHA_MANN_WHITNEY = 1e-2
N_FOLDS_XGB_IMP = 10
HIST_LEN = 150
SEED = 42

# Hiperparâmetros XGBoost CUDA para importância de atributos (padrão + desbalanceamento)
XGB_N_ESTIMATORS = 150
XGB_MAX_DEPTH = 6
XGB_LR = 0.1

# Ordem oficial dos 7 indicadores escalares BTD (Silvan Seção 3.4 / Braz Seção 5.3)
BTD7_NAMES = ["iter", "relfval", "fval", "relstep", "delta", "rho", "relerr"]
RRI5_NAMES = [f"rri_{i}" for i in range(1, 6)]
HIST30_NAMES = [f"rri_hist_bin{i:02d}" for i in range(1, 31)]

HDF5_COMPRESSION = "lzf"


# =============================================================================
# CONFIGURAÇÃO GPU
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


# =============================================================================
# FUNÇÕES ESTATÍSTICAS 100% GPU
# =============================================================================

@torch.no_grad()
def limpar_tensor_gpu(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Substitui eventuais NaN/Inf por 0 na GPU e retorna contagem de não-finitos."""
    bad = int((~torch.isfinite(x)).sum().item())
    if bad > 0:
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, bad


@torch.no_grad()
def mann_whitney_u_matriz_gpu(
    X: torch.Tensor, y: torch.Tensor, feature_names: List[str], grupo: str
) -> pd.DataFrame:
    """
    Executa o Teste U de Mann-Whitney bicaudal com correção exata de empates
    e tamanho de efeito rank-biserial 100% na GPU para cada coluna de X.
    """
    N, D = X.shape
    y_b = y.to(torch.int64)
    n1 = int((y_b == 1).sum().item())
    n0 = N - n1
    pos_1based = torch.arange(1, N + 1, dtype=torch.float64, device=X.device)
    ones_N = torch.ones(N, dtype=torch.float64, device=X.device)
    mu_U = (n1 * n0) / 2.0
    m_fa = y_b == 1
    m_nf = y_b == 0

    rows = []
    for j in range(D):
        col = X[:, j].to(torch.float64)
        x_s, order = torch.sort(col)
        y_s = y_b[order]

        is_new = torch.ones(N, dtype=torch.bool, device=X.device)
        is_new[1:] = x_s[1:] != x_s[:-1]
        gid = is_new.to(torch.int64).cumsum(dim=0) - 1
        ng = int(gid[-1].item()) + 1

        g_sum = torch.zeros(ng, dtype=torch.float64, device=X.device).scatter_add_(0, gid, pos_1based)
        g_cnt = torch.zeros(ng, dtype=torch.float64, device=X.device).scatter_add_(0, gid, ones_N)
        avg_ranks = (g_sum / g_cnt)[gid]

        U1 = avg_ranks[y_s == 1].sum() - (n1 * (n1 + 1)) / 2.0
        tie_term = (g_cnt * g_cnt * g_cnt - g_cnt).sum()
        var_U = (n1 * n0 / 12.0) * ((N + 1.0) - tie_term / max(N * (N - 1), 1))
        sigma_U = torch.sqrt(var_U.clamp(min=1e-30))

        # Se variância zero (coluna constante), z=0, p=1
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
            "mediana_FA": float(v_fa.median().item()),
            "media_FA": float(v_fa.mean().item()),
            "mediana_NaoFA": float(v_nf.median().item()),
            "media_NaoFA": float(v_nf.mean().item()),
            "U_stat": float(U1.item()),
            "z_stat": round(float(z.item()), 4),
            "p_valor": p_f,
            "H0_rejeitada_0p01": "Rejeitada" if p_f < ALPHA_MANN_WHITNEY else "Não Rejeitada",
            "efeito_rank_biserial": round(float(r_rb.item()), 4),
            "abs_efeito": round(abs(float(r_rb.item())), 4),
        })

    return pd.DataFrame(rows)


@torch.no_grad()
def correlacao_pearson_gpu(X: torch.Tensor, feature_names: List[str]) -> pd.DataFrame:
    """Calcula matriz de correlação de Pearson exata em float64 100% na GPU."""
    Xf = X.to(torch.float64)
    mu = Xf.mean(dim=0, keepdim=True)
    Xc = Xf - mu
    norms = torch.sqrt((Xc * Xc).sum(dim=0, keepdim=True))
    zero_var = norms <= 1e-30
    Xn = torch.where(zero_var, torch.zeros_like(Xc), Xc / norms.clamp(min=1e-30))
    corr = (Xn.T @ Xn).clamp(-1.0, 1.0)
    # Garante diagonal = 1 (exceto colunas constantes = 0)
    diag_idx = torch.arange(X.shape[1], device=X.device)
    corr[diag_idx, diag_idx] = torch.where(zero_var.squeeze(0), torch.zeros(X.shape[1], dtype=torch.float64, device=X.device), torch.ones(X.shape[1], dtype=torch.float64, device=X.device))
    return pd.DataFrame(corr.cpu().numpy(), index=feature_names, columns=feature_names)


@torch.no_grad()
def estatisticas_iteracoes_por_classe_gpu(
    iter_vec: torch.Tensor, y: torch.Tensor, max_iter_teto: int, nome_banco: str
) -> List[Dict]:
    """Estatísticas descritivas detalhadas do número de iterações por classe 100% na GPU."""
    qs = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], dtype=torch.float64, device=iter_vec.device)
    rows = []
    for classe_lbl, mask in [("FA", y == 1), ("Nao-FA", y == 0), ("Global", torch.ones_like(y, dtype=torch.bool))]:
        v = iter_vec[mask].to(torch.float64)
        qv = torch.quantile(v, qs).tolist()
        pct_teto = 100.0 * float((v >= max_iter_teto).float().mean().item())
        rows.append({
            "banco_btd": nome_banco,
            "classe": classe_lbl,
            "n": int(v.numel()),
            "media": round(float(v.mean().item()), 2),
            "dp": round(float(v.std(unbiased=True).item()), 2),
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


def importancia_xgboost_10fold_gpu(
    X_gpu: torch.Tensor,
    y_gpu: torch.Tensor,
    patient_ids_np: np.ndarray,
    feature_names: List[str],
    nome_conjunto: str,
    n_splits: int = N_FOLDS_XGB_IMP,
) -> pd.DataFrame:
    """
    Calcula importância média ± desvio padrão dos atributos via XGBoost 100% na GPU
    (device='cuda', tree_method='hist') com validação cruzada estratificada por
    paciente (StratifiedGroupKFold, 10 dobras) — Braz (2025), Seção 6.1 adaptado.
    """
    y_np_for_split = y_gpu.cpu().numpy().astype(np.int64)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)

    D = X_gpu.shape[1]
    imp_gain_folds = torch.zeros((n_splits, D), dtype=torch.float64, device=X_gpu.device)
    imp_weight_folds = torch.zeros((n_splits, D), dtype=torch.float64, device=X_gpu.device)

    use_cuda_direct = True
    X_cpu_cache = None

    for fold_i, (tr_idx, _) in enumerate(sgkf.split(np.zeros(len(y_np_for_split)), y_np_for_split, patient_ids_np)):
        tr_t = torch.as_tensor(tr_idx, dtype=torch.int64, device=X_gpu.device)
        y_tr_g = y_gpu[tr_t]
        n_pos = float((y_tr_g == 1).sum().item())
        n_neg = float((y_tr_g == 0).sum().item())
        spw = n_neg / max(n_pos, 1.0)

        clf = xgb.XGBClassifier(
            n_estimators=XGB_N_ESTIMATORS,
            max_depth=XGB_MAX_DEPTH,
            learning_rate=XGB_LR,
            scale_pos_weight=spw,
            device="cuda",
            tree_method="hist",
            importance_type="gain",
            eval_metric="logloss",
            random_state=SEED + fold_i,
            verbosity=0,
        )

        # Tenta passar tensores CUDA diretamente (zero cópia para CPU); fallback seguro só para transferência
        if use_cuda_direct:
            try:
                clf.fit(X_gpu[tr_t], y_tr_g)
            except Exception:
                use_cuda_direct = False
                X_cpu_cache = X_gpu.cpu().numpy()
                clf.fit(X_cpu_cache[tr_idx], y_np_for_split[tr_idx])
        else:
            clf.fit(X_cpu_cache[tr_idx], y_np_for_split[tr_idx])

        # Extrai importância normalizada (gain e weight) e acumula na GPU
        g_imp = torch.as_tensor(clf.feature_importances_, dtype=torch.float64, device=X_gpu.device)
        g_sum = g_imp.sum()
        if g_sum > 0:
            g_imp = g_imp / g_sum
        imp_gain_folds[fold_i] = g_imp

        booster = clf.get_booster()
        w_dict = booster.get_score(importance_type="weight")
        w_vec = np.zeros(D, dtype=np.float64)
        for k_f, v_f in w_dict.items():
            idx_f = int(k_f[1:])  # "f0", "f1", ...
            w_vec[idx_f] = v_f
        w_t = torch.as_tensor(w_vec, dtype=torch.float64, device=X_gpu.device)
        w_sum = w_t.sum()
        if w_sum > 0:
            w_t = w_t / w_sum
        imp_weight_folds[fold_i] = w_t

    gain_mean = imp_gain_folds.mean(dim=0)
    gain_std = imp_gain_folds.std(dim=0, unbiased=True)
    wt_mean = imp_weight_folds.mean(dim=0)
    wt_std = imp_weight_folds.std(dim=0, unbiased=True)

    df = pd.DataFrame({
        "conjunto": nome_conjunto,
        "atributo": feature_names,
        "gain_media": gain_mean.cpu().numpy(),
        "gain_dp": gain_std.cpu().numpy(),
        "weight_media": wt_mean.cpu().numpy(),
        "weight_dp": wt_std.cpu().numpy(),
    })
    df = df.sort_values("gain_media", ascending=False).reset_index(drop=True)
    df["rank_gain"] = np.arange(1, len(df) + 1)
    return df


# =============================================================================
# CARREGAMENTO DE BANCOS BTD E MONTAGEM DAS CONFIGURAÇÕES (a) A (l)
# =============================================================================

def carregar_banco_btd_gpu(
    h5_path: Path, exam_id_ref: np.ndarray, device: torch.device
) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """Lê um arquivo HDF5 de saída da BTD (4b/4c), valida alinhamento por exam_id e envia para GPU."""
    if not h5_path.exists():
        raise FileNotFoundError(f"Arquivo BTD não encontrado: {h5_path}")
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

    btd7_g, bad1 = limpar_tensor_gpu(torch.from_numpy(btd7_np).to(device))
    hf_g, bad2 = limpar_tensor_gpu(torch.from_numpy(hist_fval_np).to(device))
    hd_g, bad3 = limpar_tensor_gpu(torch.from_numpy(hist_delta_np).to(device))
    re_g, bad4 = limpar_tensor_gpu(torch.from_numpy(relerr_np).to(device))
    meta["n_nan_inf_corrigidos"] = bad1 + bad2 + bad3 + bad4

    return {"btd7": btd7_g, "hist_fval": hf_g, "hist_delta": hd_g, "relerr": re_g}, meta


# =============================================================================
# EXECUÇÃO PRINCIPAL DA FASE 5
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    device = configurar_gpu()
    torch.cuda.reset_peak_memory_stats(device)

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

    n_total = len(exam_id)
    tr_mask_np = is_test == 0
    print(
        f"Base consolidada: {n_total:,} exames (Treino={int(tr_mask_np.sum()):,} | "
        f"Teste={int((~tr_mask_np).sum()):,} | FA={int(af.sum()):,} [{100*af.mean():.2f}%])"
    )

    # Move tensores compartilhados e do Método A para a GPU
    y_all_g = torch.from_numpy(af.astype(np.int64)).to(device)
    tr_mask_g = torch.from_numpy(tr_mask_np).to(device)
    y_tr_g = y_all_g[tr_mask_g]
    pat_tr_np = patient_id[tr_mask_np]

    rri5_g, _ = limpar_tensor_gpu(torch.from_numpy(rri5_np).to(device))
    hist30_g, _ = limpar_tensor_gpu(torch.from_numpy(hist30_np).to(device))

    svd_g = {}
    for k_s, arr_s in [
        ("h", feat_h_np), ("i_raw", feat_iraw_np), ("i_morph", feat_imorph_np),
        ("j", feat_j_np), ("l", feat_l_np),
    ]:
        svd_g[k_s], _ = limpar_tensor_gpu(torch.from_numpy(arr_s).to(device))

    svd_all_compact_g = torch.cat([svd_g["h"], svd_g["i_morph"], svd_g["j"], svd_g["l"]], dim=1)
    svd_all_compact_names = svd_names["h"] + svd_names["i_morph"] + svd_names["j"] + svd_names["l"]

    # 2) Carrega os 3 bancos BTD (Método B Rápido, Método C Fiel, Método C Rápido) para a GPU
    bancos_btd = {}
    metas_btd = {}
    for tag, path_h5 in [
        ("B_rapido", FASE4C_B_RAP_H5),
        ("C_fiel",   FASE4B_C_FIEL_H5),
        ("C_rapido", FASE4C_C_RAP_H5),
    ]:
        bancos_btd[tag], metas_btd[tag] = carregar_banco_btd_gpu(path_h5, exam_id, device)
        print(
            f"  [BTD OK] {tag:8s} | R={metas_btd[tag]['R']}, Lr={metas_btd[tag]['Lr']} "
            f"| max_iter={metas_btd[tag]['max_iter']} | NaN/Inf corrigidos={metas_btd[tag]['n_nan_inf_corrigidos']}"
        )

    # =========================================================================
    # 3) MONTAGEM E GRAVAÇÃO DO HDF5 CONSOLIDADO (CONFIGURAÇÕES a A l)
    # =========================================================================
    print("\n" + "=" * 96)
    print("[5.1] MONTAGEM DAS CONFIGURAÇÕES DE ATRIBUTOS (a a l) EM HDF5 CONSOLIDADO (100% GPU)")
    print("=" * 96)

    out_h5 = OUTPUT_DIR / "fase5_conjuntos_atributos.hdf5"
    catalogo_configs: List[Dict] = []

    def _salvar_cfg(grp_h5, nome_cfg: str, X_g: torch.Tensor, col_names: List[str], metodo: str, origem: str):
        ds = grp_h5.create_dataset(
            nome_cfg,
            data=X_g.cpu().numpy().astype(np.float32),
            compression=HDF5_COMPRESSION,
        )
        ds.attrs["feature_names"] = json.dumps(col_names)
        ds.attrs["metodo"] = metodo
        ds.attrs["origem"] = origem
        catalogo_configs.append({
            "metodo": metodo,
            "config": nome_cfg,
            "n_atributos": int(X_g.shape[1]),
            "origem": origem,
        })

    fval150_names = [f"fval_it{i:03d}" for i in range(1, HIST_LEN + 1)]
    delta150_names = [f"delta_it{i:03d}" for i in range(1, HIST_LEN + 1)]

    with h5py.File(out_h5, "w") as f_out:
        # Metadados imutáveis e divisão treino/teste 80/20 idêntica para todos os métodos
        f_out.create_dataset("exam_id", data=exam_id)
        f_out.create_dataset("patient_id", data=patient_id)
        f_out.create_dataset("AF", data=af)
        f_out.create_dataset("is_test", data=is_test)
        f_out.create_dataset("is_pilot", data=is_pilot)
        f_out.create_dataset("pilot_code", data=pilot_code)
        f_out.attrs["seed"] = SEED
        f_out.attrs["bancos_btd_meta"] = json.dumps(metas_btd)

        # --- Compartilhadas (Ritmo) ---
        g_shared = f_out.create_group("shared")
        _salvar_cfg(g_shared, "a_rri5", rri5_g, RRI5_NAMES, "Shared (A/B/C)", "Silvan (2026), Seção 3.5")
        _salvar_cfg(g_shared, "a_rri_hist30", hist30_g, HIST30_NAMES, "Shared (Braz)", "Braz (2025), Seção 5.2 / Tabela 7")

        # --- Método A (SVD): configurações h, i_raw, i_morph, j, l, svd_all + combinações k com RRIs ---
        g_a = f_out.create_group("metodo_A_svd")
        _salvar_cfg(g_a, "h_svd_svals",      svd_g["h"],        svd_names["h"],        "A (SVD)", "Proposta (Silvan 3.3 / Geirnaert)")
        _salvar_cfg(g_a, "i_v1_raw",         svd_g["i_raw"],    svd_names["i_raw"],    "A (SVD)", "Proposta (Silvan 3.3, v1_tilde)")
        _salvar_cfg(g_a, "i_v1_morph",       svd_g["i_morph"],  svd_names["i_morph"],  "A (SVD)", "Proposta (descritores de v1_tilde)")
        _salvar_cfg(g_a, "j_hankel_svd",     svd_g["j"],        svd_names["j"],        "A (SVD)", "Proposta (contraparte matricial BTD)")
        _salvar_cfg(g_a, "l_asvc_atrial",    svd_g["l"],        svd_names["l"],        "A (SVD)", "Proposta (Oliveira Seções 3.5 e 5.2)")
        _salvar_cfg(g_a, "svd_all_compact",  svd_all_compact_g, svd_all_compact_names, "A (SVD)", "Proposta (h + i_morph + j + l)")

        # Combinações (k): RRIs + cada bloco SVD (para comparação justa RRIs+SVD vs. RRIs+BTD)
        for suf, key_s, orig_s in [
            ("k_rri_h",          "h",       "RRIs + (h)"),
            ("k_rri_i_raw",      "i_raw",   "RRIs + (i_raw)"),
            ("k_rri_i_morph",    "i_morph", "RRIs + (i_morph)"),
            ("k_rri_j",          "j",       "RRIs + (j)"),
            ("k_rri_l",          "l",       "RRIs + (l)"),
        ]:
            X_k = torch.cat([rri5_g, svd_g[key_s]], dim=1)
            _salvar_cfg(g_a, suf, X_k, RRI5_NAMES + svd_names[key_s], "A (SVD)", f"Proposta ({orig_s})")

        _salvar_cfg(
            g_a, "k_rri_svd_all_compact",
            torch.cat([rri5_g, svd_all_compact_g], dim=1),
            RRI5_NAMES + svd_all_compact_names,
            "A (SVD)", "Proposta (RRIs + h + i_morph + j + l)",
        )

        # --- Métodos B (Rápido) e C (Fiel e Rápido): configurações (b) a (g) + (c_hist) ---
        for tag, g_name, met_lbl in [
            ("B_rapido", "metodo_B_rapido", "B (Hankel-BTD Rápido)"),
            ("C_fiel",   "metodo_C_fiel",   "C (SVD-Hankel-BTD Fiel)"),
            ("C_rapido", "metodo_C_rapido", "C (SVD-Hankel-BTD Rápido)"),
        ]:
            grp = f_out.create_group(g_name)
            bd = bancos_btd[tag]
            _salvar_cfg(grp, "b_btd7",            bd["btd7"], BTD7_NAMES, met_lbl, "Silvan (2026) / Braz (2025)")
            _salvar_cfg(grp, "c_rri_btd7",        torch.cat([rri5_g, bd["btd7"]], dim=1), RRI5_NAMES + BTD7_NAMES, met_lbl, "Silvan (2026), Seção 3.5")
            _salvar_cfg(grp, "c_btd7_hist30",     torch.cat([bd["btd7"], hist30_g], dim=1), BTD7_NAMES + HIST30_NAMES, met_lbl, "Braz (2025), Tabela 8")
            _salvar_cfg(grp, "d_fval150",         bd["hist_fval"], fval150_names, met_lbl, "Braz (2025), Seção 5.3")
            _salvar_cfg(grp, "e_fval_delta300",   torch.cat([bd["hist_fval"], bd["hist_delta"]], dim=1), fval150_names + delta150_names, met_lbl, "Braz (2025), Seção 5.3")
            _salvar_cfg(grp, "f_fval_delta_rel301", torch.cat([bd["hist_fval"], bd["hist_delta"], bd["relerr"]], dim=1), fval150_names + delta150_names + ["relerr"], met_lbl, "Braz (2025), Seção 5.3")
            _salvar_cfg(grp, "g_fval_hist180",    torch.cat([bd["hist_fval"], hist30_g], dim=1), fval150_names + HIST30_NAMES, met_lbl, "Braz (2025), Seção 5.3")

    df_cat = pd.DataFrame(catalogo_configs)
    df_cat.to_csv(OUTPUT_DIR / "fase5_catalogo_configuracoes.csv", index=False)
    print(df_cat.to_string(index=False))
    print(f"\nHDF5 consolidado salvo em: {out_h5} ({out_h5.stat().st_size / (1024**2):.1f} MB)")

    # =========================================================================
    # 4) ANÁLISE ESTATÍSTICA 1: ESTATÍSTICAS DE ITERAÇÕES POR CLASSE (100% GPU)
    # =========================================================================
    print("\n" + "=" * 96)
    print("[5.2] ESTATÍSTICAS DO NÚMERO DE ITERAÇÕES POR CLASSE (100% GPU — Ref. Braz: RSN 129,56 vs. FA 59,58)")
    print("=" * 96)
    iter_rows = []
    for tag in ["B_rapido", "C_fiel", "C_rapido"]:
        iter_rows.extend(
            estatisticas_iteracoes_por_classe_gpu(
                bancos_btd[tag]["btd7"][:, 0], y_all_g, metas_btd[tag]["max_iter"], tag
            )
        )
    df_iter = pd.DataFrame(iter_rows)
    print(df_iter.to_string(index=False))
    df_iter.to_csv(OUTPUT_DIR / "fase5_iteracoes_por_classe.csv", index=False)

    # =========================================================================
    # 5) ANÁLISE ESTATÍSTICA 2: TESTE U DE MANN-WHITNEY (α = 1e-2, 100% GPU)
    # =========================================================================
    print("\n" + "=" * 96)
    print(f"[5.3] TESTE U DE MANN-WHITNEY (100% GPU, α = {ALPHA_MANN_WHITNEY} — Braz, Seção 6.1)")
    print("=" * 96)
    mw_frames = [
        mann_whitney_u_matriz_gpu(rri5_g, y_all_g, RRI5_NAMES, "Shared_RRI5"),
        mann_whitney_u_matriz_gpu(bancos_btd["B_rapido"]["btd7"], y_all_g, BTD7_NAMES, "B_rapido_BTD7"),
        mann_whitney_u_matriz_gpu(bancos_btd["C_fiel"]["btd7"],   y_all_g, BTD7_NAMES, "C_fiel_BTD7"),
        mann_whitney_u_matriz_gpu(bancos_btd["C_rapido"]["btd7"], y_all_g, BTD7_NAMES, "C_rapido_BTD7"),
        mann_whitney_u_matriz_gpu(svd_g["h"],       y_all_g, svd_names["h"],       "A_SVD_h"),
        mann_whitney_u_matriz_gpu(svd_g["i_morph"], y_all_g, svd_names["i_morph"], "A_SVD_i_morph"),
        mann_whitney_u_matriz_gpu(svd_g["j"],       y_all_g, svd_names["j"],       "A_SVD_j"),
        mann_whitney_u_matriz_gpu(svd_g["l"],       y_all_g, svd_names["l"],       "A_SVD_l"),
    ]
    df_mw_all = pd.concat(mw_frames, ignore_index=True)
    df_mw_all.to_csv(OUTPUT_DIR / "fase5_mann_whitney_todos.csv", index=False)

    # Imprime tabela completa dos BTD-7 e RRIs + Top-15 atributos do Método A por |efeito|
    print("\n--- Indicadores BTD-7 e RRIs (todos) ---")
    sub_btd_rri = df_mw_all[df_mw_all["grupo"].isin(["Shared_RRI5", "B_rapido_BTD7", "C_fiel_BTD7", "C_rapido_BTD7"])]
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
    # 6) ANÁLISE ESTATÍSTICA 3: IMPORTÂNCIA VIA XGBOOST CUDA (10-FOLD CV TREINO)
    # =========================================================================
    print("\n" + "=" * 96)
    print(f"[5.4] IMPORTÂNCIA DE ATRIBUTOS — XGBOOST CUDA ({N_FOLDS_XGB_IMP}-FOLD StratifiedGroupKFold NO TREINO)")
    print("=" * 96)

    imp_frames = []
    # (1) Apenas BTD-7 (como na Figura 8 do Braz)
    for tag in ["B_rapido", "C_fiel", "C_rapido"]:
        df_i = importancia_xgboost_10fold_gpu(
            bancos_btd[tag]["btd7"][tr_mask_g], y_tr_g, pat_tr_np, BTD7_NAMES, f"{tag}_BTD7"
        )
        imp_frames.append(df_i)
        print(f"\n  >>> {tag}_BTD7 (Gain normalizado — média ± dp em 10 dobras):")
        print(df_i[["rank_gain", "atributo", "gain_media", "gain_dp", "weight_media"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # (2) RRIs + BTD-7 (12 atributos — Silvan)
    for tag in ["B_rapido", "C_fiel", "C_rapido"]:
        X_12 = torch.cat([rri5_g, bancos_btd[tag]["btd7"]], dim=1)[tr_mask_g]
        df_i = importancia_xgboost_10fold_gpu(X_12, y_tr_g, pat_tr_np, RRI5_NAMES + BTD7_NAMES, f"{tag}_RRI_BTD12")
        imp_frames.append(df_i)
        print(f"\n  >>> {tag}_RRI_BTD12 (Top-8 por Gain):")
        print(df_i.head(8)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # (3) Método A — SVD compacto (130) e RRIs + SVD compacto (135)
    df_imp_svd = importancia_xgboost_10fold_gpu(
        svd_all_compact_g[tr_mask_g], y_tr_g, pat_tr_np, svd_all_compact_names, "A_SVD_all_compact"
    )
    imp_frames.append(df_imp_svd)
    print("\n  >>> A_SVD_all_compact (Top-15 atributos por Gain):")
    print(df_imp_svd.head(15)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    X_rri_svd_tr = torch.cat([rri5_g, svd_all_compact_g], dim=1)[tr_mask_g]
    df_imp_rri_svd = importancia_xgboost_10fold_gpu(
        X_rri_svd_tr, y_tr_g, pat_tr_np, RRI5_NAMES + svd_all_compact_names, "A_RRI_SVD_compact"
    )
    imp_frames.append(df_imp_rri_svd)
    print("\n  >>> A_RRI_SVD_compact (Top-15 atributos por Gain):")
    print(df_imp_rri_svd.head(15)[["rank_gain", "atributo", "gain_media", "gain_dp"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    df_imp_all = pd.concat(imp_frames, ignore_index=True)
    df_imp_all.to_csv(OUTPUT_DIR / "fase5_xgboost_importancia_10fold.csv", index=False)

    # =========================================================================
    # 7) ANÁLISE ESTATÍSTICA 4: MATRIZES DE CORRELAÇÃO DE PEARSON (100% GPU)
    # =========================================================================
    print("\n" + "=" * 96)
    print("[5.5] MATRIZES DE CORRELAÇÃO DE PEARSON (100% GPU — Braz, Figura 9)")
    print("=" * 96)
    corr_dir = OUTPUT_DIR / "correlacoes_pearson"
    corr_dir.mkdir(parents=True, exist_ok=True)

    for tag in ["B_rapido", "C_fiel", "C_rapido"]:
        df_c7 = correlacao_pearson_gpu(bancos_btd[tag]["btd7"], BTD7_NAMES)
        df_c7.to_csv(corr_dir / f"pearson_{tag}_BTD7.csv")
        df_c12 = correlacao_pearson_gpu(torch.cat([rri5_g, bancos_btd[tag]["btd7"]], dim=1), RRI5_NAMES + BTD7_NAMES)
        df_c12.to_csv(corr_dir / f"pearson_{tag}_RRI_BTD12.csv")
        print(f"\n  >>> Correlação de Pearson — {tag}_BTD7:")
        print(df_c7.to_string(float_format=lambda v: f"{v:+.3f}"))

    # Correlação para os blocos do Método A e Top-15 do Método A
    for k_s in ["h", "i_morph", "j", "l"]:
        df_cs = correlacao_pearson_gpu(svd_g[k_s], svd_names[k_s])
        df_cs.to_csv(corr_dir / f"pearson_A_SVD_{k_s}.csv")

    top15_svd_names = df_imp_svd.head(15)["atributo"].tolist()
    top15_svd_idx = [svd_all_compact_names.index(n) for n in top15_svd_names]
    df_c_top15 = correlacao_pearson_gpu(svd_all_compact_g[:, top15_svd_idx], top15_svd_names)
    df_c_top15.to_csv(corr_dir / "pearson_A_SVD_top15.csv")

    # Pares mais correlacionados (|r| >= 0.70) nos BTD-7
    print("\n  >>> Pares com |r| >= 0,70 nos indicadores BTD-7:")
    for tag in ["B_rapido", "C_fiel", "C_rapido"]:
        df_c7 = pd.read_csv(corr_dir / f"pearson_{tag}_BTD7.csv", index_col=0)
        pares = []
        for i in range(len(BTD7_NAMES)):
            for j in range(i + 1, len(BTD7_NAMES)):
                val = float(df_c7.iloc[i, j])
                if abs(val) >= 0.70:
                    pares.append(f"{BTD7_NAMES[i]}×{BTD7_NAMES[j]} ({val:+.3f})")
        print(f"    {tag:8s}: {', '.join(pares) if pares else 'Nenhum par com |r| >= 0,70'}")

    torch.cuda.synchronize(device)
    tempo_s = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    resumo = {
        "n_exames_total": int(n_total),
        "n_treino": int(tr_mask_np.sum()),
        "n_teste": int((~tr_mask_np).sum()),
        "n_configuracoes_salvas": len(catalogo_configs),
        "tempo_total_s": round(tempo_s, 2),
        "pico_vram_mb": round(vram_mb, 1),
        "arquivo_hdf5": str(out_h5),
        "bancos_btd": metas_btd,
    }
    resumo_path = OUTPUT_DIR / "fase5_resumo.json"
    with open(resumo_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 96)
    print(f"FASE 5 CONCLUÍDA em {tempo_s:.2f} s | Pico VRAM: {vram_mb:.1f} MB | Saídas em: {OUTPUT_DIR}")
    print("=" * 96)


if __name__ == "__main__":
    main()