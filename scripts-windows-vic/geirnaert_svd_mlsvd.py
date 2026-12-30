# -*- coding: utf-8 -*-
"""
Módulo Algébrico e de Subespaços — Geirnaert et al. (2018)
"Tensor-based ECG Signal Processing Applied to Atrial Fibrillation Detection"
(52nd Asilomar Conference on Signals, Systems, and Computers, IEEE, 2018)

Implementa fielmente (100% CPU, precisão float64, zero vazamento de dados):
1. Álgebra Multilinear (Seção I-A e I-B, convenção de Kolda & Bader [6]):
   - Vetorização column-major vec(X), matricização/unfolding por modo T_(n),
     produto modo-n (T ·_n U) e produto de Kronecker (⊗).
2. Construção do Modelo e Projeção para ECG de 1 Derivação — SVD (Seção II-B e II-C):
   - Eq. (1): D_model ≈ U_hat_time @ S_hat @ U_hat_recording^T, com B = U_hat_time @ S_hat
   - Vetores normalizados do banco: c_tilde_rec^(i) = sign(c_rec,1^(i)) * c_rec^(i) / ||c_rec^(i)||_2
   - Projeção de novas gravações (Subseção II-C):
       c_rec^(new) = S_hat^(-1) @ U_hat_time^T @ x_r^(new)
3. Construção do Modelo e Projeção Geral Multi-Derivação — MLSVD (Seção III-A a III-D):
   - Eq. (2): D_model ≈ S_hat ·_1 U_hat_lead ·_2 U_hat_time ·_3 U_hat_recording
   - Base geradora do modo-3 (Subseção III-B):
       B = B_(3)^T = (U_hat_time ⊗ U_hat_lead) @ S_hat_(3)^T
   - Projeção de novas gravações (Subseção III-D):
       vec(X_r^(new)) ≈ B @ c_rec^(new)  =>  c_rec^(new) = B^+ @ vec(X_r^(new))
   (Nota: para n_k = 1 derivação e r_lead = 1, a MLSVD reduz-se identicamente ao SVD da Seção II.)
4. Scores de Similaridade Morfológica por Classe (Subseção II-C e IV-A/B):
   - Produto interno s_i = (c_tilde_rec^(new))^T @ c_tilde_rec^(i) e média ponderada
     dos W melhores scores por classe (f_NaoFA, f_FA, f_FA - f_NaoFA), com mascaramento
     por patient_id quando avaliado dentro do próprio conjunto de treino (zero auto-match).
5. Estimação do Posto Truncado r via Validação Cruzada (Subseções II-C, III-C e IV-A):
   - StratifiedGroupKFold por patient_id reajustando D_model estritamente na dobra de treino.
6. Atributos Clássicos de HRV + Distância de Toeplitz (Tabela I e Algoritmo 1, Seção III-E).
7. Transformadores compatíveis com scikit-learn Pipeline / GridSearchCV para reajuste
   automático de D_model dentro de cada dobra na Fase 6.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import StratifiedGroupKFold

# Pesos de Geirnaert et al. (2018), Seção IV-A (W=15) e Seção IV-B (W=10):
# Proporcionais a [16, 8, 6, 4, 2, 1, 1, ..., 1], normalizados para somar 1.0.
DEFAULT_TOP_W = 15


def pesos_geirnaert_top_w(w_top: int = DEFAULT_TOP_W) -> np.ndarray:
    """
    Gera o vetor de pesos w ∈ R^W de Geirnaert et al. (2018), Subseções II-C / IV-A / IV-B:
      - Para W = 15: [0.3478, 0.1739, 0.1304, 0.0870, 0.0435, 0.0217 x 10] (soma = 1)
      - Para W = 10: [0.3902, 0.1951, 0.1463, 0.0976, 0.0488, 0.0244 x 5]  (soma = 1)
    """
    if w_top <= 0:
        raise ValueError("w_top deve ser >= 1.")
    head = [16.0, 8.0, 6.0, 4.0, 2.0]
    if w_top <= len(head):
        raw = np.asarray(head[:w_top], dtype=np.float64)
    else:
        raw = np.asarray(head + [1.0] * (w_top - len(head)), dtype=np.float64)
    return raw / raw.sum()


# =============================================================================
# 1. PRIMITIVAS DE ÁLGEBRA MULTILINEAR (SEÇÃO I-A e I-B — KOLDA & BADER [6])
# =============================================================================

def vec_colmajor(X: np.ndarray) -> np.ndarray:
    """
    Vetorização vec(X) preenchendo primeiro pelo 1º modo, depois pelo 2º, ..., até o N-ésimo
    (ordem column-major / Fortran, exatamente como definido na Seção I-A de Geirnaert 2018).
    Para uma batelada de matrizes X de shape (M, n_k, N), retorna matriz ((n_k * N), M)
    onde cada coluna i é vec(X^(i)) ∈ R^(n_k * N).
    """
    if X.ndim == 2:
        return np.asarray(X, dtype=np.float64).reshape(-1, order="F")
    if X.ndim == 3:
        # X: (M, n_k, N) -> cada fatia X[i] ∈ R^(n_k x N) vira uma coluna de tamanho n_k*N
        M, n_k, N = X.shape
        cols = np.moveaxis(np.asarray(X, dtype=np.float64), 0, -1)  # (n_k, N, M)
        return cols.reshape(n_k * N, M, order="F")
    raise ValueError(f"Dimensão inesperada em vec_colmajor: {X.shape}")


def unfold_mode(T: np.ndarray, mode: int) -> np.ndarray:
    """
    Matricização modo-n T_(n) (mode ∈ {1, 2, 3}, 1-indexado) segundo Kolda & Bader [6]:
      - T ∈ R^(I1 × I2 × I3)
      - mode=1 -> shape (I1, I2 * I3), variando I2 mais rápido e depois I3
      - mode=2 -> shape (I2, I1 * I3), variando I1 mais rápido e depois I3
      - mode=3 -> shape (I3, I1 * I2), variando I1 mais rápido e depois I2
    """
    if T.ndim != 3 or mode not in (1, 2, 3):
        raise ValueError(f"Esperado tensor 3D e mode em {{1,2,3}}; recebido shape={T.shape}, mode={mode}")
    ax = mode - 1
    moved = np.moveaxis(np.asarray(T, dtype=np.float64), ax, 0)
    return moved.reshape(T.shape[ax], -1, order="F")


def fold_mode(T_unf: np.ndarray, mode: int, shape: Tuple[int, int, int]) -> np.ndarray:
    """Operação inversa exata de unfold_mode."""
    ax = mode - 1
    other_dims = [shape[i] for i in range(3) if i != ax]
    reshaped = np.asarray(T_unf, dtype=np.float64).reshape([shape[ax]] + other_dims, order="F")
    return np.moveaxis(reshaped, 0, ax)


def mode_n_product(T: np.ndarray, U: np.ndarray, mode: int) -> np.ndarray:
    """
    Produto modo-n (T ·_n U) definido na Seção I-A:
      (T ·_n U)_(n) = U @ T_(n), onde U ∈ R^(J × I_n).
    """
    if U.ndim != 2:
        raise ValueError(f"Matriz U deve ser 2D; recebido {U.shape}")
    ax = mode - 1
    if T.shape[ax] != U.shape[1]:
        raise ValueError(
            f"Dimensão incompatível no modo-{mode}: T.shape[{ax}]={T.shape[ax]} != U.shape[1]={U.shape[1]}"
        )
    new_shape = list(T.shape)
    new_shape[ax] = U.shape[0]
    unf = unfold_mode(T, mode)
    return fold_mode(U @ unf, mode, (new_shape[0], new_shape[1], new_shape[2]))


def normalizar_coeficientes_geirnaert(C: np.ndarray) -> np.ndarray:
    """
    Normaliza os vetores de coeficientes conforme Subseção II-B (pág. 2):
      c_tilde_rec^(i) = sign(c_rec,1^(i)) * c_rec^(i) / ||c_rec^(i)||_2
    Entrada C: shape (M, r), onde cada linha i é (c_rec^(i))^T.
    Saída: shape (M, r) com norma L2 unitária e 1ª coordenada não-negativa.
    """
    C64 = np.asarray(C, dtype=np.float64)
    if C64.ndim == 1:
        C64 = C64[None, :]
    norms = np.linalg.norm(C64, axis=1, keepdims=True)
    norms_safe = np.where(norms > 1e-12, norms, 1.0)
    signs = np.where(C64[:, 0:1] < 0.0, -1.0, 1.0)
    return signs * (C64 / norms_safe)


# =============================================================================
# 2. MODELO SVD TRUNCADO (1 DERIVAÇÃO — SEÇÃO II-B e II-C, IMAGEM 1)
#    E MODELO MLSVD TRUNCADO (MULTI-DERIVAÇÃO — SEÇÃO III-B e III-D, IMAGEM 2)
# =============================================================================

@dataclass
class GeirnaertSubspaceModel:
    """
    Armazena os fatores aprendidos sobre D_model (estritamente no conjunto de treino/modelo)
    tanto para a formulação matricial SVD (n_k = 1, Eq. 1) quanto tensorial MLSVD (n_k >= 1, Eq. 2).
    """
    n_leads: int
    n_samples: int
    n_recordings: int
    r_lead: int
    r_time: int
    r_recording: int
    U_lead: np.ndarray          # (n_k, r_lead)
    U_time: np.ndarray          # (N, r_time)
    U_recording: np.ndarray     # (M, r_recording)
    S_core: np.ndarray          # (r_lead, r_time, r_recording); se n_k=1, diagonal de S_hat em S_diag
    S_diag_1lead: np.ndarray | None  # (r,) quando n_k == 1 (Eq. 1)
    B_basis: np.ndarray         # (n_k * N, r_recording): B = (U_time ⊗ U_lead) @ S_(3)^T (= U_time @ S_hat se n_k=1)
    c_rec_model: np.ndarray     # (M, r_recording)
    c_tilde_model: np.ndarray   # (M, r_recording) normalizado com correção de sinal
    y_model: np.ndarray         # (M,) rótulos das gravações do modelo
    patient_id_model: np.ndarray  # (M,) IDs dos pacientes do modelo (para evitar auto-match por paciente)


def ajustar_modelo_svd_1lead(
    X_rep_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids_train: np.ndarray,
    rank_r: int,
) -> GeirnaertSubspaceModel:
    """
    Subseção II-B (Eq. 1 — ECG de 1 derivação):
      D_model ∈ R^(N × M) ≈ U_hat_time @ S_hat @ U_hat_recording^T
      B = U_hat_time @ S_hat ∈ R^(N × r)
    Entrada X_rep_train: (M, N) ou (M, 1, N) ou (M, N, 1).
    """
    Xr = np.asarray(X_rep_train, dtype=np.float64)
    if Xr.ndim == 3:
        if Xr.shape[1] == 1:
            Xr = Xr[:, 0, :]
        elif Xr.shape[2] == 1:
            Xr = Xr[:, :, 0]
        else:
            raise ValueError(f"ajustar_modelo_svd_1lead exige 1 derivação; recebido shape={Xr.shape}")
    M, N = Xr.shape
    D_model = Xr.T  # (N, M): colunas são os M batimentos representativos x_r^(i) ∈ R^N

    U_full, s_full, Vt_full = np.linalg.svd(D_model, full_matrices=False)
    r_eff = max(1, min(int(rank_r), U_full.shape[1]))

    U_time = U_full[:, :r_eff]                  # (N, r)
    s_hat = s_full[:r_eff]                      # (r,)
    U_recording = Vt_full[:r_eff, :].T          # (M, r)

    # Base B = U_hat_time @ S_hat (Eq. 1)
    B_basis = U_time * s_hat[None, :]           # (N, r)

    # Tensor núcleo 3D equivalente (1, r, r) para compatibilidade unificada com Eq. (2)
    S_core = np.zeros((1, r_eff, r_eff), dtype=np.float64)
    S_core[0, np.arange(r_eff), np.arange(r_eff)] = s_hat
    U_lead = np.ones((1, 1), dtype=np.float64)

    c_rec_model = U_recording.copy()            # i-ésima linha de U_hat_recording (Subseção II-B)
    c_tilde_model = normalizar_coeficientes_geirnaert(c_rec_model)

    return GeirnaertSubspaceModel(
        n_leads=1,
        n_samples=N,
        n_recordings=M,
        r_lead=1,
        r_time=r_eff,
        r_recording=r_eff,
        U_lead=U_lead,
        U_time=U_time,
        U_recording=U_recording,
        S_core=S_core,
        S_diag_1lead=s_hat,
        B_basis=B_basis,
        c_rec_model=c_rec_model,
        c_tilde_model=c_tilde_model,
        y_model=np.asarray(y_train, dtype=np.int64).copy(),
        patient_id_model=np.asarray(patient_ids_train, dtype=np.int64).copy(),
    )


def ajustar_modelo_mlsvd(
    X_rep_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids_train: np.ndarray,
    r_lead: int,
    r_time: int,
    r_recording: int,
) -> GeirnaertSubspaceModel:
    """
    Subseção III-A e III-B (Eq. 2 — MLSVD truncada geral para n_k >= 1 derivações, Imagem 2):
      D_model ∈ R^(n_k × N × M) ≈ S_hat ·_1 U_hat_lead ·_2 U_hat_time ·_3 U_hat_recording
      B = B_(3)^T = (U_hat_time ⊗ U_hat_lead) @ S_hat_(3)^T ∈ R^((n_k * N) × r_recording)
      vec(X_r^(i)) ≈ B @ c_rec^(i)

    Entrada X_rep_train: shape (M, n_k, N), onde cada fatia i é X_r^(i) ∈ R^(n_k × N).
    """
    Xr = np.asarray(X_rep_train, dtype=np.float64)
    if Xr.ndim == 2:
        Xr = Xr[:, None, :]  # (M, 1, N)
    M, n_k, N = Xr.shape

    # Empilha nos modos (lead × time × recording) conforme Figura 1 de Geirnaert (2018)
    D_model = np.moveaxis(Xr, 0, 2)  # (n_k, N, M)

    rl = max(1, min(int(r_lead), n_k))
    rt = max(1, min(int(r_time), N, M))
    rr = max(1, min(int(r_recording), n_k * N, M))

    # Modo 1 (lead): D_(1) ∈ R^(n_k × N*M) via SVD fina (sem elevar número de condição ao quadrado)
    D1 = unfold_mode(D_model, 1)
    U1_full, _, _ = np.linalg.svd(D1, full_matrices=False)
    U_lead = U1_full[:, :rl]

    # Modo 2 (time): D_(2) ∈ R^(N × n_k*M) via SVD fina
    D2 = unfold_mode(D_model, 2)
    U2_full, _, _ = np.linalg.svd(D2, full_matrices=False)
    U_time = U2_full[:, :rt]

    # Modo 3 (recording): D_(3) ∈ R^(M × n_k*N). Como n_k*N << M em bases grandes,
    # calculamos SVD sobre D_(3)^T ∈ R^((n_k*N) × M) -> V^T fornece U_recording^T exato!
    D3_T = unfold_mode(D_model, 3).T  # (n_k * N, M)
    _, _, Vt3 = np.linalg.svd(D3_T, full_matrices=False)
    U_recording = Vt3[:rr, :].T  # (M, r_recording)

    # Tensor núcleo S_hat = D_model ·_1 U_lead^T ·_2 U_time^T ·_3 U_recording^T
    S_core = mode_n_product(D_model, U_lead.T, 1)
    S_core = mode_n_product(S_core, U_time.T, 2)
    S_core = mode_n_product(S_core, U_recording.T, 3)

    # Matriz de base B pela fórmula exata da Subseção III-B (Imagem 2):
    #   B = (U_hat_time ⊗ U_hat_lead) @ S_hat_(3)^T ∈ R^((n_k * N) × r_recording)
    S_unf_3 = unfold_mode(S_core, 3)  # (r_recording, r_lead * r_time)
    B_basis = np.kron(U_time, U_lead) @ S_unf_3.T

    c_rec_model = U_recording.copy()
    c_tilde_model = normalizar_coeficientes_geirnaert(c_rec_model)

    return GeirnaertSubspaceModel(
        n_leads=n_k,
        n_samples=N,
        n_recordings=M,
        r_lead=rl,
        r_time=rt,
        r_recording=rr,
        U_lead=U_lead,
        U_time=U_time,
        U_recording=U_recording,
        S_core=S_core,
        S_diag_1lead=None,
        B_basis=B_basis,
        c_rec_model=c_rec_model,
        c_tilde_model=c_tilde_model,
        y_model=np.asarray(y_train, dtype=np.int64).copy(),
        patient_id_model=np.asarray(patient_ids_train, dtype=np.int64).copy(),
    )


def projetar_novas_gravacoes(
    model: GeirnaertSubspaceModel,
    X_rep_new: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Projeta novas gravações no subespaço gerado por B:
      - Caso 1 derivação (Subseção II-C, Imagem 1):
          c_rec^(new) = S_hat^(-1) @ U_hat_time^T @ x_r^(new)
      - Caso geral MLSVD (Subseção III-D, Imagem 2):
          Resolve vec(X_r^(new)) ≈ B @ c_rec^(new) por mínimos quadrados:
          c_rec^(new) = B^+ @ vec(X_r^(new))
    Retorna dicionário contendo:
      - 'c_rec'       : (L, r_recording) coeficientes brutos na base B
      - 'c_tilde'     : (L, r_recording) coeficientes normalizados com sinal corrigido
      - 'proj_subsp'  : (L, r_lead * r_time) coordenadas ortogonais vec(U_lead^T @ X_r @ U_time)
      - 'rel_proj_err': (L, 1) erro relativo de reconstrução ||vec(X_r) - B c_rec||_2 / ||vec(X_r)||_2
    """
    Xn = np.asarray(X_rep_new, dtype=np.float64)
    if Xn.ndim == 2:
        # (L, N) -> (L, 1, N)
        Xn = Xn[:, None, :]
    L, n_k, N = Xn.shape
    if n_k != model.n_leads or N != model.n_samples:
        raise ValueError(
            f"Shape incompatível em projetar_novas_gravacoes: esperado (*, {model.n_leads}, {model.n_samples}), "
            f"recebido {Xn.shape}"
        )

    vec_X = vec_colmajor(Xn)  # ((n_k * N), L)

    if model.n_leads == 1 and model.S_diag_1lead is not None:
        # Equação exata da Subseção II-C (Imagem 1):
        #   c_rec^(new) = S_hat^(-1) @ U_hat_time^T @ x_r^(new)
        Ut_x = model.U_time.T @ vec_X  # (r, L)
        inv_s = 1.0 / np.maximum(model.S_diag_1lead, 1e-12)
        C_rec_T = inv_s[:, None] * Ut_x  # (r, L)
        proj_subsp = Ut_x.T              # (L, r)
    else:
        # Equação exata da Subseção III-D (Imagem 2):
        #   vec(X_r^(new)) = B @ c_rec^(new)  => mínimos quadrados em B
        C_rec_T, _, _, _ = np.linalg.lstsq(model.B_basis, vec_X, rcond=None)
        # Projeção ortogonal equivalente (anotação Ul^T * X_r * Ut)
        D_new = np.moveaxis(Xn, 0, 2)  # (n_k, N, L)
        P_sub = mode_n_product(mode_n_product(D_new, model.U_lead.T, 1), model.U_time.T, 2)
        proj_subsp = unfold_mode(P_sub, 3)  # (L, r_lead * r_time)

    c_rec = C_rec_T.T  # (L, r_recording)
    c_tilde = normalizar_coeficientes_geirnaert(c_rec)

    rec_vec_X = model.B_basis @ C_rec_T  # ((n_k * N), L)
    num_err = np.linalg.norm(vec_X - rec_vec_X, axis=0)
    den_err = np.maximum(np.linalg.norm(vec_X, axis=0), 1e-12)
    rel_err = (num_err / den_err)[:, None]

    return {
        "c_rec": c_rec.astype(np.float32),
        "c_tilde": c_tilde.astype(np.float32),
        "proj_subsp": proj_subsp.astype(np.float32),
        "rel_proj_err": rel_err.astype(np.float32),
    }


def calcular_scores_similaridade_geirnaert(
    model: GeirnaertSubspaceModel,
    c_tilde_query: np.ndarray,
    query_patient_ids: np.ndarray | None = None,
    w_top: int = DEFAULT_TOP_W,
) -> np.ndarray:
    """
    Subseção II-C (pág. 3):
      1. Calcula produtos internos s_i = (c_tilde^(new))^T @ c_tilde^(i), i = 1..M
      2. Para cada classe c ∈ {0 (Não-FA), 1 (FA)}, ordena s_i em ordem decrescente e calcula
         f_c^(new) = sum_{m=1}^W w_m * s_(m),c
      3. Retorna matriz (L, 3): [f_NaoFA, f_FA, f_FA - f_NaoFA].

    Prevenção rigorosa de auto-comparação no treino:
      Se `query_patient_ids` for informado (ex.: ao extrair features para o próprio conjunto
      de treino), mascara todos os pares com `patient_id_query == patient_id_model` para `-inf`,
      garantindo que nenhum exame seja comparado consigo mesmo ou com outro exame do mesmo paciente.
    """
    Cq = np.asarray(c_tilde_query, dtype=np.float64)
    Cm = model.c_tilde_model  # (M, r)
    sims = Cq @ Cm.T          # (L, M)

    if query_patient_ids is not None:
        q_pids = np.asarray(query_patient_ids, dtype=np.int64)[:, None]
        m_pids = model.patient_id_model[None, :]
        sims = np.where(q_pids == m_pids, -np.inf, sims)

    L = Cq.shape[0]
    scores_out = np.zeros((L, 2), dtype=np.float64)

    for cls_val in (0, 1):
        cls_mask = model.y_model == cls_val
        sims_cls = sims[:, cls_mask]
        n_cls = sims_cls.shape[1]
        if n_cls == 0:
            continue
        w_eff = min(w_top, n_cls)
        weights = pesos_geirnaert_top_w(w_eff)

        # Extrai os w_eff maiores produtos internos de cada consulta em O(M) via argpartition
        if w_eff < n_cls:
            part = np.partition(sims_cls, n_cls - w_eff, axis=1)[:, -w_eff:]
        else:
            part = sims_cls.copy()
        top_sorted = np.sort(part, axis=1)[:, ::-1]
        top_sorted = np.where(np.isfinite(top_sorted), top_sorted, 0.0)
        scores_out[:, cls_val] = top_sorted @ weights

    diff_af_nfa = scores_out[:, 1:2] - scores_out[:, 0:1]
    return np.hstack([scores_out, diff_af_nfa]).astype(np.float32)


# =============================================================================
# 3. SELEÇÃO DO POSTO ÓTIMO r VIA K-FOLD CV NO TREINO (SUBSEÇÕES II-C / IV-A)
# =============================================================================

def _average_precision_binario_np(y_true: np.ndarray, scores: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    n_pos = float((yt == 1).sum())
    if n_pos <= 0:
        return 0.0
    order = np.argsort(-sc, kind="mergesort")
    y_s = yt[order]
    sc_s = sc[order]
    tps = np.cumsum(y_s == 1).astype(np.float64)
    fps = np.cumsum(y_s == 0).astype(np.float64)
    distinct = np.ones(len(sc_s), dtype=bool)
    distinct[:-1] = sc_s[:-1] != sc_s[1:]
    tp_u = tps[distinct]
    fp_u = fps[distinct]
    rec = tp_u / n_pos
    prec = tp_u / np.maximum(tp_u + fp_u, 1.0)
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    return float(np.sum((rec - rec_prev) * prec))


def _melhor_f1_calibrado_no_treino(
    y_tr: np.ndarray, sc_tr: np.ndarray, y_va: np.ndarray, sc_va: np.ndarray
) -> Tuple[float, float]:
    """
    Avalia simultaneamente:
      1) A regra direta de Geirnaert (f_FA > f_NaoFA <=> diff > 0)
      2) F1 na validação usando o limiar ótimo de F1 calibrado APENAS na dobra de treino
         (compensa o desbalanceamento ~9,3:1 da CODE-15% sem olhar a dobra de validação).
    """
    pred_dir = (sc_va > 0.0).astype(np.int64)
    tp_d = float(((pred_dir == 1) & (y_va == 1)).sum())
    fp_d = float(((pred_dir == 1) & (y_va == 0)).sum())
    fn_d = float(((pred_dir == 0) & (y_va == 1)).sum())
    f1_direto = (2.0 * tp_d / max(2.0 * tp_d + fp_d + fn_d, 1e-12))

    qs = np.quantile(sc_tr, np.linspace(0.05, 0.98, 60))
    best_thr = 0.0
    best_f1_tr = -1.0
    for thr in qs:
        p_t = sc_tr >= thr
        tp = float((p_t & (y_tr == 1)).sum())
        fp = float((p_t & (y_tr == 0)).sum())
        fn = float(((~p_t) & (y_tr == 1)).sum())
        f1_t = 2.0 * tp / max(2.0 * tp + fp + fn, 1e-12)
        if f1_t > best_f1_tr:
            best_f1_tr = f1_t
            best_thr = float(thr)

    pred_cal = (sc_va >= best_thr).astype(np.int64)
    tp_c = float(((pred_cal == 1) & (y_va == 1)).sum())
    fp_c = float(((pred_cal == 1) & (y_va == 0)).sum())
    fn_c = float(((pred_cal == 0) & (y_va == 1)).sum())
    f1_cal = 2.0 * tp_c / max(2.0 * tp_c + fp_c + fn_c, 1e-12)
    return f1_direto, f1_cal


def estimar_posto_otimo_geirnaert_cv(
    X_rep_train: np.ndarray,
    y_train: np.ndarray,
    patient_ids_train: np.ndarray,
    r_min: int = 2,
    r_max: int = 30,
    n_folds: int = 5,
    w_top: int = DEFAULT_TOP_W,
    seed: int = 42,
) -> Tuple[int, pd.DataFrame]:
    """
    Estima o posto truncado ótimo r ∈ [r_min, r_max] por StratifiedGroupKFold
    estritamente dentro do conjunto de treino (inspirado em Geirnaert Seção IV-A,
    que avalia r ∈ [1, 30] via validação cruzada).

    Otimização algébrica: em cada dobra, calcula-se UMA ÚNICA SVD fina de D_fold_train
    e avaliam-se todos os postos r ∈ [r_min, r_max] fatiando os r primeiros modos!
    """
    Xr = np.asarray(X_rep_train, dtype=np.float64)
    if Xr.ndim == 2:
        Xr = Xr[:, None, :]
    M, n_k, N = Xr.shape
    y_np = np.asarray(y_train, dtype=np.int64)
    pats_np = np.asarray(patient_ids_train, dtype=np.int64)

    n_p_pos = int(np.unique(pats_np[y_np == 1]).size)
    n_p_neg = int(np.unique(pats_np[y_np == 0]).size)
    n_folds_eff = max(2, min(n_folds, n_p_pos, n_p_neg))

    sgkf = StratifiedGroupKFold(n_splits=n_folds_eff, shuffle=True, random_state=seed)
    splits = list(sgkf.split(np.zeros(M), y_np, pats_np))

    min_fold_tr = min(len(i_tr) for i_tr, _ in splits)
    r_upper = max(r_min, min(int(r_max), n_k * N, min_fold_tr - 1))
    candidatos_r = list(range(max(1, int(r_min)), r_upper + 1))

    # Pré-computa a decomposição completa até r_upper para cada dobra UMA única vez
    fold_svd_cache = []
    for i_tr, i_va in splits:
        if n_k == 1:
            D_tr = Xr[i_tr, 0, :].T  # (N, M_tr)
            U_f, s_f, Vt_f = np.linalg.svd(D_tr, full_matrices=False)
            D_va = Xr[i_va, 0, :].T  # (N, M_va)
            Ut_D_va = U_f[:, :r_upper].T @ D_va  # (r_upper, M_va)
            fold_svd_cache.append((i_tr, i_va, s_f[:r_upper], Vt_f[:r_upper, :].T, Ut_D_va))
        else:
            fold_svd_cache.append((i_tr, i_va, None, None, None))

    registros = []
    for r_cand in candidatos_r:
        aprs, f1_cals, f1_dirs = [], [], []
        for i_tr, i_va, s_f, U_rec_f, Ut_D_va in fold_svd_cache:
            if n_k == 1 and s_f is not None:
                c_tr_tilde = normalizar_coeficientes_geirnaert(U_rec_f[:, :r_cand])
                inv_s = 1.0 / np.maximum(s_f[:r_cand], 1e-12)
                c_va = (inv_s[:, None] * Ut_D_va[:r_cand, :]).T
                c_va_tilde = normalizar_coeficientes_geirnaert(c_va)

                dummy_mod = GeirnaertSubspaceModel(
                    n_leads=1, n_samples=N, n_recordings=len(i_tr),
                    r_lead=1, r_time=r_cand, r_recording=r_cand,
                    U_lead=np.ones((1, 1)), U_time=np.empty((1, 1)),
                    U_recording=U_rec_f[:, :r_cand], S_core=np.empty((1, 1, 1)),
                    S_diag_1lead=s_f[:r_cand], B_basis=np.empty((1, 1)),
                    c_rec_model=U_rec_f[:, :r_cand], c_tilde_model=c_tr_tilde,
                    y_model=y_np[i_tr], patient_id_model=pats_np[i_tr],
                )
            else:
                dummy_mod = ajustar_modelo_mlsvd(
                    Xr[i_tr], y_np[i_tr], pats_np[i_tr],
                    r_lead=n_k, r_time=min(r_cand, N), r_recording=r_cand,
                )
                c_va_tilde = projetar_novas_gravacoes(dummy_mod, Xr[i_va])["c_tilde"]
                c_tr_tilde = dummy_mod.c_tilde_model

            f_tr = calcular_scores_similaridade_geirnaert(
                dummy_mod, c_tr_tilde, query_patient_ids=pats_np[i_tr], w_top=w_top
            )
            f_va = calcular_scores_similaridade_geirnaert(
                dummy_mod, c_va_tilde, query_patient_ids=None, w_top=w_top
            )
            sc_tr = f_tr[:, 2]  # f_FA - f_NaoFA
            sc_va = f_va[:, 2]

            aprs.append(_average_precision_binario_np(y_np[i_va], sc_va))
            f1_d, f1_c = _melhor_f1_calibrado_no_treino(y_np[i_tr], sc_tr, y_np[i_va], sc_va)
            f1_dirs.append(f1_d)
            f1_cals.append(f1_c)

        registros.append({
            "rank_r": r_cand,
            "cv_folds": n_folds_eff,
            "cv_f1_calibrado_media": round(float(np.mean(f1_cals)), 6),
            "cv_f1_calibrado_dp": round(float(np.std(f1_cals, ddof=1)) if len(f1_cals) > 1 else 0.0, 6),
            "cv_auc_pr_sim_media": round(float(np.mean(aprs)), 6),
            "cv_auc_pr_sim_dp": round(float(np.std(aprs, ddof=1)) if len(aprs) > 1 else 0.0, 6),
            "cv_f1_direto_media": round(float(np.mean(f1_dirs)), 6),
        })

    df_ranks = pd.DataFrame(registros)
    # Seleciona o posto que maximiza (F1 calibrado + AUC-PR de similaridade morfológica)
    score_comb = df_ranks["cv_f1_calibrado_media"] + df_ranks["cv_auc_pr_sim_media"]
    best_idx = int(score_comb.idxmax())
    r_otimo = int(df_ranks.loc[best_idx, "rank_r"])
    df_ranks["escolhido"] = [i == best_idx for i in range(len(df_ranks))]
    return r_otimo, df_ranks


# =============================================================================
# 4. ATRIBUTOS DE HRV CLÁSSICOS + DISTÂNCIA DE TOEPLITZ (TABELA I & ALGORITMO 1)
# =============================================================================

GEIRNAERT_HRV7_NAMES: List[str] = [
    "hrv_AVRR_s",
    "hrv_RMSSD_s",
    "hrv_pRR50",
    "hrv_Cov_dRR",
    "hrv_min_RR_s",
    "hrv_SD1_SD2_ratio",
    "hrv_toeplitz_dist_s",
]


def calcular_toeplitz_distance_algoritmo1(r_peaks_sec: np.ndarray) -> np.ndarray:
    """
    Algoritmo 1 de Geirnaert et al. (2018) — Toeplitz distance (Seção III-E, pág. 4):
      Entrada: vetor q ∈ R^P de posições dos picos R (em segundos) para cada exame -> shape (M, P).
      Passos:
        1. Matriz de distâncias simétrica D_{ij} = |q_j - q_i|, 1 <= i, j <= P
        2. Média ao longo de cada sub/super-diagonal k = |j - i| para gerar D_toep
        3. td = (1 / P) * ||D - D_toep||_F
    """
    q = np.asarray(r_peaks_sec, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    M, P = q.shape
    D = np.abs(q[:, :, None] - q[:, None, :])  # (M, P, P)
    D_toep = np.zeros_like(D)

    for k in range(1, P):
        idx_i = np.arange(0, P - k)
        idx_j = idx_i + k
        diag_mean = D[:, idx_i, idx_j].mean(axis=1, keepdims=True)  # (M, 1)
        D_toep[:, idx_i, idx_j] = diag_mean
        D_toep[:, idx_j, idx_i] = diag_mean

    diff = D - D_toep
    frob = np.sqrt(np.sum(diff * diff, axis=(1, 2)))
    return (frob / float(max(P, 1))).astype(np.float32)


def extrair_hrv_geirnaert_tabela1(
    rri_sec: np.ndarray,
    r_peaks_samples: np.ndarray,
    fs_hz: float = 400.0,
) -> np.ndarray:
    """
    Extrai os descritores de variabilidade da frequência cardíaca da Tabela I de
    Geirnaert et al. (2018) adaptados a janelas curtas (5 RRIs / 6 picos R):
      1. AVRR            : média dos RRIs (s)
      2. RMSSD           : raiz da média quadrática de ΔRR sucessivos (s)
      3. pRR50           : fração de |ΔRR| > 50 ms
      4. Cov(ΔRR)        : desvio padrão de ΔRR / AVRR (Tateno & Glass, 2001)
      5. min(RR)         : menor RRI da janela (s)
      6. SD1/SD2 ratio   : razão dos eixos do gráfico de Poincaré (Khandoker et al., 2013)
      7. Toeplitz dist.  : não-uniformidade global dos picos R (Algoritmo 1)
    Retorna matriz (M, 7) em float32.
    """
    rr = np.asarray(rri_sec, dtype=np.float64)
    drr = np.diff(rr, axis=1)  # (M, 4)

    avrr = rr.mean(axis=1)
    rmssd = np.sqrt(np.mean(drr * drr, axis=1))
    prr50 = np.mean(np.abs(drr) > 0.050, axis=1)
    std_drr = np.std(drr, axis=1, ddof=0)
    cov_drr = std_drr / np.maximum(avrr, 1e-6)
    min_rr = np.min(rr, axis=1)

    # Gráfico de Poincaré: SD1^2 = 0.5 * Var(ΔRR), SD2^2 = max(2*Var(RR) - 0.5*Var(ΔRR), eps)
    var_rr = np.var(rr, axis=1, ddof=0)
    sd1 = np.sqrt(0.5 * (std_drr * std_drr))
    sd2 = np.sqrt(np.maximum(2.0 * var_rr - 0.5 * (std_drr * std_drr), 1e-8))
    sd1_sd2 = sd1 / np.maximum(sd2, 1e-4)

    q_sec = np.asarray(r_peaks_samples, dtype=np.float64) / float(fs_hz)
    td = calcular_toeplitz_distance_algoritmo1(q_sec).astype(np.float64)

    out = np.column_stack([avrr, rmssd, prr50, cov_drr, min_rr, sd1_sd2, td])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


# =============================================================================
# 5. TRANSFORMADOR SCIKIT-LEARN SEM VAZAMENTO POR DOBRA (PARA K-FOLD & GRIDSEARCH)
# =============================================================================

class GeirnaertFoldFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Transformador compatível com scikit-learn Pipeline / GridSearchCV que reconstrói
    D_model (SVD/MLSVD) ESTRITAMENTE nos exames de treino da dobra atual e projeta os
    exames de validação/teste como gravações inéditas via `projetar_novas_gravacoes`.

    Entrada X esperada (float64):
      - Se `has_pid_col=True`: [ patient_id (1 col) | prefix_features (n_prefix cols) | vec_X_rep ]
      - Se `has_pid_col=False`: [ prefix_features (n_prefix cols) | vec_X_rep ]
    Modos suportados (`output_mode`):
      - 'c_rec'      : [prefix | c_rec]
      - 'c_tilde'    : [prefix | c_tilde | rel_proj_err]
      - 'sim_scores' : [prefix | f_NaoFA, f_FA, f_FA - f_NaoFA]
    """

    def __init__(
        self,
        n_prefix: int = 0,
        n_leads: int = 1,
        n_samples: int = 233,
        rank_r: int = 22,
        w_top: int = DEFAULT_TOP_W,
        output_mode: str = "c_rec",
        has_pid_col: bool = True,
    ):
        self.n_prefix = n_prefix
        self.n_leads = n_leads
        self.n_samples = n_samples
        self.rank_r = rank_r
        self.w_top = w_top
        self.output_mode = output_mode
        self.has_pid_col = has_pid_col

    def _separar_entrada(self, X: np.ndarray) -> Tuple[np.ndarray | None, np.ndarray, np.ndarray]:
        X_arr = np.asarray(X, dtype=np.float64)
        offset = 1 if self.has_pid_col else 0
        pids = np.rint(X_arr[:, 0]).astype(np.int64) if self.has_pid_col else None
        pref = X_arr[:, offset : offset + self.n_prefix].astype(np.float32)
        x_flat = X_arr[:, offset + self.n_prefix :]
        L = X_arr.shape[0]
        X_rep = x_flat.reshape(L, self.n_leads, self.n_samples)
        return pids, pref, X_rep

    def fit(self, X: np.ndarray, y: np.ndarray, patient_ids: np.ndarray | None = None) -> "GeirnaertFoldFeatureExtractor":
        pids_col, _, X_rep = self._separar_entrada(X)
        y_int = np.asarray(y, dtype=np.int64)
        if patient_ids is not None:
            pids = np.asarray(patient_ids, dtype=np.int64)
        elif pids_col is not None:
            pids = pids_col
        else:
            pids = np.arange(len(y_int), dtype=np.int64)

        if self.n_leads == 1:
            self.subspace_model_ = ajustar_modelo_svd_1lead(X_rep, y_int, pids, rank_r=self.rank_r)
        else:
            self.subspace_model_ = ajustar_modelo_mlsvd(
                X_rep, y_int, pids,
                r_lead=self.n_leads, r_time=min(self.rank_r, self.n_samples), r_recording=self.rank_r,
            )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        pids_col, pref, X_rep = self._separar_entrada(X)
        proj = projetar_novas_gravacoes(self.subspace_model_, X_rep)

        if self.output_mode == "c_rec":
            morph = proj["c_rec"]
        elif self.output_mode == "c_tilde":
            morph = np.hstack([proj["c_tilde"], proj["rel_proj_err"]])
        elif self.output_mode == "sim_scores":
            # Mascara automaticamente qualquer par com mesmo patient_id (elimina auto-match no treino
            # e não afeta validação/teste pois os pacientes são estritamente disjuntos!)
            morph = calcular_scores_similaridade_geirnaert(
                self.subspace_model_, proj["c_tilde"], query_patient_ids=pids_col, w_top=self.w_top
            )
        else:
            raise ValueError(f"output_mode inválido: {self.output_mode}")

        if self.n_prefix > 0:
            return np.hstack([pref, morph]).astype(np.float32)
        return morph.astype(np.float32)
