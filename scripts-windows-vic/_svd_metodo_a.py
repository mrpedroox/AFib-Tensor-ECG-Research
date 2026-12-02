# -*- coding: utf-8 -*-
"""
FASE 3 — Método A (SVD) e Batimento Representativo (para o Método C) — 100% GPU

Pesquisa: Detecção de Fibrilação Atrial a Partir de ECG Usando a Decomposição
          Tensorial BTD com Batimentos Representativos

Rastreabilidade metodológica:
- Segmentação fixa [-250 ms, +330 ms] (W = 233 a 400 Hz), alinhamento por
  correlação cruzada com o batimento médio, SVD de Pa, correção de polaridade e
  norma unitária do batimento representativo v1_tilde:
    * TCC Francisco Silvan (2026), Cap. 3, Seção 3.3, Eq. 3.1–3.3 (Geirnaert et al., 2018).
- Segmentação adaptativa [r_i - 0,3*RRmin, r_i + 0,7*RRmin] e cancelamento
  ventricular por valores singulares (ASVC: 1º comp. = QRST, seguintes = AA):
    * Tese Pedro Oliveira (2020), Cap. 3, Seção 3.5, Eq. 3.15–3.18 (Alcaraz & Rieta, 2008).
- Dimensões balanceadas da matriz de Hankel (I = floor(N/2), J = N - I + 1) e
  índices espectrais atriais (DF em 3–9 Hz, SC Eq. 5.1, curtose complexa Eq. 5.2):
    * Tese Pedro Oliveira (2020), Cap. 4 (Seção 4.6) e Cap. 5 (Seção 5.2).
- SVD randomizado batelado para a matriz de Hankel (fonte externa):
    * Halko, Martinsson & Tropp (2011), SIAM Review, 53(2), 217–288.
- Definição dos conjuntos de atributos do SVD isolado (h, i_raw, i_morph, j, l),
  benchmark GPU (svd vs. eigh Gram vs. iteração de potência / SVD randomizado) e
  ensaio piloto das divergências (janela fixa vs. adaptativa; K=2 vs. K=12):
    * Propostas próprias.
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
import torch.nn.functional as F
from tqdm import tqdm

# =============================================================================
# PARÂMETROS GERAIS DA FASE 3 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR = Path(r"D:\Faculdade\bolsa\base de dados")
FASE2_H5_PATH = BASE_DIR / "pipeline_resultados" / "fase2" / "fase2_janelas_preprocessadas.hdf5"
OUTPUT_DIR = BASE_DIR / "pipeline_resultados" / "fase3"

FS_HZ = 400.0
N_BEATS = 6  # 6 picos R = 5 RRIs (Braz e Silvan)

# Parâmetros da janela fixa (Silvan, Seção 3.3, Eq. 3.1)
PRE_FIXED_MS = 250.0
POST_FIXED_MS = 330.0
PRE_FIXED_SMP = int(math.floor(PRE_FIXED_MS * 1e-3 * FS_HZ))    # 100 amostras
POST_FIXED_SMP = int(math.floor(POST_FIXED_MS * 1e-3 * FS_HZ))  # 132 amostras
W_FIXED = PRE_FIXED_SMP + POST_FIXED_SMP + 1                    # 233 amostras

# Parâmetros da janela adaptativa (Oliveira, Seção 3.5, Eq. 3.15)
ADAP_PRE_FRAC = 0.30
ADAP_POST_FRAC = 0.70
ADAP_W_CAP = 640  # Teto de segurança para batimentos muito lentos (1,6 s)

# Alinhamento por correlação cruzada (Silvan, Seção 3.3; Geirnaert et al., 2018)
ALIGN_MAX_LAG_MS = 40.0
ALIGN_MAX_LAG_SMP = int(round(ALIGN_MAX_LAG_MS * 1e-3 * FS_HZ))  # ±16 amostras

# Derivações candidatas para a divergência K=2 vs. K=12
LEADS_K2 = ("DII", "V1")  # Justificativa: DII (QRS/onda P) + V1 (ondas f; Oliveira Cap. 5–6)

# Parâmetros do SVD da matriz de Hankel (configuração j)
HANKEL_TOP_Q = 20          # Top-q valores singulares extraídos
HANKEL_RSVD_OVERSAMPLE = 12
HANKEL_RSVD_POWER_ITERS = 2
HANKEL_MAX_GPU_BYTES = 350 * 1024 * 1024  # Orçamento máximo de VRAM por sub-lote Hankel (~350 MB)

# Parâmetros dos benchmarks GPU (equivalência numérica + velocidade)
BENCH_BEAT_N = 512
BENCH_HANKEL_N = 96
BENCH_REPEATS = 5
POWER_ITER_STEPS = 15
HANKEL_RSVD_RELERR_TOL = 1e-2  # Tolerância de erro relativo médio nos top-20 valores singulares

# Critérios de eficiência do ensaio piloto (Regra de Divergências)
PILOT_TOL_F1_PP = 1.0      # Equivalência em F1: <= 1,0 ponto percentual
PILOT_TOL_AUC = 0.01       # Equivalência em AUC-ROC: <= 0,01
PILOT_TIME_TIE_PCT = 2.0   # Empate técnico de velocidade: <= 2%

# Lotes de processamento na GPU (RTX 4060 — 8 GB VRAM)
BEAT_BATCH_SIZE = 256
HANKEL_IO_CHUNK = 1024     # Lê sequencialmente 1024 exames do HDF5 e ordena por N em RAM
HDF5_COMPRESSION = "lzf"
SEED = 42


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
        f"| PyTorch: {torch.__version__}"
    )
    return device


# =============================================================================
# SEGMENTAÇÃO DE BATIMENTOS (FIXA E ADAPTATIVA) + ALINHAMENTO cuFFT (100% GPU)
# =============================================================================

def segmentar_batimentos_gpu(
    sig: torch.Tensor,
    r_peaks: torch.Tensor,
    win_len: torch.Tensor,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Segmenta os 6 batimentos de cada exame 100% na GPU.
    Entrada:
      sig     : (N, T, K) sinais filtrados da Fase 2
      r_peaks : (N, 6) posições dos 6 picos R relativas ao início da janela salva
      win_len : (N,) comprimento útil de cada janela salva
      mode    : "fixa" (Silvan, Eq. 3.1) ou "adaptativa" (Oliveira, Eq. 3.15)
    Retorna:
      P      : (N, K, 6, W_batch) matriz de batimentos (zero-padded além de w_exam)
      w_exam : (N,) comprimento nativo de cada exame
      r_pos  : (N,) posição relativa do pico R dentro da janela [0 .. w_exam-1]
    """
    N, T, K = sig.shape
    device = sig.device

    if mode == "fixa":
        offs = torch.arange(-PRE_FIXED_SMP, POST_FIXED_SMP + 1, device=device, dtype=torch.int64)  # (W_FIXED,)
        pos = r_peaks[:, :, None] + offs[None, None, :]  # (N, 6, W_FIXED)
        valid = (pos >= 0) & (pos < win_len[:, None, None])
        pos_safe = pos.clamp(0, T - 1)

        # (N, K, T) -> gather em (N, K, 6*W_FIXED) -> (N, K, 6, W_FIXED)
        sig_k = sig.permute(0, 2, 1).contiguous()
        idx_exp = pos_safe.view(N, 1, -1).expand(N, K, N_BEATS * W_FIXED)
        P = sig_k.gather(2, idx_exp).view(N, K, N_BEATS, W_FIXED)
        P = P * valid[:, None, :, :]
        w_exam = torch.full((N,), W_FIXED, dtype=torch.int64, device=device)
        r_pos = torch.full((N,), PRE_FIXED_SMP, dtype=torch.int64, device=device)
        return P, w_exam, r_pos

    elif mode == "adaptativa":
        rr_samps = r_peaks[:, 1:] - r_peaks[:, :-1]  # (N, 5)
        rr_min = rr_samps.min(dim=1).values          # (N,)
        n_pre = torch.floor(ADAP_PRE_FRAC * rr_min.to(torch.float32)).to(torch.int64).clamp(min=20)
        n_post = torch.floor(ADAP_POST_FRAC * rr_min.to(torch.float32)).to(torch.int64).clamp(min=40)
        w_exam = (n_pre + n_post + 1).clamp(max=ADAP_W_CAP)
        # Se truncou no teto ADAP_W_CAP, ajusta n_post mantendo n_pre
        n_post = w_exam - n_pre - 1
        W_max = int(w_exam.max().item())

        t_col = torch.arange(W_max, device=device, dtype=torch.int64)[None, :]  # (1, W_max)
        col_valid = t_col < w_exam[:, None]                                     # (N, W_max)
        offs = t_col - n_pre[:, None]                                           # (N, W_max)

        pos = r_peaks[:, :, None] + offs[:, None, :]                            # (N, 6, W_max)
        valid = col_valid[:, None, :] & (pos >= 0) & (pos < win_len[:, None, None])
        pos_safe = pos.clamp(0, T - 1)

        sig_k = sig.permute(0, 2, 1).contiguous()
        idx_exp = pos_safe.view(N, 1, -1).expand(N, K, N_BEATS * W_max)
        P = sig_k.gather(2, idx_exp).view(N, K, N_BEATS, W_max)
        P = P * valid[:, None, :, :]
        return P, w_exam, n_pre

    else:
        raise ValueError(f"Modo de segmentação inválido: {mode}")


def alinhar_batimentos_correlacao_cruzada_gpu(
    P: torch.Tensor,
    w_exam: torch.Tensor,
    max_lag: int = ALIGN_MAX_LAG_SMP,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Alinha temporalmente os 6 batimentos de cada exame/derivação ao batimento médio
    por correlação cruzada via cuFFT (Silvan, Seção 3.3; Geirnaert et al., 2018), 100% GPU.

    Entrada: P (N, K, 6, W), w_exam (N,)
    Retorna: Pa (N, K, 6, W) alinhada, lags (N, K, 6) deslocamentos aplicados.
    """
    N, K, B, W = P.shape
    device = P.device

    # Batimento médio de referência
    p_mean = P.mean(dim=2, keepdim=True)  # (N, K, 1, W)

    # Potência de 2 >= W + 2*max_lag (evita aliasing circular na correlação)
    n_fft = 1 << int(math.ceil(math.log2(max(W + 2 * max_lag + 1, 64))))
    Fp = torch.fft.rfft(P, n=n_fft, dim=-1)
    Fm = torch.fft.rfft(p_mean, n=n_fft, dim=-1)
    cc = torch.fft.irfft(Fp * torch.conj(Fm), n=n_fft, dim=-1)  # (N, K, B, n_fft)

    # Reorganiza lags [-max_lag .. -1, 0 .. +max_lag]
    lags_grid = torch.arange(-max_lag, max_lag + 1, device=device, dtype=torch.int64)
    cc_neg = cc[..., n_fft - max_lag : n_fft]
    cc_pos = cc[..., 0 : max_lag + 1]
    cc_win = torch.cat([cc_neg, cc_pos], dim=-1)  # (N, K, B, 2*max_lag+1)

    best_idx = cc_win.argmax(dim=-1)              # (N, K, B)
    best_lag = lags_grid[best_idx]                # (N, K, B)

    # Aplica deslocamento Pa[..., t] = P[..., t + best_lag] com zeros fora de [0, w_exam-1]
    t_grid = torch.arange(W, device=device, dtype=torch.int64)[None, None, None, :]
    src_t = t_grid + best_lag.unsqueeze(-1)       # (N, K, B, W)
    w_lim = w_exam[:, None, None, None]
    in_bounds = (src_t >= 0) & (src_t < w_lim) & (t_grid < w_lim)
    Pa = P.gather(-1, src_t.clamp(0, W - 1)) * in_bounds
    return Pa, best_lag


# =============================================================================
# SVD DE BATIMENTOS (3 ALGORITMOS EM GPU PARA BENCHMARK E EXTRAÇÃO)
# =============================================================================

def _corrigir_polaridade_e_normalizar_v1_gpu(v1: torch.Tensor) -> torch.Tensor:
    """
    Correção de polaridade e normalização unitária (Silvan, Seção 3.3, Eq. 3.3):
    garante que o pico de maior magnitude de v1 seja positivo e ||v1_tilde||_2 = 1.
    Entrada/Saída: (..., W)
    """
    idx_abs = v1.abs().argmax(dim=-1, keepdim=True)
    val_at_abs = v1.gather(-1, idx_abs)
    sign = torch.where(val_at_abs < 0.0, -torch.ones_like(val_at_abs), torch.ones_like(val_at_abs))
    v1_corr = v1 * sign
    return v1_corr / v1_corr.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def beat_svd_completo_gpu(Pa: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    SVD completo batelado via torch.linalg.svd(Pa, full_matrices=False).
    Entrada: Pa (..., B=6, W)
    Retorna: svals (..., 6), v1_tilde (..., W), u1 (..., 6)
    """
    U, S, Vh = torch.linalg.svd(Pa, full_matrices=False)
    v1_tilde = _corrigir_polaridade_e_normalizar_v1_gpu(Vh[..., 0, :])
    u1 = U[..., :, 0]
    return S, v1_tilde, u1


def beat_svd_gram_eigh_gpu(Pa: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Alternativa rápida e matematicamente equivalente via autovetores da matriz
    de Gram 6x6: G = Pa @ Pa^T, eigh(G) -> autovalores = sigma^2, U -> v1 = Pa^T u1 / sigma1.
    """
    G = torch.matmul(Pa, Pa.transpose(-1, -2))            # (..., 6, 6)
    eigvals, U = torch.linalg.eigh(G)                     # ordem crescente
    eigvals = eigvals.clamp(min=0.0).flip(dims=[-1])      # decrescente
    U = U.flip(dims=[-1])
    S = torch.sqrt(eigvals)
    u1 = U[..., :, 0]                                     # (..., 6)
    v1_raw = torch.matmul(u1.unsqueeze(-2), Pa).squeeze(-2)  # (..., W) = u1^T Pa = sigma1 * v1^T
    v1_tilde = _corrigir_polaridade_e_normalizar_v1_gpu(v1_raw)
    return S, v1_tilde, u1


def beat_svd_power_iter_gpu(
    Pa: torch.Tensor, n_iters: int = POWER_ITER_STEPS
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Iteração de potência batelada sobre G = Pa @ Pa^T (6x6):
    retorna apenas o 1º par singular (sigma1, v1_tilde, u1).
    """
    G = torch.matmul(Pa, Pa.transpose(-1, -2))  # (..., 6, 6)
    u = torch.full(Pa.shape[:-1], 1.0 / math.sqrt(Pa.shape[-2]), device=Pa.device, dtype=Pa.dtype)
    for _ in range(n_iters):
        u_next = torch.matmul(G, u.unsqueeze(-1)).squeeze(-1)
        u = u_next / u_next.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    v1_raw = torch.matmul(u.unsqueeze(-2), Pa).squeeze(-2)
    sigma1 = v1_raw.norm(dim=-1)
    v1_tilde = _corrigir_polaridade_e_normalizar_v1_gpu(v1_raw)
    return sigma1, v1_tilde, u


# =============================================================================
# SVD DA MATRIZ DE HANKEL (3 ALGORITMOS EM GPU: SVD, GRAM EIGH, SVD RANDOMIZADO)
# =============================================================================

def construir_hankel_lote_gpu(
    segs: torch.Tensor,
    lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Constrói lote de matrizes de Hankel H (N, K, I_max, J_max) na GPU usando
    view sem cópia (unfold) + máscara exata para as dimensões balanceadas de
    Oliveira (2020, Seção 4.6): I = floor(N/2), J = N - I + 1.
    Retorna: H (M, I_max, J_max) com M = N*K, e frob_sq (M,) exato.
    """
    N, K, L_max = segs.shape
    device = segs.device

    I_vec = lengths // 2             # (N,)
    J_vec = lengths - I_vec + 1      # (N,)
    I_max = int(I_vec.max().item())
    J_max = int(J_vec.max().item())

    # View Hankel sem cópia sobre as L_max amostras (precisa L_max >= I_max + J_max - 1)
    needed = I_max + J_max - 1
    if L_max < needed:
        segs = F.pad(segs, (0, needed - L_max))
    H_view = segs.unfold(dimension=-1, size=J_max, step=1)[:, :, :I_max, :]  # (N, K, I_max, J_max)

    i_grid = torch.arange(I_max, device=device)[None, :, None]
    j_grid = torch.arange(J_max, device=device)[None, None, :]
    mask = ((i_grid < I_vec[:, None, None]) & (j_grid < J_vec[:, None, None])).unsqueeze(1)
    H = (H_view * mask).reshape(N * K, I_max, J_max)
    frob_sq = (H * H).sum(dim=(-2, -1))
    return H, frob_sq


def hankel_svdvals_completo_gpu(H: torch.Tensor, top_q: int = HANKEL_TOP_Q) -> torch.Tensor:
    """SVD completo batelado via torch.linalg.svdvals (referência exata)."""
    S = torch.linalg.svdvals(H)
    return S[:, :top_q]


def hankel_svdvals_gram_eigh_gpu(H: torch.Tensor, top_q: int = HANKEL_TOP_Q) -> torch.Tensor:
    """Autovalores da matriz de Gram H @ H^T via cuBLAS bmm + eigvalsh."""
    G = torch.bmm(H, H.transpose(1, 2))
    eigvals = torch.linalg.eigvalsh(G).clamp(min=0.0).flip(dims=[1])
    return torch.sqrt(eigvals[:, :top_q])


def hankel_svdvals_randomizado_gpu(
    H: torch.Tensor,
    top_q: int = HANKEL_TOP_Q,
    oversample: int = HANKEL_RSVD_OVERSAMPLE,
    n_iter: int = HANKEL_RSVD_POWER_ITERS,
    seed: int = SEED,
) -> torch.Tensor:
    """
    SVD randomizado batelado na GPU (Halko, Martinsson & Tropp, 2011) com
    iteração de subespaço (power iterations) e ortogonalização QR estável.
    Complexidade: O(M * I * J * (q + p)) dominada por cuBLAS bmm.
    """
    M, I, J = H.shape
    l = min(top_q + oversample, I, J)
    gen = torch.Generator(device=H.device)
    gen.manual_seed(seed)
    Omega = torch.randn((M, J, l), generator=gen, device=H.device, dtype=H.dtype)

    Y = torch.bmm(H, Omega)  # (M, I, l)
    for _ in range(n_iter):
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        Z = torch.bmm(H.transpose(1, 2), Q)
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = torch.bmm(H, Qz)

    Q, _ = torch.linalg.qr(Y, mode="reduced")      # (M, I, l)
    B_proj = torch.bmm(Q.transpose(1, 2), H)       # (M, l, J)
    S = torch.linalg.svdvals(B_proj)               # (M, l)
    return S[:, :top_q]


# =============================================================================
# EXTRAÇÃO DE ATRIBUTOS DO MÉTODO A — CONFIGURAÇÕES (h), (i), (j), (l) (100% GPU)
# =============================================================================

def reamostrar_v1_para_233_gpu(v1: torch.Tensor, w_exam: torch.Tensor) -> torch.Tensor:
    """
    Reamostra batimentos representativos de comprimento variável w_exam para
    W_FIXED = 233 amostras via interpolação linear 100% na GPU (usado apenas se
    a janela adaptativa for selecionada). Se w_exam == 233, retorna v1 sem alteração.
    """
    N, K, W = v1.shape
    if W == W_FIXED and bool((w_exam == W_FIXED).all().item()):
        return v1

    device = v1.device
    u = torch.linspace(0.0, 1.0, W_FIXED, device=device, dtype=v1.dtype)[None, :]  # (1, 233)
    x_pos = u * (w_exam.to(v1.dtype) - 1.0).clamp(min=1.0)[:, None]                # (N, 233)
    x0 = x_pos.floor().to(torch.int64).clamp(0, W - 1)
    x1 = (x0 + 1).clamp(0, W - 1)
    alpha = (x_pos - x0.to(v1.dtype))[:, None, :]                                  # (N, 1, 233)

    v0 = v1.gather(2, x0[:, None, :].expand(N, K, W_FIXED))
    v1_hi = v1.gather(2, x1[:, None, :].expand(N, K, W_FIXED))
    out = (1.0 - alpha) * v0 + alpha * v1_hi
    return out / out.norm(dim=-1, keepdim=True).clamp(min=1e-12)


def extrair_atributos_h_i_l_gpu(
    Pa: torch.Tensor,
    S: torch.Tensor,
    v1_tilde: torch.Tensor,
    u1: torch.Tensor,
    w_exam: torch.Tensor,
    r_pos: torch.Tensor,
    fs: float = FS_HZ,
) -> Dict[str, torch.Tensor]:
    """
    Extrai 100% na GPU os atributos do Método A derivados de Pa e v1_tilde:
      - (h)       : 8 atributos / derivação (sigmas norm., razão energia 1º comp., entropia singular)
      - (i_raw)   : 233 amostras / derivação (batimento representativo padronizado)
      - (i_morph) : 14 atributos / derivação (morfologia P, QRS, ST-T, momentos e bandas PSD de v1)
      - (l)       : 14 atributos / derivação (ASVC Seção 3.5 + índices atriais DF/SC/curtose Seção 5.2)
    """
    N, K, B, W = Pa.shape
    device = Pa.device

    # ---- Configuração (h): espectro singular de Pa ----
    s_sum = S.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    s_norm = S / s_sum                                         # (N, K, 6)
    e = S * S
    e_tot = e.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    p_e = e / e_tot                                            # (N, K, 6)
    e1_ratio = p_e[..., 0:1]                                   # (N, K, 1)
    s_ent = -(p_e * torch.log(p_e.clamp(min=1e-12))).sum(dim=-1, keepdim=True) / math.log(B)
    feat_h = torch.cat([s_norm, e1_ratio, s_ent], dim=-1).reshape(N, -1)  # (N, 8*K)

    # ---- Configuração (i_raw): batimento representativo padronizado ----
    v1_233 = reamostrar_v1_para_233_gpu(v1_tilde, w_exam)      # (N, K, 233)
    feat_i_raw = v1_233.reshape(N, -1)                         # (N, 233*K)

    # ---- Configuração (i_morph): descritores morfológicos e espectrais de v1_tilde ----
    # Máscaras temporais relativas ao pico R dentro da janela nativa
    t_idx = torch.arange(W, device=device)[None, :]            # (1, W)
    dt_ms = (t_idx - r_pos[:, None]).to(torch.float32) * (1000.0 / fs)  # (N, W)
    in_w = t_idx < w_exam[:, None]

    m_p = (in_w & (dt_ms >= -250.0) & (dt_ms <= -60.0))[:, None, :]     # Região onda P
    m_qrs = (in_w & (dt_ms >= -50.0) & (dt_ms <= 50.0))[:, None, :]     # Região QRS
    m_stt = (in_w & (dt_ms >= 60.0) & (dt_ms <= 330.0))[:, None, :]     # Região ST-T
    m_all = in_w[:, None, :]

    v_sq = v1_tilde * v1_tilde                                 # ||v1_tilde||^2 == 1
    e_p = (v_sq * m_p).sum(dim=-1, keepdim=True)
    e_qrs = (v_sq * m_qrs).sum(dim=-1, keepdim=True)
    e_stt = (v_sq * m_stt).sum(dim=-1, keepdim=True)
    ratio_p_qrs = e_p / e_qrs.clamp(min=1e-6)

    p_abs = v1_tilde.abs() * m_p
    p_max_abs = p_abs.amax(dim=-1, keepdim=True)
    p_mean_abs = p_abs.sum(dim=-1, keepdim=True) / m_p.sum(dim=-1, keepdim=True).clamp(min=1).to(v1_tilde.dtype)
    stt_max_abs = (v1_tilde.abs() * m_stt).amax(dim=-1, keepdim=True)

    # Largura efetiva do QRS (fração de amostras na zona QRS acima de 25% do pico R)
    qrs_peak = (v1_tilde.abs() * m_qrs).amax(dim=-1, keepdim=True).clamp(min=1e-6)
    qrs_width_frac = ((v1_tilde.abs() >= 0.25 * qrs_peak) & m_qrs).sum(dim=-1, keepdim=True).to(v1_tilde.dtype) / m_qrs.sum(dim=-1, keepdim=True).clamp(min=1).to(v1_tilde.dtype)

    # Momentos estatísticos e taxa de cruzamento por zero de v1_tilde
    cnt_all = m_all.sum(dim=-1, keepdim=True).clamp(min=1).to(v1_tilde.dtype)
    mu_v = (v1_tilde * m_all).sum(dim=-1, keepdim=True) / cnt_all
    dv = (v1_tilde - mu_v) * m_all
    var_v = (dv * dv).sum(dim=-1, keepdim=True) / cnt_all
    sd_v = torch.sqrt(var_v.clamp(min=1e-12))
    skew_v = ((dv / sd_v) ** 3 * m_all).sum(dim=-1, keepdim=True) / cnt_all
    kurt_v = ((dv / sd_v) ** 4 * m_all).sum(dim=-1, keepdim=True) / cnt_all

    zcr = (((v1_tilde[..., 1:] * v1_tilde[..., :-1]) < 0.0) & m_all[..., 1:]).sum(dim=-1, keepdim=True).to(v1_tilde.dtype) / cnt_all

    # Potência espectral relativa de v1_tilde nas 4 bandas do ECG (0,5–40 Hz)
    n_fft_v = 512
    psd_v = torch.fft.rfft(v1_tilde * m_all, n=n_fft_v, dim=-1).abs().square()
    f_v = torch.fft.rfftfreq(n_fft_v, d=1.0 / fs).to(device)
    bm_v_tot = (f_v >= 0.5) & (f_v <= 40.0)
    tot_pv = psd_v[..., bm_v_tot].sum(dim=-1, keepdim=True).clamp(min=1e-12)
    band_v_feats = []
    for f1, f2 in [(0.5, 4.0), (4.0, 10.0), (10.0, 25.0), (25.0, 40.0)]:
        bm = (f_v >= f1) & (f_v < f2)
        band_v_feats.append(psd_v[..., bm].sum(dim=-1, keepdim=True) / tot_pv)

    feat_i_morph = torch.cat(
        [e_p, e_qrs, e_stt, ratio_p_qrs, p_max_abs, p_mean_abs, stt_max_abs,
         qrs_width_frac, skew_v, kurt_v, zcr] + band_v_feats,
        dim=-1,
    ).reshape(N, -1)  # (N, 15*K)

    # ---- Configuração (l): inspirados na Seção 3.5 (ASVC) e Seção 5.2 (DF/SC/curtose) ----
    # Energia relativa dos componentes 2..6 e somas atriais 2..3, 2..4
    e_2_to_6 = p_e[..., 1:6]                                   # (N, K, 5)
    e_2_3 = p_e[..., 1:3].sum(dim=-1, keepdim=True)            # (N, K, 1)
    e_2_4 = p_e[..., 1:4].sum(dim=-1, keepdim=True)            # (N, K, 1)

    # Resíduo após cancelamento do 1º componente (QRST): R_AA = Pa - u1 (u1^T Pa)
    proj1 = torch.matmul(u1.unsqueeze(-1), torch.matmul(u1.unsqueeze(-2), Pa))  # (N, K, B, W)
    R_aa = Pa - proj1
    pa_sq_tot = (Pa * Pa).sum(dim=(-2, -1)).clamp(min=1e-12)                    # (N, K)
    raa_sq = R_aa * R_aa
    raa_e_tot = (raa_sq.sum(dim=(-2, -1)) / pa_sq_tot).unsqueeze(-1)            # (N, K, 1)
    raa_e_p = ((raa_sq * m_p.unsqueeze(2)).sum(dim=(-2, -1)) / pa_sq_tot).unsqueeze(-1)
    raa_e_stt = ((raa_sq * m_stt.unsqueeze(2)).sum(dim=(-2, -1)) / pa_sq_tot).unsqueeze(-1)

    # Índices espectrais atriais do resíduo R_AA (Oliveira, Seção 5.2, Eq. 5.1–5.2)
    n_fft_r = 1024
    S_r = torch.fft.rfft(R_aa, n=n_fft_r, dim=-1)              # (N, K, B, F) complexo
    f_r = torch.fft.rfftfreq(n_fft_r, d=1.0 / fs).to(device)
    psd_r = (S_r.real * S_r.real + S_r.imag * S_r.imag).mean(dim=2)  # (N, K, F) média nos 6 batimentos

    bm_05_40 = (f_r >= 0.5) & (f_r <= 40.0)
    bm_3_9 = (f_r >= 3.0) & (f_r <= 9.0)
    tot_pr = psd_r[..., bm_05_40].sum(dim=-1, keepdim=True).clamp(min=1e-12)
    aa_band_ratio = psd_r[..., bm_3_9].sum(dim=-1, keepdim=True) / tot_pr

    # Frequência dominante (DF) em 3–9 Hz
    psd_aa_band = psd_r[..., bm_3_9]
    f_aa_band = f_r[bm_3_9]
    df_idx = psd_aa_band.argmax(dim=-1)                        # (N, K)
    df_hz = f_aa_band[df_idx].unsqueeze(-1)                    # (N, K, 1)

    # Concentração espectral (SC, Eq. 5.1: potência em [0.82*DF, 1.17*DF] / potência total)
    in_sc_band = (f_r[None, None, :] >= 0.82 * df_hz) & (f_r[None, None, :] <= 1.17 * df_hz)
    sc_val = (psd_r * in_sc_band).sum(dim=-1, keepdim=True) / tot_pr

    # Curtose espectral complexa não-circular (Eq. 5.2 da tese), média nos 6 batimentos
    S_sub = S_r[..., bm_05_40]
    abs2 = S_sub.real * S_sub.real + S_sub.imag * S_sub.imag
    m2 = abs2.mean(dim=-1)
    m4 = (abs2 * abs2).mean(dim=-1)
    s2_re = (S_sub.real * S_sub.real - S_sub.imag * S_sub.imag).mean(dim=-1)
    s2_im = (2.0 * S_sub.real * S_sub.imag).mean(dim=-1)
    kappa_beats = (m4 - 2.0 * m2 * m2 - (s2_re * s2_re + s2_im * s2_im)) / (m2 * m2).clamp(min=1e-12)
    kappa_mean = kappa_beats.mean(dim=2, keepdim=True)         # (N, K, 1)

    feat_l = torch.cat(
        [e_2_to_6, e_2_3, e_2_4, raa_e_tot, raa_e_p, raa_e_stt,
         df_hz, sc_val, aa_band_ratio, kappa_mean],
        dim=-1,
    ).reshape(N, -1)  # (N, 14*K)

    return {
        "h": torch.nan_to_num(feat_h, nan=0.0, posinf=0.0, neginf=0.0),
        "i_raw": torch.nan_to_num(feat_i_raw, nan=0.0, posinf=0.0, neginf=0.0),
        "i_morph": torch.nan_to_num(feat_i_morph, nan=0.0, posinf=0.0, neginf=0.0),
        "l": torch.nan_to_num(feat_l, nan=0.0, posinf=0.0, neginf=0.0),
    }


def sintetizar_atributos_j_de_svals_gpu(
    svals_hankel: torch.Tensor,
    frob_sq: torch.Tensor,
    n_exams: int,
    n_leads: int,
) -> torch.Tensor:
    """
    A partir dos top-20 valores singulares de cada matriz de Hankel (M, 20) e
    sua energia total ||H||_F^2 (M,), gera os 28 atributos da configuração (j)
    por derivação, 100% na GPU.
    """
    S = svals_hankel.reshape(n_exams, n_leads, -1)          # (N, K, 20)
    frob = torch.sqrt(frob_sq.reshape(n_exams, n_leads, 1).clamp(min=1e-12))
    s_norm = S / frob                                       # (N, K, 20)

    e = S * S
    e_tot = frob_sq.reshape(n_exams, n_leads, 1).clamp(min=1e-12)
    cum_e2 = e[..., :2].sum(dim=-1, keepdim=True) / e_tot
    cum_e5 = e[..., :5].sum(dim=-1, keepdim=True) / e_tot
    cum_e10 = e[..., :10].sum(dim=-1, keepdim=True) / e_tot
    cum_e20 = e[..., :20].sum(dim=-1, keepdim=True) / e_tot

    s1 = S[..., 0:1].clamp(min=1e-12)
    r_2_1 = S[..., 1:2] / s1
    r_5_1 = S[..., 4:5] / s1
    r_10_1 = S[..., 9:10] / s1

    p_top = e / e.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    ent_top = -(p_top * torch.log(p_top.clamp(min=1e-12))).sum(dim=-1, keepdim=True) / math.log(S.shape[-1])

    feat_j = torch.cat(
        [s_norm, cum_e2, cum_e5, cum_e10, cum_e20, r_2_1, r_5_1, r_10_1, ent_top],
        dim=-1,
    ).reshape(n_exams, -1)  # (N, 28*K)
    return torch.nan_to_num(feat_j, nan=0.0, posinf=0.0, neginf=0.0)


def extrair_atributos_j_lote_gpu(
    sig_full: torch.Tensor,
    r_peaks: torch.Tensor,
    method: str,
) -> torch.Tensor:
    """
    Extrai os atributos (j) (valores singulares da matriz de Hankel do trecho de
    5 RRIs [r_0 : r_5+1]) 100% na GPU, agrupando por comprimento em sub-lotes que
    respeitam o orçamento HANKEL_MAX_GPU_BYTES.
    """
    N, T, K = sig_full.shape
    device = sig_full.device
    r0 = r_peaks[:, 0]
    r5 = r_peaks[:, -1]
    lengths = (r5 - r0 + 1).clamp(min=40)

    # Ordena por comprimento para minimizar padding na matriz de Hankel
    order = torch.argsort(lengths)
    len_sorted = lengths[order]
    r0_sorted = r0[order]
    sig_sorted = sig_full[order]  # (N, T, K)

    out_svals = torch.empty((N, K, HANKEL_TOP_Q), dtype=torch.float32, device=device)
    out_frob = torch.empty((N, K), dtype=torch.float32, device=device)

    idx = 0
    while idx < N:
        # Escolhe dinamicamente o tamanho do sub-lote respeitando o limite de VRAM
        L_peek = int(len_sorted[min(idx + 31, N - 1)].item())
        I_est = L_peek // 2
        J_est = L_peek - I_est + 1
        bytes_per_exam = max(K * I_est * J_est * 4, 1)
        bs = max(1, min(64, int(HANKEL_MAX_GPU_BYTES // bytes_per_exam)))
        end = min(idx + bs, N)

        L_sub = len_sorted[idx:end]
        L_max = int(L_sub.max().item())
        B_sub = end - idx

        t_grid = torch.arange(L_max, device=device)[None, :]
        g_pos = (r0_sorted[idx:end, None] + t_grid).clamp(0, T - 1)
        valid_t = t_grid < L_sub[:, None]

        seg_sub = sig_sorted[idx:end].gather(1, g_pos.unsqueeze(2).expand(B_sub, L_max, K))
        seg_sub = (seg_sub * valid_t.unsqueeze(2)).permute(0, 2, 1).contiguous()  # (B_sub, K, L_max)

        H, frob_sq = construir_hankel_lote_gpu(seg_sub, L_sub)
        if method == "svd":
            svals = hankel_svdvals_completo_gpu(H, HANKEL_TOP_Q)
        elif method == "gram_eigh":
            svals = hankel_svdvals_gram_eigh_gpu(H, HANKEL_TOP_Q)
        elif method == "rsvd":
            svals = hankel_svdvals_randomizado_gpu(H, HANKEL_TOP_Q)
        else:
            raise ValueError(f"Método Hankel SVD inválido: {method}")

        out_svals[idx:end] = svals.reshape(B_sub, K, HANKEL_TOP_Q)
        out_frob[idx:end] = frob_sq.reshape(B_sub, K)
        idx = end

    # Restaura ordem original do lote
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(N, device=device)
    svals_orig = out_svals[inv_order]
    frob_orig = out_frob[inv_order]
    return sintetizar_atributos_j_de_svals_gpu(svals_orig, frob_orig, N, K)


# =============================================================================
# BENCHMARK GPU: ALTERNATIVAS AO SVD COMPLETO (BATIMENTOS E MATRIZ DE HANKEL)
# =============================================================================

def executar_benchmarks_svd_gpu(
    sig_sample: torch.Tensor,
    r_peaks_sample: torch.Tensor,
    win_len_sample: torch.Tensor,
    k2_indices: List[int],
    device: torch.device,
) -> Tuple[str, str, pd.DataFrame]:
    """
    Compara na GPU (velocidade + equivalência numérica):
      1) SVD de batimentos (6x233): svd completo vs. eigh(Gram 6x6) vs. iteração de potência
      2) SVD da matriz de Hankel (I x J): svdvals vs. eigvalsh(Gram) vs. SVD randomizado
    """
    print("\n" + "=" * 90)
    print("BENCHMARK GPU — ALTERNATIVAS AO SVD COMPLETO (BATIMENTOS 6xW E MATRIZ DE HANKEL)")
    print("=" * 90)

    k2_t = torch.tensor(k2_indices, dtype=torch.long, device=device)
    sig_k2 = sig_sample.index_select(2, k2_t)

    # --- 1) Benchmark SVD de batimentos (6 x 233) ---
    P_b, w_b, _ = segmentar_batimentos_gpu(
        sig_k2[:BENCH_BEAT_N], r_peaks_sample[:BENCH_BEAT_N], win_len_sample[:BENCH_BEAT_N], mode="fixa"
    )
    Pa_b, _ = alinhar_batimentos_correlacao_cruzada_gpu(P_b, w_b)

    # Referência exata em float64 na GPU
    S_ref64, v1_ref64, _ = beat_svd_completo_gpu(Pa_b.to(torch.float64))
    S_ref = S_ref64.to(torch.float32)
    v1_ref = v1_ref64.to(torch.float32)

    def _cronometrar(fn) -> Tuple[float, tuple]:
        out = fn()
        torch.cuda.synchronize(device)
        tempos = []
        for _ in range(BENCH_REPEATS):
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            out = fn()
            ev1.record()
            torch.cuda.synchronize(device)
            tempos.append(ev0.elapsed_time(ev1))
        return float(torch.tensor(tempos, device=device).median().item()), out

    t_bsvd, (S_svd, v1_svd, _) = _cronometrar(lambda: beat_svd_completo_gpu(Pa_b))
    t_bgram, (S_gram, v1_gram, _) = _cronometrar(lambda: beat_svd_gram_eigh_gpu(Pa_b))
    t_bpow, (s1_pow, v1_pow, _) = _cronometrar(lambda: beat_svd_power_iter_gpu(Pa_b, POWER_ITER_STEPS))

    err_s_svd = ((S_svd - S_ref).abs() / S_ref.clamp(min=1e-6)).mean().item()
    err_v_svd = (1.0 - (v1_svd * v1_ref).sum(dim=-1).abs()).max().item()
    err_s_gram = ((S_gram - S_ref).abs() / S_ref.clamp(min=1e-6)).mean().item()
    err_v_gram = (1.0 - (v1_gram * v1_ref).sum(dim=-1).abs()).max().item()
    err_s1_pow = ((s1_pow - S_ref[..., 0]).abs() / S_ref[..., 0].clamp(min=1e-6)).mean().item()
    err_v_pow = (1.0 - (v1_pow * v1_ref).sum(dim=-1).abs()).max().item()

    # Escolhe entre svd e gram_eigh (ambos entregam todos os 6 valores singulares para Método A + v1 para Método C)
    beat_method = "gram_eigh" if (t_bgram < t_bsvd and err_v_gram < 1e-4) else "svd"

    # --- 2) Benchmark SVD da matriz de Hankel (top-20 valores singulares) ---
    sig_h = sig_k2[:BENCH_HANKEL_N]
    rp_h = r_peaks_sample[:BENCH_HANKEL_N]
    r0_h = rp_h[:, 0]
    len_h = (rp_h[:, -1] - r0_h + 1).clamp(min=40)
    # Pega 32 segmentos de comprimento representativo (perto da mediana) para benchmark justo
    order_h = torch.argsort(len_h)
    mid_slice = order_h[BENCH_HANKEL_N // 2 - 16 : BENCH_HANKEL_N // 2 + 16]
    L_sub = len_h[mid_slice]
    L_max = int(L_sub.max().item())
    t_g = torch.arange(L_max, device=device)[None, :]
    g_p = (r0_h[mid_slice, None] + t_g).clamp(0, sig_h.shape[1] - 1)
    seg_sub = (sig_h[mid_slice].gather(1, g_p.unsqueeze(2).expand(32, L_max, 2)) * (t_g < L_sub[:, None]).unsqueeze(2)).permute(0, 2, 1).contiguous()
    H_bench, _ = construir_hankel_lote_gpu(seg_sub, L_sub)

    t_hsvd, Sh_svd = _cronometrar(lambda: hankel_svdvals_completo_gpu(H_bench, HANKEL_TOP_Q))
    t_hgram, Sh_gram = _cronometrar(lambda: hankel_svdvals_gram_eigh_gpu(H_bench, HANKEL_TOP_Q))
    t_hrsvd, Sh_rsvd = _cronometrar(lambda: hankel_svdvals_randomizado_gpu(H_bench, HANKEL_TOP_Q))

    err_hg_mean = ((Sh_gram - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).mean().item()
    err_hg_max = ((Sh_gram - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).max().item()
    err_hr_mean = ((Sh_rsvd - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).mean().item()
    err_hr_max = ((Sh_rsvd - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).max().item()

    # Escolhe o algoritmo de Hankel SVD mais rápido dentro da tolerância de equivalência
    hankel_cands = [
        ("svd", t_hsvd, 0.0),
        ("gram_eigh", t_hgram, err_hg_mean),
        ("rsvd", t_hrsvd, err_hr_mean),
    ]
    hankel_valid = [c for c in hankel_cands if c[2] <= HANKEL_RSVD_RELERR_TOL]
    hankel_method = min(hankel_valid, key=lambda c: c[1])[0]

    rows = [
        {
            "etapa": f"SVD Batimentos (6x233, {BENCH_BEAT_N}x2)",
            "algoritmo": "torch.linalg.svd (completo)",
            "tempo_ms": round(t_bsvd, 3),
            "speedup_vs_svd": 1.00,
            "erro_rel_sigma_medio": f"{err_s_svd:.2e}",
            "erro_v1_cos_max": f"{err_v_svd:.2e}",
            "nota": "ESCOLHIDO" if beat_method == "svd" else "Referência exata",
        },
        {
            "etapa": f"SVD Batimentos (6x233, {BENCH_BEAT_N}x2)",
            "algoritmo": "eigh(Matriz de Gram 6x6)",
            "tempo_ms": round(t_bgram, 3),
            "speedup_vs_svd": round(t_bsvd / max(t_bgram, 1e-6), 2),
            "erro_rel_sigma_medio": f"{err_s_gram:.2e}",
            "erro_v1_cos_max": f"{err_v_gram:.2e}",
            "nota": "ESCOLHIDO (todos os 6 sigmas + v1)" if beat_method == "gram_eigh" else "Alternativa",
        },
        {
            "etapa": f"SVD Batimentos (6x233, {BENCH_BEAT_N}x2)",
            "algoritmo": f"Iteração de potência ({POWER_ITER_STEPS} it.)",
            "tempo_ms": round(t_bpow, 3),
            "speedup_vs_svd": round(t_bsvd / max(t_bpow, 1e-6), 2),
            "erro_rel_sigma_medio": f"{err_s1_pow:.2e} (só σ1)",
            "erro_v1_cos_max": f"{err_v_pow:.2e}",
            "nota": "Só 1º componente (insuficiente p/ h e l)",
        },
        {
            "etapa": f"SVD Hankel ({H_bench.shape[1]}x{H_bench.shape[2]}, 32x2)",
            "algoritmo": "torch.linalg.svdvals (completo)",
            "tempo_ms": round(t_hsvd, 3),
            "speedup_vs_svd": 1.00,
            "erro_rel_sigma_medio": "0.00e+00",
            "erro_v1_cos_max": "—",
            "nota": "ESCOLHIDO" if hankel_method == "svd" else "Referência exata",
        },
        {
            "etapa": f"SVD Hankel ({H_bench.shape[1]}x{H_bench.shape[2]}, 32x2)",
            "algoritmo": "eigvalsh(Gram H@H^T)",
            "tempo_ms": round(t_hgram, 3),
            "speedup_vs_svd": round(t_hsvd / max(t_hgram, 1e-6), 2),
            "erro_rel_sigma_medio": f"{err_hg_mean:.2e} (max {err_hg_max:.2e})",
            "erro_v1_cos_max": "—",
            "nota": "ESCOLHIDO" if hankel_method == "gram_eigh" else "Alternativa",
        },
        {
            "etapa": f"SVD Hankel ({H_bench.shape[1]}x{H_bench.shape[2]}, 32x2)",
            "algoritmo": f"SVD Randomizado (q={HANKEL_TOP_Q}, p={HANKEL_RSVD_OVERSAMPLE}, it={HANKEL_RSVD_POWER_ITERS})",
            "tempo_ms": round(t_hrsvd, 3),
            "speedup_vs_svd": round(t_hsvd / max(t_hrsvd, 1e-6), 2),
            "erro_rel_sigma_medio": f"{err_hr_mean:.2e} (max {err_hr_max:.2e})",
            "erro_v1_cos_max": "—",
            "nota": "ESCOLHIDO" if hankel_method == "rsvd" else "Alternativa",
        },
    ]

    df_bench = pd.DataFrame(rows)
    print(df_bench.to_string(index=False))
    print(f"\n[BENCHMARK] Algoritmos fixados: Batimentos = '{beat_method}' | Hankel = '{hankel_method}'")
    print("=" * 90 + "\n")
    return beat_method, hankel_method, df_bench


# =============================================================================
# ENSAIO PILOTO DAS DIVERGÊNCIAS DA FASE 3 (FIXA vs. ADAPTATIVA; K=2 vs. K=12)
# =============================================================================

def _avaliar_logreg_gpu(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    l2_reg: float = 10.0,
) -> Tuple[float, float]:
    """Regressão Logística L2 balanceada (L-BFGS) + F1 e AUC-ROC exatos 100% GPU."""
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd

    n_tr, d = X_tr_n.shape
    y_f = y_tr.to(torch.float32)
    n_pos = y_f.sum().clamp(min=1.0)
    n_neg = (n_tr - n_pos).clamp(min=1.0)
    sample_w = torch.where(y_tr == 1, n_tr / (2.0 * n_pos), n_tr / (2.0 * n_neg))

    w = torch.zeros(d, device=X_tr.device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, device=X_tr.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X_tr_n @ w + b
        loss = F.binary_cross_entropy_with_logits(logits, y_f, weight=sample_w, reduction="mean")
        loss = loss + (0.5 * l2_reg / n_tr) * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        probs = torch.sigmoid(X_va_n @ w + b)
        preds = (probs >= 0.5).to(torch.int64)
        tp = ((preds == 1) & (y_va == 1)).sum().to(torch.float32)
        fp = ((preds == 1) & (y_va == 0)).sum().to(torch.float32)
        fn = ((preds == 0) & (y_va == 1)).sum().to(torch.float32)
        f1 = (2.0 * tp / (2.0 * tp + fp + fn).clamp(min=1e-12)).item()

        order = torch.argsort(probs)
        y_sorted = y_va[order].to(torch.float32)
        n_p = y_sorted.sum().clamp(min=1.0)
        n_n = (y_sorted.numel() - n_p).clamp(min=1.0)
        ranks = torch.arange(1, y_sorted.numel() + 1, device=X_tr.device, dtype=torch.float32)
        auc = ((ranks[y_sorted == 1.0].sum() - n_p * (n_p + 1.0) / 2.0) / (n_p * n_n)).item()
    return f1, auc


def executar_piloto_divergencias_fase3(
    sig_pilot: torch.Tensor,
    r_peaks_pilot: torch.Tensor,
    win_len_pilot: torch.Tensor,
    rri_pilot: torch.Tensor,
    y_pilot: torch.Tensor,
    pcode_pilot: torch.Tensor,
    k2_indices: List[int],
    beat_method: str,
    hankel_method: str,
    device: torch.device,
) -> Tuple[str, int, pd.DataFrame]:
    """
    Avalia as 2 divergências da Fase 3 no subconjunto piloto (pilot_train / pilot_val):
      1) Segmentação dos batimentos: fixa (Silvan) vs. adaptativa (Oliveira, Seção 3.5)
      2) Número de derivações: K=2 (DII, V1 — TCCs) vs. K=12 (Oliveira)
    """
    print("=" * 90)
    print("ENSAIO PILOTO — DIVERGÊNCIAS DA FASE 3 (JANELA FIXA vs. ADAPTATIVA; K=2 vs. K=12)")
    print("=" * 90)

    k2_t = torch.tensor(k2_indices, dtype=torch.long, device=device)
    m_tr = pcode_pilot == 1
    m_va = pcode_pilot == 2
    svd_fn = beat_svd_gram_eigh_gpu if beat_method == "gram_eigh" else beat_svd_completo_gpu

    combinacoes = [
        ("fixa",       2,  "Silvan (2026) / Braz (2025)"),
        ("adaptativa", 2,  "Oliveira (2020) janela + TCCs K=2"),
        ("fixa",       12, "Silvan (2026) janela + Oliveira (2020) K=12"),
        ("adaptativa", 12, "Oliveira (2020), Seção 3.5 + Cap. 5–6"),
    ]

    registros = []
    for win_mode, k_leads, origem in combinacoes:
        x_use = sig_pilot.index_select(2, k2_t) if k_leads == 2 else sig_pilot
        N_p = x_use.shape[0]

        # Cronometra extração completa do Método A (segmentação + alinhamento + beat SVD + Hankel SVD)
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()

        h_chunks, im_chunks, l_chunks = [], [], []
        bs_p = 128 if (win_mode == "adaptativa" and k_leads == 12) else BEAT_BATCH_SIZE
        for s0 in range(0, N_p, bs_p):
            s1 = min(s0 + bs_p, N_p)
            P, w_ex, r_pos = segmentar_batimentos_gpu(
                x_use[s0:s1], r_peaks_pilot[s0:s1], win_len_pilot[s0:s1], mode=win_mode
            )
            Pa, _ = alinhar_batimentos_correlacao_cruzada_gpu(P, w_ex)
            S, v1_t, u1 = svd_fn(Pa)
            feats = extrair_atributos_h_i_l_gpu(Pa, S, v1_t, u1, w_ex, r_pos, FS_HZ)
            h_chunks.append(feats["h"])
            im_chunks.append(feats["i_morph"])
            l_chunks.append(feats["l"])

        feat_h = torch.cat(h_chunks, dim=0)
        feat_im = torch.cat(im_chunks, dim=0)
        feat_l = torch.cat(l_chunks, dim=0)
        feat_j = extrair_atributos_j_lote_gpu(x_use, r_peaks_pilot, method=hankel_method)

        ev1.record()
        torch.cuda.synchronize(device)
        tempo_ms = ev0.elapsed_time(ev1)

        # Avaliação 100% GPU: SVD isolado (h + i_morph + j + l) e RRIs + SVD
        X_svd = torch.cat([feat_h, feat_im, feat_j, feat_l], dim=1)
        X_rri_svd = torch.cat([rri_pilot, X_svd], dim=1)

        f1_svd, auc_svd = _avaliar_logreg_gpu(X_svd[m_tr], y_pilot[m_tr], X_svd[m_va], y_pilot[m_va])
        f1_comb, auc_comb = _avaliar_logreg_gpu(X_rri_svd[m_tr], y_pilot[m_tr], X_rri_svd[m_va], y_pilot[m_va])

        registros.append({
            "divergencia": "Janela batimento × Nº derivações (K)",
            "variante": f"{win_mode} | K={k_leads}",
            "win_mode": win_mode,
            "K_leads": k_leads,
            "trabalho_origem": origem,
            "n_atributos_svd": int(X_svd.shape[1]),
            "tempo_gpu_ms": round(tempo_ms, 1),
            "F1_svd_pct": round(100.0 * f1_svd, 2),
            "AUC_svd": round(auc_svd, 4),
            "F1_rri_svd_pct": round(100.0 * f1_comb, 2),
            "AUC_rri_svd": round(auc_comb, 4),
        })

    df_pil = pd.DataFrame(registros)

    # Aplica a Regra de Eficiência sobre (F1_rri_svd, AUC_rri_svd) com tolerâncias definidas
    best_f1 = df_pil["F1_rri_svd_pct"].max()
    best_auc = df_pil["AUC_rri_svd"].max()
    elegiveis = df_pil[
        (df_pil["F1_rri_svd_pct"] >= best_f1 - PILOT_TOL_F1_PP)
        & (df_pil["AUC_rri_svd"] >= best_auc - PILOT_TOL_AUC)
    ].copy()
    if len(elegiveis) == 0:
        # Se nenhuma atingir simultaneamente o topo de F1 e AUC, usa média combinada
        df_pil["_score"] = df_pil["F1_rri_svd_pct"] + 100.0 * df_pil["AUC_rri_svd"]
        best_sc = df_pil["_score"].max()
        elegiveis = df_pil[df_pil["_score"] >= best_sc - (PILOT_TOL_F1_PP + 100.0 * PILOT_TOL_AUC)].copy()

    min_t = elegiveis["tempo_gpu_ms"].min()
    empate = elegiveis[elegiveis["tempo_gpu_ms"] <= min_t * (1.0 + PILOT_TIME_TIE_PCT / 100.0)].copy()
    empate["_tie"] = empate["F1_rri_svd_pct"] + 100.0 * empate["AUC_rri_svd"] + 0.5 * empate["F1_svd_pct"]
    idx_win = empate["_tie"].idxmax()

    df_pil["escolha"] = ["ESCOLHIDA" if i == idx_win else "Descartada" for i in df_pil.index]
    df_pil = df_pil.drop(columns=[c for c in ["_score"] if c in df_pil.columns])

    cols_show = [
        "divergencia", "variante", "trabalho_origem", "tempo_gpu_ms",
        "F1_svd_pct", "AUC_svd", "F1_rri_svd_pct", "AUC_rri_svd", "escolha",
    ]
    print(df_pil[cols_show].to_string(index=False))

    win_mode_final = str(df_pil.loc[idx_win, "win_mode"])
    k_final = int(df_pil.loc[idx_win, "K_leads"])
    print(
        f"\n[DECISÃO PILOTO FASE 3] Configuração fixada para o Método A: "
        f"janela='{win_mode_final}' | K={k_final} derivações.\n"
        f"(Obs.: os batimentos representativos v1_tilde serão salvos para todas as 12 derivações "
        f"para permitir avaliar K=2 vs. K=12 no Método C na Fase 4.)"
    )
    print("=" * 90 + "\n")
    return win_mode_final, k_final, df_pil


# =============================================================================
# NOMES DAS COLUNAS DE ATRIBUTOS (RASTREABILIDADE PARA FASE 5)
# =============================================================================

def gerar_nomes_atributos(lead_names_svd: List[str]) -> Dict[str, List[str]]:
    nomes_h, nomes_iraw, nomes_imorph, nomes_j, nomes_l = [], [], [], [], []
    for ld in lead_names_svd:
        nomes_h.extend([f"{ld}_svd_s{i}_norm" for i in range(1, N_BEATS + 1)])
        nomes_h.extend([f"{ld}_svd_e1_ratio", f"{ld}_svd_s_entropy"])

        nomes_iraw.extend([f"{ld}_v1_t{t:03d}" for t in range(W_FIXED)])

        nomes_imorph.extend([
            f"{ld}_v1_e_P", f"{ld}_v1_e_QRS", f"{ld}_v1_e_STT", f"{ld}_v1_ratio_P_QRS",
            f"{ld}_v1_P_max_abs", f"{ld}_v1_P_mean_abs", f"{ld}_v1_STT_max_abs",
            f"{ld}_v1_QRS_width_frac", f"{ld}_v1_skew", f"{ld}_v1_kurt", f"{ld}_v1_zcr",
            f"{ld}_v1_psd_0p5_4", f"{ld}_v1_psd_4_10", f"{ld}_v1_psd_10_25", f"{ld}_v1_psd_25_40",
        ])

        nomes_j.extend([f"{ld}_hankel_s{q:02d}_norm" for q in range(1, HANKEL_TOP_Q + 1)])
        nomes_j.extend([
            f"{ld}_hankel_cum_e2", f"{ld}_hankel_cum_e5", f"{ld}_hankel_cum_e10",
            f"{ld}_hankel_cum_e20", f"{ld}_hankel_r_s2_s1", f"{ld}_hankel_r_s5_s1",
            f"{ld}_hankel_r_s10_s1", f"{ld}_hankel_top20_entropy",
        ])

        nomes_l.extend([f"{ld}_asvc_e{i}_rel" for i in range(2, N_BEATS + 1)])
        nomes_l.extend([
            f"{ld}_asvc_e2_3", f"{ld}_asvc_e2_4",
            f"{ld}_asvc_res_e_tot", f"{ld}_asvc_res_e_P", f"{ld}_asvc_res_e_STT",
            f"{ld}_asvc_res_DF_hz", f"{ld}_asvc_res_SC",
            f"{ld}_asvc_res_aa_band_ratio", f"{ld}_asvc_res_spec_kurt",
        ])

    return {
        "h": nomes_h,
        "i_raw": nomes_iraw,
        "i_morph": nomes_imorph,
        "j": nomes_j,
        "l": nomes_l,
    }


# =============================================================================
# EXECUÇÃO PRINCIPAL DA FASE 3
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = configurar_gpu()

    if not FASE2_H5_PATH.exists():
        raise FileNotFoundError(f"Arquivo da Fase 2 não encontrado: {FASE2_H5_PATH}")

    with h5py.File(FASE2_H5_PATH, "r") as f2:
        n_total, n_samples, n_leads = f2["signals_filtered"].shape
        lead_names = json.loads(f2.attrs["lead_names"])
        r_peaks_all = f2["r_peaks_rel"][:]
        win_len_all = f2["win_len"][:]
        rri_5_all = f2["rri_5_sec"][:]
        exam_ids = f2["exam_id"][:]
        patient_ids = f2["patient_id"][:]
        af_all = f2["AF"][:]
        is_test_all = f2["is_test"][:]
        is_pilot_all = f2["is_pilot"][:]
        pilot_code_all = f2["pilot_code"][:]

        # Carrega subconjunto piloto (966 exames ≈ 180 MB) para benchmarks e piloto
        pilot_idx = np.nonzero(is_pilot_all == 1)[0]
        sig_pilot_np = np.asarray(f2["signals_filtered"][pilot_idx, :, :], dtype=np.float32)

    k2_indices = [lead_names.index(l) for l in LEADS_K2]
    print(
        f"Entrada Fase 2: {n_total:,} janelas válidas | shape=({n_total}, {n_samples}, {n_leads}) "
        f"| Piloto: {len(pilot_idx):,} exames"
    )

    sig_pilot_gpu = torch.from_numpy(sig_pilot_np).to(device)
    rp_pilot_gpu = torch.from_numpy(r_peaks_all[pilot_idx].astype(np.int64)).to(device)
    wl_pilot_gpu = torch.from_numpy(win_len_all[pilot_idx].astype(np.int64)).to(device)
    rri_pilot_gpu = torch.from_numpy(rri_5_all[pilot_idx].astype(np.float32)).to(device)
    y_pilot_gpu = torch.from_numpy(af_all[pilot_idx].astype(np.int64)).to(device)
    pc_pilot_gpu = torch.from_numpy(pilot_code_all[pilot_idx].astype(np.int64)).to(device)

    # 1) Benchmarks GPU das alternativas ao SVD completo
    beat_method, hankel_method, df_bench = executar_benchmarks_svd_gpu(
        sig_pilot_gpu, rp_pilot_gpu, wl_pilot_gpu, k2_indices, device
    )
    bench_csv = OUTPUT_DIR / "fase3_benchmark_svd_gpu.csv"
    df_bench.to_csv(bench_csv, index=False)

    # 2) Ensaio piloto das divergências da Fase 3 (janela fixa vs. adaptativa; K=2 vs. K=12)
    win_mode_final, k_svd_final, df_piloto = executar_piloto_divergencias_fase3(
        sig_pilot_gpu, rp_pilot_gpu, wl_pilot_gpu, rri_pilot_gpu, y_pilot_gpu, pc_pilot_gpu,
        k2_indices, beat_method, hankel_method, device
    )
    piloto_csv = OUTPUT_DIR / "fase3_piloto_divergencias_svd.csv"
    df_piloto.to_csv(piloto_csv, index=False)

    del sig_pilot_gpu, rp_pilot_gpu, wl_pilot_gpu, rri_pilot_gpu, y_pilot_gpu, pc_pilot_gpu
    torch.cuda.empty_cache()

    # 3) Extração completa dos 9.744 exames na GPU com a configuração vencedora
    lead_indices_svd = k2_indices if k_svd_final == 2 else list(range(n_leads))
    lead_names_svd = [lead_names[i] for i in lead_indices_svd]
    lead_svd_t = torch.tensor(lead_indices_svd, dtype=torch.long, device=device)
    svd_fn = beat_svd_gram_eigh_gpu if beat_method == "gram_eigh" else beat_svd_completo_gpu
    nomes_cols = gerar_nomes_atributos(lead_names_svd)

    # Comprimento máximo de v1_rep_all12 salvo (233 se fixa; até ADAP_W_CAP se adaptativa)
    v1_save_w = W_FIXED if win_mode_final == "fixa" else ADAP_W_CAP

    out_h5 = OUTPUT_DIR / "fase3_svd_resultados.hdf5"
    torch.cuda.reset_peak_memory_stats(device)
    t_total_0 = time.perf_counter()

    # Acumuladores de auditoria NaN/Inf 100% na GPU
    nan_inf_gpu = torch.zeros((), dtype=torch.int64, device=device)

    with h5py.File(FASE2_H5_PATH, "r") as f_in, h5py.File(out_h5, "w") as f_out:
        ds_in = f_in["signals_filtered"]

        # Batimentos representativos (todas as 12 derivações) para alimentar o Método C na Fase 4
        ds_v1_all12 = f_out.create_dataset(
            "v1_rep_all12",
            shape=(n_total, v1_save_w, n_leads),
            dtype=np.float32,
            chunks=(min(BEAT_BATCH_SIZE, n_total), v1_save_w, n_leads),
            compression=HDF5_COMPRESSION,
        )
        ds_v1_len = f_out.create_dataset("v1_rep_len", shape=(n_total,), dtype=np.int32)

        # Atributos do Método A (configurações h, i_raw, i_morph, j, l)
        ds_h = f_out.create_dataset("feat_h", shape=(n_total, len(nomes_cols["h"])), dtype=np.float32)
        ds_iraw = f_out.create_dataset("feat_i_raw", shape=(n_total, len(nomes_cols["i_raw"])), dtype=np.float32)
        ds_imorph = f_out.create_dataset("feat_i_morph", shape=(n_total, len(nomes_cols["i_morph"])), dtype=np.float32)
        ds_j = f_out.create_dataset("feat_j", shape=(n_total, len(nomes_cols["j"])), dtype=np.float32)
        ds_l = f_out.create_dataset("feat_l", shape=(n_total, len(nomes_cols["l"])), dtype=np.float32)

        # Metadados de alinhamento
        f_out.create_dataset("exam_id", data=exam_ids)
        f_out.create_dataset("patient_id", data=patient_ids)
        f_out.create_dataset("AF", data=af_all)
        f_out.create_dataset("is_test", data=is_test_all)
        f_out.create_dataset("is_pilot", data=is_pilot_all)
        f_out.create_dataset("pilot_code", data=pilot_code_all)

        f_out.attrs["fs_hz"] = FS_HZ
        f_out.attrs["lead_names_all12"] = json.dumps(lead_names)
        f_out.attrs["lead_names_svd"] = json.dumps(lead_names_svd)
        f_out.attrs["win_mode_chosen"] = win_mode_final
        f_out.attrs["k_svd_chosen"] = k_svd_final
        f_out.attrs["beat_svd_algorithm"] = beat_method
        f_out.attrs["hankel_svd_algorithm"] = hankel_method
        f_out.attrs["feature_names_json"] = json.dumps(nomes_cols)

        # --- Passagem 1: Batimentos + Alinhamento + SVD (h, i_raw, i_morph, l) + v1_all12 ---
        t_p1_0 = time.perf_counter()
        bs_pass1 = 128 if win_mode_final == "adaptativa" else BEAT_BATCH_SIZE

        for s0 in tqdm(range(0, n_total, bs_pass1), desc="Fase 3 (1/2): Beat SVD + v1 na GPU", unit="lote"):
            s1 = min(s0 + bs_pass1, n_total)
            x_np = np.asarray(ds_in[s0:s1, :, :], dtype=np.float32)
            x_gpu = torch.from_numpy(x_np).pin_memory().to(device, non_blocking=True)
            rp_gpu = torch.from_numpy(r_peaks_all[s0:s1].astype(np.int64)).to(device, non_blocking=True)
            wl_gpu = torch.from_numpy(win_len_all[s0:s1].astype(np.int64)).to(device, non_blocking=True)

            # Segmentação, alinhamento e SVD sobre todas as 12 derivações (rápido na GPU!)
            P_12, w_ex, r_pos = segmentar_batimentos_gpu(x_gpu, rp_gpu, wl_gpu, mode=win_mode_final)
            Pa_12, _ = alinhar_batimentos_correlacao_cruzada_gpu(P_12, w_ex)
            S_12, v1_12, u1_12 = svd_fn(Pa_12)

            # Salva batimento representativo de todas as 12 derivações: (B, W_save, 12)
            v1_t_save = v1_12.permute(0, 2, 1).contiguous()  # (B, W_cur, 12)
            if v1_t_save.shape[1] < v1_save_w:
                v1_t_save = F.pad(v1_t_save, (0, 0, 0, v1_save_w - v1_t_save.shape[1]))

            # Extrai atributos h, i_raw, i_morph, l nas derivações escolhidas pelo piloto (K=2 ou K=12)
            if k_svd_final == 12:
                Pa_s, S_s, v1_s, u1_s = Pa_12, S_12, v1_12, u1_12
            else:
                Pa_s = Pa_12.index_select(1, lead_svd_t)
                S_s = S_12.index_select(1, lead_svd_t)
                v1_s = v1_12.index_select(1, lead_svd_t)
                u1_s = u1_12.index_select(1, lead_svd_t)

            feats = extrair_atributos_h_i_l_gpu(Pa_s, S_s, v1_s, u1_s, w_ex, r_pos, FS_HZ)

            for tensor_chk in (v1_t_save, feats["h"], feats["i_raw"], feats["i_morph"], feats["l"]):
                nan_inf_gpu += (~torch.isfinite(tensor_chk)).sum()

            ds_v1_all12[s0:s1] = v1_t_save.cpu().numpy()
            ds_v1_len[s0:s1] = w_ex.cpu().numpy().astype(np.int32)
            ds_h[s0:s1] = feats["h"].cpu().numpy()
            ds_iraw[s0:s1] = feats["i_raw"].cpu().numpy()
            ds_imorph[s0:s1] = feats["i_morph"].cpu().numpy()
            ds_l[s0:s1] = feats["l"].cpu().numpy()

        torch.cuda.synchronize(device)
        tempo_p1 = time.perf_counter() - t_p1_0

        # --- Passagem 2: Valores singulares da Matriz de Hankel (configuração j) ---
        t_p2_0 = time.perf_counter()
        for s0 in tqdm(range(0, n_total, HANKEL_IO_CHUNK), desc="Fase 3 (2/2): Hankel SVD (j) na GPU", unit="bloco"):
            s1 = min(s0 + HANKEL_IO_CHUNK, n_total)
            x_np = np.asarray(ds_in[s0:s1, :, :], dtype=np.float32)
            if k_svd_final < n_leads:
                x_np = np.ascontiguousarray(x_np[:, :, lead_indices_svd])
            x_gpu = torch.from_numpy(x_np).pin_memory().to(device, non_blocking=True)
            rp_gpu = torch.from_numpy(r_peaks_all[s0:s1].astype(np.int64)).to(device, non_blocking=True)

            feat_j = extrair_atributos_j_lote_gpu(x_gpu, rp_gpu, method=hankel_method)
            nan_inf_gpu += (~torch.isfinite(feat_j)).sum()
            ds_j[s0:s1] = feat_j.cpu().numpy()

        torch.cuda.synchronize(device)
        tempo_p2 = time.perf_counter() - t_p2_0

    tempo_total = time.perf_counter() - t_total_0
    vram_pico_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    tam_mb = out_h5.stat().st_size / (1024 ** 2)
    n_nan_inf = int(nan_inf_gpu.item())

    print("\n" + "=" * 90)
    print("RESUMO DA FASE 3 — MÉTODO A (SVD) E BATIMENTO REPRESENTATIVO (100% GPU)")
    print("=" * 90)
    print(f"Decisões do piloto         : janela='{win_mode_final}' | K={k_svd_final} ({lead_names_svd})")
    print(f"Algoritmos GPU vencedores  : Beat SVD='{beat_method}' | Hankel SVD='{hankel_method}'")
    print(f"Tempo Passagem 1 (Beat SVD): {tempo_p1:.2f} s ({n_total / max(tempo_p1, 1e-6):.1f} exames/s)")
    print(f"Tempo Passagem 2 (Hankel)  : {tempo_p2:.2f} s ({n_total / max(tempo_p2, 1e-6):.1f} exames/s)")
    print(f"Tempo total (9.744 exames) : {tempo_total:.2f} s | Pico VRAM: {vram_pico_mb:.1f} MB")
    print(f"Arquivo salvo              : {out_h5} ({tam_mb:.1f} MB)")
    print(f"Auditoria NaN/Inf (GPU)    : {n_nan_inf} valores inválidos")
    print("\nDimensões dos conjuntos de atributos do Método A:")
    for cfg in ("h", "i_raw", "i_morph", "j", "l"):
        print(f"  - Config ({cfg:7s}): {len(nomes_cols[cfg]):4d} atributos")
    print(f"  - Batimentos representativos p/ Método C (v1_rep_all12): shape=({n_total}, {v1_save_w}, {n_leads})")
    print("=" * 90)

    resumo = {
        "win_mode_chosen": win_mode_final,
        "k_svd_chosen": k_svd_final,
        "lead_names_svd": lead_names_svd,
        "beat_svd_algorithm": beat_method,
        "hankel_svd_algorithm": hankel_method,
        "tempo_passagem1_beat_svd_s": round(tempo_p1, 3),
        "tempo_passagem2_hankel_svd_s": round(tempo_p2, 3),
        "tempo_total_s": round(tempo_total, 3),
        "vram_pico_mb": round(vram_pico_mb, 2),
        "tamanho_h5_mb": round(tam_mb, 2),
        "n_nan_inf": n_nan_inf,
        "dimensoes_atributos": {k: len(v) for k, v in nomes_cols.items()},
    }
    resumo_path = OUTPUT_DIR / "fase3_resumo.json"
    with open(resumo_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print(f"Benchmark salvo em : {bench_csv}")
    print(f"Piloto salvo em    : {piloto_csv}")
    print(f"Resumo salvo em    : {resumo_path}")


if __name__ == "__main__":
    main()