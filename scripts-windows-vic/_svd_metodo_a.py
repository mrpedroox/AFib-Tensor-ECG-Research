"""Fase 3. SVD dos seis batimentos alinhados, x_rep_233 e atributos locais.

A janela fixa de Geirnaert et al. (2018) usa 100 amostras antes do pico R
e 132 após o pico. A ordem das derivações segue PESQUISA_LEADS.
"""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config_gpu import (
    DEFAULT_LEADS, configurar_execucao, marcar_tempo, medir_ram_pico_mb,
    medir_vram_pico_mb, obter_diretorios, tensor_lote, validar_particoes,
)

# =============================================================================
# PARÂMETROS GERAIS DA FASE 3 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR, PIPE_DIR = obter_diretorios()
FASE2_H5_PATH = PIPE_DIR / "fase2" / "fase2_janelas_preprocessadas.hdf5"
OUTPUT_DIR = PIPE_DIR / "fase3"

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

# Derivação(ões) selecionadas para o Método A (modo padrão DII,V1)
SELECTED_LEADS = DEFAULT_LEADS

# Fixação opcional do modo de janela de batimento após auditoria do piloto:
# - "fixa" (PADRÃO): fixa a janela [-250 ms, +330 ms] (233 amostras, Silvan 2026 / Geirnaert 2018),
#   preservando a escala temporal absoluta da onda P e evitando que a reamostragem proporcional ao
#   RRI da janela adaptativa distorça a morfologia atrial e infle o posto r* de D_model (12 -> 18).
# - None: delega a decisão automaticamente ao ensaio piloto interno ao treino.
FORCAR_WIN_MODE: str | None = "fixa"

# Foco atual: SVD de batimentos + subespaço de Geirnaert et al. (2018).
# False (PADRÃO): desativa o lento SVD de Hankel (bloco j, ~92% do tempo da Fase 3 e menor F1).
# Altere para True caso queira reativar o bloco j_hankel_svd em estudos futuros com Hankel-BTD.
ENABLE_HANKEL_SVD = False

# Parâmetros do SVD da matriz de Hankel (configuração j)
HANKEL_TOP_Q = 20          # Top-q valores singulares extraídos
HANKEL_RSVD_OVERSAMPLE = 12
HANKEL_RSVD_POWER_ITERS = 2
HANKEL_MAX_MEM_BYTES = 200 * 1024 * 1024  # Orçamento máximo de RAM por sub-lote Hankel (~200 MB)

# Parâmetros dos benchmarks (equivalência numérica + velocidade)
BENCH_BEAT_N = 256
BENCH_HANKEL_N = 64
BENCH_REPEATS = 3
POWER_ITER_STEPS = 15
HANKEL_RSVD_RELERR_TOL = 1e-2  # Tolerância de erro relativo médio nos top-20 valores singulares

# Critérios de eficiência do ensaio piloto (Regra de Divergências)
PILOT_TOL_F1_PP = 1.0      # Equivalência em F1: <= 1,0 ponto percentual
PILOT_TOL_AUC = 0.01       # Equivalência em AUC-ROC: <= 0,01
PILOT_TIME_TIE_PCT = 2.0   # Empate técnico de velocidade: <= 2%

# Lotes de processamento
BEAT_BATCH_SIZE = 128
HANKEL_IO_CHUNK = 512      # Lê sequencialmente 512 exames do HDF5 e ordena por comprimento em RAM
HDF5_COMPRESSION = "lzf"
SEED = 42


# =============================================================================
# SEGMENTAÇÃO DE BATIMENTOS (FIXA E ADAPTATIVA) + ALINHAMENTO FFT
# =============================================================================

@torch.no_grad()
def segmentar_batimentos(
    sig: torch.Tensor,
    r_peaks: torch.Tensor,
    win_len: torch.Tensor,
    mode: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Segmenta os 6 batimentos de cada exame em lote."""
    N, T, K = sig.shape
    device = sig.device

    if mode == "fixa":
        offs = torch.arange(-PRE_FIXED_SMP, POST_FIXED_SMP + 1, device=device, dtype=torch.int64)
        pos = r_peaks[:, :, None] + offs[None, None, :]
        valid = (pos >= 0) & (pos < win_len[:, None, None])
        pos_safe = pos.clamp(0, T - 1)

        sig_k = sig.permute(0, 2, 1).contiguous()
        idx_exp = pos_safe.view(N, 1, -1).expand(N, K, N_BEATS * W_FIXED)
        P = sig_k.gather(2, idx_exp).view(N, K, N_BEATS, W_FIXED)
        P = P * valid[:, None, :, :]
        w_exam = torch.full((N,), W_FIXED, dtype=torch.int64, device=device)
        r_pos = torch.full((N,), PRE_FIXED_SMP, dtype=torch.int64, device=device)
        return P, w_exam, r_pos

    if mode == "adaptativa":
        rr_samps = r_peaks[:, 1:] - r_peaks[:, :-1]
        rr_min = rr_samps.min(dim=1).values
        n_pre = torch.floor(ADAP_PRE_FRAC * rr_min.to(torch.float32)).to(torch.int64).clamp(min=20)
        n_post = torch.floor(ADAP_POST_FRAC * rr_min.to(torch.float32)).to(torch.int64).clamp(min=40)
        w_exam = (n_pre + n_post + 1).clamp(max=ADAP_W_CAP)
        n_post = w_exam - n_pre - 1
        W_max = int(w_exam.max().item())

        t_col = torch.arange(W_max, device=device, dtype=torch.int64)[None, :]
        col_valid = t_col < w_exam[:, None]
        offs = t_col - n_pre[:, None]

        pos = r_peaks[:, :, None] + offs[:, None, :]
        valid = col_valid[:, None, :] & (pos >= 0) & (pos < win_len[:, None, None])
        pos_safe = pos.clamp(0, T - 1)

        sig_k = sig.permute(0, 2, 1).contiguous()
        idx_exp = pos_safe.view(N, 1, -1).expand(N, K, N_BEATS * W_max)
        P = sig_k.gather(2, idx_exp).view(N, K, N_BEATS, W_max)
        P = P * valid[:, None, :, :]
        return P, w_exam, n_pre

    raise ValueError(f"Modo de segmentação inválido: {mode}")


@torch.no_grad()
def alinhar_batimentos_correlacao_cruzada(
    P: torch.Tensor,
    w_exam: torch.Tensor,
    max_lag: int = ALIGN_MAX_LAG_SMP,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Alinha temporalmente os 6 batimentos ao batimento médio via FFT."""
    N, K, B, W = P.shape
    device = P.device

    p_mean = P.mean(dim=2, keepdim=True)
    n_fft = 1 << int(math.ceil(math.log2(max(W + 2 * max_lag + 1, 64))))
    Fp = torch.fft.rfft(P, n=n_fft, dim=-1)
    Fm = torch.fft.rfft(p_mean, n=n_fft, dim=-1)
    cc = torch.fft.irfft(Fp * torch.conj(Fm), n=n_fft, dim=-1)

    lags_grid = torch.arange(-max_lag, max_lag + 1, device=device, dtype=torch.int64)
    cc_neg = cc[..., n_fft - max_lag : n_fft]
    cc_pos = cc[..., 0 : max_lag + 1]
    cc_win = torch.cat([cc_neg, cc_pos], dim=-1)

    best_idx = cc_win.argmax(dim=-1)
    best_lag = lags_grid[best_idx]

    t_grid = torch.arange(W, device=device, dtype=torch.int64)[None, None, None, :]
    src_t = t_grid + best_lag.unsqueeze(-1)
    w_lim = w_exam[:, None, None, None]
    in_bounds = (src_t >= 0) & (src_t < w_lim) & (t_grid < w_lim)
    Pa = P.gather(-1, src_t.clamp(0, W - 1)) * in_bounds
    return Pa, best_lag


# =============================================================================
# SVD DE BATIMENTOS (3 ALGORITMOS PARA BENCHMARK E EXTRAÇÃO)
# =============================================================================

def _corrigir_polaridade_e_normalizar_v1(
    v1: torch.Tensor, r_pos: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Garante polaridade positiva do pico R e norma L2 unitária no batimento representativo x_r
    (Geirnaert et al., 2018, Subseções II-A e III-A: 'ensured that the sign of the R-peak is positive').
    v1: shape (N, K, W). r_pos opcional: shape (N,).
    """
    W = v1.shape[-1]
    if r_pos is not None:
        t_idx = torch.arange(W, device=v1.device)[None, None, :]
        rp = r_pos[:, None, None]
        qrs_mask = (t_idx >= (rp - 12)) & (t_idx <= (rp + 12))
        v_qrs_abs = torch.where(qrs_mask, v1.abs(), torch.full_like(v1, -1.0))
        qrs_max, idx_qrs = v_qrs_abs.max(dim=-1, keepdim=True)
        idx_glob = v1.abs().argmax(dim=-1, keepdim=True)
        idx_ref = torch.where(qrs_max > 1e-6, idx_qrs, idx_glob)
    else:
        idx_ref = v1.abs().argmax(dim=-1, keepdim=True)

    val_at_ref = v1.gather(-1, idx_ref)
    sign = torch.where(val_at_ref < 0.0, -torch.ones_like(val_at_ref), torch.ones_like(val_at_ref))
    v1_corr = v1 * sign
    return v1_corr / v1_corr.norm(dim=-1, keepdim=True).clamp(min=1e-12)


@torch.no_grad()
def beat_svd_completo(
    Pa: torch.Tensor, r_pos: torch.Tensor | None = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    U, S, Vh = torch.linalg.svd(Pa, full_matrices=False)
    v1_tilde = _corrigir_polaridade_e_normalizar_v1(Vh[..., 0, :], r_pos=r_pos)
    u1 = U[..., :, 0]
    return S, v1_tilde, u1


@torch.no_grad()
def beat_svd_gram_eigh(
    Pa: torch.Tensor, r_pos: torch.Tensor | None = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    G = torch.matmul(Pa, Pa.transpose(-1, -2))
    eigvals, U = torch.linalg.eigh(G)
    eigvals = eigvals.clamp(min=0.0).flip(dims=[-1])
    U = U.flip(dims=[-1])
    S = torch.sqrt(eigvals)
    u1 = U[..., :, 0]
    v1_raw = torch.matmul(u1.unsqueeze(-2), Pa).squeeze(-2)
    v1_tilde = _corrigir_polaridade_e_normalizar_v1(v1_raw, r_pos=r_pos)
    return S, v1_tilde, u1


@torch.no_grad()
def beat_svd_power_iter(
    Pa: torch.Tensor, n_iters: int = POWER_ITER_STEPS, r_pos: torch.Tensor | None = None
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    G = torch.matmul(Pa, Pa.transpose(-1, -2))
    u = torch.full(Pa.shape[:-1], 1.0 / math.sqrt(Pa.shape[-2]), device=Pa.device, dtype=Pa.dtype)
    for _ in range(n_iters):
        u_next = torch.matmul(G, u.unsqueeze(-1)).squeeze(-1)
        u = u_next / u_next.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    v1_raw = torch.matmul(u.unsqueeze(-2), Pa).squeeze(-2)
    sigma1 = v1_raw.norm(dim=-1)
    v1_tilde = _corrigir_polaridade_e_normalizar_v1(v1_raw, r_pos=r_pos)
    return sigma1, v1_tilde, u


# =============================================================================
# SVD DA MATRIZ DE HANKEL (SVD COMPLETO, GRAM EIGH E SVD RANDOMIZADO)
# =============================================================================

@torch.no_grad()
def construir_hankel_lote(
    segs: torch.Tensor,
    lengths: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    N, K, L_max = segs.shape
    device = segs.device

    I_vec = lengths // 2
    J_vec = lengths - I_vec + 1
    I_max = int(I_vec.max().item())
    J_max = int(J_vec.max().item())

    needed = I_max + J_max - 1
    if L_max < needed:
        segs = F.pad(segs, (0, needed - L_max))
    H_view = segs.unfold(dimension=-1, size=J_max, step=1)[:, :, :I_max, :]

    i_grid = torch.arange(I_max, device=device)[None, :, None]
    j_grid = torch.arange(J_max, device=device)[None, None, :]
    mask = ((i_grid < I_vec[:, None, None]) & (j_grid < J_vec[:, None, None])).unsqueeze(1)
    H = (H_view * mask).reshape(N * K, I_max, J_max)
    frob_sq = (H * H).sum(dim=(-2, -1))
    return H, frob_sq


def _pad_top_q(S: torch.Tensor, top_q: int) -> torch.Tensor:
    if S.shape[1] >= top_q:
        return S[:, :top_q]
    return F.pad(S, (0, top_q - S.shape[1]))


@torch.no_grad()
def hankel_svdvals_completo(H: torch.Tensor, top_q: int = HANKEL_TOP_Q) -> torch.Tensor:
    S = torch.linalg.svdvals(H)
    return _pad_top_q(S, top_q)


@torch.no_grad()
def hankel_svdvals_gram_eigh(H: torch.Tensor, top_q: int = HANKEL_TOP_Q) -> torch.Tensor:
    G = torch.bmm(H, H.transpose(1, 2))
    eigvals = torch.linalg.eigvalsh(G).clamp(min=0.0).flip(dims=[1])
    return _pad_top_q(torch.sqrt(eigvals), top_q)


@torch.no_grad()
def hankel_svdvals_randomizado(
    H: torch.Tensor,
    top_q: int = HANKEL_TOP_Q,
    oversample: int = HANKEL_RSVD_OVERSAMPLE,
    n_iter: int = HANKEL_RSVD_POWER_ITERS,
    seed: int = SEED,
) -> torch.Tensor:
    M, I, J = H.shape
    l = min(top_q + oversample, I, J)
    gen = torch.Generator(device=H.device)
    gen.manual_seed(seed)
    Omega = torch.randn((M, J, l), generator=gen, device=H.device, dtype=H.dtype)

    Y = torch.bmm(H, Omega)
    for _ in range(n_iter):
        Q, _ = torch.linalg.qr(Y, mode="reduced")
        Z = torch.bmm(H.transpose(1, 2), Q)
        Qz, _ = torch.linalg.qr(Z, mode="reduced")
        Y = torch.bmm(H, Qz)

    Q, _ = torch.linalg.qr(Y, mode="reduced")
    B_proj = torch.bmm(Q.transpose(1, 2), H)
    S = torch.linalg.svdvals(B_proj)
    return _pad_top_q(S, top_q)


# =============================================================================
# EXTRAÇÃO DE ATRIBUTOS DO MÉTODO A — CONFIGURAÇÕES (h), (i), (j), (l)
# =============================================================================

@torch.no_grad()
def reamostrar_v1_para_233(v1: torch.Tensor, w_exam: torch.Tensor) -> torch.Tensor:
    N, K, W = v1.shape
    if W == W_FIXED and bool((w_exam == W_FIXED).all().item()):
        return v1

    device = v1.device
    u = torch.linspace(0.0, 1.0, W_FIXED, device=device, dtype=v1.dtype)[None, :]
    x_pos = u * (w_exam.to(v1.dtype) - 1.0).clamp(min=1.0)[:, None]
    x0 = x_pos.floor().to(torch.int64).clamp(0, W - 1)
    x1 = (x0 + 1).clamp(0, W - 1)
    alpha = (x_pos - x0.to(v1.dtype))[:, None, :]

    v0 = v1.gather(2, x0[:, None, :].expand(N, K, W_FIXED))
    v1_hi = v1.gather(2, x1[:, None, :].expand(N, K, W_FIXED))
    out = (1.0 - alpha) * v0 + alpha * v1_hi
    return out / out.norm(dim=-1, keepdim=True).clamp(min=1e-12)


@torch.no_grad()
def extrair_atributos_h_i_l(
    Pa: torch.Tensor,
    S: torch.Tensor,
    v1_tilde: torch.Tensor,
    u1: torch.Tensor,
    w_exam: torch.Tensor,
    r_pos: torch.Tensor,
    fs: float = FS_HZ,
) -> Dict[str, torch.Tensor]:
    N, K, B, W = Pa.shape
    device = Pa.device

    # ---- Configuração (h): espectro singular de Pa ----
    s_sum = S.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    s_norm = S / s_sum
    e = S * S
    e_tot = e.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    p_e = e / e_tot
    e1_ratio = p_e[..., 0:1]
    s_ent = -(p_e * torch.log(p_e.clamp(min=1e-12))).sum(dim=-1, keepdim=True) / math.log(B)
    feat_h = torch.cat([s_norm, e1_ratio, s_ent], dim=-1).reshape(N, -1)

    # ---- Configuração (i_raw): batimento representativo padronizado ----
    v1_233 = reamostrar_v1_para_233(v1_tilde, w_exam)
    feat_i_raw = v1_233.reshape(N, -1)

    # ---- Configuração (i_morph): descritores morfológicos e espectrais de v1_tilde ----
    t_idx = torch.arange(W, device=device)[None, :]
    dt_ms = (t_idx - r_pos[:, None]).to(torch.float32) * (1000.0 / fs)
    in_w = t_idx < w_exam[:, None]

    m_p = (in_w & (dt_ms >= -250.0) & (dt_ms <= -60.0))[:, None, :]
    m_qrs = (in_w & (dt_ms >= -50.0) & (dt_ms <= 50.0))[:, None, :]
    m_stt = (in_w & (dt_ms >= 60.0) & (dt_ms <= 330.0))[:, None, :]
    m_all = in_w[:, None, :]

    v_sq = v1_tilde * v1_tilde
    e_p = (v_sq * m_p).sum(dim=-1, keepdim=True)
    e_qrs = (v_sq * m_qrs).sum(dim=-1, keepdim=True)
    e_stt = (v_sq * m_stt).sum(dim=-1, keepdim=True)
    ratio_p_qrs = e_p / e_qrs.clamp(min=1e-6)

    p_abs = v1_tilde.abs() * m_p
    p_max_abs = p_abs.amax(dim=-1, keepdim=True)
    p_mean_abs = p_abs.sum(dim=-1, keepdim=True) / m_p.sum(dim=-1, keepdim=True).clamp(min=1).to(v1_tilde.dtype)
    stt_max_abs = (v1_tilde.abs() * m_stt).amax(dim=-1, keepdim=True)

    qrs_peak = (v1_tilde.abs() * m_qrs).amax(dim=-1, keepdim=True).clamp(min=1e-6)
    qrs_width_frac = (
        ((v1_tilde.abs() >= 0.25 * qrs_peak) & m_qrs).sum(dim=-1, keepdim=True).to(v1_tilde.dtype)
        / m_qrs.sum(dim=-1, keepdim=True).clamp(min=1).to(v1_tilde.dtype)
    )

    cnt_all = m_all.sum(dim=-1, keepdim=True).clamp(min=1).to(v1_tilde.dtype)
    mu_v = (v1_tilde * m_all).sum(dim=-1, keepdim=True) / cnt_all
    dv = (v1_tilde - mu_v) * m_all
    var_v = (dv * dv).sum(dim=-1, keepdim=True) / cnt_all
    sd_v = torch.sqrt(var_v.clamp(min=1e-12))
    skew_v = ((dv / sd_v) ** 3 * m_all).sum(dim=-1, keepdim=True) / cnt_all
    kurt_v = ((dv / sd_v) ** 4 * m_all).sum(dim=-1, keepdim=True) / cnt_all

    zcr = (
        (((v1_tilde[..., 1:] * v1_tilde[..., :-1]) < 0.0) & m_all[..., 1:])
        .sum(dim=-1, keepdim=True)
        .to(v1_tilde.dtype)
        / cnt_all
    )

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
    ).reshape(N, -1)

    # ---- Configuração (l): ASVC (Seção 3.5) + índices atriais DF/SC/curtose (Seção 5.2) ----
    e_2_to_6 = p_e[..., 1:6]
    e_2_3 = p_e[..., 1:3].sum(dim=-1, keepdim=True)
    e_2_4 = p_e[..., 1:4].sum(dim=-1, keepdim=True)

    proj1 = torch.matmul(u1.unsqueeze(-1), torch.matmul(u1.unsqueeze(-2), Pa))
    R_aa = Pa - proj1
    pa_sq_tot = (Pa * Pa).sum(dim=(-2, -1)).clamp(min=1e-12)
    raa_sq = R_aa * R_aa
    raa_e_tot = (raa_sq.sum(dim=(-2, -1)) / pa_sq_tot).unsqueeze(-1)
    raa_e_p = ((raa_sq * m_p.unsqueeze(2)).sum(dim=(-2, -1)) / pa_sq_tot).unsqueeze(-1)
    raa_e_stt = ((raa_sq * m_stt.unsqueeze(2)).sum(dim=(-2, -1)) / pa_sq_tot).unsqueeze(-1)

    n_fft_r = 1024
    S_r = torch.fft.rfft(R_aa, n=n_fft_r, dim=-1)
    f_r = torch.fft.rfftfreq(n_fft_r, d=1.0 / fs).to(device)
    psd_r = (S_r.real * S_r.real + S_r.imag * S_r.imag).mean(dim=2)

    bm_05_40 = (f_r >= 0.5) & (f_r <= 40.0)
    bm_3_9 = (f_r >= 3.0) & (f_r <= 9.0)
    tot_pr = psd_r[..., bm_05_40].sum(dim=-1, keepdim=True).clamp(min=1e-12)
    aa_band_ratio = psd_r[..., bm_3_9].sum(dim=-1, keepdim=True) / tot_pr

    psd_aa_band = psd_r[..., bm_3_9]
    f_aa_band = f_r[bm_3_9]
    df_idx = psd_aa_band.argmax(dim=-1)
    df_hz = f_aa_band[df_idx].unsqueeze(-1)

    in_sc_band = (f_r[None, None, :] >= 0.82 * df_hz) & (f_r[None, None, :] <= 1.17 * df_hz)
    sc_val = (psd_r * in_sc_band).sum(dim=-1, keepdim=True) / tot_pr

    S_sub = S_r[..., bm_05_40]
    abs2 = S_sub.real * S_sub.real + S_sub.imag * S_sub.imag
    m2 = abs2.mean(dim=-1)
    m4 = (abs2 * abs2).mean(dim=-1)
    s2_re = (S_sub.real * S_sub.real - S_sub.imag * S_sub.imag).mean(dim=-1)
    s2_im = (2.0 * S_sub.real * S_sub.imag).mean(dim=-1)
    kappa_beats = (m4 - 2.0 * m2 * m2 - (s2_re * s2_re + s2_im * s2_im)) / (m2 * m2).clamp(min=1e-12)
    kappa_mean = kappa_beats.mean(dim=2, keepdim=True)

    feat_l = torch.cat(
        [e_2_to_6, e_2_3, e_2_4, raa_e_tot, raa_e_p, raa_e_stt,
         df_hz, sc_val, aa_band_ratio, kappa_mean],
        dim=-1,
    ).reshape(N, -1)

    return {
        "h": torch.nan_to_num(feat_h, nan=0.0, posinf=0.0, neginf=0.0),
        "i_raw": torch.nan_to_num(feat_i_raw, nan=0.0, posinf=0.0, neginf=0.0),
        "i_morph": torch.nan_to_num(feat_i_morph, nan=0.0, posinf=0.0, neginf=0.0),
        "l": torch.nan_to_num(feat_l, nan=0.0, posinf=0.0, neginf=0.0),
    }


@torch.no_grad()
def sintetizar_atributos_j_de_svals(
    svals_hankel: torch.Tensor,
    frob_sq: torch.Tensor,
    n_exams: int,
    n_leads: int,
) -> torch.Tensor:
    S = svals_hankel.reshape(n_exams, n_leads, -1)
    frob = torch.sqrt(frob_sq.reshape(n_exams, n_leads, 1).clamp(min=1e-12))
    s_norm = S / frob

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
    ).reshape(n_exams, -1)
    return torch.nan_to_num(feat_j, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def extrair_atributos_j_lote(
    sig_full: torch.Tensor,
    r_peaks: torch.Tensor,
    method: str,
) -> torch.Tensor:
    N, T, K = sig_full.shape
    device = sig_full.device
    r0 = r_peaks[:, 0]
    r5 = r_peaks[:, -1]
    lengths = (r5 - r0 + 1).clamp(min=40)

    order = torch.argsort(lengths)
    len_sorted = lengths[order]
    r0_sorted = r0[order]
    sig_sorted = sig_full[order]

    out_svals = torch.empty((N, K, HANKEL_TOP_Q), dtype=torch.float32, device=device)
    out_frob = torch.empty((N, K), dtype=torch.float32, device=device)

    idx = 0
    while idx < N:
        L_peek = int(len_sorted[min(idx + 31, N - 1)].item())
        I_est = L_peek // 2
        J_est = L_peek - I_est + 1
        bytes_per_exam = max(K * I_est * J_est * 4, 1)
        bs = max(1, min(32, int(HANKEL_MAX_MEM_BYTES // bytes_per_exam)))
        end = min(idx + bs, N)

        L_sub = len_sorted[idx:end]
        L_max = int(L_sub.max().item())
        B_sub = end - idx

        t_grid = torch.arange(L_max, device=device)[None, :]
        g_pos = (r0_sorted[idx:end, None] + t_grid).clamp(0, T - 1)
        valid_t = t_grid < L_sub[:, None]

        seg_sub = sig_sorted[idx:end].gather(1, g_pos.unsqueeze(2).expand(B_sub, L_max, K))
        seg_sub = (seg_sub * valid_t.unsqueeze(2)).permute(0, 2, 1).contiguous()

        H, frob_sq = construir_hankel_lote(seg_sub, L_sub)
        if method == "svd":
            svals = hankel_svdvals_completo(H, HANKEL_TOP_Q)
        elif method == "gram_eigh":
            svals = hankel_svdvals_gram_eigh(H, HANKEL_TOP_Q)
        elif method == "rsvd":
            svals = hankel_svdvals_randomizado(H, HANKEL_TOP_Q)
        else:
            raise ValueError(f"Método Hankel SVD inválido: {method}")

        out_svals[idx:end] = svals.reshape(B_sub, K, HANKEL_TOP_Q)
        out_frob[idx:end] = frob_sq.reshape(B_sub, K)
        idx = end

    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(N, device=device)
    svals_orig = out_svals[inv_order]
    frob_orig = out_frob[inv_order]
    return sintetizar_atributos_j_de_svals(svals_orig, frob_orig, N, K)


# =============================================================================
# BENCHMARK: ALTERNATIVAS AO SVD COMPLETO (BATIMENTOS E MATRIZ DE HANKEL)
# =============================================================================

def executar_benchmarks_svd(
    sig_sample: torch.Tensor,
    r_peaks_sample: torch.Tensor,
    win_len_sample: torch.Tensor,
    sel_indices: List[int],
    device: torch.device,
) -> Tuple[str, str, pd.DataFrame]:
    k_sel = len(sel_indices)
    print("\n" + "=" * 90)
    print(f"BENCHMARK — ALTERNATIVAS AO SVD COMPLETO (BATIMENTOS 6xW E MATRIZ DE HANKEL | K={k_sel})")
    print("=" * 90)

    sel_t = torch.tensor(sel_indices, dtype=torch.long, device=device)
    sig_k2 = sig_sample.index_select(2, sel_t)
    n_avail = sig_k2.shape[0]

    # --- 1) Benchmark SVD de batimentos (6 x 233) ---
    n_beat_b = min(BENCH_BEAT_N, n_avail)
    P_b, w_b, _ = segmentar_batimentos(
        sig_k2[:n_beat_b], r_peaks_sample[:n_beat_b], win_len_sample[:n_beat_b], mode="fixa"
    )
    Pa_b, _ = alinhar_batimentos_correlacao_cruzada(P_b, w_b)

    S_ref64, v1_ref64, _ = beat_svd_completo(Pa_b.to(torch.float64))
    S_ref = S_ref64.to(torch.float32)
    v1_ref = v1_ref64.to(torch.float32)

    def _cronometrar(fn):
        out = fn()
        tempos = []
        for _ in range(BENCH_REPEATS):
            t0 = marcar_tempo(device)
            out = fn()
            tempos.append((marcar_tempo(device) - t0) * 1000.0)
        return float(np.median(tempos)), out

    t_bsvd, (S_svd, v1_svd, _) = _cronometrar(lambda: beat_svd_completo(Pa_b))
    t_bgram, (S_gram, v1_gram, _) = _cronometrar(lambda: beat_svd_gram_eigh(Pa_b))
    t_bpow, (s1_pow, v1_pow, _) = _cronometrar(lambda: beat_svd_power_iter(Pa_b, POWER_ITER_STEPS))

    err_s_svd = ((S_svd - S_ref).abs() / S_ref.clamp(min=1e-6)).mean().item()
    err_v_svd = (1.0 - (v1_svd * v1_ref).sum(dim=-1).abs()).max().item()
    err_s_gram = ((S_gram - S_ref).abs() / S_ref.clamp(min=1e-6)).mean().item()
    err_v_gram = (1.0 - (v1_gram * v1_ref).sum(dim=-1).abs()).max().item()
    err_s1_pow = ((s1_pow - S_ref[..., 0]).abs() / S_ref[..., 0].clamp(min=1e-6)).mean().item()
    err_v_pow = (1.0 - (v1_pow * v1_ref).sum(dim=-1).abs()).max().item()

    beat_method = "gram_eigh" if (t_bgram < t_bsvd and err_v_gram < 1e-4) else "svd"

    rows = [
        {
            "etapa": f"SVD Batimentos (6x233, {n_beat_b}x{k_sel})",
            "algoritmo": "torch.linalg.svd (completo)",
            "tempo_ms": round(t_bsvd, 3),
            "speedup_vs_svd": 1.00,
            "erro_rel_sigma_medio": f"{err_s_svd:.2e}",
            "erro_v1_cos_max": f"{err_v_svd:.2e}",
            "nota": "ESCOLHIDO" if beat_method == "svd" else "Referência exata",
        },
        {
            "etapa": f"SVD Batimentos (6x233, {n_beat_b}x{k_sel})",
            "algoritmo": "eigh(Matriz de Gram 6x6)",
            "tempo_ms": round(t_bgram, 3),
            "speedup_vs_svd": round(t_bsvd / max(t_bgram, 1e-6), 2),
            "erro_rel_sigma_medio": f"{err_s_gram:.2e}",
            "erro_v1_cos_max": f"{err_v_gram:.2e}",
            "nota": "ESCOLHIDO (todos os 6 sigmas + v1)" if beat_method == "gram_eigh" else "Alternativa",
        },
        {
            "etapa": f"SVD Batimentos (6x233, {n_beat_b}x{k_sel})",
            "algoritmo": f"Iteração de potência ({POWER_ITER_STEPS} it.)",
            "tempo_ms": round(t_bpow, 3),
            "speedup_vs_svd": round(t_bsvd / max(t_bpow, 1e-6), 2),
            "erro_rel_sigma_medio": f"{err_s1_pow:.2e} (só σ1)",
            "erro_v1_cos_max": f"{err_v_pow:.2e}",
            "nota": "Só 1º componente (insuficiente p/ h e l)",
        },
    ]

    # --- 2) Benchmark SVD da matriz de Hankel (apenas se ENABLE_HANKEL_SVD=True) ---
    if ENABLE_HANKEL_SVD:
        n_hank_b = min(BENCH_HANKEL_N, n_avail)
        sig_h = sig_k2[:n_hank_b]
        rp_h = r_peaks_sample[:n_hank_b]
        r0_h = rp_h[:, 0]
        len_h = (rp_h[:, -1] - r0_h + 1).clamp(min=40)
        order_h = torch.argsort(len_h)
        n_sub = min(32, n_hank_b)
        start_m = max(0, n_hank_b // 2 - n_sub // 2)
        mid_slice = order_h[start_m : start_m + n_sub]
        L_sub = len_h[mid_slice]
        L_max = int(L_sub.max().item())
        t_g = torch.arange(L_max, device=device)[None, :]
        g_p = (r0_h[mid_slice, None] + t_g).clamp(0, sig_h.shape[1] - 1)
        seg_sub = (
            sig_h[mid_slice].gather(1, g_p.unsqueeze(2).expand(n_sub, L_max, k_sel))
            * (t_g < L_sub[:, None]).unsqueeze(2)
        ).permute(0, 2, 1).contiguous()
        H_bench, _ = construir_hankel_lote(seg_sub, L_sub)

        t_hsvd, Sh_svd = _cronometrar(lambda: hankel_svdvals_completo(H_bench, HANKEL_TOP_Q))
        t_hgram, Sh_gram = _cronometrar(lambda: hankel_svdvals_gram_eigh(H_bench, HANKEL_TOP_Q))
        t_hrsvd, Sh_rsvd = _cronometrar(lambda: hankel_svdvals_randomizado(H_bench, HANKEL_TOP_Q))

        err_hg_mean = ((Sh_gram - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).mean().item()
        err_hg_max = ((Sh_gram - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).max().item()
        err_hr_mean = ((Sh_rsvd - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).mean().item()
        err_hr_max = ((Sh_rsvd - Sh_svd).abs() / Sh_svd.clamp(min=1e-6)).max().item()

        hankel_cands = [
            ("svd", t_hsvd, 0.0),
            ("gram_eigh", t_hgram, err_hg_mean),
            ("rsvd", t_hrsvd, err_hr_mean),
        ]
        hankel_valid = [c for c in hankel_cands if c[2] <= HANKEL_RSVD_RELERR_TOL]
        hankel_method = min(hankel_valid, key=lambda c: c[1])[0]

        rows.extend([
            {
                "etapa": f"SVD Hankel ({H_bench.shape[1]}x{H_bench.shape[2]}, {n_sub}x{k_sel})",
                "algoritmo": "torch.linalg.svdvals (completo)",
                "tempo_ms": round(t_hsvd, 3),
                "speedup_vs_svd": 1.00,
                "erro_rel_sigma_medio": "0.00e+00",
                "erro_v1_cos_max": "—",
                "nota": "ESCOLHIDO" if hankel_method == "svd" else "Referência exata",
            },
            {
                "etapa": f"SVD Hankel ({H_bench.shape[1]}x{H_bench.shape[2]}, {n_sub}x{k_sel})",
                "algoritmo": "eigvalsh(Gram H@H^T)",
                "tempo_ms": round(t_hgram, 3),
                "speedup_vs_svd": round(t_hsvd / max(t_hgram, 1e-6), 2),
                "erro_rel_sigma_medio": f"{err_hg_mean:.2e} (max {err_hg_max:.2e})",
                "erro_v1_cos_max": "—",
                "nota": "ESCOLHIDO" if hankel_method == "gram_eigh" else "Alternativa",
            },
            {
                "etapa": f"SVD Hankel ({H_bench.shape[1]}x{H_bench.shape[2]}, {n_sub}x{k_sel})",
                "algoritmo": f"SVD Randomizado (q={HANKEL_TOP_Q}, p={HANKEL_RSVD_OVERSAMPLE}, it={HANKEL_RSVD_POWER_ITERS})",
                "tempo_ms": round(t_hrsvd, 3),
                "speedup_vs_svd": round(t_hsvd / max(t_hrsvd, 1e-6), 2),
                "erro_rel_sigma_medio": f"{err_hr_mean:.2e} (max {err_hr_max:.2e})",
                "erro_v1_cos_max": "—",
                "nota": "ESCOLHIDO" if hankel_method == "rsvd" else "Alternativa",
            },
        ])
    else:
        hankel_method = "desativado"

    df_bench = pd.DataFrame(rows)
    print(df_bench.to_string(index=False))
    print(f"\n[BENCHMARK] Algoritmos fixados: Batimentos = '{beat_method}' | Hankel = '{hankel_method}'")
    print("=" * 90 + "\n")
    return beat_method, hankel_method, df_bench


# =============================================================================
# ENSAIO PILOTO DAS DIVERGÊNCIAS DA FASE 3 (FIXA vs. ADAPTATIVA; K=2 vs. K=12)
# =============================================================================

def _avaliar_logreg(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    l2_reg: float = 10.0,
) -> Tuple[float, float]:
    if X_tr.shape[0] < 2 or X_va.shape[0] < 2:
        return 0.0, 0.5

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
    sel_indices: List[int],
    sel_lead_names: List[str],
    beat_method: str,
    hankel_method: str,
) -> Tuple[str, int, pd.DataFrame]:
    k_sel = len(sel_indices)
    leads_lbl = ",".join(sel_lead_names)
    print("=" * 90)
    print(f"ENSAIO PILOTO — DIVERGÊNCIAS DA FASE 3 (JANELA FIXA vs. ADAPTATIVA | K={k_sel} [{leads_lbl}] — {sig_pilot.device})")
    print("=" * 90)

    device = sig_pilot.device
    sel_t = torch.tensor(sel_indices, dtype=torch.long, device=device)
    m_tr = pcode_pilot == 1
    m_va = pcode_pilot == 2
    svd_fn = beat_svd_gram_eigh if beat_method == "gram_eigh" else beat_svd_completo

    combinacoes = [
        ("fixa",       k_sel, f"Silvan (2026) janela fixa | K={k_sel} ({leads_lbl})"),
        ("adaptativa", k_sel, f"Oliveira (2020) janela adaptativa | K={k_sel} ({leads_lbl})"),
    ]
    if k_sel > 1 and sig_pilot.shape[2] >= 12 and k_sel != 12:
        combinacoes.extend([
            ("fixa",       12, "Silvan (2026) janela + Oliveira (2020) K=12"),
            ("adaptativa", 12, "Oliveira (2020), Seção 3.5 + Cap. 5–6"),
        ])

    registros = []
    for win_mode, k_leads, origem in combinacoes:
        if k_leads == 12 and sig_pilot.shape[2] < 12:
            continue
        x_use = sig_pilot.index_select(2, sel_t) if k_leads == k_sel else sig_pilot
        N_p = x_use.shape[0]

        t0 = marcar_tempo(device)
        h_chunks, im_chunks, l_chunks = [], [], []
        bs_p = 64 if (win_mode == "adaptativa" and k_leads == 12) else BEAT_BATCH_SIZE
        for s0 in range(0, N_p, bs_p):
            s1 = min(s0 + bs_p, N_p)
            P, w_ex, r_pos = segmentar_batimentos(
                x_use[s0:s1], r_peaks_pilot[s0:s1], win_len_pilot[s0:s1], mode=win_mode
            )
            Pa, _ = alinhar_batimentos_correlacao_cruzada(P, w_ex)
            S, v1_t, u1 = svd_fn(Pa, r_pos=r_pos)
            feats = extrair_atributos_h_i_l(Pa, S, v1_t, u1, w_ex, r_pos, FS_HZ)
            h_chunks.append(feats["h"])
            im_chunks.append(feats["i_morph"])
            l_chunks.append(feats["l"])

        feat_h = torch.cat(h_chunks, dim=0)
        feat_im = torch.cat(im_chunks, dim=0)
        feat_l = torch.cat(l_chunks, dim=0)
        if ENABLE_HANKEL_SVD:
            feat_j = extrair_atributos_j_lote(x_use, r_peaks_pilot, method=hankel_method)
            X_svd = torch.cat([feat_h, feat_im, feat_j, feat_l], dim=1)
        else:
            X_svd = torch.cat([feat_h, feat_im, feat_l], dim=1)
        tempo_ms = (marcar_tempo(device) - t0) * 1000.0
        X_rri_svd = torch.cat([rri_pilot, X_svd], dim=1)

        f1_svd, auc_svd = _avaliar_logreg(X_svd[m_tr], y_pilot[m_tr], X_svd[m_va], y_pilot[m_va])
        f1_comb, auc_comb = _avaliar_logreg(X_rri_svd[m_tr], y_pilot[m_tr], X_rri_svd[m_va], y_pilot[m_va])

        registros.append({
            "divergencia": "Janela batimento × Nº derivações (K)",
            "variante": f"{win_mode} | K={k_leads}",
            "win_mode": win_mode,
            "K_leads": k_leads,
            "trabalho_origem": origem,
            "n_atributos_svd": int(X_svd.shape[1]),
            "tempo_ms": round(tempo_ms, 1),
            "F1_svd_pct": round(100.0 * f1_svd, 2),
            "AUC_svd": round(auc_svd, 4),
            "F1_rri_svd_pct": round(100.0 * f1_comb, 2),
            "AUC_rri_svd": round(auc_comb, 4),
        })

    df_pil = pd.DataFrame(registros)

    best_f1 = df_pil["F1_rri_svd_pct"].max()
    best_auc = df_pil["AUC_rri_svd"].max()
    elegiveis = df_pil[
        (df_pil["F1_rri_svd_pct"] >= best_f1 - PILOT_TOL_F1_PP)
        & (df_pil["AUC_rri_svd"] >= best_auc - PILOT_TOL_AUC)
    ].copy()
    if len(elegiveis) == 0:
        df_pil["_score"] = df_pil["F1_rri_svd_pct"] + 100.0 * df_pil["AUC_rri_svd"]
        best_sc = df_pil["_score"].max()
        elegiveis = df_pil[df_pil["_score"] >= best_sc - (PILOT_TOL_F1_PP + 100.0 * PILOT_TOL_AUC)].copy()

    min_t = elegiveis["tempo_ms"].min()
    empate = elegiveis[elegiveis["tempo_ms"] <= min_t * (1.0 + PILOT_TIME_TIE_PCT / 100.0)].copy()
    empate["_tie"] = empate["F1_rri_svd_pct"] + 100.0 * empate["AUC_rri_svd"] + 0.5 * empate["F1_svd_pct"]
    idx_win = empate["_tie"].idxmax()

    df_pil["escolha"] = ["ESCOLHIDA" if i == idx_win else "Descartada" for i in df_pil.index]
    df_pil = df_pil.drop(columns=[c for c in ["_score"] if c in df_pil.columns])

    cols_show = [
        "divergencia", "variante", "trabalho_origem", "tempo_ms",
        "F1_svd_pct", "AUC_svd", "F1_rri_svd_pct", "AUC_rri_svd", "escolha",
    ]
    print(df_pil[cols_show].to_string(index=False))

    win_mode_final = str(df_pil.loc[idx_win, "win_mode"])
    k_final = int(df_pil.loc[idx_win, "K_leads"])
    print(
        f"\n[DECISÃO PILOTO FASE 3] Configuração fixada para o Método A: "
        f"janela='{win_mode_final}' | K={k_final} derivações.\n"
        f"(Obs.: os batimentos representativos v1_tilde serão salvos para todas as derivações "
        f"para alimentar o Método C na Fase 4.)"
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
    device, _ = configurar_execucao(seed=SEED)

    if not FASE2_H5_PATH.exists():
        raise FileNotFoundError(
            f"Arquivo da Fase 2 não encontrado: {FASE2_H5_PATH}\n"
            f"Execute 'python preprocessamento.py' primeiro."
        )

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
        validar_particoes(f2)
        split_code_all = f2["split_code"][:]
        is_val_all = f2["is_val"][:]
        is_pilot_all = f2["is_pilot"][:]
        pilot_code_all = f2["pilot_code"][:]

        pilot_idx = np.nonzero(is_pilot_all == 1)[0]
        sig_pilot_np = np.asarray(f2["signals_filtered"][pilot_idx, :, :], dtype=np.float32)

    if list(SELECTED_LEADS) != lead_names:
        raise ValueError("PESQUISA_LEADS diverge da Fase 2. Confira a rodada e a ordem das derivações.")
    sel_indices = list(range(n_leads))
    print(
        f"Entrada Fase 2: {n_total:,} janelas válidas | shape=({n_total}, {n_samples}, {n_leads}) "
        f"| Derivações ativas: {list(SELECTED_LEADS)} (K={len(sel_indices)}) | Piloto: {len(pilot_idx):,} exames"
    )

    sig_pilot = tensor_lote(sig_pilot_np, device)
    rp_pilot = tensor_lote(r_peaks_all[pilot_idx].astype(np.int64), device)
    wl_pilot = tensor_lote(win_len_all[pilot_idx].astype(np.int64), device)
    rri_pilot = tensor_lote(rri_5_all[pilot_idx].astype(np.float32), device)
    y_pilot = tensor_lote(af_all[pilot_idx].astype(np.int64), device)
    pc_pilot = tensor_lote(pilot_code_all[pilot_idx].astype(np.int64), device)

    # 1) Benchmarks das alternativas ao SVD completo
    beat_method, hankel_method, df_bench = executar_benchmarks_svd(
        sig_pilot, rp_pilot, wl_pilot, sel_indices, device
    )
    bench_csv = OUTPUT_DIR / f"fase3_benchmark_svd_{device.type}.csv"
    df_bench.to_csv(bench_csv, index=False)

    # 2) Ensaio piloto das divergências da Fase 3 (janela fixa vs. adaptativa em SELECTED_LEADS)
    win_mode_final, k_svd_final, df_piloto = executar_piloto_divergencias_fase3(
        sig_pilot, rp_pilot, wl_pilot, rri_pilot, y_pilot, pc_pilot,
        sel_indices, list(SELECTED_LEADS), beat_method, hankel_method
    )
    piloto_csv = OUTPUT_DIR / "fase3_piloto_divergencias_svd.csv"
    df_piloto.to_csv(piloto_csv, index=False)

    if FORCAR_WIN_MODE is not None:
        if FORCAR_WIN_MODE not in ("fixa", "adaptativa"):
            raise ValueError(f"FORCAR_WIN_MODE='{FORCAR_WIN_MODE}' inválido (use 'fixa', 'adaptativa' ou None).")
        if win_mode_final != FORCAR_WIN_MODE:
            print(
                f"[Ajuste Metodológico] Piloto sugeriu janela='{win_mode_final}', "
                f"mas FORCAR_WIN_MODE='{FORCAR_WIN_MODE}' foi aplicado."
            )
        win_mode_final = FORCAR_WIN_MODE

    del sig_pilot, rp_pilot, wl_pilot, rri_pilot, y_pilot, pc_pilot
    gc.collect()

    # 3) Extração completa dos exames com a configuração vencedora
    lead_indices_svd = sel_indices if k_svd_final == len(sel_indices) else list(range(n_leads))
    lead_names_svd = [lead_names[i] for i in lead_indices_svd]

    svd_fn = beat_svd_gram_eigh if beat_method == "gram_eigh" else beat_svd_completo
    nomes_cols = gerar_nomes_atributos(lead_names_svd)

    v1_save_w = W_FIXED if win_mode_final == "fixa" else ADAP_W_CAP

    out_h5 = OUTPUT_DIR / "fase3_svd_resultados.hdf5"
    t_total_0 = marcar_tempo(device)
    n_nan_inf = 0

    with h5py.File(FASE2_H5_PATH, "r") as f_in, h5py.File(out_h5, "w") as f_out:
        ds_in = f_in["signals_filtered"]

        ds_v1_rep = f_out.create_dataset(
            "v1_rep",
            shape=(n_total, v1_save_w, k_svd_final),
            dtype=np.float32,
            chunks=(min(BEAT_BATCH_SIZE, max(n_total, 1)), v1_save_w, k_svd_final),
            compression=HDF5_COMPRESSION,
        )
        ds_v1_len = f_out.create_dataset("v1_rep_len", shape=(n_total,), dtype=np.int32)

        # Batimento representativo padronizado X_r^(i) ∈ R^(K_svd × 233) para Geirnaert et al. (2018)
        ds_x_rep = f_out.create_dataset(
            "x_rep_233",
            shape=(n_total, k_svd_final, W_FIXED),
            dtype=np.float32,
            chunks=(min(BEAT_BATCH_SIZE, max(n_total, 1)), k_svd_final, W_FIXED),
            compression=HDF5_COMPRESSION,
        )

        ds_h = f_out.create_dataset("feat_h", shape=(n_total, len(nomes_cols["h"])), dtype=np.float32)
        ds_iraw = f_out.create_dataset("feat_i_raw", shape=(n_total, len(nomes_cols["i_raw"])), dtype=np.float32)
        ds_imorph = f_out.create_dataset("feat_i_morph", shape=(n_total, len(nomes_cols["i_morph"])), dtype=np.float32)
        ds_j = (
            f_out.create_dataset("feat_j", shape=(n_total, len(nomes_cols["j"])), dtype=np.float32)
            if ENABLE_HANKEL_SVD
            else None
        )
        ds_l = f_out.create_dataset("feat_l", shape=(n_total, len(nomes_cols["l"])), dtype=np.float32)

        f_out.create_dataset("exam_id", data=exam_ids)
        f_out.create_dataset("patient_id", data=patient_ids)
        f_out.create_dataset("AF", data=af_all)
        f_out.create_dataset("split_code", data=split_code_all)
        f_out.create_dataset("is_val", data=is_val_all)
        f_out.create_dataset("is_test", data=is_test_all)
        f_out.create_dataset("is_pilot", data=is_pilot_all)
        f_out.create_dataset("pilot_code", data=pilot_code_all)

        f_out.attrs["fs_hz"] = FS_HZ
        f_out.attrs["lead_names_svd"] = json.dumps(lead_names_svd)
        f_out.attrs["win_mode_chosen"] = win_mode_final
        f_out.attrs["k_svd_chosen"] = k_svd_final
        f_out.attrs["beat_svd_algorithm"] = beat_method
        f_out.attrs["hankel_svd_algorithm"] = hankel_method
        f_out.attrs["enable_hankel_svd"] = bool(ENABLE_HANKEL_SVD)
        f_out.attrs["feature_names_json"] = json.dumps(nomes_cols)
        f_out.attrs["compute_backend"] = device.type

        # --- Passagem 1: Batimentos + Alinhamento + SVD (h, i_raw, i_morph, l) + x_r^(i) ---
        t_p1_0 = marcar_tempo(device)
        bs_pass1 = 64 if win_mode_final == "adaptativa" else BEAT_BATCH_SIZE

        for s0 in tqdm(range(0, n_total, bs_pass1), desc=f"Fase 3: Beat SVD + x_r ({lead_names_svd})", unit="lote"):
            s1 = min(s0 + bs_pass1, n_total)
            x_raw_b = np.asarray(ds_in[s0:s1, :, :], dtype=np.float32)
            if lead_indices_svd != list(range(n_leads)):
                x_np = np.ascontiguousarray(x_raw_b[:, :, lead_indices_svd])
            else:
                x_np = np.ascontiguousarray(x_raw_b)
            x_lote = tensor_lote(x_np, device)
            rp_lote = tensor_lote(r_peaks_all[s0:s1].astype(np.int64), device)
            wl_lote = tensor_lote(win_len_all[s0:s1].astype(np.int64), device)

            P_s, w_ex, r_pos = segmentar_batimentos(x_lote, rp_lote, wl_lote, mode=win_mode_final)
            Pa_s, _ = alinhar_batimentos_correlacao_cruzada(P_s, w_ex)
            S_s, v1_s, u1_s = svd_fn(Pa_s, r_pos=r_pos)

            v1_t_save = v1_s.permute(0, 2, 1).contiguous()
            if v1_t_save.shape[1] < v1_save_w:
                v1_t_save = F.pad(v1_t_save, (0, 0, 0, v1_save_w - v1_t_save.shape[1]))

            x_rep_b = reamostrar_v1_para_233(v1_s, w_ex)  # (B_sub, K_svd, 233)
            feats = extrair_atributos_h_i_l(Pa_s, S_s, v1_s, u1_s, w_ex, r_pos, FS_HZ)

            for tensor_chk in (v1_t_save, x_rep_b, feats["h"], feats["i_raw"], feats["i_morph"], feats["l"]):
                n_nan_inf += int((~torch.isfinite(tensor_chk)).sum().item())

            ds_v1_rep[s0:s1] = v1_t_save.cpu().numpy()
            ds_v1_len[s0:s1] = w_ex.cpu().numpy().astype(np.int32)
            ds_x_rep[s0:s1] = x_rep_b.cpu().numpy()
            ds_h[s0:s1] = feats["h"].cpu().numpy()
            ds_iraw[s0:s1] = feats["i_raw"].cpu().numpy()
            ds_imorph[s0:s1] = feats["i_morph"].cpu().numpy()
            ds_l[s0:s1] = feats["l"].cpu().numpy()

        tempo_p1 = marcar_tempo(device) - t_p1_0

        # --- Passagem 2 opcional: Valores singulares da Matriz de Hankel (configuração j) ---
        if ENABLE_HANKEL_SVD and ds_j is not None:
            t_p2_0 = marcar_tempo(device)
            for s0 in tqdm(range(0, n_total, HANKEL_IO_CHUNK), desc="Fase 3 (2/2): Hankel SVD (j)", unit="bloco"):
                s1 = min(s0 + HANKEL_IO_CHUNK, n_total)
                x_np = np.asarray(ds_in[s0:s1, :, :], dtype=np.float32)
                if lead_indices_svd != list(range(n_leads)):
                    x_np = np.ascontiguousarray(x_np[:, :, lead_indices_svd])
                else:
                    x_np = np.ascontiguousarray(x_np)
                x_lote = tensor_lote(x_np, device)
                rp_lote = tensor_lote(r_peaks_all[s0:s1].astype(np.int64), device)

                feat_j = extrair_atributos_j_lote(x_lote, rp_lote, method=hankel_method)
                n_nan_inf += int((~torch.isfinite(feat_j)).sum().item())
                ds_j[s0:s1] = feat_j.cpu().numpy()
            tempo_p2 = marcar_tempo(device) - t_p2_0
        else:
            tempo_p2 = 0.0

    tempo_total = marcar_tempo(device) - t_total_0
    ram_pico_mb = medir_ram_pico_mb()
    tam_mb = out_h5.stat().st_size / (1024 ** 2)

    print("\n" + "=" * 90)
    print(f"RESUMO DA FASE 3 — MÉTODO A (SVD) E BATIMENTO REPRESENTATIVO ({device})")
    print("=" * 90)
    print(f"Decisões do piloto         : janela='{win_mode_final}' | K={k_svd_final} ({lead_names_svd})")
    print(f"Algoritmos vencedores  : Beat SVD='{beat_method}' | Hankel SVD='{hankel_method}'")
    print(f"Tempo Passagem 1 (Beat SVD): {tempo_p1:.2f} s ({n_total / max(tempo_p1, 1e-6):.1f} exames/s)")
    print(f"Tempo Passagem 2 (Hankel)  : {tempo_p2:.2f} s ({n_total / max(tempo_p2, 1e-6):.1f} exames/s)")
    print(f"Tempo total ({n_total:,} exames): {tempo_total:.2f} s | Pico RAM: {ram_pico_mb:.1f} MB")
    print(f"Arquivo salvo              : {out_h5} ({tam_mb:.1f} MB)")
    print(f"Auditoria NaN/Inf    : {n_nan_inf} valores inválidos")
    print("\nDimensões dos conjuntos de atributos do Método A:")
    cfgs_ativas = ("h", "i_raw", "i_morph", "j", "l") if ENABLE_HANKEL_SVD else ("h", "i_raw", "i_morph", "l")
    for cfg in cfgs_ativas:
        print(f"  - Config ({cfg:7s}): {len(nomes_cols[cfg]):4d} atributos")
    print(f"  - Batimentos representativos X_r^(i) p/ Geirnaert (x_rep_233): shape=({n_total}, {k_svd_final}, {W_FIXED})")
    print("=" * 90)

    resumo = {
        "win_mode_chosen": win_mode_final,
        "win_mode_forcado": FORCAR_WIN_MODE,
        "k_svd_chosen": k_svd_final,
        "lead_names_svd": lead_names_svd,
        "beat_svd_algorithm": beat_method,
        "hankel_svd_algorithm": hankel_method,
        "enable_hankel_svd": bool(ENABLE_HANKEL_SVD),
        "tempo_passagem1_beat_svd_s": round(tempo_p1, 3),
        "tempo_passagem2_hankel_svd_s": round(tempo_p2, 3),
        "tempo_total_s": round(tempo_total, 3),
        "ram_pico_mb": round(ram_pico_mb, 2),
        "tamanho_h5_mb": round(tam_mb, 2),
        "n_nan_inf": n_nan_inf,
        "dimensoes_atributos": {k: len(nomes_cols[k]) for k in cfgs_ativas},
        "backend": device.type,
        "vram_pico_torch_mb": medir_vram_pico_mb(device),
    }
    resumo_path = OUTPUT_DIR / "fase3_resumo.json"
    with open(resumo_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print(f"Benchmark salvo em : {bench_csv}")
    print(f"Piloto salvo em    : {piloto_csv}")
    print(f"Resumo salvo em    : {resumo_path}")


if __name__ == "__main__":
    main()
