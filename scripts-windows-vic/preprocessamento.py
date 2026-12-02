# -*- coding: utf-8 -*-
"""
FASE 2 — Pré-processamento 100% GPU (Remoção de Zero-Padding, Pan-Tompkins,
         Janelas de 5 RRIs, Filtragem Chebyshev Tipo II Fase-Zero e
         Ensaio Piloto da Divergência de Banda do Filtro)

Pesquisa: Detecção de Fibrilação Atrial a Partir de ECG Usando a Decomposição
          Tensorial BTD com Batimentos Representativos

Rastreabilidade metodológica:
- Filtro Chebyshev Tipo II fase-zero (divergência resolvida no piloto):
    * 0,5–45 Hz : TCC Francisco Silvan (2026), Cap. 3, Seção 3.4
    * 0,35–60 Hz: TCC Lucas Braz (2025), Cap. 5, Seção 5.2
    * 0,5–40 Hz : Tese Pedro Oliveira (2020), Cap. 1, Seção 1.3
- Detector Pan-Tompkins: Tese Pedro Oliveira (2020), Cap. 3, Seção 3.5,
  adaptado para GPU em lote a 400 Hz (CODE-15% não tem picos R anotados).
- Janelas de 5 RRIs (6 picos R) e descarte com >20% de amostras nulas:
  TCC Braz (2025), Seção 5.2 e TCC Silvan (2026), Seção 3.2.
- Histograma de 30 bins dos RRIs: TCC Braz (2025), Seção 5.2
  (limites fixos [0,20; 2,00] s: proposta própria).
- Projeto analítico do Chebyshev II em GPU + cuFFT com reflexão ímpar,
  Pan-Tompkins multi-derivação com search-back/refinamento fiducial e
  protocolo do ensaio piloto 100% GPU: propostas próprias.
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
# PARÂMETROS GERAIS DA FASE 2 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR = Path(r"D:\Faculdade\bolsa\base de dados")
FASE1_H5_PATH = BASE_DIR / "pipeline_resultados" / "fase1" / "fase1_exames_selecionados.hdf5"
OUTPUT_DIR = BASE_DIR / "pipeline_resultados" / "fase2"

# Frequência de amostragem do CODE-15% (Hz)
FS_HZ = 400.0

# Divergência de bandas do filtro Chebyshev Tipo II fase-zero (avaliadas no piloto)
FILTER_CANDIDATES = [
    {"nome": "cheby2_0.5_45",  "origem": "Silvan (2026), Seção 3.4",   "f_low": 0.50, "f_high": 45.0},
    {"nome": "cheby2_0.35_60", "origem": "Braz (2025), Seção 5.2",     "f_low": 0.35, "f_high": 60.0},
    {"nome": "cheby2_0.5_40",  "origem": "Oliveira (2020), Seção 1.3", "f_low": 0.50, "f_high": 40.0},
]

# Parâmetros do filtro Chebyshev Tipo II fase-zero (cascata HP + LP em GPU/cuFFT)
CHEBY2_ORDER = 6          # Ordem de cada seção (HP e LP)
CHEBY2_RS_DB = 40.0       # Atenuação na banda de rejeição por passagem (80 dB em fase-zero)
FFT_PAD_LEN = 1500        # Reflexão ímpar por borda (3,75 s a 400 Hz)
FFT_N = 8192              # Tamanho da FFT (potência de 2 >= 4096 + 2*1500)
FFT_TAPER_LEN = 256       # Janela cossenoidal nas extremidades do padding

# Critérios de eficiência do ensaio piloto (Regra de Divergências)
PILOT_TOL_F1_PP = 1.0     # Diferença <= 1,0 ponto percentual em F1 = equivalente
PILOT_TOL_AUC = 0.01      # Diferença <= 0,01 em AUC-ROC = equivalente
PILOT_TIME_TIE_PCT = 2.0  # Diferença de tempo <= 2% = empate técnico de velocidade
PILOT_TIMING_REPEATS = 5  # Repetições para cronometragem CUDA estável

# Parâmetros do detector Pan-Tompkins em GPU
RPEAK_DETECT_LEADS = ("DII", "V1")  # Derivações usadas na energia QRS
RPEAK_REFINE_PRIMARY = "DII"        # Derivação primária para refinamento fiducial
RPEAK_REFINE_FALLBACK = "V1"        # Derivação reserva caso DII seja nula
PT_BP_LOW_HZ = 5.0                  # Passa-banda QRS clássico (Pan-Tompkins)
PT_BP_HIGH_HZ = 15.0
PT_MWI_MS = 150.0                   # Janela de integração móvel (ms)
PT_REFRACTORY_MS = 200.0            # Período refratário mínimo entre batimentos (ms)
PT_REFINE_HALF_MS = 50.0            # Janela ±50 ms para ajuste ao pico R exato
PT_THR_PRIMARY_FRAC = 0.25          # Fração do nível QRS robusto (limiar primário)
PT_THR_SEARCHBACK_FRAC = 0.125      # Limiar reduzido no search-back
PT_SEARCHBACK_GAP_FACTOR = 1.66     # Razão RR/RR_mediana que aciona search-back
PT_MAX_PEAKS = 40                   # Máximo de picos candidatos por exame (10 s)

# Parâmetros da extração de janela de 5 RRIs (6 picos R) e qualidade
N_RRIS_WINDOW = 5                   # 5 RRIs = 6 picos R (Braz e Silvan)
N_WINDOWS_PER_EXAM = 1              # Padrão: 1 janela por exame (a mais central)
MIN_VALID_SAMPLES = 1600            # Mínimo de 4,0 s de sinal útil (> FFT_PAD_LEN)
RRI_MIN_SEC = 0.22                  # Limite inferior fisiológico (~272 bpm)
RRI_MAX_SEC = 2.50                  # Limite superior fisiológico (~24 bpm)
MAX_NULL_FRACTION = 0.20            # Critério dos 2 TCCs: descartar se >20% nulas
NULL_AMP_EPS = 1e-6                 # Limiar de amostra com amplitude nula

# Margens ao redor de [r_0, r_5] para suportar a Fase 3 (SVD fixa e adaptativa)
MARGIN_PRE_MIN_SAMPLES = int(math.floor(0.25 * FS_HZ))       # 100 amostras (250 ms)
MARGIN_POST_MIN_SAMPLES = int(math.floor(0.33 * FS_HZ)) + 1  # 133 amostras (332,5 ms)
MARGIN_PRE_SAVE_SAMPLES = int(round(0.45 * FS_HZ))           # 180 amostras (450 ms)
MARGIN_POST_SAVE_SAMPLES = int(round(0.80 * FS_HZ))          # 320 amostras (800 ms)

# Histograma de 30 bins dos RRIs (Braz, Seção 5.2; faixa fixa proposta nossa)
RRI_HIST_BINS = 30
RRI_HIST_MIN_SEC = 0.20
RRI_HIST_MAX_SEC = 2.00

# Processamento em lote na GPU (respeitando 8 GB VRAM da RTX 4060)
BATCH_SIZE = 256
HDF5_COMPRESSION = "lzf"
SEED = 42


# =============================================================================
# VERIFICAÇÃO DO AMBIENTE CUDA
# =============================================================================

def configurar_gpu() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA indisponível! A regra do pipeline exige que 100% dos cálculos "
            "numéricos rodem na GPU."
        )
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    print(
        f"[GPU ATIVA] {props.name} | VRAM: {props.total_memory / (1024**3):.2f} GB "
        f"| Compute Capability: {props.major}.{props.minor} | PyTorch: {torch.__version__}"
    )
    return device


# =============================================================================
# FILTRO CHEBYSHEV TIPO II FASE-ZERO (100% GPU — PROJETO ANALÍTICO + cuFFT)
# =============================================================================

def _chebyshev_poly_sq(n: int, x: torch.Tensor) -> torch.Tensor:
    """Calcula T_n(x)^2 em float64 na GPU sem risco de overflow para |x| grande."""
    ax = x.abs()
    inside = ax <= 1.0
    x_in = ax.clamp(max=1.0)
    x_out = ax.clamp(min=1.0)
    # cosh(30)^2 > 1e25: na expressão eps^2*T^2/(1+eps^2*T^2) equivale a 1.0 em fp64
    arg_out = (n * torch.acosh(x_out)).clamp(max=30.0)
    t_val = torch.where(inside, torch.cos(n * torch.acos(x_in)), torch.cosh(arg_out))
    return t_val * t_val


def construir_resposta_cheby2_fase_zero_gpu(
    f_low: float,
    f_high: float,
    fs: float,
    n_fft: int,
    order: int,
    rs_db: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Constrói diretamente na GPU (float64 -> float32) a resposta em frequência
    H_zp(w) = |H_HP(w)|^2 * |H_LP(w)|^2 da cascata Chebyshev Tipo II com bordas
    de -3 dB (passo único) exatamente em f_low e f_high.
    """
    eps_sq = 1.0 / (10.0 ** (rs_db / 10.0) - 1.0)
    inv_eps = math.sqrt(1.0 / eps_sq)
    y_3db = math.cosh(math.acosh(inv_eps) / order)

    k = torch.arange(n_fft // 2 + 1, dtype=torch.float64, device=device)
    omega = 2.0 * math.pi * k / float(n_fft)  # [0, pi]

    # Pré-distorção bilinear: Omega = tan(omega / 2)
    omega_safe = omega.clamp(min=1e-12, max=math.pi - 1e-12)
    Omega = torch.tan(0.5 * omega_safe)

    # Passa-baixas (borda -3 dB de passo único em f_high)
    Omega_s_lp = math.tan(math.pi * f_high / fs) * y_3db
    x_lp = Omega_s_lp / Omega
    t2_lp = _chebyshev_poly_sq(order, x_lp)
    h2_lp = (eps_sq * t2_lp) / (1.0 + eps_sq * t2_lp)
    h2_lp[0] = 1.0
    h2_lp[-1] = 0.0

    # Passa-altas (borda -3 dB de passo único em f_low)
    Omega_s_hp = math.tan(math.pi * f_low / fs) / y_3db
    x_hp = Omega / Omega_s_hp
    t2_hp = _chebyshev_poly_sq(order, x_hp)
    h2_hp = (eps_sq * t2_hp) / (1.0 + eps_sq * t2_hp)
    h2_hp[0] = 0.0  # Rejeição exata de DC

    return (h2_hp * h2_lp).to(torch.float32)


def remover_zero_padding_gpu(
    x_raw: torch.Tensor,
    min_valid_samples: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Identifica na GPU o trecho ativo [start_idx, end_idx) sem zero-padding nas bordas.
    Entrada: x_raw (B, T, K).
    """
    _, T, _ = x_raw.shape
    active = x_raw.abs().amax(dim=2) > NULL_AMP_EPS  # (B, T)
    any_active = active.any(dim=1)                   # (B,)

    start_idx = active.to(torch.int64).argmax(dim=1)
    end_idx = T - active.flip(dims=[1]).to(torch.int64).argmax(dim=1)
    valid_len = torch.where(any_active, end_idx - start_idx, torch.zeros_like(start_idx))
    has_signal = valid_len >= min_valid_samples

    # Índices seguros para exames descartados (evita indexação fora do limite em lote)
    start_safe = torch.where(has_signal, start_idx, torch.zeros_like(start_idx))
    end_safe = torch.where(has_signal, end_idx, torch.full_like(end_idx, min_valid_samples))
    return start_safe, end_safe, valid_len, has_signal


def aplicar_filtro_fase_zero_gpu(
    x_raw: torch.Tensor,
    start_idx: torch.Tensor,
    end_idx: torch.Tensor,
    h_zp: torch.Tensor,
    pad_len: int = FFT_PAD_LEN,
    n_fft: int = FFT_N,
    taper_len: int = FFT_TAPER_LEN,
) -> torch.Tensor:
    """
    Aplica filtragem Chebyshev II fase-zero via cuFFT 100% na GPU sobre o trecho útil
    [start_idx : end_idx] de cada exame, com remoção de média, reflexão ímpar
    nas bordas reais e suavização cossenoidal antes da FFT.

    Retorna tensor (B, T, K) alinhado em t = 0 .. (L - 1), zerado após L.
    """
    B, T, K = x_raw.shape
    device = x_raw.device
    L = end_idx - start_idx  # (B,) >= MIN_VALID_SAMPLES > pad_len

    # 1) Alinha cada exame a partir de t=0 e remove média do trecho válido
    t_base = torch.arange(T, device=device, dtype=torch.int64)[None, :]  # (1, T)
    mask_valid = t_base < L[:, None]                                     # (B, T)
    gather_idx = (start_idx[:, None] + t_base).clamp(0, T - 1)           # (B, T)
    x_aligned = x_raw.gather(1, gather_idx.unsqueeze(2).expand(B, T, K))
    x_aligned = x_aligned * mask_valid.unsqueeze(2)

    mean_valid = x_aligned.sum(dim=1, keepdim=True) / L[:, None, None].clamp(min=1).to(x_raw.dtype)
    x_c = (x_aligned - mean_valid) * mask_valid.unsqueeze(2)             # (B, T, K)

    # 2) Buffer (B, n_fft, K) com reflexão ímpar vetorizada nas duas bordas
    t_fft = torch.arange(n_fft, device=device, dtype=torch.int64)[None, :]  # (1, n_fft)
    u = t_fft - pad_len                                                     # (1, n_fft)
    L_col = L[:, None]                                                      # (B, 1)

    is_left = u < 0
    is_mid = (u >= 0) & (u < L_col)
    is_right = (u >= L_col) & (u < (L_col + pad_len))

    idx_mid = u.clamp(0, T - 1).expand(B, n_fft)
    idx_left = (-u).clamp(0, T - 1).expand(B, n_fft)
    idx_right = (2 * (L_col - 1) - u).clamp(0, T - 1)

    # Suavização cossenoidal nas extremidades mais distantes do sinal real
    ramp = 0.5 * (
        1.0 - torch.cos(math.pi * torch.arange(taper_len, device=device, dtype=x_raw.dtype) / float(taper_len))
    )
    left_taper = torch.ones(pad_len, device=device, dtype=x_raw.dtype)
    left_taper[:taper_len] = ramp
    right_taper = torch.ones(pad_len, device=device, dtype=x_raw.dtype)
    right_taper[-taper_len:] = ramp.flip(dims=[0])

    x_first = x_c[:, 0:1, :]
    last_pos = (L - 1).clamp(0, T - 1)[:, None, None].expand(B, 1, K)
    x_last = x_c.gather(1, last_pos)

    idx_all = torch.where(is_mid, idx_mid, torch.where(is_left, idx_left, idx_right))
    x_gathered = x_c.gather(1, idx_all.unsqueeze(2).expand(B, n_fft, K))

    w_left = left_taper[t_fft.clamp(0, pad_len - 1)].unsqueeze(2)
    w_right = right_taper[(u - L_col).clamp(0, pad_len - 1)].unsqueeze(2)

    val_left = (2.0 * x_first - x_gathered) * w_left
    val_right = (2.0 * x_last - x_gathered) * w_right

    buf = torch.where(
        is_mid.unsqueeze(2),
        x_gathered,
        torch.where(
            is_left.unsqueeze(2),
            val_left,
            torch.where(is_right.unsqueeze(2), val_right, torch.zeros_like(x_gathered)),
        ),
    )

    # 3) Filtragem fase-zero via cuFFT
    spec = torch.fft.rfft(buf, dim=1)
    spec = spec * h_zp[None, :, None]
    y_full = torch.fft.irfft(spec, n=n_fft, dim=1)

    return y_full[:, pad_len : pad_len + T, :] * mask_valid.unsqueeze(2)


# =============================================================================
# DETECTOR DE PICOS R PAN-TOMPKINS (100% GPU EM LOTE)
# =============================================================================

def detectar_picos_r_pan_tompkins_gpu(
    x_raw: torch.Tensor,
    x_filt_aligned: torch.Tensor,
    start_idx: torch.Tensor,
    end_idx: torch.Tensor,
    has_signal: torch.Tensor,
    detect_lead_indices: List[int],
    refine_primary_idx: int,
    refine_fallback_idx: int,
    h_zp_pt: torch.Tensor,
    fs: float = FS_HZ,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Implementação batelada 100% GPU do detector de picos R Pan-Tompkins:
      1) Passa-banda 5–15 Hz fase-zero em DII e V1
      2) Derivada de 5 pontos [-1, -2, 0, 2, 1] / 8
      3) Quadratura + normalização robusta (percentil 98) + soma multi-derivação
      4) Integração em janela móvel simétrica (150 ms)
      5) Máximos locais (período refratário 200 ms) + limiar adaptativo + search-back
      6) Refinamento fiducial (±50 ms) ao ápice do QRS mantendo polaridade dominante
    """
    B, T, _ = x_raw.shape
    device = x_raw.device
    L = end_idx - start_idx

    # 1) Passa-banda QRS 5–15 Hz fase-zero
    det_idx_t = torch.tensor(detect_lead_indices, dtype=torch.long, device=device)
    x_det_raw = x_raw.index_select(2, det_idx_t)  # (B, T, K_det)
    x_bp = aplicar_filtro_fase_zero_gpu(x_det_raw, start_idx, end_idx, h_zp_pt)

    # 2) Derivada de 5 pontos via conv1d depthwise na GPU
    K_det = x_bp.shape[2]
    x_bp_ch = x_bp.permute(0, 2, 1).contiguous()  # (B, K_det, T)
    deriv_kernel = torch.tensor([-1.0, -2.0, 0.0, 2.0, 1.0], device=device, dtype=x_raw.dtype) / 8.0
    deriv_kernel = deriv_kernel.view(1, 1, 5).expand(K_det, 1, 5).contiguous()
    deriv = F.conv1d(x_bp_ch, deriv_kernel, padding=2, groups=K_det)

    # 3) Quadratura + normalização robusta + soma entre derivações
    sq = deriv * deriv  # (B, K_det, T)
    t_idx = torch.arange(T, device=device)[None, :]
    border = int(round(0.04 * fs))  # 40 ms de guarda nas bordas
    inner_mask = (t_idx >= border) & (t_idx < (L[:, None] - border))

    sq_masked = sq * inner_mask.unsqueeze(1)
    scale = torch.quantile(sq_masked, 0.98, dim=2, keepdim=True)
    lead_ativo = scale > 1e-10
    sq_norm = torch.where(lead_ativo, sq_masked / scale.clamp(min=1e-10), torch.zeros_like(sq_masked))
    energy = sq_norm.sum(dim=1, keepdim=True)  # (B, 1, T)

    # 4) Moving Window Integration (150 ms, kernel ímpar simétrico)
    mwi_w = int(round(PT_MWI_MS * 1e-3 * fs))
    if mwi_w % 2 == 0:
        mwi_w += 1
    mwi_kernel = torch.ones((1, 1, mwi_w), device=device, dtype=x_raw.dtype) / float(mwi_w)
    mwi = F.conv1d(energy, mwi_kernel, padding=mwi_w // 2).squeeze(1) * inner_mask

    # 5) Máximos locais com período refratário (200 ms)
    refr = int(round(PT_REFRACTORY_MS * 1e-3 * fs))
    pooled = F.max_pool1d(mwi.unsqueeze(1), kernel_size=2 * refr + 1, stride=1, padding=refr).squeeze(1)
    left_prev = F.pad(mwi[:, :-1], (1, 0), value=-1.0)
    is_local_max = (mwi == pooled) & (mwi > left_prev) & (mwi > 0.0) & inner_mask
    peak_scores = torch.where(is_local_max, mwi, torch.zeros_like(mwi))

    cand_vals, cand_pos = torch.topk(peak_scores, k=PT_MAX_PEAKS, dim=1)

    # Nível QRS robusto: mediana dos picos 2..6 (imune a 1 artefato isolado)
    qrs_ref = cand_vals[:, 1:6].median(dim=1, keepdim=True).values
    thr1 = PT_THR_PRIMARY_FRAC * qrs_ref
    thr_sb = PT_THR_SEARCHBACK_FRAC * qrs_ref

    accepted = (cand_vals >= thr1) & (cand_vals > 0.0) & (qrs_ref > 0.0) & has_signal[:, None]
    INF_POS = 999_999
    pos_acc = torch.where(accepted, cand_pos, torch.full_like(cand_pos, INF_POS))
    pos_acc, _ = torch.sort(pos_acc, dim=1)

    # 5b) Search-back vetorizado na GPU para intervalos > 1,66 * RR_mediana
    rr_init = (pos_acc[:, 1:] - pos_acc[:, :-1]).to(torch.float32)
    valid_rr = (pos_acc[:, 1:] < INF_POS) & (rr_init >= refr) & (rr_init <= int(RRI_MAX_SEC * fs))
    rr_nan = torch.where(valid_rr, rr_init, torch.full_like(rr_init, float("nan")))
    med_rr = torch.nanmedian(rr_nan, dim=1).values
    med_rr = torch.where(torch.isnan(med_rr), torch.full_like(med_rr, 0.8 * fs), med_rr)

    gap_wide = (pos_acc[:, 1:] < INF_POS) & (rr_init > PT_SEARCHBACK_GAP_FACTOR * med_rr[:, None])
    cand_sb_ok = (~accepted) & (cand_vals >= thr_sb) & (cand_vals > 0.0) & has_signal[:, None]

    in_gap = (
        gap_wide[:, :, None]
        & cand_sb_ok[:, None, :]
        & (cand_pos[:, None, :] > (pos_acc[:, :-1, None] + refr))
        & (cand_pos[:, None, :] < (pos_acc[:, 1:, None] - refr))
    )
    sb_scores = torch.where(in_gap, cand_vals[:, None, :], torch.full_like(in_gap, -1.0, dtype=x_raw.dtype))
    best_sb_val, best_sb_idx = sb_scores.max(dim=2)
    best_sb_pos = cand_pos.gather(1, best_sb_idx)
    recovered_pos = torch.where(best_sb_val > 0.0, best_sb_pos, torch.full_like(best_sb_pos, INF_POS))

    merged_pos = torch.cat([pos_acc, recovered_pos], dim=1)
    merged_pos, _ = torch.sort(merged_pos, dim=1)
    pos_final = merged_pos[:, :PT_MAX_PEAKS]

    # 6) Refinamento fiducial (±50 ms) no sinal filtrado (DII, fallback V1)
    ref_p = x_filt_aligned[:, :, refine_primary_idx]
    ref_fb = x_filt_aligned[:, :, refine_fallback_idx]
    use_primary = ref_p.abs().amax(dim=1, keepdim=True) > 1e-5
    ref_sig = torch.where(use_primary, ref_p, ref_fb)

    half_w = int(round(PT_REFINE_HALF_MS * 1e-3 * fs))
    offs = torch.arange(-half_w, half_w + 1, device=device, dtype=torch.int64)
    W_ref = offs.numel()

    valid_pk = pos_final < INF_POS
    cand_ref_pos = (pos_final[:, :, None] + offs[None, None, :]).clamp(0, T - 1)
    win_vals = ref_sig.gather(1, cand_ref_pos.view(B, -1)).view(B, PT_MAX_PEAKS, W_ref)

    # Polaridade dominante do complexo QRS no exame
    arg_abs = win_vals.abs().argmax(dim=2, keepdim=True)
    signed_at_abs = win_vals.gather(2, arg_abs).squeeze(2)
    signed_nan = torch.where(valid_pk, signed_at_abs, torch.full_like(signed_at_abs, float("nan")))
    med_pol = torch.nanmedian(signed_nan, dim=1).values
    is_pos_pol = torch.where(torch.isnan(med_pol), torch.ones_like(med_pol, dtype=torch.bool), med_pol >= 0.0)

    best_off_idx = torch.where(is_pos_pol[:, None], win_vals.argmax(dim=2), win_vals.argmin(dim=2))
    refined = (pos_final + offs[best_off_idx]).clamp(0, T - 1)
    refined = torch.where(valid_pk, refined, torch.full_like(refined, INF_POS))
    refined, _ = torch.sort(refined, dim=1)

    # Remove colisões após refinamento (< período refratário)
    diffs = refined[:, 1:] - refined[:, :-1]
    keep = torch.ones_like(refined, dtype=torch.bool)
    keep[:, 1:] = (refined[:, 1:] < INF_POS) & (diffs >= refr)
    keep[:, 0] = refined[:, 0] < INF_POS
    cleaned = torch.where(keep, refined, torch.full_like(refined, INF_POS))
    cleaned, _ = torch.sort(cleaned, dim=1)
    n_peaks = (cleaned < INF_POS).sum(dim=1)

    return cleaned, n_peaks


# =============================================================================
# SELEÇÃO DA JANELA DE 5 RRIs (6 PICOS R) E CHECAGEM DE QUALIDADE (100% GPU)
# =============================================================================

def selecionar_janela_5rri_gpu(
    x_raw: torch.Tensor,
    start_idx: torch.Tensor,
    end_idx: torch.Tensor,
    has_signal: torch.Tensor,
    peaks_pos: torch.Tensor,
    n_peaks: torch.Tensor,
    check_lead_indices: List[int],
    fs: float = FS_HZ,
) -> Dict[str, torch.Tensor]:
    """
    Seleciona a melhor janela contígua de 6 picos R (5 RRIs) por exame, 100% na GPU:
      - Margens mínimas [-250 ms, +330 ms] antes de r_0 e após r_5 (para Fase 3)
      - RRIs fisiológicos [0,22 s, 2,50 s]
      - Critério dos 2 TCCs: <= 20% de amostras com amplitude nula em cada derivação monitorada
      - Entre as janelas válidas, escolhe a mais próxima do centro do sinal útil.
    """
    B, T, K = x_raw.shape
    device = x_raw.device
    L = end_idx - start_idx
    n_req = N_RRIS_WINDOW + 1  # 6 picos R

    # Alinha sinal bruto ao trecho útil para checar fração de amostras nulas por canal
    t_base = torch.arange(T, device=device, dtype=torch.int64)[None, :]
    gather_idx = (start_idx[:, None] + t_base).clamp(0, T - 1)
    x_raw_al = x_raw.gather(1, gather_idx.unsqueeze(2).expand(B, T, K))

    chk_idx = torch.tensor(check_lead_indices, dtype=torch.long, device=device)
    x_chk = x_raw_al.index_select(2, chk_idx)                      # (B, T, K_chk)
    K_chk = x_chk.shape[2]

    # Critério exato de Braz (Seção 5.2) e Silvan (Seção 3.2): amplitude nula por canal
    is_null_ch = x_chk.abs() <= NULL_AMP_EPS                       # (B, T, K_chk)
    # Soma prefixada por canal -> consulta O(1) para todas as janelas candidatas
    null_prefix = F.pad(is_null_ch.to(torch.int32).cumsum(dim=1), (0, 0, 1, 0), value=0)  # (B, T+1, K_chk)

    # Todas as janelas contíguas de 6 picos R via unfold: (B, n_cand, 6)
    cand_pks = peaks_pos.unfold(dimension=1, size=n_req, step=1)
    r0 = cand_pks[:, :, 0]
    r5 = cand_pks[:, :, -1]
    n_cand = cand_pks.shape[1]

    # 1) Todos os 6 picos existem
    ok_exists = (r5 < 999_999) & has_signal[:, None]

    # 2) Margens mínimas para recorte dos 6 batimentos na Fase 3
    ok_margins = (r0 >= MARGIN_PRE_MIN_SAMPLES) & (r5 <= (L[:, None] - 1 - MARGIN_POST_MIN_SAMPLES))

    # 3) RRIs fisiológicos
    rr_samps = cand_pks[:, :, 1:] - cand_pks[:, :, :-1]  # (B, n_cand, 5)
    rr_min_s = int(round(RRI_MIN_SEC * fs))
    rr_max_s = int(round(RRI_MAX_SEC * fs))
    ok_rri = ((rr_samps >= rr_min_s) & (rr_samps <= rr_max_s)).all(dim=2)

    # 4) Critério dos 2 TCCs: fração máxima de amostras nulas entre as derivações <= 20%
    r0_safe = r0.clamp(0, T - 1)
    r5_safe = r5.clamp(0, T - 1)
    win_samples = (r5_safe - r0_safe + 1).clamp(min=1)  # (B, n_cand)

    idx_r5 = (r5_safe + 1).unsqueeze(2).expand(B, n_cand, K_chk)
    idx_r0 = r0_safe.unsqueeze(2).expand(B, n_cand, K_chk)
    n_nulls_ch = null_prefix.gather(1, idx_r5) - null_prefix.gather(1, idx_r0)  # (B, n_cand, K_chk)
    null_frac_max = (n_nulls_ch.to(torch.float32) / win_samples.unsqueeze(2).to(torch.float32)).amax(dim=2)
    ok_null = null_frac_max <= MAX_NULL_FRACTION

    cand_valid = ok_exists & ok_margins & ok_rri & ok_null

    # Janela válida mais próxima do centro do trecho útil
    center_win = 0.5 * (r0.to(torch.float32) + r5.to(torch.float32))
    center_sig = 0.5 * L[:, None].to(torch.float32)
    dist_center = (center_win - center_sig).abs()
    score = torch.where(cand_valid, dist_center, torch.full_like(dist_center, 1e9))

    best_dist, best_c = score.min(dim=1)
    exam_valid = best_dist < 1e8

    best_pks = cand_pks.gather(1, best_c[:, None, None].expand(B, 1, n_req)).squeeze(1)  # (B, 6)
    best_rri_samps = best_pks[:, 1:] - best_pks[:, :-1]                                 # (B, 5)
    best_rri_sec = best_rri_samps.to(torch.float32) / float(fs)                         # (B, 5)
    best_null_frac = null_frac_max.gather(1, best_c[:, None]).squeeze(1)
    best_rri_mean = best_rri_sec.mean(dim=1)
    best_rri_std = best_rri_sec.std(dim=1, unbiased=False)

    # Motivo de descarte codificado em GPU:
    # 0=válido, 1=sinal nulo/curto, 2=<6 picos R, 3=margem/RRI fora da faixa, 4=>20% nulas
    tem_6_picos = n_peaks >= n_req
    tem_alguma_sem_null = (ok_exists & ok_margins & ok_rri).any(dim=1)
    motivo = torch.zeros(B, dtype=torch.int64, device=device)
    motivo = torch.where(~exam_valid & tem_alguma_sem_null, torch.full_like(motivo, 4), motivo)
    motivo = torch.where(~exam_valid & (~tem_alguma_sem_null) & tem_6_picos, torch.full_like(motivo, 3), motivo)
    motivo = torch.where(~exam_valid & (~tem_6_picos) & has_signal, torch.full_like(motivo, 2), motivo)
    motivo = torch.where(~has_signal, torch.full_like(motivo, 1), motivo)

    # Limites de recorte da janela salva (com margens generosas para Fase 3 fixa/adaptativa)
    win_start = (best_pks[:, 0] - MARGIN_PRE_SAVE_SAMPLES).clamp(min=0)
    win_end = torch.minimum(best_pks[:, -1] + MARGIN_POST_SAVE_SAMPLES + 1, L)
    win_len = (win_end - win_start).clamp(min=1)
    r_peaks_rel = best_pks - win_start[:, None]

    # Histograma de 30 bins dos 5 RRIs (Braz, Seção 5.2) 100% na GPU
    bin_idx = ((best_rri_sec - RRI_HIST_MIN_SEC) / (RRI_HIST_MAX_SEC - RRI_HIST_MIN_SEC) * RRI_HIST_BINS).long()
    bin_idx = bin_idx.clamp(0, RRI_HIST_BINS - 1)
    rri_hist = torch.zeros((B, RRI_HIST_BINS), dtype=torch.float32, device=device)
    rri_hist.scatter_add_(1, bin_idx, torch.ones_like(best_rri_sec))
    rri_hist = rri_hist / float(N_RRIS_WINDOW)  # Densidade relativa (soma = 1)

    return {
        "exam_valid": exam_valid,
        "motivo": motivo,
        "best_pks": best_pks,
        "r_peaks_rel": r_peaks_rel,
        "win_start": win_start,
        "win_end": win_end,
        "win_len": win_len,
        "rri_samps": best_rri_samps,
        "rri_sec": best_rri_sec,
        "rri_mean": best_rri_mean,
        "rri_std": best_rri_std,
        "rri_hist": rri_hist,
        "null_frac": best_null_frac,
    }


# =============================================================================
# ENSAIO PILOTO DA DIVERGÊNCIA DE BANDA DO FILTRO (100% GPU)
# =============================================================================

def _extrair_atributos_piloto_gpu(
    x_filt_al: torch.Tensor,
    best_pks: torch.Tensor,
    rri_sec: torch.Tensor,
    lead_indices: List[int],
    fs: float = FS_HZ,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extrai atributos rápidos de morfologia/espectro (SVD de batimentos + bandas PSD)
    diretamente na GPU para comparar objetivamente as 3 bandas do filtro no piloto.
    """
    N, T, _ = x_filt_al.shape
    device = x_filt_al.device
    idx_l = torch.tensor(lead_indices, dtype=torch.long, device=device)
    x_sel = x_filt_al.index_select(2, idx_l)  # (N, T, 2)

    pre = MARGIN_PRE_MIN_SAMPLES
    post = MARGIN_POST_MIN_SAMPLES - 1
    W = pre + post + 1  # 233 amostras a 400 Hz
    offs = torch.arange(-pre, post + 1, device=device, dtype=torch.int64)
    pos = (best_pks[:, :, None] + offs[None, None, :]).clamp(0, T - 1)  # (N, 6, W)

    feats_list = []
    for k_i in range(x_sel.shape[2]):
        sig = x_sel[:, :, k_i]
        beats = sig.gather(1, pos.view(N, -1)).view(N, 6, W)
        beats = beats - beats.mean(dim=2, keepdim=True)
        # Autovalores da matriz de Gram 6x6 (equivalentes aos quadrados dos valores singulares)
        gram = torch.bmm(beats, beats.transpose(1, 2))
        eigvals = torch.linalg.eigvalsh(gram).clamp(min=0.0).flip(dims=[1])
        svals = torch.sqrt(eigvals + 1e-12)
        tot_e = eigvals.sum(dim=1, keepdim=True).clamp(min=1e-12)
        energy_ratios = eigvals / tot_e
        resid_ratio = 1.0 - energy_ratios[:, 0:1]
        svals_norm = svals / svals.sum(dim=1, keepdim=True).clamp(min=1e-12)
        feats_list.extend([svals_norm, energy_ratios[:, 0:3], resid_ratio])

    # Potência espectral relativa nas bandas do ECG na janela de 5 RRIs (cuFFT)
    r0 = best_pks[:, 0]
    r5 = best_pks[:, -1]
    max_w = 2048
    t_w = torch.arange(max_w, device=device)[None, :]
    win_l = (r5 - r0 + 1).clamp(max=max_w)
    m_w = t_w < win_l[:, None]
    g_w = (r0[:, None] + t_w).clamp(0, T - 1)
    freqs = torch.fft.rfftfreq(max_w, d=1.0 / fs).to(device)
    bands = [(0.5, 3.0), (3.0, 10.0), (10.0, 25.0), (25.0, 40.0), (40.0, 60.0)]

    for k_i in range(x_sel.shape[2]):
        seg = x_sel[:, :, k_i].gather(1, g_w) * m_w
        psd = torch.fft.rfft(seg, dim=1).abs().square()
        tot_p = psd[:, 1:].sum(dim=1, keepdim=True).clamp(min=1e-12)
        for f1, f2 in bands:
            bm = (freqs >= f1) & (freqs < f2)
            feats_list.append(psd[:, bm].sum(dim=1, keepdim=True) / tot_p)
        bm_all = (freqs >= 0.5) & (freqs <= 45.0)
        p_norm = psd[:, bm_all] / psd[:, bm_all].sum(dim=1, keepdim=True).clamp(min=1e-12)
        spec_ent = -(p_norm * torch.log(p_norm.clamp(min=1e-12))).sum(dim=1, keepdim=True)
        feats_list.append(spec_ent)

    X_morph = torch.cat(feats_list, dim=1)
    X_morph_rri = torch.cat([X_morph, rri_sec], dim=1)
    return X_morph, X_morph_rri


def _avaliar_logreg_gpu(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    l2_reg: float = 1.0,
) -> Tuple[float, float]:
    """
    Treina Regressão Logística L2 balanceada (L-BFGS) e calcula F1-score e
    AUC-ROC exatos 100% na GPU.
    """
    mu = X_tr.mean(dim=0, keepdim=True)
    sd = X_tr.std(dim=0, keepdim=True).clamp(min=1e-6)
    X_tr_n = (X_tr - mu) / sd
    X_va_n = (X_va - mu) / sd

    n_tr, d = X_tr_n.shape
    y_f = y_tr.to(torch.float32)
    n_pos = y_f.sum().clamp(min=1.0)
    n_neg = (n_tr - n_pos).clamp(min=1.0)
    w_pos = n_tr / (2.0 * n_pos)
    w_neg = n_tr / (2.0 * n_neg)
    sample_w = torch.where(y_tr == 1, w_pos, w_neg)

    w = torch.zeros(d, device=X_tr.device, dtype=torch.float32, requires_grad=True)
    b = torch.zeros(1, device=X_tr.device, dtype=torch.float32, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        logits = X_tr_n @ w + b
        loss_bce = F.binary_cross_entropy_with_logits(logits, y_f, weight=sample_w, reduction="mean")
        loss = loss_bce + (0.5 * l2_reg / n_tr) * (w * w).sum()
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


def executar_piloto_bandas_filtro(
    h5_path: Path,
    pilot_indices: np.ndarray,
    pilot_codes: np.ndarray,
    pilot_af: np.ndarray,
    lead_names: List[str],
    device: torch.device,
) -> Tuple[Dict, pd.DataFrame]:
    """
    Compara as 3 bandas divergentes do filtro Chebyshev Tipo II (Silvan, Braz, Oliveira)
    estritamente no subconjunto piloto (pilot_train / pilot_val) 100% na GPU e fixa a vencedora.
    """
    print("\n" + "=" * 86)
    print("ENSAIO PILOTO — DIVERGÊNCIA DE BANDA DO FILTRO CHEBYSHEV TIPO II (100% GPU)")
    print("=" * 86)

    with h5py.File(h5_path, "r") as f:
        x_pilot_np = np.asarray(f["tracings"][pilot_indices, :, :], dtype=np.float32)

    x_pilot_gpu = torch.from_numpy(x_pilot_np).to(device)
    y_pilot_gpu = torch.from_numpy(pilot_af.astype(np.int64)).to(device)
    code_pilot_gpu = torch.from_numpy(pilot_codes.astype(np.int64)).to(device)

    det_idx = [lead_names.index(l) for l in RPEAK_DETECT_LEADS]
    ref_p_idx = lead_names.index(RPEAK_REFINE_PRIMARY)
    ref_fb_idx = lead_names.index(RPEAK_REFINE_FALLBACK)

    h_zp_pt = construir_resposta_cheby2_fase_zero_gpu(
        PT_BP_LOW_HZ, PT_BP_HIGH_HZ, FS_HZ, FFT_N, order=4, rs_db=30.0, device=device
    )

    start_idx, end_idx, _, has_signal = remover_zero_padding_gpu(x_pilot_gpu, MIN_VALID_SAMPLES)

    resultados = []
    for cand in FILTER_CANDIDATES:
        h_zp = construir_resposta_cheby2_fase_zero_gpu(
            cand["f_low"], cand["f_high"], FS_HZ, FFT_N, CHEBY2_ORDER, CHEBY2_RS_DB, device
        )

        # Warm-up CUDA + cronometragem pura na GPU
        _ = aplicar_filtro_fase_zero_gpu(x_pilot_gpu[:BATCH_SIZE], start_idx[:BATCH_SIZE], end_idx[:BATCH_SIZE], h_zp)
        torch.cuda.synchronize(device)

        tempos_ms = []
        for _ in range(PILOT_TIMING_REPEATS):
            ev_ini = torch.cuda.Event(enable_timing=True)
            ev_fim = torch.cuda.Event(enable_timing=True)
            ev_ini.record()
            chunks_filt = []
            for s0 in range(0, len(pilot_indices), BATCH_SIZE):
                s1 = min(s0 + BATCH_SIZE, len(pilot_indices))
                chunks_filt.append(
                    aplicar_filtro_fase_zero_gpu(
                        x_pilot_gpu[s0:s1], start_idx[s0:s1], end_idx[s0:s1], h_zp
                    )
                )
            ev_fim.record()
            torch.cuda.synchronize(device)
            tempos_ms.append(ev_ini.elapsed_time(ev_fim))

        x_filt_pilot = torch.cat(chunks_filt, dim=0)
        tempo_med_ms = float(torch.tensor(tempos_ms, device=device).median().item())

        pks, n_pks = detectar_picos_r_pan_tompkins_gpu(
            x_pilot_gpu, x_filt_pilot, start_idx, end_idx, has_signal,
            det_idx, ref_p_idx, ref_fb_idx, h_zp_pt, FS_HZ
        )
        sel = selecionar_janela_5rri_gpu(
            x_pilot_gpu, start_idx, end_idx, has_signal, pks, n_pks, det_idx, FS_HZ
        )
        m_val = sel["exam_valid"]

        X_m, X_mr = _extrair_atributos_piloto_gpu(
            x_filt_pilot[m_val], sel["best_pks"][m_val], sel["rri_sec"][m_val], det_idx, FS_HZ
        )
        y_v = y_pilot_gpu[m_val]
        c_v = code_pilot_gpu[m_val]
        m_tr = c_v == 1
        m_va = c_v == 2

        f1_m, auc_m = _avaliar_logreg_gpu(X_m[m_tr], y_v[m_tr], X_m[m_va], y_v[m_va])
        f1_mr, auc_mr = _avaliar_logreg_gpu(X_mr[m_tr], y_v[m_tr], X_mr[m_va], y_v[m_va])

        resultados.append({
            "divergencia": "Banda filtro Chebyshev II (fase zero)",
            "variante": f"{cand['f_low']}–{cand['f_high']} Hz",
            "trabalho_origem": cand["origem"],
            "f_low": cand["f_low"],
            "f_high": cand["f_high"],
            "n_piloto_validos": int(m_val.sum().item()),
            "tempo_gpu_ms": round(tempo_med_ms, 2),
            "F1_morf_pct": round(100.0 * f1_m, 2),
            "AUC_morf": round(auc_m, 4),
            "F1_completo_pct": round(100.0 * f1_mr, 2),
            "AUC_completo": round(auc_mr, 4),
            "nome_interno": cand["nome"],
        })

    del x_pilot_gpu, x_filt_pilot
    torch.cuda.empty_cache()

    df_res = pd.DataFrame(resultados)

    # Regra de Eficiência: dentre as variantes equivalentes em F1/AUC, vence a mais rápida
    best_f1 = df_res["F1_completo_pct"].max()
    best_auc = df_res["AUC_completo"].max()
    elegiveis = df_res[
        (df_res["F1_completo_pct"] >= best_f1 - PILOT_TOL_F1_PP)
        & (df_res["AUC_completo"] >= best_auc - PILOT_TOL_AUC)
    ].copy()
    if len(elegiveis) == 0:
        elegiveis = df_res.copy()

    min_t = elegiveis["tempo_gpu_ms"].min()
    empate_tempo = elegiveis[elegiveis["tempo_gpu_ms"] <= min_t * (1.0 + PILOT_TIME_TIE_PCT / 100.0)]
    empate_tempo = empate_tempo.assign(
        score_desempate=empate_tempo["F1_completo_pct"]
        + 100.0 * empate_tempo["AUC_completo"]
        + 0.5 * empate_tempo["F1_morf_pct"]
        + 50.0 * empate_tempo["AUC_morf"]
    )
    idx_vencedor = empate_tempo["score_desempate"].idxmax()

    df_res["escolha"] = ["ESCOLHIDA" if i == idx_vencedor else "Descartada" for i in df_res.index]

    col_print = [
        "divergencia", "variante", "trabalho_origem", "tempo_gpu_ms",
        "F1_morf_pct", "AUC_morf", "F1_completo_pct", "AUC_completo", "escolha",
    ]
    print(df_res[col_print].to_string(index=False))

    vencedora = next(c for c in FILTER_CANDIDATES if c["nome"] == df_res.loc[idx_vencedor, "nome_interno"])
    print(
        f"\n[DECISÃO PILOTO] Banda fixada para os 10.000 exames: "
        f"{vencedora['f_low']}–{vencedora['f_high']} Hz ({vencedora['origem']}).\n"
        f"Critério: ΔF1 ≤ {PILOT_TOL_F1_PP:.1f} p.p., ΔAUC ≤ {PILOT_TOL_AUC:.2f}, "
        f"empate técnico de tempo ≤ {PILOT_TIME_TIE_PCT:.1f}%."
    )
    print("=" * 86 + "\n")
    return vencedora, df_res


# =============================================================================
# PROCESSAMENTO COMPLETO DOS 10.000 EXAMES EM LOTES 100% NA GPU
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = configurar_gpu()

    if not FASE1_H5_PATH.exists():
        raise FileNotFoundError(f"Arquivo da Fase 1 não encontrado: {FASE1_H5_PATH}")

    # Leitura apenas de metadados/índices da Fase 1 (I/O em CPU)
    with h5py.File(FASE1_H5_PATH, "r") as f1:
        n_total, n_samples, n_leads = f1["tracings"].shape
        lead_names = json.loads(f1.attrs["lead_names"])
        exam_ids = f1["exam_id"][:]
        patient_ids = f1["patient_id"][:]
        af_labels = f1["AF"][:]
        is_test = f1["is_test"][:]
        is_pilot = f1["is_pilot"][:]
        pilot_code = f1["pilot_code"][:]

    print(
        f"Entrada Fase 1: {n_total:,} exames | shape=({n_total}, {n_samples}, {n_leads}) "
        f"| Derivações: {lead_names}"
    )

    # 1) Ensaio piloto da divergência de banda do filtro
    pilot_indices = np.nonzero(is_pilot == 1)[0]
    banda_escolhida, df_piloto = executar_piloto_bandas_filtro(
        h5_path=FASE1_H5_PATH,
        pilot_indices=pilot_indices,
        pilot_codes=pilot_code[pilot_indices],
        pilot_af=af_labels[pilot_indices],
        lead_names=lead_names,
        device=device,
    )
    piloto_csv_path = OUTPUT_DIR / "fase2_piloto_divergencia_filtro.csv"
    df_piloto.to_csv(piloto_csv_path, index=False)

    # 2) Pré-computa respostas em frequência na GPU (banda vencedora + Pan-Tompkins)
    h_zp_ecg = construir_resposta_cheby2_fase_zero_gpu(
        banda_escolhida["f_low"], banda_escolhida["f_high"],
        FS_HZ, FFT_N, CHEBY2_ORDER, CHEBY2_RS_DB, device
    )
    h_zp_pt = construir_resposta_cheby2_fase_zero_gpu(
        PT_BP_LOW_HZ, PT_BP_HIGH_HZ, FS_HZ, FFT_N, order=4, rs_db=30.0, device=device
    )

    det_idx = [lead_names.index(l) for l in RPEAK_DETECT_LEADS]
    ref_p_idx = lead_names.index(RPEAK_REFINE_PRIMARY)
    ref_fb_idx = lead_names.index(RPEAK_REFINE_FALLBACK)

    out_h5_path = OUTPUT_DIR / "fase2_janelas_preprocessadas.hdf5"
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)

    motivo_counts_gpu = torch.zeros(5, dtype=torch.int64, device=device)
    registros_meta: List[Dict] = []
    n_valid_acum = 0

    with h5py.File(FASE1_H5_PATH, "r") as f_in, h5py.File(out_h5_path, "w") as f_out:
        ds_in = f_in["tracings"]

        # Salva as 12 derivações filtradas na janela [win_start:win_end] para permitir
        # o ensaio piloto K=2 vs. K=12 nas Fases 3 e 4 sem refazer o pré-processamento
        ds_sig = f_out.create_dataset(
            "signals_filtered",
            shape=(0, n_samples, n_leads),
            maxshape=(n_total, n_samples, n_leads),
            dtype=np.float32,
            chunks=(min(BATCH_SIZE, 128), n_samples, n_leads),
            compression=HDF5_COMPRESSION,
        )
        ds_win_len = f_out.create_dataset("win_len", shape=(0,), maxshape=(n_total,), dtype=np.int32)
        ds_r_rel = f_out.create_dataset("r_peaks_rel", shape=(0, N_RRIS_WINDOW + 1), maxshape=(n_total, N_RRIS_WINDOW + 1), dtype=np.int32)
        ds_rri_sec = f_out.create_dataset("rri_5_sec", shape=(0, N_RRIS_WINDOW), maxshape=(n_total, N_RRIS_WINDOW), dtype=np.float32)
        ds_rri_smp = f_out.create_dataset("rri_5_samples", shape=(0, N_RRIS_WINDOW), maxshape=(n_total, N_RRIS_WINDOW), dtype=np.int32)
        ds_rri_hist = f_out.create_dataset("rri_hist_30", shape=(0, RRI_HIST_BINS), maxshape=(n_total, RRI_HIST_BINS), dtype=np.float32)
        ds_orig_idx = f_out.create_dataset("orig_sample_idx", shape=(0,), maxshape=(n_total,), dtype=np.int64)
        ds_exam_id = f_out.create_dataset("exam_id", shape=(0,), maxshape=(n_total,), dtype=np.int64)
        ds_pat_id = f_out.create_dataset("patient_id", shape=(0,), maxshape=(n_total,), dtype=np.int64)
        ds_af = f_out.create_dataset("AF", shape=(0,), maxshape=(n_total,), dtype=np.uint8)
        ds_is_test = f_out.create_dataset("is_test", shape=(0,), maxshape=(n_total,), dtype=np.uint8)
        ds_is_pilot = f_out.create_dataset("is_pilot", shape=(0,), maxshape=(n_total,), dtype=np.uint8)
        ds_pilot_code = f_out.create_dataset("pilot_code", shape=(0,), maxshape=(n_total,), dtype=np.uint8)

        # Metadados de rastreabilidade
        f_out.attrs["fs_hz"] = FS_HZ
        f_out.attrs["lead_names"] = json.dumps(lead_names)
        f_out.attrs["filter_chosen_name"] = banda_escolhida["nome"]
        f_out.attrs["filter_chosen_origin"] = banda_escolhida["origem"]
        f_out.attrs["filter_f_low_hz"] = banda_escolhida["f_low"]
        f_out.attrs["filter_f_high_hz"] = banda_escolhida["f_high"]
        f_out.attrs["filter_order_per_section"] = CHEBY2_ORDER
        f_out.attrs["filter_rs_db"] = CHEBY2_RS_DB
        f_out.attrs["rri_hist_bins"] = RRI_HIST_BINS
        f_out.attrs["rri_hist_range_sec"] = [RRI_HIST_MIN_SEC, RRI_HIST_MAX_SEC]

        t_grid = torch.arange(n_samples, device=device, dtype=torch.int64)[None, :]

        for s0 in tqdm(range(0, n_total, BATCH_SIZE), desc="Pré-processando na GPU", unit="lote"):
            s1 = min(s0 + BATCH_SIZE, n_total)

            # Leitura em lote (I/O) -> memória pinned -> transferência assíncrona para GPU
            x_np = np.asarray(ds_in[s0:s1, :, :], dtype=np.float32)
            x_gpu = torch.from_numpy(x_np).pin_memory().to(device, non_blocking=True)

            # 1) Remoção de zero-padding (GPU)
            start_idx, end_idx, valid_len, has_signal = remover_zero_padding_gpu(x_gpu, MIN_VALID_SAMPLES)

            # 2) Filtragem Chebyshev Tipo II fase-zero (GPU)
            x_filt_al = aplicar_filtro_fase_zero_gpu(x_gpu, start_idx, end_idx, h_zp_ecg)

            # 3) Detecção de picos R Pan-Tompkins (GPU)
            pks, n_pks = detectar_picos_r_pan_tompkins_gpu(
                x_gpu, x_filt_al, start_idx, end_idx, has_signal,
                det_idx, ref_p_idx, ref_fb_idx, h_zp_pt, FS_HZ
            )

            # 4) Seleção da janela de 5 RRIs + controle de qualidade (GPU)
            sel = selecionar_janela_5rri_gpu(
                x_gpu, start_idx, end_idx, has_signal, pks, n_pks, det_idx, FS_HZ
            )

            # Acumula motivos de descarte 100% na GPU
            motivo_counts_gpu += torch.bincount(sel["motivo"], minlength=5)

            val_mask = sel["exam_valid"]
            n_val_b = int(val_mask.sum().item())
            if n_val_b == 0:
                continue

            # Recorta e alinha em t=0 cada janela válida [win_start : win_end] na GPU
            ws_v = sel["win_start"][val_mask]
            wl_v = sel["win_len"][val_mask]
            xf_v = x_filt_al[val_mask]

            g_win = (ws_v[:, None] + t_grid).clamp(0, n_samples - 1)
            m_win = (t_grid < wl_v[:, None]).unsqueeze(2)
            sig_out_gpu = xf_v.gather(1, g_win.unsqueeze(2).expand(n_val_b, n_samples, n_leads)) * m_win
            len_5rri_gpu = sel["r_peaks_rel"][val_mask, -1] - sel["r_peaks_rel"][val_mask, 0] + 1

            # Transfere lote pronto para escrita no disco
            val_idx_local = torch.nonzero(val_mask, as_tuple=False).squeeze(1).cpu().numpy()
            val_idx_global = s0 + val_idx_local

            sig_out_np = sig_out_gpu.cpu().numpy()
            wl_np = wl_v.cpu().numpy().astype(np.int32)
            r_rel_np = sel["r_peaks_rel"][val_mask].cpu().numpy().astype(np.int32)
            rri_sec_np = sel["rri_sec"][val_mask].cpu().numpy().astype(np.float32)
            rri_smp_np = sel["rri_samps"][val_mask].cpu().numpy().astype(np.int32)
            rri_hist_np = sel["rri_hist"][val_mask].cpu().numpy().astype(np.float32)
            rri_mean_np = sel["rri_mean"][val_mask].cpu().numpy().astype(np.float32)
            rri_std_np = sel["rri_std"][val_mask].cpu().numpy().astype(np.float32)
            len_5rri_np = len_5rri_gpu.cpu().numpy().astype(np.int32)
            n_pks_np = n_pks[val_mask].cpu().numpy().astype(np.int32)
            null_f_np = sel["null_frac"][val_mask].cpu().numpy().astype(np.float32)
            vlen_np = valid_len[val_mask].cpu().numpy().astype(np.int32)

            novo_total = n_valid_acum + n_val_b
            ds_sig.resize(novo_total, axis=0)
            ds_win_len.resize(novo_total, axis=0)
            ds_r_rel.resize(novo_total, axis=0)
            ds_rri_sec.resize(novo_total, axis=0)
            ds_rri_smp.resize(novo_total, axis=0)
            ds_rri_hist.resize(novo_total, axis=0)
            ds_orig_idx.resize(novo_total, axis=0)
            ds_exam_id.resize(novo_total, axis=0)
            ds_pat_id.resize(novo_total, axis=0)
            ds_af.resize(novo_total, axis=0)
            ds_is_test.resize(novo_total, axis=0)
            ds_is_pilot.resize(novo_total, axis=0)
            ds_pilot_code.resize(novo_total, axis=0)

            sl = slice(n_valid_acum, novo_total)
            ds_sig[sl] = sig_out_np
            ds_win_len[sl] = wl_np
            ds_r_rel[sl] = r_rel_np
            ds_rri_sec[sl] = rri_sec_np
            ds_rri_smp[sl] = rri_smp_np
            ds_rri_hist[sl] = rri_hist_np
            ds_orig_idx[sl] = val_idx_global
            ds_exam_id[sl] = exam_ids[val_idx_global]
            ds_pat_id[sl] = patient_ids[val_idx_global]
            ds_af[sl] = af_labels[val_idx_global]
            ds_is_test[sl] = is_test[val_idx_global]
            ds_is_pilot[sl] = is_pilot[val_idx_global]
            ds_pilot_code[sl] = pilot_code[val_idx_global]

            for j, g_i in enumerate(val_idx_global):
                registros_meta.append({
                    "fase2_idx": n_valid_acum + j,
                    "orig_sample_idx": int(g_i),
                    "exam_id": int(exam_ids[g_i]),
                    "patient_id": int(patient_ids[g_i]),
                    "AF": int(af_labels[g_i]),
                    "is_test": int(is_test[g_i]),
                    "is_pilot": int(is_pilot[g_i]),
                    "pilot_code": int(pilot_code[g_i]),
                    "valid_exam_samples": int(vlen_np[j]),
                    "n_rpeaks_detected": int(n_pks_np[j]),
                    "win_len_samples": int(wl_np[j]),
                    "len_5rri_samples": int(len_5rri_np[j]),
                    "null_frac_window": float(null_f_np[j]),
                    "rri_mean_sec": float(rri_mean_np[j]),
                    "rri_std_sec": float(rri_std_np[j]),
                })

            n_valid_acum = novo_total

    torch.cuda.synchronize(device)
    tempo_s = time.perf_counter() - t0
    vram_pico_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    tam_mb = out_h5_path.stat().st_size / (1024 ** 2)
    motivo_counts = motivo_counts_gpu.cpu().numpy()

    df_meta2 = pd.DataFrame(registros_meta)
    meta2_csv = OUTPUT_DIR / "fase2_metadados.csv"
    meta2_pq = OUTPUT_DIR / "fase2_metadados.parquet"
    df_meta2.to_csv(meta2_csv, index=False)
    df_meta2.to_parquet(meta2_pq, index=False)

    # Quantis do comprimento das janelas de 5 RRIs calculados na GPU
    len_5rri_gpu_all = torch.tensor(df_meta2["len_5rri_samples"].to_numpy(), dtype=torch.float32, device=device)
    q_vals = torch.quantile(len_5rri_gpu_all, torch.tensor([0.0, 0.05, 0.50, 0.95, 1.0], device=device)).cpu().numpy()
    len_min, len_p5, len_med, len_p95, len_max = [int(round(v)) for v in q_vals]

    n_af_val = int(df_meta2["AF"].sum())
    n_tr_val = int((df_meta2["is_test"] == 0).sum())
    n_te_val = int((df_meta2["is_test"] == 1).sum())
    n_tr_af = int(((df_meta2["is_test"] == 0) & (df_meta2["AF"] == 1)).sum())
    n_te_af = int(((df_meta2["is_test"] == 1) & (df_meta2["AF"] == 1)).sum())
    n_p_tr = int((df_meta2["pilot_code"] == 1).sum())
    n_p_va = int((df_meta2["pilot_code"] == 2).sum())

    print("\n" + "=" * 86)
    print("RESUMO DA FASE 2 — PRÉ-PROCESSAMENTO 100% GPU")
    print("=" * 86)
    print(f"Filtro fixado pelo piloto  : {banda_escolhida['f_low']}–{banda_escolhida['f_high']} Hz ({banda_escolhida['origem']})")
    print(f"Tempo total (10.000 exames): {tempo_s:.2f} s ({n_total / max(tempo_s, 1e-6):.1f} exames/s) | Pico VRAM: {vram_pico_mb:.1f} MB")
    print(f"Arquivo salvo              : {out_h5_path} ({tam_mb:.1f} MB)")
    print("\nAuditoria de retenção / descarte:")
    print(f"  - Válidos retidos (motivo 0)              : {motivo_counts[0]:,} ({100*motivo_counts[0]/n_total:.2f}%)")
    print(f"  - Descartados: sinal nulo / <4,0 s (1)    : {motivo_counts[1]:,}")
    print(f"  - Descartados: <6 picos R detectados (2)  : {motivo_counts[2]:,}")
    print(f"  - Descartados: margem/RRI inválido (3)    : {motivo_counts[3]:,}")
    print(f"  - Descartados: >20% amostras nulas (4)    : {motivo_counts[4]:,}")
    print("\nDistribuição final das janelas válidas:")
    print(f"  - Total : {n_valid_acum:,} | FA={n_af_val:,} ({100*n_af_val/max(n_valid_acum,1):.2f}%)")
    print(f"  - Treino: {n_tr_val:,} | FA={n_tr_af:,} ({100*n_tr_af/max(n_tr_val,1):.2f}%)")
    print(f"  - Teste : {n_te_val:,} | FA={n_te_af:,} ({100*n_te_af/max(n_te_val,1):.2f}%)")
    print(f"  - Piloto: pilot_train={n_p_tr:,} | pilot_val={n_p_va:,}")
    print("\nComprimento N das janelas de 5 RRIs (400 Hz) e unicidade Hankel-BTD:")
    print(f"  - N min={len_min} | P5={len_p5} | mediana={len_med} | P95={len_p95} | max={len_max}")
    print(
        f"  - Dimensão mínima I=floor(N/2)={len_min // 2} "
        f"(condição I,J >= sum(Lr): Silvan R=2,Lr=70 -> 140; Braz R=5,Lr=17 -> 85)"
    )
    print("=" * 86)

    resumo = {
        "banda_escolhida": banda_escolhida,
        "tempo_total_s": round(tempo_s, 3),
        "vram_pico_mb": round(vram_pico_mb, 2),
        "tamanho_h5_mb": round(tam_mb, 2),
        "n_entrada": int(n_total),
        "n_validos": int(n_valid_acum),
        "n_af_validos": n_af_val,
        "n_treino": n_tr_val,
        "n_teste": n_te_val,
        "descartes": {
            "sinal_nulo_ou_curto": int(motivo_counts[1]),
            "menos_de_6_picos_r": int(motivo_counts[2]),
            "margem_ou_rri_invalido": int(motivo_counts[3]),
            "mais_de_20pct_nulas": int(motivo_counts[4]),
        },
        "len_5rri_stats": {
            "min": len_min,
            "p5": len_p5,
            "mediana": len_med,
            "p95": len_p95,
            "max": len_max,
        },
    }
    resumo_path = OUTPUT_DIR / "fase2_resumo.json"
    with open(resumo_path, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    print(f"Piloto salvo em : {piloto_csv_path}")
    print(f"Resumo salvo em : {resumo_path}")


if __name__ == "__main__":
    main()