"""Hankel-BTD real (L,L,1) em lote. NLS Dogleg com produtos JᵀJ sem formar J.

Na mistura Y = MS de Oliveira, cada bloco A_r B_rᵀ representa a Hankel
de uma fonte e c_r é sua coluna de mistura. A fatoração de Vandermonde
motiva o modelo, mas não impomos polos nem unicidade ao ajuste.
O eixo inicial sempre identifica o exame, inclusive nos escalares do PCG.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

SEED = 42
HIST_LEN = 150
BTD7 = ("iter", "relfval", "fval", "relstep", "delta", "rho", "relerr")
Factors = tuple[Tensor, Tensor, Tensor]
EPS = 1e-30


@dataclass(frozen=True)
class Params:
    R: int
    Lr: int
    max_iter: int = 150
    tol_fun: float = 1e-6
    tol_x: float = 1e-6
    cg_steps: int = 12
    precision: str = "double"


def ll1_rnd(exam_ids, lengths, k, n, cfg, device):
    """Sorteia somente as entradas válidas. Padding não consome o RNG."""
    q = cfg.R * cfg.Lr
    size_i = (n + 1) // 2
    a = np.zeros((len(exam_ids), size_i, q))
    b = np.zeros((len(exam_ids), n - size_i + 1, q))
    c = np.empty((len(exam_ids), k, cfg.R))
    for t, (eid, length) in enumerate(zip(exam_ids, lengths, strict=True)):
        rng = np.random.default_rng([SEED, int(eid)])
        i = (int(length) + 1) // 2
        j = int(length) - i + 1
        a[t, :i] = rng.standard_normal((i, q))
        b[t, :j] = rng.standard_normal((j, q))
        c[t] = rng.standard_normal((k, cfg.R))
    return tuple(torch.as_tensor(x, device=device) for x in (a, b, c))


def _dot(x: Factors, y: Factors):
    return sum((a * b).sum((1, 2), dtype=torch.float64) for a, b in zip(x, y))


def _axpy(x: Factors, scale: Tensor, y: Factors):
    return tuple(a + scale[:, None, None] * b for a, b in zip(x, y))


def _where(mask, x, y):
    return tuple(torch.where(mask[:, None, None], a, b) for a, b in zip(x, y))


def _long(x, y, dtype):
    return torch.bmm(x.to(dtype), y.to(dtype)).double()


class Hankel:
    """Operadores H_k e H_kᵀ. Os zeros de um bucket ficam fora do domínio."""

    def __init__(self, x, lengths, implicit, dtype):
        self.dtype = dtype
        n = x.size(-1)
        self.nfft = 1 << (n - 1).bit_length()
        i = (lengths + 1) // 2
        j = lengths - i + 1
        t = torch.arange(n, device=x.device)[None, :]
        self.mi = (t[:, :(n + 1) // 2] < i[:, None]).unsqueeze(-1)
        self.mj = (t[:, :n // 2 + 1] < j[:, None]).unsqueeze(-1)
        w = torch.minimum(torch.minimum(t + 1, lengths[:, None] - t), i[:, None]).clamp_min(0)
        self.norm2 = (x.double().square().sum(1) * w).sum(1)
        self.implicit = implicit
        if implicit:
            self.data = torch.fft.rfft(x.to(dtype), n=self.nfft)
        else:
            self.data = x.to(dtype).unfold(2, self.mj.size(1), 1).contiguous()

    def compact(self, idx):
        self.data, self.norm2, self.mi, self.mj = (
            u.index_select(0, idx) for u in (self.data, self.norm2, self.mi, self.mj)
        )

    def products(self, u, transpose=False):
        mask = self.mj if transpose else self.mi
        if self.implicit:
            # Correlação circular sem aliasing nos índices válidos.
            # i+j <= I+J-2 = N-1. Uma FFT do fator para todas as derivações.
            spec = torch.fft.rfft(u.mT.to(self.dtype).contiguous(), n=self.nfft).conj()
            for h in self.data.unbind(1):
                v = torch.fft.irfft(spec * h[:, None, :], n=self.nfft)
                yield v[:, :, :mask.size(1)].mT.double() * mask
        else:
            for h in self.data.unbind(1):
                yield _long(h.mT if transpose else h, u, self.dtype) * mask


def _blocks(m, r, l):
    return m.reshape(-1, r, l, r, l).sum((2, 4))


class Normal:
    """Gramianos e ação exata de JᵀJ, incluindo os blocos cruzados."""

    def __init__(self, z: Factors, dtype):
        self.a, self.b, self.c = z
        self.dtype = dtype
        self.r = self.c.size(2)
        self.l = self.a.size(2) // self.r
        self.e = self.c.repeat_interleave(self.l, dim=2)
        self.u = self.a.mT @ self.a
        self.v = self.b.mT @ self.b
        self.w = self.e.mT @ self.e
        self.diag = (self.v * self.w, self.u * self.w,
                     _blocks(self.u * self.v, self.r, self.l))

    def apply(self, d: Factors):
        da, db, dc = d
        ad, bd = self.a.mT @ da, self.b.mT @ db
        cd = self.e.mT @ dc.repeat_interleave(self.l, dim=2)
        aa, bb, cc = self.diag
        return (
            _long(da, aa, self.dtype) + _long(self.a, bd * self.w + self.v * cd, self.dtype),
            _long(db, bb, self.dtype) + _long(self.b, ad * self.w + self.u * cd, self.dtype),
            dc @ cc + self.c @ _blocks(ad * self.v + self.u * bd, self.r, self.l),
        )

    def evaluate(self, h: Hankel, gradient=True):
        aa, bb, cc = self.diag
        gc = self.c @ cc
        norm2 = (gc * self.c).sum((1, 2))
        if gradient:
            ga = _long(self.a, aa, self.dtype)
            gb = _long(self.b, bb, self.dtype)
        cross = torch.zeros_like(norm2)
        for k, hb in enumerate(h.products(self.b)):
            ac = (self.a * hb).sum(1).reshape(-1, self.r, self.l).sum(2)
            cross += (ac * self.c[:, k]).sum(1)
            if gradient:
                gc[:, k] -= ac
                ga.addcmul_(hb, self.e[:, k:k+1], value=-1)
        f = (0.5 * (h.norm2 + norm2) - cross).clamp_min(0)
        if not gradient:
            return f
        for k, ha in enumerate(h.products(self.a, transpose=True)):
            gb.addcmul_(ha, self.e[:, k:k+1], value=-1)
        return f, (ga, gb, gc)


def _cholesky(m):
    """Jitter relativo por exame. Em falha, desloca até dominância diagonal."""
    diag = m.diagonal(dim1=1, dim2=2)
    jitter = diag.abs().amax(1).clamp_min(EPS) * 1e-10
    eye = torch.eye(m.size(-1), dtype=m.dtype, device=m.device)
    chol, info = torch.linalg.cholesky_ex(m + jitter[:, None, None] * eye)
    # Evita sincronizar o host por iteração na GPU.
    shift = (m.abs().sum(2) - 2 * diag).amax(1).clamp_min(0) + jitter
    safe, _ = torch.linalg.cholesky_ex(m + shift[:, None, None] * eye)
    return torch.where((info == 0)[:, None, None], chol, safe)


def _pcg(op, g, steps):
    factors = tuple(_cholesky(m) for m in op.diag)

    def precondition(res):
        out = []
        for l, x in zip(factors, res):
            tmp = torch.linalg.solve_triangular(l, x.mT, upper=False)
            out.append(torch.linalg.solve_triangular(l.mT, tmp, upper=True).mT)
        return tuple(out)

    p = tuple(torch.zeros_like(x) for x in g)
    res = tuple(-x for x in g)
    d = precondition(res)
    rz = _dot(res, d)
    cutoff = rz * 1e-16
    for t in range(steps):
        hd = op.apply(d)
        curvature = _dot(d, hd)
        valid = (rz > cutoff) & (curvature > EPS)
        alpha = torch.where(valid, rz / curvature.clamp_min(EPS), 0.)
        p = _axpy(p, alpha, d)
        if t + 1 == steps:
            break
        res = _axpy(res, -alpha, hd)
        u = precondition(res)
        new = _dot(res, u)
        beta = torch.where(valid, new / rz.clamp_min(EPS), 0.)
        d = _axpy(u, beta, d)
        rz = torch.where(valid, new, 0.)
    return p


def _dogleg(op, g, radius, steps):
    gg = _dot(g, g)
    alpha = gg / _dot(g, op.apply(g)).clamp_min(EPS)
    pc = tuple(-alpha[:, None, None] * x for x in g)
    gn = _pcg(op, g, steps)
    # Se o PCG estagnou sem produzir direção de descida, usa Cauchy.
    gn = _where(_dot(gn, g) < 0, gn, pc)
    diff = tuple(a - b for a, b in zip(gn, pc))
    aa, ab = _dot(diff, diff), _dot(pc, diff)
    slack = radius.square() - _dot(pc, pc)
    root = (ab.square() + aa * slack).clamp_min(0).sqrt()
    tau = torch.where(ab >= 0, slack / (root + ab).clamp_min(EPS),
                      (root - ab) / aa.clamp_min(EPS)).clamp(0, 1)
    along = -radius / gg.sqrt().clamp_min(EPS)
    edge = tuple(along[:, None, None] * x for x in g)
    path = _where(slack <= 0, edge, _axpy(pc, tau, diff))
    return _where(_dot(gn, gn) <= radius.square(), gn, path)


@torch.no_grad()
def ll1_nls(signals, exam_ids, cfg: Params, *, device="cpu", implicit=False, lengths=None):
    """Entrada (lote, K, N), opcionalmente com zeros à direita. Saída em NumPy."""
    x = torch.as_tensor(signals, device=device, dtype=torch.float64)
    batch, k, n = x.shape
    lengths = np.full(batch, n) if lengths is None else np.asarray(lengths)
    if (lengths.shape != (batch,) or len(exam_ids) != batch or batch < 1 or k < 1
            or np.any(lengths < 1) or np.any(lengths > n)
            or min(cfg.R, cfg.Lr, cfg.max_iter, cfg.cg_steps) < 1
            or cfg.precision not in ("mixed", "double")):
        raise ValueError("Dimensões, comprimentos ou parâmetros BTD inválidos.")
    dtype = torch.float32 if cfg.precision == "mixed" else torch.float64
    sizes = torch.as_tensor(lengths, device=device)
    x = x.masked_fill(torch.arange(n, device=device) >= sizes[:, None, None], 0)
    h = Hankel(x, sizes, implicit, dtype)
    z = ll1_rnd(exam_ids, lengths, k, n, cfg, device)
    radius = _dot(z, z).sqrt()
    idx = torch.arange(batch, device=device)
    active = torch.ones_like(idx, dtype=torch.bool)
    final = x.new_zeros((batch, len(BTD7)))
    history = x.new_zeros((batch, 2, HIST_LEN), dtype=torch.float32)

    for t in range(1, cfg.max_iter + 1):
        op = Normal(z, dtype)
        f, g = op.evaluate(h)
        if t == 1:
            f0 = f.clamp_min(EPS)
        p = _dogleg(op, g, radius, cfg.cg_steps)
        norm_p = _dot(p, p).sqrt()
        relstep = norm_p / _dot(z, z).sqrt().clamp_min(EPS)
        pred = -_dot(g, p) - 0.5 * _dot(p, op.apply(p))
        trial = tuple(u + v for u, v in zip(z, p))
        ft = Normal(trial, dtype).evaluate(h, gradient=False)
        rho = torch.where(pred > 0, (f - ft) / pred, 0.)
        accepted = active & (rho > 0)
        relfval = torch.where(accepted, (f - ft).abs() / f0, 0.)
        fnew = torch.where(accepted, ft, f)
        radius = torch.where(rho < 0.25, 0.25 * radius,
                             torch.where((rho > 0.75) & (norm_p >= 0.99 * radius),
                                         2 * radius, radius))
        z = _where(accepted, trial, z)
        relerr = (2 * fnew / h.norm2.clamp_min(EPS)).sqrt()
        row = torch.stack((torch.full_like(f, t), relfval, fnew, relstep,
                           radius, rho, relerr), dim=1)
        final[idx] = torch.where(active[:, None], row, final[idx])
        if t <= HIST_LEN:
            pair = torch.stack((fnew, radius), dim=1)
            history[idx, :, t - 1] = torch.where(active[:, None], pair, 0.).float()
        active = active & ~((accepted & (relfval <= cfg.tol_fun)) | (relstep <= cfg.tol_x))
        del op, trial, p, g
        if t % 8 == 0 and t < cfg.max_iter:
            keep = active.nonzero(as_tuple=True)[0]
            if not keep.numel():
                break
            if keep.numel() < idx.numel():
                z = tuple(u.index_select(0, keep) for u in z)
                idx, radius, active, f0 = idx[keep], radius[keep], active[keep], f0[keep]
                h.compact(keep)

    values, hist = final.cpu().numpy(), history.cpu().numpy()
    if not np.isfinite(values).all() or not np.isfinite(hist).all():
        raise FloatingPointError("BTD não finita. Verifique os sinais e a precisão.")
    out = dict(zip(BTD7, values.T))
    out["iter"] = out["iter"].astype(np.int32)
    out.update(hist_fval=hist[:, 0], hist_delta=hist[:, 1])
    return out
