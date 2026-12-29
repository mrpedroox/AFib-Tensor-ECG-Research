"""Hankel-BTD opcional entre as Fases 3 e 5 do protocolo 70/15/15 do Windows."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from uuid import uuid4

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score
from tqdm import tqdm
from xgboost import XGBClassifier

from config_gpu import (
    CPU_THREADS, DEFAULT_LEADS, assinatura_protocolo, configurar_execucao,
    obter_diretorios, validar_particoes,
)
from hankel_btd_torch import BTD7, SEED, Params, ll1_nls

FORCAR_POSTO_METODO_B: tuple[int, int] | None = None
POSTOS_B = ((5, 17), (2, 70))  # Cardoso/Braz e Silvan, respectivamente
PILOT_TOL_F1_PP = 1.0
PILOT_TOL_AUC = 0.01
PILOT_TIME_TIE_PCT = 2.0
C_FIEL = Params(2, 20, max_iter=1000, tol_fun=1e-12, tol_x=1e-6)
BUCKET_WIDTH = 128
_, ROOT = obter_diretorios()
FIEL = ROOT / "fase4b_btd_fiel"
RAPIDO = ROOT / "fase4c_btd_rapido"


@dataclass
class Dados:
    ids: np.ndarray
    leads: list[str]
    janelas: list[np.ndarray]
    rep: np.ndarray
    rri: np.ndarray
    af: np.ndarray
    piloto: np.ndarray
    codigo: np.ndarray
    filtro: str
    protocolo: str


def ler_dados(permitir_um: bool) -> Dados:
    with (h5py.File(ROOT / "fase2/fase2_janelas_preprocessadas.hdf5", "r") as f2,
          h5py.File(ROOT / "fase3/fase3_svd_resultados.hdf5", "r") as f3):
        if "split_code" not in f2 or "split_code" not in f3 or "x_rep_233" not in f3:
            raise ValueError(
                "Entradas incompatíveis com o protocolo 70/15/15. Execute as Fases 1–3 "
                'de scripts-windows-vic com PESQUISA_LEADS="DII,V1" e confira PESQUISA_OUTPUT_DIR.'
            )
        validar_particoes(f2)
        validar_particoes(f3)
        leads = json.loads(f2.attrs["lead_names"])
        k = len(leads)
        if k < 2 and not permitir_um:
            raise ValueError('BTD exige K >= 2. Refaça as Fases 1–3 com PESQUISA_LEADS="DII,V1" '
                             'ou use --allow-1lead apenas para uma ablação sem diversidade espacial.')
        if (leads != json.loads(f3.attrs["lead_names_svd"]) or len(set(leads)) != k
                or (os.getenv("PESQUISA_LEADS") and tuple(leads) != DEFAULT_LEADS)):
            raise ValueError("Derivações distintas, repetidas ou fora de ordem nas Fases 2/3 e ambiente.")
        if (f2.attrs["fs_hz"] != 400 or f3.attrs["fs_hz"] != 400
                or f3.attrs["win_mode_chosen"] != "fixa"):
            raise ValueError("Requer 400 Hz e janela fixa da Fase 3 (−250 a +330 ms).")
        n = len(f2["exam_id"])
        meta = {}
        for key in ("exam_id", "patient_id", "split_code", "is_pilot", "pilot_code", "AF"):
            v = f2[key][:]
            if v.shape != (n,) or not np.array_equal(v, f3[key][:]):
                raise ValueError(f"{key} desalinhado entre as Fases 2 e 3.")
            meta[key] = v
        ids, pid, split = meta["exam_id"], meta["patient_id"], meta["split_code"]
        code = meta["pilot_code"]
        pilot = np.flatnonzero((meta["is_pilot"] == 1) & (split == 0))
        peaks, win = f2["r_peaks_rel"][:], f2["win_len"][:]
        sig, rep = f2["signals_filtered"], f3["x_rep_233"][:]
        rri = f2["rri_5_sec"][:]
        if (sig.ndim != 3 or sig.shape[::2] != (n, k) or rep.shape != (n, k, 233)
                or peaks.shape != (n, 6) or win.shape != (n,) or rri.shape != (n, 5)
                or np.any(win > sig.shape[1]) or np.any(peaks[:, 0] < 0)
                or np.any(peaks[:, -1] >= win) or np.any(np.diff(peaks) <= 0)
                or not np.allclose(np.diff(peaks) / 400., rri) or not np.isfinite(rep).all()):
            raise ValueError("Forma, janela, picos R, RRIs ou x_rep_233 inconsistentes.")
        windows = []
        # Lê blocos contíguos do HDF5. O último pico R pertence à janela.
        for start in range(0, n, 128):
            for i, signal in enumerate(sig[start:start+128], start):
                x = signal[peaks[i, 0]:peaks[i, -1] + 1].T.copy()
                if not np.isfinite(x).all():
                    raise ValueError(f"Sinal não finito no exame {ids[i]}.")
                windows.append(x)
        filtro = str(f2.attrs["filter_chosen_name"])
        protocolo = assinatura_protocolo(pid, split, code, peaks, filtro, f3.attrs["win_mode_chosen"])
        return Dados(ids.astype(np.int64), leads, windows, rep, rri, meta["AF"], pilot, code,
                     filtro, protocolo)


def limite_lote(n, cfg, requested):
    # Orçamento aproximado de 1,8 GiB para fatores, PCG, Gramianos e FFTs.
    # Reserva adicional para bibliotecas, planos e fragmentação do alocador.
    q = cfg.R * cfg.Lr
    bytes_exam = 8 * (18 * (n + 1) * q + 24 * q * q)
    return max(1, min(requested, int(1.8 * 2**30) // bytes_exam))


def extrair(data, indices, metodo, cfg, batch, device, desc=None):
    """Agrupa por comprimento e dispersa na ordem de entrada, inclusive após OOM."""
    inicio = time.perf_counter()
    implicit = metodo == "B"
    if implicit:
        lengths = np.array([data.janelas[i].shape[1] for i in indices])
        buckets = ((lengths + BUCKET_WIDTH - 1) // BUCKET_WIDTH) * BUCKET_WIDTH
    else:
        lengths = buckets = np.full(len(indices), 233)
    result = {"seg_amortized_s": np.zeros(len(indices), dtype=np.float32)}
    with tqdm(total=len(indices), desc=desc, unit="exame", disable=desc is None) as bar:
        for size in np.unique(buckets):
            size = int(size)
            order = np.flatnonzero(buckets == size)
            limit = limite_lote(size, cfg, batch) if implicit else batch
            pos = 0
            while pos < len(order):
                loc = order[pos:pos+limit]
                idx = indices[loc]
                t = time.perf_counter()
                if implicit:
                    x = np.zeros((len(idx), len(data.leads), size), dtype=np.float32)
                    for j, i in enumerate(idx):
                        window = data.janelas[i]
                        x[j, :, :window.shape[1]] = window
                else:
                    x = data.rep[idx]
                try:
                    out = ll1_nls(x, data.ids[idx], cfg, device=device, implicit=implicit,
                                  lengths=lengths[loc])
                except torch.cuda.OutOfMemoryError:
                    if device != "cuda" or len(idx) == 1:
                        raise
                    out = None
                if out is None:
                    # Fora do except para liberar o traceback e seus tensores.
                    torch.cuda.empty_cache()
                    limit = len(idx) // 2
                    tqdm.write(f"Memória CUDA insuficiente. Repetindo lote com {limit} exames.")
                    continue
                result["seg_amortized_s"][loc] = (time.perf_counter() - t) / len(idx)
                for name, values in out.items():
                    if name not in result:
                        result[name] = np.empty((len(indices), *values.shape[1:]), dtype=values.dtype)
                    result[name][loc] = values
                pos += len(loc)
                bar.update(len(loc))
    # ll1_nls transfere para CPU antes de retornar. Inclui agrupamento e retries.
    total = time.perf_counter() - inicio
    result["seg_amortized_s"] *= total / result["seg_amortized_s"].sum(dtype=np.float64)
    return result, total


def avaliar_piloto(x, y, tr, va):
    model = XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1, tree_method="hist",
                          device="cpu", random_state=SEED, n_jobs=CPU_THREADS,
                          scale_pos_weight=float((y[tr] == 0).sum() / (y[tr] == 1).sum()))
    model.fit(x[tr], y[tr])
    prob = model.predict_proba(x[va])[:, 1]
    return 100 * f1_score(y[va], prob >= 0.5), roc_auc_score(y[va], prob)


def escolher_posto(data, args):
    if FORCAR_POSTO_METODO_B is not None and FORCAR_POSTO_METODO_B not in POSTOS_B:
        raise ValueError(f"FORCAR_POSTO_METODO_B deve pertencer a {POSTOS_B}.")
    if args.skip_pilot:
        return FORCAR_POSTO_METODO_B or POSTOS_B[0]
    idx = data.piloto
    tr, va = data.codigo[idx] == 1, data.codigo[idx] == 2
    y = data.af[idx]
    if any(np.unique(y[m]).size != 2 for m in (tr, va)):
        raise ValueError("Cada partição do piloto precisa de ambas as classes.")
    rows = []
    for r, l in POSTOS_B:
        cfg = Params(r, l, precision=args.precision)
        extrair(data, idx[:2], "B", replace(cfg, max_iter=2), args.batch_b, args.device)
        out, tempo = extrair(data, idx, "B", cfg, args.batch_b, args.device, f"Piloto B ({r},{l})")
        btd = np.column_stack([out[key] for key in BTD7])
        f1, auc = avaliar_piloto(btd, y, tr, va)
        f1c, aucc = avaliar_piloto(np.column_stack((data.rri[idx], btd)), y, tr, va)
        rows.append(dict(R=r, Lr=l, n_train=tr.sum(), n_val=va.sum(), tempo_s=tempo,
                         device=args.device, precision=cfg.precision, max_iter=cfg.max_iter,
                         F1_btd7_pct=f1, AUC_btd7=auc, F1_rri_btd7_pct=f1c, AUC_rri_btd7=aucc))
    df = pd.DataFrame(rows)
    f, a = df.F1_rri_btd7_pct, df.AUC_rri_btd7
    eligible = (f >= f.max() - PILOT_TOL_F1_PP) & (a >= a.max() - PILOT_TOL_AUC)
    score = f + 100 * a
    if not eligible.any():
        eligible = score >= score.max() - (PILOT_TOL_F1_PP + 100 * PILOT_TOL_AUC)
    tie = eligible & (df.tempo_s <= df.tempo_s[eligible].min() * (1 + PILOT_TIME_TIE_PCT / 100))
    winner = (score + 0.5 * df.F1_btd7_pct)[tie].idxmax()
    selected = FORCAR_POSTO_METODO_B or POSTOS_B[winner]
    df["vencedor_piloto"] = df.index == winner
    df["posto_aplicado"] = df.index == POSTOS_B.index(selected)
    df.to_csv(RAPIDO / "fase4_piloto_divergencia_btd.csv", index=False)
    return selected


def benchmark(data, bancos):
    if not len(data.piloto):
        raise ValueError("Sem exames do piloto para benchmark.")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(data.piloto, min(64, len(data.piloto)), replace=False)
    rows = []
    for tag, cfg, batch in bancos:
        times = {}
        for device in ("cuda", "cpu"):
            extrair(data, idx[:2], tag[0], replace(cfg, max_iter=2), batch, device)
            _, times[device] = extrair(data, idx, tag[0], cfg, batch, device, f"Benchmark {tag} {device}")
        rows.append(dict(banco=tag, **asdict(cfg), seed=SEED, n=len(idx), batch=batch,
                         cpu_s=times["cpu"], gpu_s=times["cuda"],
                         cpu_exames_s=len(idx) / times["cpu"], gpu_exames_s=len(idx) / times["cuda"],
                         speedup=times["cpu"] / times["cuda"],
                         estimativa_cpu_s=times["cpu"] * len(data.ids) / len(idx)))
    pd.DataFrame(rows).to_csv(RAPIDO / "fase4_benchmark_gpu_cpu.csv", index=False)


def gerar_banco(data, tag, cfg, batch, args, run_id):
    metodo, modo = tag.split("_")
    folder = FIEL if modo == "fiel" else RAPIDO
    path = folder / f"{folder.name}_metodo_{metodo}.hdf5"
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    out, tempo = extrair(data, np.arange(len(data.ids)), metodo, cfg, batch, args.device, tag)
    peak = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else 0.
    attrs = dict(metodo=metodo, modo=modo, **asdict(cfg), lead_names=json.dumps(data.leads),
                 k_leads=len(data.leads), device=args.device, seed=SEED, batch_solicitado=batch,
                 filtro=data.filtro, protocolo=data.protocolo, run_id=run_id,
                 tempo_total_s=tempo, pico_cuda_mib=peak,
                 piloto_executado=not args.skip_pilot, posto_forcado=FORCAR_POSTO_METODO_B is not None)
    tmp = path.with_suffix(".hdf5.tmp")
    with h5py.File(tmp, "w") as f:
        f.attrs.update(attrs)
        f.create_dataset("exam_id", data=data.ids, dtype="int64")
        for key, values in out.items():
            f.create_dataset(key, data=values)
    tmp.replace(path)
    print(f"{tag} salvo em {path} ({tempo:.2f} s, pico alocado CUDA {peak:.1f} MiB)")
    return {**attrs, "lead_names": data.leads, "n_exames": len(data.ids), "arquivo": path.name}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), help="Sobrescreve PESQUISA_DEVICE")
    cli.add_argument("--batch-b", type=int, default=64)
    cli.add_argument("--batch-c", type=int, help="Teto comum para C (padrões 256 fiel e 512 rápido)")
    cli.add_argument("--precision", choices=("mixed", "double"), default="mixed")
    cli.add_argument("--skip-bench", action="store_true")
    cli.add_argument("--skip-pilot", action="store_true", help="Usar posto forçado ou (5,17)")
    cli.add_argument("--allow-1lead", action="store_true")
    args = cli.parse_args()
    if args.batch_b < 1 or (args.batch_c is not None and args.batch_c < 1):
        cli.error("Os lotes precisam ser positivos.")
    device, _ = configurar_execucao(SEED, opcao=args.device)
    args.device = device.type
    data = ler_dados(args.allow_1lead)
    print(f"Fase 4 | {args.device} | {data.leads} | {len(data.ids)} exames")
    for folder in (FIEL, RAPIDO):
        folder.mkdir(parents=True, exist_ok=True)
    rank = escolher_posto(data, args)
    print(f"Posto aplicado a B (R,Lr) = {rank}")
    bancos = [
        ("C_fiel", C_FIEL, args.batch_c or 256),
        ("C_rapido", Params(2, 20, precision=args.precision), args.batch_c or 512),
        ("B_rapido", Params(*rank, precision=args.precision), args.batch_b),
    ]
    if args.device == "cuda" and not args.skip_bench:
        benchmark(data, bancos)
    run_id = uuid4().hex
    summaries = {}
    for tag, cfg, batch in bancos:
        summaries[tag] = gerar_banco(data, tag, cfg, batch, args, run_id)
    for path, tags in ((FIEL / "fase4b_resumo.json", ["C_fiel"]),
                       (RAPIDO / "fase4c_resumo.json", ["B_rapido", "C_rapido"])):
        summary = {"bancos": {key: summaries[key] for key in tags},
                   "tempo_total_s": sum(summaries[key]["tempo_total_s"] for key in tags)}
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


if __name__ == "__main__":
    main()
