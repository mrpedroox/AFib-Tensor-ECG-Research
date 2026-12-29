"""Configuração local do pipeline Windows. CPU e CUDA compartilham o protocolo 70/15/15."""
from __future__ import annotations

import json
import os
import re
import time
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import psutil
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_DIR = SCRIPT_DIR.parent / "exames"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "pipeline_resultados"
CODE15_LEADS = ("DI", "DII", "DIII", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
CPU_THREADS = int(os.getenv("PESQUISA_CPU_THREADS", os.cpu_count() or 4))
if CPU_THREADS < 1:
    raise ValueError("PESQUISA_CPU_THREADS deve ser positivo.")


def obter_derivacoes_selecionadas():
    names = tuple(x.strip().upper() for x in os.getenv("PESQUISA_LEADS", "DII,V1").split(","))
    if not set(names).issubset(CODE15_LEADS) or len(set(names)) != len(names):
        raise ValueError(f"PESQUISA_LEADS inválido ou com repetição: {names}. Use DII,V1.")
    return names


DEFAULT_LEADS = obter_derivacoes_selecionadas()


def obter_diretorios() -> tuple[Path, Path]:
    base = os.getenv("PESQUISA_BASE_DIR", "").strip()
    out = os.getenv("PESQUISA_OUTPUT_DIR", "").strip()
    return (Path(base).expanduser().resolve() if base else DEFAULT_BASE_DIR,
            Path(out).expanduser().resolve() if out else DEFAULT_OUTPUT_DIR)


def listar_partes_hdf5(base_dir: Path) -> list[str]:
    parts = [path for path in base_dir.glob("*.hdf5")
             if path.is_file() and not path.name.startswith("fase")]

    def ordem(path):
        match = re.search(r"(\d+)", path.stem)
        return (0, int(match.group()), path.name) if match else (1, 0, path.name)

    return [path.name for path in sorted(parts, key=ordem)]


def assinatura_protocolo(pacientes, split, piloto, picos, filtro, janela) -> str:
    """Mesma assinatura do protocolo usada pelos bancos HDF5 da versão CPU."""
    digest = sha256(f"{filtro}|{janela}".encode())
    for v in (pacientes, split, piloto, picos):
        digest.update(np.asarray(v, dtype="<i8").tobytes())
    return digest.hexdigest()


def validar_particoes(f):
    """Rejeita bancos 80/20 legados e pacientes em mais de uma partição."""
    keys = ("exam_id", "patient_id", "AF", "split_code", "is_val", "is_test", "pilot_code", "is_pilot")
    if any(k not in f for k in keys):
        raise ValueError(f"{f.filename} sem metadados 70/15/15. Refaça as fases anteriores.")
    ids, pid, y, split, val, test, pilot, is_pilot = (f[k][:] for k in keys)
    if (ids.ndim != 1 or any(v.shape != ids.shape for v in (pid, y, split, val, test, pilot, is_pilot))
            or np.any(ids <= 0) or np.unique(ids).size != len(ids) or not np.isin(y, [0, 1]).all()
            or set(np.unique(split)) != {0, 1, 2} or not np.array_equal(val, split == 1)
            or not np.array_equal(test, split == 2) or not np.isin(pilot, [0, 1, 2]).all()
            or not np.array_equal(is_pilot, pilot > 0) or np.any((pilot > 0) & (split != 0))):
        raise ValueError(f"IDs, rótulos ou códigos de partição inválidos em {f.filename}.")
    for groups in (split, pilot):
        if len(np.unique(np.column_stack((pid, groups)), axis=0)) != np.unique(pid).size:
            raise ValueError(f"Paciente em partições distintas em {f.filename}.")


@lru_cache(maxsize=None)
def dispositivo(opcao: str | None = None) -> torch.device:
    modo = (opcao or os.getenv("PESQUISA_DEVICE", "auto")).strip().lower()
    if modo not in ("auto", "cpu", "cuda"):
        raise ValueError("PESQUISA_DEVICE deve ser auto, cuda ou cpu.")
    if modo == "auto":
        modo = "cuda" if torch.cuda.is_available() else "cpu"
    if modo == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível. Verifique driver e PyTorch ou use PESQUISA_DEVICE=cpu.")
    return torch.device(modo)


def configurar_execucao(seed=42, extra_info="", opcao=None):
    device = dispositivo(opcao)
    torch.manual_seed(seed)
    torch.set_num_threads(CPU_THREADS)
    try:
        torch.set_num_interop_threads(max(1, min(4, CPU_THREADS // 2)))
    except RuntimeError:
        pass  # Ambiente interativo já configurado.
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        print(f"CUDA | {torch.cuda.get_device_name(device)}")
    print(f"PyTorch {torch.__version__} | {device} | CPU {CPU_THREADS} threads | {extra_info}")
    print(f"Saídas em {obter_diretorios()[1]}")
    return device, CPU_THREADS


def tensor_lote(array: np.ndarray, device: torch.device) -> torch.Tensor:
    x = torch.from_numpy(array)
    if device.type == "cuda":
        return x.pin_memory().to(device, non_blocking=True)
    return x


def marcar_tempo(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def medir_vram_pico_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated(device) / 2**20, 2)
    return 0.0


def medir_ram_atual_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def medir_ram_pico_mb() -> float:
    if os.name == "nt":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.


def verificar_xgboost(modelo):
    """Impede que um fallback silencioso para CPU seja registrado como treino CUDA."""
    if dispositivo().type == "cuda":
        cfg = json.loads(modelo.get_booster().save_config())
        if not cfg["learner"]["generic_param"]["device"].startswith("cuda"):
            raise RuntimeError("XGBoost não ativou CUDA. Verifique o pacote ou use PESQUISA_DEVICE=cpu.")
