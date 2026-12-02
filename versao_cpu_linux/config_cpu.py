# -*- coding: utf-8 -*-
"""
Configuração centralizada de caminhos Linux e paralelismo em CPU (sem GPU NVIDIA).

Por padrão, lê exclusivamente os exames presentes em:
  /home/pedro/Área de trabalho/pesquisa/exames/
e salva os resultados do pipeline em:
  /home/pedro/Área de trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/
"""

from __future__ import annotations

import os
import re
import resource
from pathlib import Path
from typing import List, Tuple

import torch

# =============================================================================
# DIRETÓRIOS PADRÃO NO LINUX
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent  # .../pesquisa
CPU_DIR = Path(__file__).resolve().parent              # .../pesquisa/versao_cpu_linux

# Pasta padrão contendo exams.csv e os arquivos HDF5 disponíveis (somente leitura)
DEFAULT_BASE_DIR = PROJECT_ROOT / "exames"
DEFAULT_OUTPUT_DIR = CPU_DIR / "pipeline_resultados"

# Ordem oficial das 12 derivações no CODE-15% (Ribeiro et al., 2021)
CODE15_LEADS: Tuple[str, ...] = (
    "DI", "DII", "DIII", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)


def obter_derivacoes_selecionadas(default: Tuple[str, ...] = ("DII",)) -> Tuple[str, ...]:
    """
    Retorna a tupla de derivações ativas no pipeline (padrão: apenas 1 lead = ('DII',)).
    Pode ser sobrescrita via PESQUISA_LEADS (ex.: PESQUISA_LEADS='V1' ou 'DII,V1').
    """
    env_leads = os.environ.get("PESQUISA_LEADS", "").strip()
    if env_leads:
        leads = tuple(p.strip().upper() for p in env_leads.split(",") if p.strip())
        invalidas = [l for l in leads if l not in CODE15_LEADS]
        if invalidas:
            raise ValueError(
                f"Derivações inválidas em PESQUISA_LEADS={env_leads!r}: {invalidas}. "
                f"Válidas: {list(CODE15_LEADS)}"
            )
        if leads:
            return leads
    return default


# Configuração padrão atual: 1 única derivação (DII)
DEFAULT_LEADS: Tuple[str, ...] = obter_derivacoes_selecionadas(("DII",))


def obter_diretorios() -> Tuple[Path, Path]:
    """
    Resolve (BASE_DIR, PIPE_DIR):
      - Por padrão usa ../exames como entrada e ./pipeline_resultados como saída.
      - Pode ser sobrescrito via PESQUISA_BASE_DIR e PESQUISA_OUTPUT_DIR.
    """
    env_base = os.environ.get("PESQUISA_BASE_DIR", "").strip()
    if env_base:
        base_dir = Path(env_base).expanduser().resolve()
    else:
        base_dir = DEFAULT_BASE_DIR

    env_out = os.environ.get("PESQUISA_OUTPUT_DIR", "").strip()
    if env_out:
        pipe_dir = Path(env_out).expanduser().resolve()
    else:
        pipe_dir = DEFAULT_OUTPUT_DIR

    return base_dir, pipe_dir


def listar_partes_hdf5(base_dir: Path) -> List[str]:
    """
    Descobre automaticamente APENAS os arquivos HDF5 de exames presentes em base_dir
    (ex.: exams_part0.hdf5, exams_part1.hdf5, exams_part17.hdf5), ignorando partes
    da CODE-15% que não estejam na pasta.
    """
    if not base_dir.exists():
        return []

    candidatos = [
        p for p in base_dir.glob("*.hdf5")
        if p.is_file() and not p.name.startswith("fase")
    ]

    def _chave_ordem(p: Path):
        m = re.search(r"(\d+)", p.stem)
        return (0, int(m.group(1)), p.name) if m else (1, 0, p.name)

    candidatos.sort(key=_chave_ordem)
    return [p.name for p in candidatos]


# =============================================================================
# CONFIGURAÇÃO E MONITORAMENTO DE CPU E RAM NO LINUX
# =============================================================================

CPU_THREADS = int(os.environ.get("PESQUISA_CPU_THREADS", os.cpu_count() or 4))
_INTEROP_CONFIGURED = False


def _ler_info_cpu_ram_linux() -> Tuple[str, float, float]:
    """Lê modelo da CPU e RAM (total e disponível em GB) via /proc no Linux."""
    cpu_model = "CPU Linux"
    ram_total_gb = 0.0
    ram_avail_gb = 0.0

    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                partes = line.split(":", 1)
                if len(partes) == 2 and partes[1].strip():
                    cpu_model = partes[1].strip()
                    break

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        valores_kb = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                toks = v.strip().split()
                if toks and toks[0].isdigit():
                    valores_kb[k.strip()] = int(toks[0])
        ram_total_gb = valores_kb.get("MemTotal", 0) / (1024 ** 2)
        ram_avail_gb = valores_kb.get("MemAvailable", 0) / (1024 ** 2)

    return cpu_model, ram_total_gb, ram_avail_gb


def configurar_cpu(seed: int = 42, extra_info: str = "") -> Tuple[torch.device, int]:
    """
    Configura o PyTorch e bibliotecas numéricas para usar exclusivamente a CPU
    com paralelismo multi-core no Linux (sem depender de GPU/CUDA).
    """
    global _INTEROP_CONFIGURED
    torch.manual_seed(seed)
    torch.set_num_threads(CPU_THREADS)
    if not _INTEROP_CONFIGURED:
        try:
            torch.set_num_interop_threads(max(1, min(4, CPU_THREADS // 2)))
        except RuntimeError:
            pass
        _INTEROP_CONFIGURED = True

    device = torch.device("cpu")
    cpu_model, ram_tot, ram_avail = _ler_info_cpu_ram_linux()
    sufixo = f" | {extra_info}" if extra_info else ""
    print(
        f"[CPU ATIVA] {cpu_model} | Threads: {torch.get_num_threads()}/{os.cpu_count()} "
        f"| RAM disp./total: {ram_avail:.1f}/{ram_tot:.1f} GB "
        f"| PyTorch: {torch.__version__}{sufixo}"
    )
    return device, CPU_THREADS


def medir_ram_atual_mb() -> float:
    """Retorna a memória RAM residente atual (VmRSS) do processo em MB no Linux."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                partes = line.split()
                if len(partes) >= 2 and partes[1].isdigit():
                    return int(partes[1]) / 1024.0
    return medir_ram_pico_mb()


def medir_ram_pico_mb() -> float:
    """Retorna o pico histórico de memória RAM residente (ru_maxrss) do processo em MB."""
    # No Linux, ru_maxrss é reportado em KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
