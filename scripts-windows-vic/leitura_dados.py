"""Fase 1. CODE-15%, divisão por paciente e auditoria em lotes com prefetch."""

from __future__ import annotations

import json
from contextlib import nullcontext
import queue
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from config_gpu import (
    CODE15_LEADS, medir_vram_pico_mb,
    DEFAULT_LEADS,
    configurar_execucao,
    listar_partes_hdf5,
    medir_ram_pico_mb,
    obter_diretorios,
)

# =============================================================================
# PARÂMETROS GERAIS DA FASE 1 (TODOS CENTRALIZADOS NO TOPO)
# =============================================================================

BASE_DIR, PIPE_DIR = obter_diretorios()
EXAMS_CSV_PATH = BASE_DIR / "exams.csv"

# Detecta automaticamente APENAS os arquivos HDF5 presentes na pasta exames/
HDF5_PARTS = listar_partes_hdf5(BASE_DIR)

# Subpasta onde todas as saídas intermediárias serão salvas
OUTPUT_DIR = PIPE_DIR / "fase1"

# Se True, apenas audita exams.csv + cabeçalhos HDF5 (sem extrair os sinais).
APENAS_AUDITORIA = False

# Quantidade total de exames a selecionar dentre os presentes na pasta exames/
# (10_000 = protocolo padrão da pesquisa: todos os 974 positivos de FA + 9.026 negativos;
#  use None se quiser processar absolutamente todos os ~45.779 exames da pasta exames/)
N_TOTAL_EXAMES: int | None = 10_000

# Política de seleção dos negativos (AF == False):
# - "all_non_af"      : todos os exames sem FA (FA vs. não-FA, cenário clínico real)
# - "normal_ecg_only" : apenas normal_ecg==True sem outras 5 anomalias (FA vs. RSN)
NEGATIVE_POOL_MODE = "all_non_af"

# Derivações na ordem configurada em PESQUISA_LEADS.
SELECTED_LEADS = DEFAULT_LEADS

# Par de referência original (mantido apenas para documentação histórica)
DEFAULT_2_LEADS = ("DII", "V1")

# Subconjunto de 8 derivações independentes (Oliveira, 2020, Seção 8.4.3)
INDEPENDENT_8_LEADS = ("DI", "DII", "V1", "V2", "V3", "V4", "V5", "V6")

# Salva as derivações selecionadas na ordem configurada.
# Altere para True somente se quiser salvar todas as 12 derivações no HDF5 da Fase 1.
SAVE_ALL_12_LEADS = False

# Divisão treino/validação/teste 70/15/15: por paciente + estratificada (0 vazamento)
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Subconjunto piloto para a Regra de Divergências (extraído APENAS do conjunto de treino,
# preservando a prevalência de FA e sem vazamento de patient_id)
PILOT_TARGET_EXAMS = 1_000
PILOT_VAL_SIZE = 0.20  # Divisão interna 80/20 do piloto (pilot_train / pilot_val)

# Semente global para reprodutibilidade
SEED = 42

# Leitura em lotes ordenados + prefetch em RAM para sobrepor leitura e escrita HDF5
READ_BATCH_SIZE = 512      # Exames por lote (~96 MB em float32)
PREFETCH_BATCHES = 2       # Lotes pré-carregados em RAM
HDF5_COMPRESSION = "lzf"   # Compressão rápida; use None se preferir máxima velocidade de disco

# Nomes dos datasets internos dos HDF5 do CODE-15%
H5_TRACINGS_KEY = "tracings"
H5_EXAM_ID_KEY = "exam_id"


# =============================================================================
# FUNÇÕES DE METADADOS E AUDITORIA
# =============================================================================

def normalizar_booleano(serie: pd.Series) -> pd.Series:
    """Converte colunas booleanas/inteiras/string do exams.csv para bool."""
    if pd.api.types.is_bool_dtype(serie):
        return serie.fillna(False)
    if pd.api.types.is_numeric_dtype(serie):
        return serie.fillna(0).astype(int).astype(bool)
    return (
        serie.astype(str)
        .str.strip()
        .str.lower()
        .isin({"true", "1", "1.0", "yes", "sim"})
    )


def mapear_arquivos_hdf5(base_dir: Path, parts: List[str]) -> Tuple[pd.DataFrame, Dict]:
    """
    Lê apenas o vetor 'exam_id' e metadados de shape de cada HDF5 (sem carregar traçados).
    Remove explicitamente a linha fantasma de padding com exam_id == 0.
    """
    registros = []
    resumo_arquivos = {}

    if not parts:
        raise FileNotFoundError(
            f"Nenhum arquivo HDF5 de exames encontrado na pasta: {base_dir}"
        )

    for nome_arquivo in parts:
        caminho = base_dir / nome_arquivo
        if not caminho.exists():
            raise FileNotFoundError(
                f"Arquivo HDF5 não encontrado: {caminho}\n"
                f"Coloque os arquivos da CODE-15% em '{base_dir}' ou defina:\n"
                f"  export PESQUISA_BASE_DIR=\"/caminho/para/base_code15\""
            )

        with h5py.File(caminho, "r") as f:
            if H5_TRACINGS_KEY not in f or H5_EXAM_ID_KEY not in f:
                raise KeyError(
                    f"Chaves inesperadas em {nome_arquivo}: {list(f.keys())} "
                    f"(esperado: '{H5_TRACINGS_KEY}' e '{H5_EXAM_ID_KEY}')."
                )
            shape_tracings = f[H5_TRACINGS_KEY].shape
            dtype_tracings = str(f[H5_TRACINGS_KEY].dtype)
            exam_ids = np.asarray(f[H5_EXAM_ID_KEY][:], dtype=np.int64)

        mask_validos = exam_ids != 0
        row_indices = np.nonzero(mask_validos)[0].astype(np.int64)
        valid_ids = exam_ids[mask_validos]

        resumo_arquivos[nome_arquivo] = {
            "shape_tracings": list(shape_tracings),
            "dtype": dtype_tracings,
            "n_linhas_total": int(len(exam_ids)),
            "n_linhas_exam_id_zero": int(np.sum(~mask_validos)),
            "n_exames_validos_h5": int(len(valid_ids)),
        }

        registros.append(
            pd.DataFrame({
                "exam_id": valid_ids,
                "h5_file": nome_arquivo,
                "h5_row_idx": row_indices,
            })
        )

    df_mapa = pd.concat(registros, ignore_index=True)
    n_dup = int(df_mapa["exam_id"].duplicated().sum())
    if n_dup > 0:
        print(f"[AVISO] {n_dup} exam_ids duplicados nos HDF5; mantendo a 1ª ocorrência.")
        df_mapa = df_mapa.drop_duplicates(subset=["exam_id"], keep="first").reset_index(drop=True)

    return df_mapa, resumo_arquivos


def carregar_e_cruzar_metadados(csv_path: Path, df_mapa_h5: pd.DataFrame) -> pd.DataFrame:
    """Carrega exams.csv e realiza junção exata por exam_id com os índices físicos dos HDF5."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Arquivo não encontrado: {csv_path}\n"
            f"Defina PESQUISA_BASE_DIR apontando para o diretório da CODE-15%."
        )

    df_csv = pd.read_csv(csv_path)
    print(f"Colunas encontradas em exams.csv ({len(df_csv.columns)}): {list(df_csv.columns)}")

    obrigatorias = ["exam_id", "patient_id", "AF"]
    faltantes = [c for c in obrigatorias if c not in df_csv.columns]
    if faltantes:
        raise ValueError(f"Colunas obrigatórias ausentes em exams.csv: {faltantes}")

    df_csv["exam_id"] = df_csv["exam_id"].astype(np.int64)
    for col in ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST", "normal_ecg", "is_male"]:
        if col in df_csv.columns:
            df_csv[col] = normalizar_booleano(df_csv[col])

    df_merged = df_mapa_h5.merge(df_csv, on="exam_id", how="inner")

    if "trace_file" in df_merged.columns:
        divergentes = int((df_merged["trace_file"].astype(str) != df_merged["h5_file"]).sum())
        if divergentes > 0:
            print(
                f"[AVISO] {divergentes} registros com 'trace_file' divergente do arquivo físico; "
                "o índice físico real ('h5_file' + 'h5_row_idx') tem precedência."
            )

    return df_merged


def imprimir_relatorio_auditoria(
    df: pd.DataFrame, resumo_arquivos: Dict, n_alvo: int
) -> Dict:
    """Exibe contagem exata de positivos de FA nas partes disponíveis e impacto do desbalanceamento."""
    print("\n" + "=" * 80)
    print(f"RELATÓRIO DE AUDITORIA — CODE-15% ({', '.join(resumo_arquivos.keys())})")
    print("=" * 80)

    print("\n1) Arquivos HDF5:")
    for nome, info in resumo_arquivos.items():
        print(
            f"   - {nome:18s} | shape={tuple(info['shape_tracings'])} "
            f"| dtype={info['dtype']} | válidos={info['n_exames_validos_h5']:,} "
            f"| padding(id=0)={info['n_linhas_exam_id_zero']}"
        )

    n_total = len(df)
    n_pos = int(df["AF"].sum())
    n_neg = n_total - n_pos
    prev_global = 100.0 * n_pos / max(n_total, 1)
    n_pac_total = int(df["patient_id"].nunique())
    n_pac_af = int(df.loc[df["AF"], "patient_id"].nunique())
    n_pac_mistos = len(
        set(df.loc[df["AF"], "patient_id"]) & set(df.loc[~df["AF"], "patient_id"])
    )

    print("\n2) Distribuição por arquivo HDF5:")
    resumo_partes = (
        df.groupby("h5_file")
        .agg(
            exames=("exam_id", "count"),
            positivos_AF=("AF", "sum"),
            pacientes_unicos=("patient_id", "nunique"),
        )
        .reset_index()
    )
    resumo_partes["pct_AF"] = 100.0 * resumo_partes["positivos_AF"] / resumo_partes["exames"]
    print(resumo_partes.to_string(index=False))

    print("\n3) Consolidado nas partes lidas:")
    print(f"   - Total de exames válidos pareados : {n_total:,}")
    print(f"   - Positivos de FA (AF=True)        : {n_pos:,} ({prev_global:.2f}%)")
    print(f"   - Negativos de FA (AF=False)       : {n_neg:,} ({100.0 - prev_global:.2f}%)")
    print(f"   - Pacientes únicos (total)         : {n_pac_total:,}")
    print(f"   - Pacientes únicos com FA          : {n_pac_af:,}")
    print(f"   - Pacientes com exames FA e não-FA : {n_pac_mistos:,}")

    outras = [c for c in ["1dAVb", "RBBB", "LBBB", "SB", "ST"] if c in df.columns]
    df_neg = df[~df["AF"]]
    print("\n4) Composição dos exames negativos (AF=False):")
    if "normal_ecg" in df.columns:
        mask_norm = df_neg["normal_ecg"]
        mask_outra = df_neg[outras].any(axis=1) if outras else pd.Series(False, index=df_neg.index)
        n_norm = int((mask_norm & ~mask_outra).sum())
        n_out = int(mask_outra.sum())
        n_rest = int((~mask_norm & ~mask_outra).sum())
        print(f"   - normal_ecg==True (sem outras 5 anomalias): {n_norm:,} ({100*n_norm/max(n_neg,1):.2f}%)")
        print(f"   - Com alguma das outras 5 anomalias        : {n_out:,} ({100*n_out/max(n_neg,1):.2f}%)")
        print(f"   - Outros achados (nem normal nem 6 classes): {n_rest:,} ({100*n_rest/max(n_neg,1):.2f}%)")

    n_alvo_ef = n_total if (n_alvo is None or n_alvo > n_total) else n_alvo
    n_neg_proj = max(n_alvo_ef - min(n_pos, n_alvo_ef), 0)
    prev_sub = 100.0 * min(n_pos, n_alvo_ef) / max(n_alvo_ef, 1)
    razao = n_neg_proj / max(min(n_pos, n_alvo_ef), 1)
    print(f"\n5) Projeção para {n_alvo_ef:,} exames (todos os positivos + amostra de negativos):")
    print(f"   - Positivos FA : {min(n_pos, n_alvo_ef):,} ({prev_sub:.2f}%)")
    print(f"   - Negativos    : {n_neg_proj:,} ({100.0 - prev_sub:.2f}%)")
    print(f"   - Razão neg:pos: {razao:.2f} : 1")
    print("=" * 80 + "\n")

    return {
        "n_total_3_partes": n_total,
        "n_pos_AF": n_pos,
        "n_neg_AF": n_neg,
        "prevalencia_global_pct": round(prev_global, 4),
        "n_pacientes_total": n_pac_total,
        "n_pacientes_AF": n_pac_af,
        "n_pacientes_mistos": n_pac_mistos,
        "projecao_prevalencia_10k_pct": round(prev_sub, 4),
        "projecao_razao_neg_pos": round(razao, 4),
    }


def selecionar_exames(
    df: pd.DataFrame,
    n_total_exames: int | None,
    negative_pool_mode: str,
    seed: int,
) -> pd.DataFrame:
    """Seleciona todos os positivos de FA e completa até n_total_exames com negativos (ou todos se None)."""
    if n_total_exames is None:
        df_sel = df.copy()
        if negative_pool_mode == "normal_ecg_only":
            outras = [c for c in ["1dAVb", "RBBB", "LBBB", "SB", "ST"] if c in df_sel.columns]
            mask_neg_ok = df_sel["normal_ecg"] & (~df_sel[outras].any(axis=1) if outras else True)
            df_sel = df_sel[df_sel["AF"] | mask_neg_ok].copy()
        df_sel = df_sel.sort_values(["h5_file", "h5_row_idx"], kind="mergesort").reset_index(drop=True)
        df_sel["sample_idx"] = np.arange(len(df_sel), dtype=np.int64)
        return df_sel

    df_pos = df[df["AF"]].copy()
    n_pos = len(df_pos)

    if n_pos >= n_total_exames:
        df_sel = df_pos.sample(n=n_total_exames, random_state=seed)
    else:
        n_neg_needed = n_total_exames - n_pos
        df_neg_pool = df[~df["AF"]].copy()
        if negative_pool_mode == "normal_ecg_only":
            if "normal_ecg" not in df_neg_pool.columns:
                raise ValueError("Coluna 'normal_ecg' ausente para NEGATIVE_POOL_MODE='normal_ecg_only'.")
            outras = [c for c in ["1dAVb", "RBBB", "LBBB", "SB", "ST"] if c in df_neg_pool.columns]
            mask = df_neg_pool["normal_ecg"]
            if outras:
                mask = mask & (~df_neg_pool[outras].any(axis=1))
            df_neg_pool = df_neg_pool[mask].copy()
        elif negative_pool_mode != "all_non_af":
            raise ValueError(f"NEGATIVE_POOL_MODE inválido: {negative_pool_mode}")

        if len(df_neg_pool) < n_neg_needed:
            print(
                f"[AVISO] Pool de negativos ({len(df_neg_pool):,}) menor que o solicitado "
                f"({n_neg_needed:,}); selecionando todos os negativos disponíveis."
            )
            df_neg_sel = df_neg_pool
        else:
            df_neg_sel = df_neg_pool.sample(n=n_neg_needed, random_state=seed)
        df_sel = pd.concat([df_pos, df_neg_sel], ignore_index=True)

    # Ordenação física por arquivo e linha crescente para leitura sequencial no h5py
    df_sel = df_sel.sort_values(["h5_file", "h5_row_idx"], kind="mergesort").reset_index(drop=True)
    df_sel["sample_idx"] = np.arange(len(df_sel), dtype=np.int64)
    return df_sel


def _melhor_split_group_stratified(
    y: np.ndarray, groups: np.ndarray, test_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Escolhe a partição do StratifiedGroupKFold mais próxima de test_size e da taxa global."""
    n = len(y)
    n_p_pos = int(np.unique(groups[y == 1]).size)
    n_p_neg = int(np.unique(groups[y == 0]).size)
    max_splits = max(2, min(20, n_p_pos, n_p_neg))

    inv = 1.0 / test_size
    if np.isclose(inv, round(inv), atol=1e-6) and int(round(inv)) <= max_splits:
        n_splits = int(round(inv))
        k_folds = 1
    else:
        n_splits = max_splits
        k_folds = max(1, min(n_splits - 1, int(round(test_size * n_splits))))

    taxa_global = y.mean()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [te_idx for _, te_idx in sgkf.split(np.zeros(n), y, groups)]
    all_idx = np.arange(n, dtype=np.int64)

    melhor_score = float("inf")
    melhor_par = None

    for start in range(n_splits):
        sel = [folds[(start + j) % n_splits] for j in range(k_folds)]
        te_idx = np.sort(np.concatenate(sel))
        mask_te = np.zeros(n, dtype=bool)
        mask_te[te_idx] = True
        tr_idx = all_idx[~mask_te]
        score = abs(len(te_idx) / n - test_size) + 2.0 * abs(y[te_idx].mean() - taxa_global)
        if score < melhor_score:
            melhor_score = score
            melhor_par = (tr_idx, te_idx)

    assert melhor_par is not None
    return melhor_par


def _melhor_split_3vias_group_stratified(
    y: np.ndarray, groups: np.ndarray, val_size: float, test_size: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Divide o dataset em 3 conjuntos disjuntos (train / val / test) agrupados por patient_id
    e estratificados por AF, minimizando o desvio das proporções e da prevalência global.
    """
    if not (0.0 < val_size < 1.0 and 0.0 < test_size < 1.0 and (val_size + test_size) < 1.0):
        raise ValueError(f"Proporções inválidas: val_size={val_size}, test_size={test_size}.")

    n = len(y)
    n_p_pos = int(np.unique(groups[y == 1]).size)
    n_p_neg = int(np.unique(groups[y == 0]).size)
    n_splits = min(20, n_p_pos, n_p_neg)
    if n_splits < 3:
        raise ValueError(
            f"Pacientes insuficientes por classe para split 3 vias (pos={n_p_pos}, neg={n_p_neg})."
        )

    k_test = max(1, int(round(test_size * n_splits)))
    k_val = max(1, int(round(val_size * n_splits)))
    while k_test + k_val >= n_splits:
        if k_val >= k_test and k_val > 1:
            k_val -= 1
        elif k_test > 1:
            k_test -= 1
        else:
            break

    taxa_global = y.mean()
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [te_idx for _, te_idx in sgkf.split(np.zeros(n), y, groups)]
    all_idx = np.arange(n, dtype=np.int64)

    melhor_score = float("inf")
    melhor_tripla = None

    for start in range(n_splits):
        val_blocks = [folds[(start + j) % n_splits] for j in range(k_val)]
        test_blocks = [folds[(start + k_val + j) % n_splits] for j in range(k_test)]

        val_idx = np.sort(np.concatenate(val_blocks))
        test_idx = np.sort(np.concatenate(test_blocks))

        mask_used = np.zeros(n, dtype=bool)
        mask_used[val_idx] = True
        mask_used[test_idx] = True
        train_idx = all_idx[~mask_used]

        score = (
            abs(len(val_idx) / n - val_size)
            + abs(len(test_idx) / n - test_size)
            + 2.0 * abs(y[val_idx].mean() - taxa_global)
            + 2.0 * abs(y[test_idx].mean() - taxa_global)
        )
        if score < melhor_score:
            melhor_score = score
            melhor_tripla = (train_idx, val_idx, test_idx)

    assert melhor_tripla is not None
    return melhor_tripla


def atribuir_divisoes_e_piloto(
    df_sel: pd.DataFrame,
    val_size: float,
    test_size: float,
    pilot_target: int,
    pilot_val_size: float,
    seed: int,
) -> pd.DataFrame:
    """
    1) Cria divisão treino/validação/teste (padrão 70/15/15) por patient_id e estratificada
       (imutável para todos os métodos, com zero sobreposição de pacientes).
    2) Cria subconjunto piloto (~pilot_target exames) ESTRITAMENTE dentro do treino,
       por paciente e estratificado, com divisão interna 80/20 (pilot_train / pilot_val)
       para o ensaio piloto da Regra de Divergências nas Fases 2 a 4.
    """
    y = df_sel["AF"].astype(int).to_numpy()
    groups = df_sel["patient_id"].to_numpy()

    train_idx, val_idx, test_idx = _melhor_split_3vias_group_stratified(
        y, groups, val_size=val_size, test_size=test_size, seed=seed
    )

    split_col = np.empty(len(df_sel), dtype=object)
    split_col[train_idx] = "train"
    split_col[val_idx] = "val"
    split_col[test_idx] = "test"
    df_sel["split"] = split_col

    # Garantia rígida de zero vazamento de paciente entre treino, validação e teste
    pac_tr = set(df_sel.loc[df_sel["split"] == "train", "patient_id"])
    pac_va = set(df_sel.loc[df_sel["split"] == "val", "patient_id"])
    pac_te = set(df_sel.loc[df_sel["split"] == "test", "patient_id"])
    assert len(pac_tr & pac_va) == 0, "Vazamento de patient_id entre treino e validação!"
    assert len(pac_tr & pac_te) == 0, "Vazamento de patient_id entre treino e teste!"
    assert len(pac_va & pac_te) == 0, "Vazamento de patient_id entre validação e teste!"

    # --- Construção do subconjunto piloto estritamente dentro do treino ---
    df_train = df_sel[df_sel["split"] == "train"].copy()
    pilot_eff = min(pilot_target, len(df_train))
    rng = np.random.default_rng(seed + 101)

    pac_info = (
        df_train.groupby("patient_id")
        .agg(n_exames=("exam_id", "count"), tem_af=("AF", "any"))
        .reset_index()
    )
    prev_train = df_train["AF"].mean()
    alvo_af = max(int(round(pilot_eff * prev_train)), min(5, int(pac_info["tem_af"].sum())))
    alvo_nao_af = max(pilot_eff - alvo_af, 1)

    def _amostrar_pacientes(df_p: pd.DataFrame, alvo_exames: int) -> set:
        ordem = rng.permutation(len(df_p))
        escolhidos = set()
        acum = 0
        pids = df_p["patient_id"].to_numpy()
        cnts = df_p["n_exames"].to_numpy()
        for i in ordem:
            if acum >= alvo_exames:
                break
            escolhidos.add(pids[i])
            acum += int(cnts[i])
        return escolhidos

    pacs_piloto_af = _amostrar_pacientes(pac_info[pac_info["tem_af"]], alvo_af)
    pacs_piloto_neg = _amostrar_pacientes(pac_info[~pac_info["tem_af"]], alvo_nao_af)
    pacs_piloto = pacs_piloto_af | pacs_piloto_neg

    mask_piloto = (df_sel["split"] == "train") & (df_sel["patient_id"].isin(pacs_piloto))
    df_sel["is_pilot"] = mask_piloto
    df_sel["pilot_split"] = "none"

    pilot_positions = np.nonzero(mask_piloto.to_numpy())[0]
    y_p = df_sel.iloc[pilot_positions]["AF"].astype(int).to_numpy()
    g_p = df_sel.iloc[pilot_positions]["patient_id"].to_numpy()
    p_tr_rel, p_va_rel = _melhor_split_group_stratified(y_p, g_p, pilot_val_size, seed + 202)

    df_sel.iloc[pilot_positions[p_tr_rel], df_sel.columns.get_loc("pilot_split")] = "pilot_train"
    df_sel.iloc[pilot_positions[p_va_rel], df_sel.columns.get_loc("pilot_split")] = "pilot_val"

    # Garantia de zero vazamento no piloto
    pac_ptr = set(df_sel.loc[df_sel["pilot_split"] == "pilot_train", "patient_id"])
    pac_pva = set(df_sel.loc[df_sel["pilot_split"] == "pilot_val", "patient_id"])
    assert len(pac_ptr & pac_pva) == 0, "Vazamento de patient_id dentro do piloto!"
    assert len((pac_ptr | pac_pva) & pac_va) == 0, "Vazamento entre piloto e validação!"
    assert len((pac_ptr | pac_pva) & pac_te) == 0, "Vazamento entre piloto e teste!"

    print("Divisão treino/validação/teste (group_stratified — por patient_id e estratificada):")
    for tag in ("train", "val", "test"):
        m = df_sel["split"] == tag
        print(
            f"  - {tag:5s}: {m.sum():,} exames ({100*m.mean():.2f}%) | "
            f"FA={df_sel.loc[m, 'AF'].sum():,} ({100*df_sel.loc[m, 'AF'].mean():.2f}%)"
        )
    print("Subconjunto piloto (estritamente dentro do treino, para a Regra de Divergências):")
    for tag in ("pilot_train", "pilot_val"):
        m = df_sel["pilot_split"] == tag
        print(
            f"  - {tag:11s}: {m.sum():,} exames | "
            f"FA={df_sel.loc[m, 'AF'].sum():,} ({100*df_sel.loc[m, 'AF'].mean():.2f}%)"
        )
    print(
        "  - Pacientes compartilhados treino∩val: 0 | treino∩teste: 0 | val∩teste: 0 | "
        "piloto∩val: 0 | piloto∩teste: 0"
    )

    return df_sel


# =============================================================================
# LEITURA EM LOTES ORDENADOS + PREFETCH EM RAM + VALIDAÇÃO NUMÉRICA
# =============================================================================

def extrair_sinais_com_prefetch_e_validacao(
    df_sel: pd.DataFrame,
    base_dir: Path,
    out_h5_path: Path,
    lead_indices: List[int],
    lead_names: List[str],
    batch_size: int,
    prefetch_batches: int,
    compression: str | None,
    device: torch.device,
) -> Dict:
    """Sobrepõe leitura à validação dos lotes e acumula totais no dispositivo."""
    n_total = len(df_sel)
    n_leads = len(lead_indices)

    primeiro_arquivo = base_dir / df_sel["h5_file"].iloc[0]
    with h5py.File(primeiro_arquivo, "r") as f0:
        n_samples = int(f0[H5_TRACINGS_KEY].shape[1])

    fila: queue.Queue = queue.Queue(maxsize=prefetch_batches)
    erro_produtor: List[BaseException] = []
    sentinela = object()

    def produtor():
        try:
            for h5_name, grupo in df_sel.groupby("h5_file", sort=False):
                caminho = base_dir / h5_name
                h5_rows = grupo["h5_row_idx"].to_numpy(dtype=np.int64)
                out_rows = grupo["sample_idx"].to_numpy(dtype=np.int64)

                if len(h5_rows) > 1 and not np.all(np.diff(h5_rows) > 0):
                    raise ValueError(f"Índices HDF5 não ordenados para {h5_name}.")

                with h5py.File(caminho, "r") as f_in:
                    ds_in = f_in[H5_TRACINGS_KEY]
                    for start in range(0, len(h5_rows), batch_size):
                        end = min(start + batch_size, len(h5_rows))
                        idx_lote = h5_rows[start:end]
                        out_start = int(out_rows[start])
                        out_end = int(out_rows[end - 1]) + 1
                        if (out_end - out_start) != len(idx_lote):
                            raise RuntimeError("Índices de saída não contíguos no lote.")

                        sinais_np = np.asarray(ds_in[idx_lote, :, :], dtype=np.float32)
                        if list(lead_indices) != list(range(sinais_np.shape[2])):
                            sinais_np = np.ascontiguousarray(sinais_np[:, :, lead_indices])
                        else:
                            sinais_np = np.ascontiguousarray(sinais_np)

                        lote = torch.from_numpy(sinais_np)
                        if device.type == "cuda":
                            lote = lote.pin_memory()
                        fila.put((out_start, out_end, lote))
        except BaseException as exc:
            erro_produtor.append(exc)
        finally:
            fila.put(sentinela)

    t0 = time.perf_counter()

    stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
    contagens = torch.zeros(4, dtype=torch.int64, device=device)

    sel_leads_idx_t = None
    if all(l in lead_names for l in SELECTED_LEADS):
        sel_leads_idx_t = torch.tensor(
            [lead_names.index(l) for l in SELECTED_LEADS], dtype=torch.long, device=device
        )
    if stream is not None:
        stream.wait_stream(torch.cuda.current_stream(device))

    thread_prod = threading.Thread(target=produtor, daemon=True)
    thread_prod.start()

    out_h5_path.parent.mkdir(parents=True, exist_ok=True)
    chunk_rows = min(batch_size, n_total)

    with h5py.File(out_h5_path, "w") as f_out:
        ds_tracings = f_out.create_dataset(
            "tracings",
            shape=(n_total, n_samples, n_leads),
            dtype=np.float32,
            chunks=(chunk_rows, n_samples, n_leads),
            compression=compression,
        )
        f_out.create_dataset("exam_id", data=df_sel["exam_id"].to_numpy(dtype=np.int64))
        f_out.create_dataset("patient_id", data=df_sel["patient_id"].to_numpy(dtype=np.int64))
        f_out.create_dataset("AF", data=df_sel["AF"].to_numpy(dtype=np.uint8))
        # Código da divisão principal: 0=train, 1=val, 2=test
        split_code = np.zeros(n_total, dtype=np.uint8)
        split_code[df_sel["split"] == "val"] = 1
        split_code[df_sel["split"] == "test"] = 2
        f_out.create_dataset("split_code", data=split_code)
        f_out.create_dataset("is_val", data=(df_sel["split"] == "val").to_numpy(dtype=np.uint8))
        f_out.create_dataset("is_test", data=(df_sel["split"] == "test").to_numpy(dtype=np.uint8))
        f_out.create_dataset("is_pilot", data=df_sel["is_pilot"].to_numpy(dtype=np.uint8))
        # Código do piloto: 0=fora, 1=pilot_train, 2=pilot_val
        pilot_code = np.zeros(n_total, dtype=np.uint8)
        pilot_code[df_sel["pilot_split"] == "pilot_train"] = 1
        pilot_code[df_sel["pilot_split"] == "pilot_val"] = 2
        f_out.create_dataset("pilot_code", data=pilot_code)

        # Atributos de rastreabilidade
        f_out.attrs["fs_hz"] = 400
        f_out.attrs["lead_names"] = json.dumps(lead_names)
        f_out.attrs["lead_indices_code15"] = np.asarray(lead_indices, dtype=np.int32)
        f_out.attrs["selected_leads"] = json.dumps(list(SELECTED_LEADS))
        f_out.attrs["default_2_leads"] = json.dumps(list(DEFAULT_2_LEADS))
        f_out.attrs["independent_8_leads"] = json.dumps(list(INDEPENDENT_8_LEADS))
        f_out.attrs["split_mode"] = "group_stratified_train_val_test"
        f_out.attrs["split_ratios"] = json.dumps({
            "train": round(1.0 - VAL_SIZE - TEST_SIZE, 4),
            "val": VAL_SIZE,
            "test": TEST_SIZE,
        })
        f_out.attrs["negative_pool_mode"] = NEGATIVE_POOL_MODE
        f_out.attrs["seed"] = SEED
        f_out.attrs["compute_backend"] = device.type

        with tqdm(total=n_total, desc=f"Lendo HDF5 + validando em {device}", unit="exame") as pbar:
            while True:
                item = fila.get()
                if item is sentinela:
                    break
                out_start, out_end, lote = item
                contexto = torch.cuda.stream(stream) if stream is not None else nullcontext()
                with torch.no_grad(), contexto:
                    x = lote.to(device, non_blocking=True)
                    contagens[0] += (x == 0).all(dim=(1, 2)).sum()
                    contagens[1] += torch.isnan(x).any(dim=(1, 2)).sum()
                    contagens[2] += torch.isinf(x).any(dim=(1, 2)).sum()
                    if sel_leads_idx_t is not None:
                        x_sel = x.index_select(2, sel_leads_idx_t)
                        contagens[3] += (x_sel == 0).all(dim=(1, 2)).sum()
                ds_tracings[out_start:out_end, :, :] = lote.numpy()
                pbar.update(out_end - out_start)

    if stream is not None:
        stream.synchronize()
    n_all_zero, n_nan, n_inf, n_sel_leads_zero = contagens.tolist()
    thread_prod.join()
    if erro_produtor:
        raise erro_produtor[0]

    ram_pico_mb = medir_ram_pico_mb()
    tempo_s = time.perf_counter() - t0
    tamanho_mb = out_h5_path.stat().st_size / (1024 ** 2)

    print(f"\nExtração concluída em {tempo_s:.2f} s ({n_total / max(tempo_s, 1e-6):.1f} exames/s).")
    print(f"Arquivo salvo: {out_h5_path} ({tamanho_mb:.1f} MB | shape=({n_total}, {n_samples}, {n_leads}) | leads={lead_names})")
    print(
        f"Auditoria numérica {device} | Pico RAM: {ram_pico_mb:.1f} MB\n"
        f"  - Exames 100% nulos (todas as derivações salvas): {n_all_zero}\n"
        f"  - Exames 100% nulos em {list(SELECTED_LEADS)}   : {n_sel_leads_zero}\n"
        f"  - Exames com NaN: {n_nan} | Exames com Inf: {n_inf}"
    )

    return {
        "tempo_extracao_s": round(tempo_s, 3),
        "vram_pico_torch_mb": medir_vram_pico_mb(device),
        "tamanho_h5_mb": round(tamanho_mb, 2),
        "shape_salvo": [n_total, n_samples, n_leads],
        "ram_pico_mb": round(ram_pico_mb, 2),
        "n_sinais_totalmente_nulos": n_all_zero,
        "n_sinais_nulos_selected_leads": n_sel_leads_zero,
        "n_sinais_com_nan": n_nan,
        "n_sinais_com_inf": n_inf,
    }


# =============================================================================
# EXECUÇÃO PRINCIPAL
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device, _ = configurar_execucao(seed=SEED)

    if SAVE_ALL_12_LEADS:
        lead_names = list(CODE15_LEADS)
        lead_indices = list(range(len(CODE15_LEADS)))
    else:
        for lead in SELECTED_LEADS:
            if lead not in CODE15_LEADS:
                raise ValueError(f"Derivação inválida: {lead}")
        lead_names = list(SELECTED_LEADS)
        lead_indices = [CODE15_LEADS.index(l) for l in lead_names]

    print(f"Derivações configuradas : {lead_names} (K={len(lead_names)})")
    print(f"Diretório base (entrada): {BASE_DIR}")
    print(f"Diretório de resultados : {OUTPUT_DIR}")
    print("Mapeando índices físicos (exam_id) nos arquivos HDF5...")
    df_mapa_h5, resumo_arquivos = mapear_arquivos_hdf5(BASE_DIR, HDF5_PARTS)

    print("Carregando exams.csv e realizando pareamento exato por exam_id...")
    df_completo = carregar_e_cruzar_metadados(EXAMS_CSV_PATH, df_mapa_h5)

    stats_auditoria = imprimir_relatorio_auditoria(df_completo, resumo_arquivos, N_TOTAL_EXAMES)

    auditoria_path = OUTPUT_DIR / "fase1_auditoria.json"
    with open(auditoria_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "arquivos": resumo_arquivos,
                "estatisticas": stats_auditoria,
                "parametros": {
                    "N_TOTAL_EXAMES": N_TOTAL_EXAMES,
                    "NEGATIVE_POOL_MODE": NEGATIVE_POOL_MODE,
                    "SAVE_ALL_12_LEADS": SAVE_ALL_12_LEADS,
                    "SELECTED_LEADS": list(SELECTED_LEADS),
                    "PILOT_TARGET_EXAMS": PILOT_TARGET_EXAMS,
                    "SEED": SEED,
                    "BACKEND": device.type,
                },
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Relatório de auditoria salvo em: {auditoria_path}")

    if APENAS_AUDITORIA:
        print(
            "\n[MODO AUDITORIA ATIVO] Nenhum traçado foi copiado ainda.\n"
            "Confira a contagem exata de positivos de FA e a composição dos negativos acima.\n"
            "Quando estiver pronto, altere APENAS_AUDITORIA = False e execute novamente."
        )
        return

    alvo_txt = f"{N_TOTAL_EXAMES:,}" if N_TOTAL_EXAMES is not None else f"TODOS ({len(df_completo):,})"
    print(f"\nSelecionando {alvo_txt} exames da pasta '{BASE_DIR.name}' (modo negativos: {NEGATIVE_POOL_MODE})...")
    df_sel = selecionar_exames(
        df=df_completo,
        n_total_exames=N_TOTAL_EXAMES,
        negative_pool_mode=NEGATIVE_POOL_MODE,
        seed=SEED,
    )

    df_sel = atribuir_divisoes_e_piloto(
        df_sel=df_sel,
        val_size=VAL_SIZE,
        test_size=TEST_SIZE,
        pilot_target=PILOT_TARGET_EXAMS,
        pilot_val_size=PILOT_VAL_SIZE,
        seed=SEED,
    )

    out_h5_path = OUTPUT_DIR / "fase1_exames_selecionados.hdf5"
    stats_extracao = extrair_sinais_com_prefetch_e_validacao(
        df_sel=df_sel,
        base_dir=BASE_DIR,
        out_h5_path=out_h5_path,
        lead_indices=lead_indices,
        lead_names=lead_names,
        batch_size=READ_BATCH_SIZE,
        prefetch_batches=PREFETCH_BATCHES,
        compression=HDF5_COMPRESSION, device=device,
    )

    meta_csv_path = OUTPUT_DIR / "fase1_metadados.csv"
    meta_parquet_path = OUTPUT_DIR / "fase1_metadados.parquet"
    df_sel.to_csv(meta_csv_path, index=False)
    df_sel.to_parquet(meta_parquet_path, index=False)

    resumo_final_path = OUTPUT_DIR / "fase1_resumo.json"
    with open(resumo_final_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "auditoria": stats_auditoria,
                "extracao": stats_extracao,
                "lead_names_salvas": lead_names,
                "split_mode": "group_stratified_train_val_test",
                "val_size": VAL_SIZE,
                "test_size": TEST_SIZE,
                "negative_pool_mode": NEGATIVE_POOL_MODE,
                "n_exames_selecionados": int(len(df_sel)),
                "n_train": int((df_sel["split"] == "train").sum()),
                "n_val": int((df_sel["split"] == "val").sum()),
                "n_test": int((df_sel["split"] == "test").sum()),
                "n_pos_selecionados": int(df_sel["AF"].sum()),
                "n_neg_selecionados": int((~df_sel["AF"]).sum()),
                "n_pilot_total": int(df_sel["is_pilot"].sum()),
                "backend": device.type,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Metadados salvos em: {meta_csv_path} e {meta_parquet_path}")
    print(f"Resumo da Fase 1 salvo em: {resumo_final_path}")


if __name__ == "__main__":
    main()
