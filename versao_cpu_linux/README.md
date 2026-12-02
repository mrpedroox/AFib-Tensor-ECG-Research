# Versão Linux — 100% CPU (Multi-Core, Sem Placa NVIDIA)

Esta pasta contém o pipeline completo adaptado para **Linux** utilizando **exclusivamente a CPU** (paralelizado em todos os núcleos/threads disponíveis, sem depender de GPU NVIDIA ou driver CUDA), configurado por padrão para **1 única derivação (`DII`, `K=1`)**, **validação cruzada `StratifiedGroupKFold` (`k=5` por paciente)** e **`GridSearchCV` (Regime 2)**.

---

## Principais Adaptações Realizadas

1. **Remoção total de dependências CUDA e Windows:**
   - Eliminadas todas as chamadas a `torch.cuda.*`, eventos/streams CUDA e `.pin_memory()` (que causam `RuntimeError` em máquinas sem driver NVIDIA).
   - Caminhos centralizados em [`config_cpu.py`](config_cpu.py) nativo para Linux, com monitoramento real de consumo de RAM (`/proc/self/status` e `ru_maxrss`).
2. **Modo de Canal Único (`1 Lead = DII`, `K=1`) de Ponta a Ponta:**
   - Centralizado em `DEFAULT_LEADS = ("DII",)` dentro de [`config_cpu.py`](config_cpu.py) (sobrescrevível sem editar código via `PESQUISA_LEADS="V1"` ou `PESQUISA_LEADS="DII,V1"`).
   - **Fase 1 (`leitura_dados.py`):** Extrai apenas `DII` (`SAVE_ALL_12_LEADS = False`, reduzindo o HDF5 bruto em ~12×).
   - **Fase 2 (`preprocessamento.py`):** Filtragem Chebyshev II fase-zero, detector Pan-Tompkins e checagem de nulos operam exclusivamente sobre `DII` (mesmo que o HDF5 da Fase 1 em disco ainda tenha 12 derivações, a Fase 2 fatia automaticamente `DII`).
   - **Fase 3 (`_svd_metodo_a.py`):** Compara janela `fixa` vs. `adaptativa` em `K=1` (`DII`) no subconjunto piloto e extrai `65` atributos compactos de SVD (`70` combinados aos `5` RRIs), acelerando o SVD de Hankel em ~2×.
3. **Validação Cruzada `StratifiedGroupKFold` + `GridSearchCV` na Fase 6 (`fase6_classificacao.py`):**
   - Mantém os **20% de teste isolados** (`is_test == 1`) e executa `StratifiedGroupKFold(n_splits=5)` agrupado por `patient_id` dentro dos **80% de treino** (zero vazamento de paciente entre dobras).
   - Modelos sensíveis a escala (`KNN`, `LogisticRegression`, `NaiveBayes`) rodam encapsulados em `sklearn.pipeline.Pipeline` com padronização Z-score ajustada estritamente dentro de cada dobra.
   - **Regime 1 (`regime1_default_kfold`):** Avalia os 8 classificadores canônicos em todas as configurações reportando `média ± dp` das 5 dobras no treino + métricas no teste.
   - **Regime 2 (`regime2_gridsearch_kfold`):** Executa `GridSearchCV` multi-core nas melhores configurações ranqueadas pelo K-Fold do treino (sem tocar no teste) + configurações âncora, salvando os melhores hiperparâmetros e o comparativo direto em `fase6_gridsearch_comparativo.csv`.
4. **Execução Flexível com ou sem a Fase 4 (BTD):**
   - Caso os arquivos `.hdf5` da Fase 4 (`fase4b_btd_fiel` e `fase4c_btd_rapido`) estejam presentes em `pipeline_resultados/`, as Fases 5 e 6 avaliam automaticamente todas as **35 configurações**; caso contrário, rodam normalmente avaliando as **14 configurações** de Ritmo + Método A (SVD).

---

## Como Personalizar Derivação, K-Fold e Grid Search

- **Trocar a derivação única (ex.: usar `V1` ou `DI` em vez de `DII`):**
  Altere `DEFAULT_LEADS` em [`config_cpu.py`](config_cpu.py) ou passe na linha de comando:
  ```bash
  PESQUISA_LEADS="V1" ./versao_cpu_linux/executar_pipeline.sh
  ```
- **Ajustar K-Fold e Grid Search (no topo de [`fase6_classificacao.py`](fase6_classificacao.py)):**
  - `CV_FOLDS = 5` (altere para `10` se desejar 10-fold CV);
  - `ENABLE_GRID_SEARCH = True` (liga/desliga o Regime 2);
  - `GRID_SEARCH_CONFIG_MODE = "auto_top"` (`"all"` para todas as 14 configs, ou lista explícita como `["metodo_A_svd__k_rri_svd_all_compact"]`);
  - `GRID_SEARCH_CLASSIFIERS` e `PARAM_GRIDS` (grades de hiperparâmetros de cada classificador).

---

## Como Executar no Linux

```bash
./versao_cpu_linux/executar_pipeline.sh
```

Ou executar fase por fase:

```bash
cd "versao_cpu_linux"
source ../.venv/bin/activate

python leitura_dados.py            # Fase 1: Seleção 10k exames (1 lead: DII) + split por paciente
python preprocessamento.py         # Fase 2: Piloto do filtro, Pan-Tompkins (DII) e janela de 5 RRIs
python _svd_metodo_a.py            # Fase 3: Benchmarks SVD, piloto (K=1) e atributos do Método A
python fase5_atributos_analise.py  # Fase 5: Montagem das configurações + Mann-Whitney + XGBoost CV
python fase6_classificacao.py      # Fase 6: Regime 1 (K-Fold) + Regime 2 (GridSearchCV) + Teste
```

Todas as saídas (`.hdf5`, `.csv`, `.parquet`, `.npz` e `.json`) ficam organizadas por fase dentro de `versao_cpu_linux/pipeline_resultados/`.
