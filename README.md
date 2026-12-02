# AFib-Tensor-ECG

### Detecção de Fibrilação Atrial a partir de ECG usando SVD e Decomposição Tensorial (Hankel-BTD) com Batimentos Representativos

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Plataforma](https://img.shields.io/badge/Plataforma-Linux%20(CPU)-lightgrey)
![Base de dados](https://img.shields.io/badge/Dataset-CODE--15%25-green)
![Status](https://img.shields.io/badge/Status-em%20desenvolvimento-yellow)

---

## Sobre o projeto

A **Fibrilação Atrial (FA)** é a arritmia cardíaca sustentada mais comum na prática clínica e uma das principais causas de AVC. Este projeto investiga a **detecção automática de FA** em exames curtos de ECG (~7 a 10 s) combinando **Aprendizado de Máquina clássico** com **Álgebra Linear e Multilinear** (decomposições matriciais e tensoriais).

O repositório implementa um **pipeline experimental completo** de engenharia de atributos, estudo de ablação e *benchmarking* sobre a base clínica brasileira **CODE-15%**, usando 10.000 exames selecionados (prevalência realista de FA de ~9,7%, razão ~9,3:1). O objetivo é responder a três perguntas:

1. Os metadados de convergência de uma decomposição tensorial (BTD) conseguem detectar FA em uma base hospitalar real, ruidosa e desbalanceada?
2. Comprimir vários batimentos em um único **batimento representativo** via SVD antes da BTD mantém (ou melhora) o desempenho reduzindo o custo computacional?
3. **Estudo de ablação:** é realmente necessário usar a BTD iterativa, ou os atributos extraídos apenas por SVD já entregam o mesmo poder preditivo por uma fração do custo?

### Linhagem científica

O trabalho dá continuidade a pesquisas do grupo da **Universidade Federal do Ceará (UFC, Campus Sobral)**: Oliveira (2020), Geirnaert et al. (2018), Cardoso (2024), Braz (2025) e Silvan (2026). Este projeto unifica e compara os três paradigmas em condições justas e sem vazamento de dados.

---

## A ideia central

Na FA ocorrem duas alterações simultâneas no ECG:

- **Ritmo:** os intervalos R-R (RRIs) tornam-se "irregularmente irregulares".
- **Morfologia:** a onda P desaparece e surgem ondas fibrilatórias (ondas *f*, 3–9 Hz).

Usar apenas RRIs gera falsos positivos, pois outras arritmias também tornam o ritmo irregular. Por isso o projeto combina **ritmo + morfologia**.

Na abordagem Hankel-BTD, o sinal é mapeado em um tensor de Hankel e decomposto por um otimizador não linear iterativo. Os **atributos de ML são as próprias métricas de convergência** do otimizador (`iter`, `fval`, `relfval`, `relstep`, `delta`, `rho`, `relerr` e as trajetórias de `fval`/`delta` nas primeiras 150 iterações), já que a decomposição tende a ser bem-posta em FA e mal-posta em não-FA.

## Métodos comparados

| Método | Nome | O que faz antes do classificador |
| :--- | :--- | :--- |
| **A** | **SVD Puro** (baseline matricial) | Extrai atributos via SVD dos 6 batimentos alinhados, do batimento representativo, da matriz de Hankel e do resíduo atrial (ASVC). **Sem BTD.** |
| **B** | **Hankel-BTD direto** | Tensor de Hankel sobre a janela contínua de 5 RRIs (~1.600 amostras) e extração dos indicadores de convergência. |
| **C** | **SVD + Hankel-BTD** | Comprime os 6 batimentos em 1 batimento representativo (233 amostras) via SVD e aplica a Hankel-BTD (tensor ~116×118). Modos *Fiel* e *Rápido*. |

---

## Pipeline

```mermaid
flowchart TD
    DB["CODE-15% (exams.csv + HDF5)"] --> F1["Fase 1: leitura_dados.py<br/>Seleção de 10.000 exames, split por paciente + piloto"]
    F1 --> F2["Fase 2: preprocessamento.py<br/>Filtro Chebyshev II, Pan-Tompkins, janela de 5 RRIs"]
    F2 --> F3["Fase 3: _svd_metodo_a.py<br/>Atributos do Método A (SVD) + batimento representativo"]
    F2 --> F4B["Fase 4: Método B (Hankel-BTD)"]
    F3 --> F4C["Fase 4: Método C (SVD-Hankel-BTD)"]
    F3 --> F5["Fase 5: fase5_atributos_analise.py<br/>Configurações de atributos + Mann-Whitney, Pearson, XGBoost"]
    F4B --> F5
    F4C --> F5
    F5 --> F6["Fase 6: fase6_classificacao.py<br/>8 classificadores, K-Fold + GridSearchCV, teste"]
```

| Fase | Script | Descrição |
| :--- | :--- | :--- |
| 1 | `leitura_dados.py` | Auditoria da base, amostragem de 10.000 exames, split 80/20 por `patient_id` (`StratifiedGroupKFold`) e subconjunto piloto interno ao treino. |
| 2 | `preprocessamento.py` | Remoção de *zero-padding*, filtro Chebyshev II de fase zero, detector Pan-Tompkins e seleção da janela de 5 RRIs (6 picos R). |
| 3 | `_svd_metodo_a.py` | Benchmarks de SVD, ensaio piloto e extração dos atributos do Método A (espectro singular, forma de onda e morfologia do batimento representativo, SVD de Hankel, ASVC + índices atriais). |
| 4 | *(Hankel-BTD)* | Geração dos bancos dos Métodos B e C. **Scripts ainda não incluídos neste repositório.** |
| 5 | `fase5_atributos_analise.py` | Montagem das configurações de atributos e análises estatísticas (Mann-Whitney, Pearson, importância via XGBoost). |
| 6 | `fase6_classificacao.py` | Classificação supervisionada com 8 modelos, validação cruzada, `GridSearchCV` e avaliação no teste isolado. |

### Classificadores avaliados

`RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `KNN`, `LogisticRegression` e `NaiveBayes`, todos com ponderação balanceada de classes.

**Métricas:** matriz de confusão, F1, AUC-PR, AUC-ROC, MCC, Kappa, sensibilidade, especificidade, VPP, VPN, acurácia (balanceada) e custo computacional ponta a ponta.

---

## Boas práticas adotadas

- **Zero vazamento de dados:** nenhum `patient_id` cruza treino, piloto e teste; escolhas estruturais (banda do filtro, tipo de janela, nº de derivações) são decididas apenas no subconjunto piloto do treino; normalização e pesos de classe são estimados somente no treino.
- **Validação robusta:** `StratifiedGroupKFold` (5 dobras) por paciente dentro do treino, com teste de 20% totalmente isolado.
- **Regime 1:** 8 classificadores com `média ± dp` das dobras. **Regime 2:** `GridSearchCV` nas melhores configurações.
- **Versão 100% CPU:** execução multi-core em Linux, sem GPU NVIDIA ou CUDA, com monitoramento de RAM.

---

## Resultados preliminares

Execução real sobre 10.000 exames (CPU, 16 threads, ~11 min 48 s para as Fases 1 a 6) avaliando ritmo + Método A (14 configurações × 8 classificadores). Conjunto de teste: 1.944 exames (186 com FA).

> **Nota:** estes números foram obtidos com **2 derivações (`DII` + `V1`)**. O pipeline foi depois reconfigurado para 1 derivação (`DII`, `K=1`) e esses experimentos ainda precisam ser reexecutados. A Fase 4 (BTD) também ainda não foi executada.

| Configuração | Nº atrib. | Melhor modelo | F1 | AUC-PR | AUC-ROC | Sensib. | Especif. |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `k_rri_svd_all_compact` (RRIs + SVD) | 135 | XGBoost | **0,8148** | **0,8583** | **0,9763** | 76,88% | 98,75% |
| `svd_all_compact` | 130 | LightGBM | 0,8000 | 0,8472 | 0,9716 | 77,42% | 98,29% |
| `a_rri5` (apenas 5 RRIs) | 5 | RandomForest | 0,6948 | 0,6533 | 0,9519 | 75,27% | 95,62% |

**Destaques:**

- Adicionar morfologia (SVD) ao ritmo **eliminou 72,5% dos falsos positivos** (de 80 para 22 nos 1.758 negativos do teste).
- Os atributos mais discriminativos vieram do **cancelamento ventricular (ASVC)** com índices atriais: a frequência dominante mediana do resíduo atrial em `V1` subiu de 3,52 Hz (não-FA) para 5,47 Hz (FA), dentro da faixa clássica das ondas *f*.
- A queda de energia na janela da onda P (52–56%) em `DII` confirma a supressão da onda P na FA.

---

## Estrutura do repositório

```text
.
├── exames/                       # Base de entrada (não versionada; ver "Base de dados")
│   ├── CODE-15_dataset.md        # Documentação do dataset
│   ├── exams.csv
│   └── exams_part*.hdf5
├── referencias/                  # Artigos, TCCs e dissertação de base (PDF, não versionados)
├── scripts-windows-vic/          # Scripts originais (Windows + GPU NVIDIA/CUDA)
│   ├── leitura_dados.py
│   ├── preprocessamento.py
│   ├── _svd_metodo_a.py
│   ├── fase5_atributos_analise.py
│   └── fase6_classificacao.py
├── versao_cpu_linux/             # Versão Linux 100% CPU
│   ├── pipeline_resultados/      # Saídas por fase (não versionadas)
│   ├── config_cpu.py             # Caminhos, threads e monitoramento de RAM
│   ├── leitura_dados.py          # Fase 1
│   ├── preprocessamento.py       # Fase 2
│   ├── _svd_metodo_a.py          # Fase 3
│   ├── fase5_atributos_analise.py
│   ├── fase6_classificacao.py
│   ├── executar_pipeline.sh
│   ├── requirements.txt
│   └── README.md                 # Guia rápido da versão CPU
├── requirements.txt              # Dependências da versão original (GPU)
├── VISAO_GERAL_PROJETO.md        # Fundamentação teórica e metodológica
└── LOG_PROJETO.md                # Registro de atividades e resultados
```

> A pasta `exames/` e os resultados em `pipeline_resultados/` não são versionados (ver `.gitignore`).

## Como executar (Linux, CPU)

**Requisitos:** Python 3.12 (os scripts em `scripts-windows-vic/` exigem GPU NVIDIA e não são usados aqui), `torch`, `numpy`, `scipy`, `scikit-learn`, `xgboost`, `lightgbm`, `h5py`, `pandas`, `pyarrow`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r versao_cpu_linux/requirements.txt

# Pipeline completo
./versao_cpu_linux/executar_pipeline.sh
```

Ou fase por fase:

```bash
cd versao_cpu_linux
python leitura_dados.py            # Fase 1
python preprocessamento.py         # Fase 2
python _svd_metodo_a.py            # Fase 3
python fase5_atributos_analise.py  # Fase 5
python fase6_classificacao.py      # Fase 6
```

**Personalização:**

```bash
PESQUISA_LEADS="V1" ./versao_cpu_linux/executar_pipeline.sh      # outra derivação
PESQUISA_LEADS="DII,V1" ./versao_cpu_linux/executar_pipeline.sh  # múltiplas derivações
```

No topo de `fase6_classificacao.py` é possível ajustar `CV_FOLDS`, `ENABLE_GRID_SEARCH`, `GRID_SEARCH_CONFIG_MODE`, `GRID_SEARCH_CLASSIFIERS` e `PARAM_GRIDS`.

Se os bancos HDF5 da Fase 4 estiverem em `pipeline_resultados/`, as Fases 5 e 6 avaliam as 35 configurações; caso contrário, avaliam as 14 de ritmo + Método A.

## Base de dados

> **A base não está incluída no repositório** (~8,5 GB para as partes usadas). Baixe o CODE-15% (Zenodo) e coloque `exams.csv` e os arquivos `exams_part*.hdf5` na pasta `exames/`. O pipeline descobre automaticamente os `.hdf5` presentes, ignorando partes ausentes. Detalhes do formato em [`exames/CODE-15_dataset.md`](exames/CODE-15_dataset.md).

Utiliza o **CODE-15%** (345.779 exames de 233.770 pacientes, ECGs de 12 derivações a 400 Hz, coletados pela Telehealth Network of Minas Gerais entre 2010 e 2016):

> Ribeiro, A. H. et al. "Automatic Diagnosis of the 12-Lead ECG Using a Deep Neural Network." *Nature Communications* 11, 1760 (2020). https://doi.org/10.1038/s41467-020-15432-4

## Roadmap

- [x] Pipeline Fases 1, 2, 3, 5 e 6 em Linux 100% CPU
- [x] Validação fim a fim e execução real em 10.000 exames
- [x] `StratifiedGroupKFold` + `GridSearchCV` na Fase 6
- [ ] Reexecutar os experimentos com 1 derivação (`DII`)
- [ ] Otimização de limiar de decisão via CV no treino e variante rápida sem SVD de Hankel
- [ ] **Fase 4:** implementar/importar Hankel-BTD (Métodos B e C) e comparar com o SVD puro

## Referências principais

- Geirnaert et al. (2018). *Tensor-based ECG Signal Processing.*
- Oliveira (2020). Tese, UFC.
- Cardoso (2024). Dissertação, UFC.
- Braz (2025). TCC, UFC.
- Silvan (2026). TCC, UFC.

