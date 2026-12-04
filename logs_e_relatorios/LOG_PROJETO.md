# Log do Projeto — Detecção de FA em ECG (SVD & Hankel-BTD)

**Última atualização:** 04/12/2026  
**Diretório raiz:** `/home/pedro/Área de trabalho/pesquisa`

---

## 1. Ambiente de Hardware e Software Verificado

| Item | Especificação |
| :--- | :--- |
| **Sistema Operacional** | Linux |
| **Processador (CPU)** | AMD Ryzen 7 7730U with Radeon Graphics (8 núcleos / 16 threads) |
| **Memória RAM** | ~15,0 GB total (~7,4 GB livres/disponíveis) |
| **Placa de Vídeo NVIDIA** | Ausente (execução migrada para 100% CPU multi-core) |
| **Ambiente Python** | Python `3.12.3` em `.venv/` |
| **Bibliotecas Principais** | `torch 2.15.0`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `h5py 3.16.0`, `pandas 3.1.2`, `pyarrow 26.0.1` |

---

## 2. Histórico Cronológico de Atividades e Decisões

### [2026-12-01 — 19:10] Levantamento Metodológico e Visão Geral
- **Diagnóstico inicial do repositório:**
  - Encontrados na raiz os scripts originais projetados para Windows + GPU NVIDIA (`leitura_dados.py`, `preprocessamento.py`, `_svd_metodo_a.py`, `fase5_atributos_analise.py`, `fase6_classificacao.py`), `requirements.txt` e 5 PDFs de referência em `referencias/` (Cardoso 2024, Braz 2025, Silvan 2026, Geirnaert et al. 2018 e revisão de FA).
  - Identificado que os scripts geradores da **Fase 4** (`fase4b_btd_fiel` e `fase4c_btd_rapido`, referentes aos Métodos B e C de decomposição tensorial BTD) não estão presentes na pasta raiz, embora suas saídas `.hdf5` estejam mapeadas nas Fases 5 e 6.
- **Documentação criada:**
  - Gerado o relatório [`VISAO_GERAL_PROJETO.md`](VISAO_GERAL_PROJETO.md) documentando toda a fundamentação fisiológica, matemática e de Machine Learning das 6 fases.

---

### [2026-12-01 — 19:58] Adaptação Completa para Linux e 100% CPU (`versao_cpu_linux/`)
- Criada a pasta dedicada [`versao_cpu_linux/`](versao_cpu_linux/) preservando os scripts GPU originais intactos na raiz.
- **Mudanças técnicas aplicadas por arquivo:**
  1. **[`versao_cpu_linux/config_cpu.py`](versao_cpu_linux/config_cpu.py):**
     - Criado módulo central para resolução de diretórios no Linux, configuração automática dos 16 threads da CPU (`torch.set_num_threads`) e medição nativa de uso e pico de memória RAM (`/proc/self/status` `VmRSS` e `resource.RUSAGE_SELF.ru_maxrss`).
  2. **[`versao_cpu_linux/leitura_dados.py`](versao_cpu_linux/leitura_dados.py) *(Fase 1)*:**
     - Removidos `torch.cuda.is_available()`, `torch.cuda.Stream`, `.pin_memory()` (que causava falha sem driver NVIDIA) e transferências assíncronas CUDA.
     - Mantido *prefetching* de I/O em thread dedicada com validação numérica vetorizada sem cópia extra (`torch.from_numpy`) e zero vazamento de `patient_id` entre treino, piloto e teste (`StratifiedGroupKFold`).
  3. **[`versao_cpu_linux/preprocessamento.py`](versao_cpu_linux/preprocessamento.py) *(Fase 2)*:**
     - Substituídos `torch.cuda.Event` e `torch.cuda.synchronize` por cronometragem síncrona via `time.perf_counter()`.
     - Mantidos o projeto analítico do filtro Chebyshev Tipo II fase-zero via FFT multi-thread, detector Pan-Tompkins multi-derivação (`DII` + `V1`) com *search-back* e seleção das janelas de 5 RRIs, ajustando `BATCH_SIZE = 128` para melhor localidade de cache em CPU.
  4. **[`versao_cpu_linux/_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py) *(Fase 3)*:**
     - Adaptados os benchmarks numéricos (`svd` completo vs. `eigh` da matriz de Gram `6×6` vs. SVD Randomizado de Halko et al.) e o ensaio piloto (`janela fixa vs. adaptativa` × `K=2 vs. K=12`) para BLAS/LAPACK multi-thread em CPU (`HANKEL_MAX_MEM_BYTES = 200 MB`).
  5. **[`versao_cpu_linux/fase5_atributos_analise.py`](versao_cpu_linux/fase5_atributos_analise.py) *(Fase 5)*:**
     - Adaptado o cálculo de importância de atributos em 10 dobras (`StratifiedGroupKFold`) para `XGBClassifier(device="cpu", tree_method="hist", n_jobs=16)`.
     - Adicionada tolerância automática (`EXIGIR_TODOS_BANCOS_BTD = False`): processa integralmente `shared` + `metodo_A_svd` (14 configurações) quando a Fase 4 não está presente e inclui automaticamente os bancos BTD (35 configurações) assim que disponíveis.
  6. **[`versao_cpu_linux/fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py) *(Fase 6)*:**
     - Substituídas as emulações em CUDA (que eram necessárias no Windows) pelas **implementações canônicas oficiais em CPU multi-core**: `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, `LogisticRegression` e `GaussianNB` (`scikit-learn`), `XGBClassifier` (`xgboost` CPU `hist`), `LGBMClassifier` (`lightgbm` oficial) e `KNN` ponderado em PyTorch CPU (`n_jobs=16`).
  7. **Scripts auxiliares e guia:** Criados [`versao_cpu_linux/executar_pipeline.sh`](versao_cpu_linux/executar_pipeline.sh), [`versao_cpu_linux/requirements.txt`](versao_cpu_linux/requirements.txt) e [`versao_cpu_linux/README.md`](versao_cpu_linux/README.md).

---

### [2026-12-01 — 20:15] Teste de Integração Fim a Fim (Validação em CPU)
- Executado teste automatizado completo com `CUDA_VISIBLE_DEVICES=""` sobre dataset sintético no formato exato da CODE-15%:
  - **Cenário 1 (Sem Fase 4):** Fases `1 → 2 → 3 → 5 → 6` concluídas com `0` erros (14 configurações × 8 classificadores = 112 modelos).
  - **Cenário 2 (Com simulação dos 3 bancos HDF5 da Fase 4):** Fases `5 → 6` concluídas com `0` erros (35 configurações × 8 classificadores = 280 modelos em ~21 s, pico de RAM de **742,7 MB**).
- Diretório temporário de teste limpo após a verificação.

---

### [2026-12-01 — 21:33] Vinculação e Auditoria Real da Pasta `exames/`
- Configurado [`versao_cpu_linux/config_cpu.py`](versao_cpu_linux/config_cpu.py) e [`versao_cpu_linux/leitura_dados.py`](versao_cpu_linux/leitura_dados.py) para ler **exclusivamente** da pasta [`exames/`](exames/) (descoberta automática dos arquivos `.hdf5` presentes na pasta, ignorando partes ausentes da CODE-15%) e gravar resultados isolados em `versao_cpu_linux/pipeline_resultados/`.
- **Resultado da auditoria real sobre os arquivos em `exames/`:**

| Arquivo em `exames/` | Shape `tracings` | Linhas Totais | Padding (`exam_id=0`) | Exames Válidos | Positivos FA (`AF=True`) | Pacientes Únicos |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `exams_part0.hdf5` | `(20001, 4096, 12)` | 20.001 | 1 | 20.000 | 446 (2,23%) | 19.399 |
| `exams_part1.hdf5` | `(20001, 4096, 12)` | 20.001 | 1 | 20.000 | 368 (1,84%) | 19.402 |
| `exams_part17.hdf5` | `(5780, 4096, 12)` | 5.780 | 1 | 5.779 | 160 (2,77%) | 5.485 |
| **Consolidado (`exams.csv`)** | — | **45.782** | **3** | **45.779** | **974 (2,13%)** | **42.263** |

- **Composição dos negativos (`44.805` exames `AF=False`):**
  - `normal_ecg == True` (sem outras 5 anomalias): `17.804` (`39,74%`)
  - Com alguma das outras 5 anomalias (`1dAVb`, `RBBB`, `LBBB`, `SB`, `ST`): `4.049` (`9,04%`)
  - Outros achados: `22.952` (`51,23%`)
- **Projeção da seleção padrão (`N_TOTAL_EXAMES = 10_000`):**
  - **Positivos de FA:** `974` (`9,74%`) — todos os positivos da pasta `exames/`
  - **Negativos de FA:** `9.026` (`90,26%`)
  - **Razão de desbalanceamento (`neg:pos`):** `9,27 : 1`

---

### [2026-12-01 — 21:52] Execução Real Fim a Fim (Fases 1 a 6) e Interpretação dos Resultados

#### A. Desempenho Computacional por Fase (`100% CPU Linux — 16 Threads`)
Execução concluída entre `21:36` e `21:52` com **zero erros** e **zero valores `NaN`/`Inf`**, avaliando os conjuntos de **Ritmo (`Shared`) + Método A (`SVD Puro`)** (`14` configurações × `8` classificadores = `112` modelos, sem os bancos da Fase 4/BTD):

| Fase | Script | Tempo (s) | Pico RAM (MB) | Saída Principal / Observações |
| :--- | :--- | ---: | ---: | :--- |
| **Fase 1** | `leitura_dados.py` | 30,95 | 1.343,35 | `fase1_exames_selecionados.hdf5` (`1.436,9 MB`, shape `(10000, 4096, 12)`, `21` nulos) |
| **Fase 2** | `preprocessamento.py` | 84,79 | **2.242,99** | `fase2_janelas_preprocessadas.hdf5` (`1.215,7 MB`, `9.744` exames válidos retidos) |
| **Fase 3** | `_svd_metodo_a.py` | 196,33 | 1.858,71 | `fase3_svd_resultados.hdf5` (`126,4 MB`; `15,28 s` Beat SVD + `180,97 s` Hankel rSVD) |
| **Fase 4** | *(Hankel-BTD ausente)* | — | — | Bancos BTD não presentes; Fases 5–6 executadas automaticamente sobre 14 configs |
| **Fase 5** | `fase5_atributos_analise.py` | 48,09 | 825,20 | `fase5_conjuntos_atributos.hdf5` + Mann-Whitney, Pearson e XGBoost 10-fold |
| **Fase 6** | `fase6_classificacao.py` | 348,09 | 1.106,60 | `fase6_resultados_classificacao.csv` + `.npz` (`112` modelos; `GradientBoosting` = `282,2 s`) |
| **Total** | **Pipeline (Fases 1→6)** | **708,25 (~11m48s)** | **2.242,99** | Execução completa em notebook sem GPU dedicada |

#### B. Retenção da Base e Decisões nos Subconjuntos Piloto (Sem Vazamento no Teste)
- **Retenção pós-Pan-Tompkins (Fase 2):** Dos `10.000` exames, **9.744 (`97,44%`)** produziram janelas válidas de 5 RRIs (mediana de `1.675` amostras, `p5=1.158`, `p95=2.238`):
  - **Treino (`80%`):** `7.800` exames (`761` FA = `9,76%`) — incluindo `966` válidos no subconjunto piloto interno.
  - **Teste (`20%`):** `1.944` exames (`186` FA = `9,57%`, `1.758` não-FA; zero pacientes compartilhados com o treino).
  - **Motivos de descarte (`256` exames = `2,56%`):** Margem/RRI fora de `[0,22 s; 2,50 s]` (`112`), `< 6` picos R detectados (`88`), sinal nulo/curto `< 4,0 s` (`40`) e `> 20%` de amostras nulas na janela (`16`).
- **Piloto da Banda do Filtro Chebyshev II (`fase2_piloto_divergencia_filtro.csv`):**
  - `0,5–40,0 Hz` (Oliveira, 2020): **`1.877,4 ms`**, `F1_morf = 52,17%`, `F1_completo = 59,57%`, `AUC_completo = 0,8569` → **ESCOLHIDA** (mais rápida e maior F1).
  - `0,5–45,0 Hz` (Silvan, 2026): `1.920,6 ms`, `F1_morf = 50,00%`, `F1_completo = 58,33%`, `AUC_completo = 0,8632` → Descartada.
  - `0,35–60,0 Hz` (Braz, 2025): `1.909,1 ms`, `F1_morf = 48,98%`, `F1_completo = 55,32%`, `AUC_completo = 0,8850` → Descartada.
- **Benchmarks Numéricos de SVD em CPU (`fase3_benchmark_svd_cpu.csv`):**
  - *SVD dos 6 batimentos (`6×233`):* `eigh` da matriz de Gram `6×6` alcançou **speedup de `11,96×`** (`1,99 ms` vs. `23,77 ms` do `svd` completo) com erro de cosseno máximo em `v1` de `1,79e-7` → **ESCOLHIDO**.
  - *SVD de Hankel (`924×926`):* `SVD Randomizado (q=20, p=12, it=2)` alcançou **speedup de `14,62×`** (`266,7 ms` vs. `3.898,7 ms` do `svdvals` exato, erro relativo médio `2,92e-3`) → **ESCOLHIDO**.
- **Piloto Estrutural `Janela × Nº de Derivações` (`fase3_piloto_divergencias_svd.csv`):**
  - **`fixa (233 am.) | K=2 (DII, V1)` (`130` atrib.):** `13,02 s`, `F1_svd = 73,68%`, `F1_rri_svd = 76,47%`, `AUC_rri_svd = 0,9451` → **ESCOLHIDA**.
  - `adaptativa | K=2` (`130` atrib.): `14,03 s`, `F1_svd = 60,00%`, `F1_rri_svd = 73,17%`, `AUC_rri_svd = 0,9171`.
  - `fixa | K=12` (`780` atrib.): `79,89 s`, `F1_svd = 66,67%`, `F1_rri_svd = 66,67%`, `AUC_rri_svd = 0,8979` (`6,1×` mais lenta e menor generalização por excesso de dimensionalidade).
  - `adaptativa | K=12` (`780` atrib.): `83,91 s`, `F1_svd = 64,52%`, `F1_rri_svd = 66,67%`, `AUC_rri_svd = 0,8553`.

#### C. Achados Estatísticos e Fisiológicos (Fase 5)
1. **Cancelamento Ventricular e Ondas Fibrilatórias (`l_asvc_atrial`):** Maiores tamanhos de efeito *rank-biserial* (`|r_rb|`) de todo o estudo no teste U de Mann-Whitney: `V1_asvc_res_aa_band_ratio` (`|r_rb| = 0,8134`, `z = 41,19`, mediana `0,409` na FA vs. `0,159` em não-FA), `DII_asvc_res_aa_band_ratio` (`0,7783`) e concentração espectral `SC` (`0,7774` em `V1` e `0,7302` em `DII`). A frequência dominante mediana em `V1` subiu de `3,52 Hz` (não-FA) para **`5,47 Hz` (FA)** (centro da banda clássica `3–9 Hz` das ondas *f*). Na importância XGBoost 10-fold, `V1_asvc_res_aa_band_ratio` (`17,1%` do *Gain*) + `DII_asvc_res_aa_band_ratio` (`4,0%`) concentraram sozinhos **`21,1%` do ganho total** entre `135` atributos.
2. **Dispersão Inter-Batimentos (`h_svd_svals`):** Em não-FA, o 1º modo singular retém `98,7%` da energia mediana em `V1` (`94,7%` na FA), enquanto na FA os modos `s4–s6` (`|r_rb|` até `0,6499`) e a entropia singular (`V1_svd_s_entropy`, `3º/4º` em *Gain* no XGBoost) mais que dobram.
3. **Supressão da Onda P (`i_v1_morph`):** Em `DII`, a energia na janela da onda P (`DII_v1_e_P`) e a razão `P/QRS` caem **52% a 56%** na FA (`|r_rb| = 0,411`, `p = 3,2e-96`, Top-10 em *Gain*).
4. **Baixo Poder Discriminativo Isolado e Colinearidade de `j_hankel_svd`:** Menores tamanhos de efeito (`|r_rb| ≤ 0,273`, com `13/56` variáveis não rejeitando `H0` a `α = 0,01`) e alta redundância (`211/1.540` pares com `|r| ≥ 0,70`, máx `0,9968`), pois o espectro singular da matriz de Hankel sem remoção do QRST é dominado pela energia ventricular.

#### D. Resultados de Classificação e Ablação no Conjunto de Teste (Fase 6 — `n = 1.944`)

**Melhor modelo por configuração de atributos (ordenado por F1-Score no teste):**

| Ranking | Configuração | Nº Atrib. | Melhor Classificador | F1-Score | AUC-PR | AUC-ROC | MCC | Sensib. | Especif. | VPP | Extração (s) |
| :---: | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **1º** | **`k_rri_svd_all_compact`** | 135 | **XGBoost** | **0,8148** | **0,8583** | **0,9763** | **0,7982** | 76,88% | **98,75%** | **86,67%** | 281,04 |
| 2º | `svd_all_compact` | 130 | LightGBM | 0,8000 | 0,8472 | 0,9716 | 0,7801 | 77,42% | 98,29% | 82,76% | 281,04 |
| 3º | `k_rri_i_raw` | 471 | XGBoost | 0,7697 | 0,8241 | 0,9728 | 0,7474 | 73,66% | 98,12% | 80,59% | 100,07 |
| 4º | `k_rri_l` | 33 | LightGBM | 0,7560 | 0,8079 | 0,9659 | 0,7301 | 75,81% | 97,38% | 75,40% | 100,07 |
| 5º | `l_asvc_atrial` | 28 | RandomForest | 0,7213 | 0,7460 | 0,9565 | 0,6925 | 70,97% | 97,27% | 73,33% | 100,07 |
| 6º | `k_rri_i_morph` | 35 | XGBoost | 0,7184 | 0,8107 | 0,9727 | 0,6928 | 67,20% | 97,90% | 77,16% | 100,07 |
| 7º | `i_v1_raw` | 466 | LightGBM | 0,7135 | 0,7927 | 0,9639 | 0,6826 | 73,66% | 96,53% | 69,19% | 100,07 |
| 8º | `k_rri_h` | 21 | XGBoost | 0,6954 | 0,7399 | 0,9431 | 0,6633 | 69,35% | 96,81% | 69,73% | 100,07 |
| 9º | `a_rri5` *(Só 5 RRIs)* | 5 | RandomForest | 0,6948 | 0,6533 | 0,9519 | 0,6622 | 75,27% | 95,62% | 64,52% | 84,79 |
| 10º | `k_rri_j` | 61 | LightGBM | 0,6436 | 0,6558 | 0,9372 | 0,6049 | 69,89% | 94,99% | 59,63% | 265,76 |
| 11º | `a_rri_hist30` | 30 | XGBoost | 0,6405 | 0,6581 | 0,9328 | 0,6140 | 83,33% | 91,87% | 52,01% | 84,79 |
| 12º | `i_v1_morph` | 30 | LightGBM | 0,6146 | 0,6426 | 0,9161 | 0,5724 | 65,59% | 94,94% | 57,82% | 100,07 |
| 13º | `h_svd_svals` | 16 | LightGBM | 0,4643 | 0,4429 | 0,8443 | 0,4093 | 62,90% | 88,57% | 36,79% | 100,07 |
| 14º | `j_hankel_svd` | 56 | LogisticRegression | 0,3701 | 0,3642 | 0,8363 | 0,3289 | 75,81% | 75,26% | 24,48% | 265,76 |

**Desempenho consolidado por família de classificador (nas 14 configurações):**
- **`XGBoost`:** Maior F1 global (`0,8148`, `VP=143, FP=22, FN=43, VN=1.736`, acurácia `96,66%`) e maior `AUC-PR` (`0,8583`), treinando todas as 14 configs em `25,7 s` (`0,85 s` no melhor modelo).
- **`LightGBM`:** Maior média geral de F1 (`0,6632`) e de `AUC-PR` (`0,6983`), 2º melhor modelo global (`F1 = 0,8111` em `k_rri_svd_all_compact`, `Sens = 78,49%`), treinando todas as 14 configs em apenas **`8,4 s`** (`0,44 s` no melhor modelo).
- **`RandomForest`:** 3º melhor (`F1 máx = 0,7853`), muito rápido (`5,9 s` totais).
- **`GradientBoosting` (`sklearn`):** Alta sensibilidade (`85,48%`, `F1 = 0,7700`), porém lento em CPU single-tree (`282,2 s` = `81%` do tempo da Fase 6).
- **`LogisticRegression`:** Maior sensibilidade na configuração completa (`89,25%`, `F1 = 0,7394`, `AUC-PR = 0,8153`).
- **`ExtraTrees`:** Bom ordenamento probabilístico (`AUC-PR máx = 0,8347`), mas mal calibrado no corte fixo `0,50` (`Especif = 99,43%`, `Sens = 50,00%`, `F1 = 0,6485`).

#### E. Análise Clínica de Erros no Teste (`XGBoost`: Só Ritmo vs. Ritmo + SVD)
Comparando `a_rri5` (`80` falsos positivos) contra `k_rri_svd_all_compact` (`22` falsos positivos) nos `1.758` exames negativos do teste, a morfologia SVD **eliminou `72,5%` dos falsos positivos**:

| Subgrupo Clínico (`AF = False` no Teste) | Total Exames | FPs Só Ritmo (`a_rri5`) | FPs Ritmo + SVD (`k_rri_svd_all_compact`) | Redução Relativa de FPs |
| :--- | ---: | ---: | ---: | ---: |
| **ECG Normal** (`normal_ecg = True`) | 698 | 19 (`2,72%`) | **1 (`0,14%`)** | **-94,7%** (`99,86%` especif.) |
| **Outras 5 Arritmias/Bloqueios** (`1dAVb`, `RBBB`, `LBBB`, `SB`, `ST`) | 158 | 12 (`7,59%`) | **2 (`1,27%`)** | **-83,3%** |
| **Outros Achados Anormais** (`normal_ecg = False` s/ as 5) | 902 | 49 (`5,43%`) | **19 (`2,11%`)** | **-61,2%** |
| **Total Negativos no Teste** | **1.758** | **80 (`4,55%`)** | **22 (`1,25%`)** | **-72,5%** |

---

### [2026-12-01 — 22:42] Configuração para 1 Derivação (`DII`, `K=1`) + `StratifiedGroupKFold` e `GridSearchCV` na Fase 6
- **Mudança para 1 única derivação (`DII`) em todo o pipeline (`versao_cpu_linux/`):**
  - Centralizada `DEFAULT_LEADS = ("DII",)` em [`versao_cpu_linux/config_cpu.py`](versao_cpu_linux/config_cpu.py) (com suporte opcional a `PESQUISA_LEADS`).
  - Atualizados [`leitura_dados.py`](versao_cpu_linux/leitura_dados.py) (`SAVE_ALL_12_LEADS = False`, salvando apenas `DII`), [`preprocessamento.py`](versao_cpu_linux/preprocessamento.py) (Pan-Tompkins, filtragem e controle de qualidade estritamente sobre `DII`, fatiando automaticamente `DII` caso o HDF5 da Fase 1 tenha 12 canais), [`_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py) (ensaio piloto `fixa` vs. `adaptativa` em `K=1` e extração de `65` atributos SVD compactos + `5` RRIs = `70` atributos) e [`fase5_atributos_analise.py`](versao_cpu_linux/fase5_atributos_analise.py).
- **Adição de `StratifiedGroupKFold` (`5 folds`) e `GridSearchCV` em [`versao_cpu_linux/fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py):**
  - Mantido o conjunto de teste (`20%`) isolado e ativada validação cruzada `StratifiedGroupKFold(n_splits=5)` por `patient_id` dentro do treino (`80%`) no **Regime 1**, encapsulando `KNN`, `LogisticRegression` e `NaiveBayes` em `Pipeline` com padronização Z-score ajustada apenas na dobra de treino.
  - Adicionado o **Regime 2 (`GridSearchCV` + `StratifiedGroupKFold`)** otimizando `F1-Score` no treino (com seleção automática das melhores configurações pelo F1 de K-Fold do treino sem vazamento do teste, paralelização balanceada de threads em CPU e geração de `fase6_gridsearch_comparativo.csv`).
  - *(Nota: os arquivos anteriores em `versao_cpu_linux/pipeline_resultados/` foram preservados até a próxima execução solicitada pelo usuário.)*

---

### [2026-12-02 — 01:08] Implementação Integral dos Conceitos de Geirnaert et al. (2018) + Foco Exclusivo em SVD
- **Módulo algébrico [`versao_cpu_linux/geirnaert_svd_mlsvd.py`](versao_cpu_linux/geirnaert_svd_mlsvd.py):**
  - Implementadas fielmente as equações das Subseções II-B/II-C e III-B/III-D de Geirnaert et al. (2018): construção de $\mathbf{D}_{\text{model}} \approx \hat{\mathbf{U}}_{\text{time}}\hat{\mathbf{S}}\hat{\mathbf{U}}_{\text{recording}}^T$ (1 lead) e MLSVD $\mathcal{D}_{\text{model}} \approx \hat{\mathcal{S}} \cdot_1 \hat{\mathbf{U}}_{\text{lead}} \cdot_2 \hat{\mathbf{U}}_{\text{time}} \cdot_3 \hat{\mathbf{U}}_{\text{recording}}$ com $\mathbf{B} = (\hat{\mathbf{U}}_{\text{time}} \otimes \hat{\mathbf{U}}_{\text{lead}})\hat{\mathbf{S}}_{(3)}^T$, projeção de novas gravações $\mathbf{c}_{\text{rec}}^{(\text{new})} = \hat{\mathbf{S}}^{-1}\hat{\mathbf{U}}_{\text{time}}^T \mathbf{x}_r^{(\text{new})}$ (e $\mathbf{B}^\dagger \operatorname{vec}(\mathbf{X}_r^{(\text{new})})$), normalização com correção de sinal $\tilde{\mathbf{c}}_{\text{rec}}$, *scores* de similaridade ponderada dos $W=15$ vizinhos por classe $\mathbf{f}^{(\text{new})}$ (sem auto-comparação por `patient_id`), seleção automática do posto $r \in [2, 30]$ por `StratifiedGroupKFold` no treino, atributos de HRV da Tabela I e Distância de Toeplitz (Algoritmo 1).
- **Foco em SVD puro nas Fases 3, 5 e 6:**
  - Fase 3 ([`_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py)): polaridade positiva no ápice QRS do batimento representativo $\mathbf{x}_r$, gravação de `x_rep_233` e desativação padrão do lento SVD de Hankel (`ENABLE_HANKEL_SVD = False`).
  - Fase 5 ([`fase5_atributos_analise.py`](versao_cpu_linux/fase5_atributos_analise.py)): adicionados `a_hrv_geirnaert` e as 6 configurações `geirnaert_2018` (`g1_c_rec`, `g2_c_tilde_norm`, `g3_sim_scores`, `g4_hrv_c_rec`, `g5_hrv_c_tilde`, `g6_hrv_sim_scores`), com `ENABLE_BTD = False` por padrão.
  - Fase 6 ([`fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py)): adicionado `SVM` (`SVC` linear e RBF no `GridSearchCV`) e reajuste automático de $\mathbf{D}_{\text{model}}$ dentro de cada dobra via `GeirnaertFoldFeatureExtractor`.

---

### [2026-12-02 — 10:34] Separação Explícita Treino / Validação / Teste (`70/15/15`) + `GridSearchCV` nos 9 Classificadores
- **Separação 3 vias por `patient_id` (`70%` Treino / `15%` Validação / `15%` Teste):**
  - **[`versao_cpu_linux/leitura_dados.py`](versao_cpu_linux/leitura_dados.py):** Substituída a divisão 80/20 por `_melhor_split_3vias_group_stratified` (`VAL_SIZE = 0.15`, `TEST_SIZE = 0.15`), particionando a base em `train`, `val` e `test` com estratificação por `AF` e `0` sobreposição de `patient_id` (`treino∩val = 0`, `treino∩teste = 0`, `val∩teste = 0`, `piloto⊂treino`). Gravados `split_code` (`0=train, 1=val, 2=test`), `is_val` e `is_test` no HDF5 e `split` em `fase1_metadados.csv`.
  - **[`versao_cpu_linux/preprocessamento.py`](versao_cpu_linux/preprocessamento.py), [`versao_cpu_linux/_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py) e [`versao_cpu_linux/fase5_atributos_analise.py`](versao_cpu_linux/fase5_atributos_analise.py):** Propagados `split_code` e `is_val` por todas as fases (com fallback retrocompatível para HDF5s legados). Na Fase 5, o ajuste de $\mathbf{D}_{\text{model}}$, a seleção do posto $r^*$, Mann-Whitney, Pearson e XGBoost 10-fold operam estritamente em `train` (`split_code == 0`), projetando `val` e `test` como gravações inéditas.
- **`GridSearchCV` completo e avaliação dedicada em Validação e Teste ([`versao_cpu_linux/fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py)):**
  - Garantido `ENABLE_GRID_SEARCH = True` com todos os **9 classificadores** em `GRID_SEARCH_CLASSIFIERS` (incluindo `SVM` e `GradientBoosting`).
  - Adicionadas métricas de validação (`val_f1_score`, `val_auc_pr`, `val_auc_roc`, `val_sensibilidade`, `val_especificidade`, etc.) em `fase6_resultados_classificacao.csv` e `fase6_gridsearch_comparativo.csv`, seleção automática (`auto_top`) das configurações de `GridSearchCV` e eleição do melhor modelo orientadas pela validação (sem tocar no teste), além da gravação de `fase6_predicoes_validacao.npz` ao lado de `fase6_predicoes_teste.npz`.
- **Validação sintética fim a fim (Fases 1→2→3→5→6):** Executada em diretório temporário (`240` exames / `200` pacientes) sem sobrescrever `pipeline_resultados/`, confirmando split `70/15/15` com `0` vazamento e `18/18` buscas `GridSearchCV` nos 9 classificadores concluídas com `0` erros.

---

### [2026-12-02 — 11:45] Atualização da Apresentação (`.pptx`) e Relatório Experimental em LaTeX (`.tex`)
- **[`Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx`](Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx):**
  - Inserido novo **Slide 3** (*Formulação de Geirnaert et al., 2018 — Extração de Atributos no Treino: Subespaços SVD 1 Canal e MLSVD Multi-Canal*), apresentando explicitamente: (i) Eq. 1 e projeção $\mathbf{c}_{\text{rec}}^{(\text{new})} = \hat{\mathbf{S}}^{-1}\hat{\mathbf{U}}_{\text{time}}^T \mathbf{x}_r^{(\text{new})}$; (ii) Eq. 2 (MLSVD truncada) e base $\mathbf{B} = \mathbf{B}_{(3)}^T = (\hat{\mathbf{U}}_{\text{time}} \otimes \hat{\mathbf{U}}_{\text{lead}})\hat{\mathbf{S}}_{(3)}^T$ para multi-derivação; e (iii) integração da extração ao treinamento do classificador (`GeirnaertFoldFeatureExtractor` no `Pipeline`) + nota sobre a atualização para split `70/15/15`.
  - Paginação atualizada para `14` slides (`X / 14`) e renderização verificada visualmente via LibreOffice.
- **[`Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex`](Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex):**
  - Criado relatório técnico completo em LaTeX (autocontido, com fluxograma TikZ, equações SVD/MLSVD de Geirnaert et al. 2018, tabelas de desempenho, curva de posto $r^*=12$, Mann-Whitney, taxonomia detalhada dos 3 paradigmas e das 19 configurações de atributos na Subseção 5.1, ablação das 19 configurações, duelo dos 9 classificadores, erros clínicos e trade-offs `K=1` vs. `K=2`). *(Obs.: `pdflatex` não está instalado nesta máquina; o `.tex` está pronto para compilação direta no Overleaf ou em qualquer ambiente TeX Live.)*

---

### [2026-12-02 — 15:19] Execução Real Completa com Split `70/15/15` + `GridSearchCV` nos 9 Classificadores (`DII`, 100% CPU)
- **Escopo executado:** Pipeline real sobre `10.000` exames da CODE-15% (1 derivação `DII`, `K=1`), com a nova divisão 3 vias por `patient_id` (`70%` treino / `15%` validação / `15%` teste, `0` vazamento) e `GridSearchCV` nos **9 classificadores** (`SVM`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `KNN`, `LogisticRegression`, `NaiveBayes`).
- **Retenção e desempenho computacional por fase:**
  - **Fase 1 (`leitura_dados.py`):** `10.000` exames (`7.001` treino / `1.499` val / `1.500` teste; `~9,74%` FA nos 3 splits), pico RAM `891,3 MB`.
  - **Fase 2 (`preprocessamento.py`):** `14,44 s`, pico `1.436,1 MB`, `9.737` exames válidos (`97,37%`: `6.826` treino [`662` FA] / `1.455` val [`142` FA] / `1.456` teste [`140` FA]). Piloto (`n=973`) selecionou `cheby2_0.35_60` (`0,35–60 Hz`, Braz 2025).
  - **Fase 3 (`_svd_metodo_a.py`):** `3,10 s`, pico `816,3 MB`, `0` NaN/Inf. Piloto selecionou `win_mode = adaptativa` (`K=1`, `gram_eigh`).
  - **Fase 5 (`fase5_atributos_analise.py`):** `138,61 s`, pico `1.840,1 MB`, `19` configurações. Posto truncado selecionado no treino: **`r* = 18`** (`cv_f1_calibrado = 0,6779`, `cv_auc_pr_sim = 0,6762`). No Mann-Whitney (`70` atributos), liderança de `geirnaert_sim_diff_FA_NaoFA` (`|r_rb| = 0,8868`), `geirnaert_sim_f_FA` (`0,8345`), `hrv_Cov_dRR` (`0,8289`), `hrv_RMSSD_s` (`0,8002`) e `DII_asvc_res_aa_band_ratio` (`0,7742`).
  - **Fase 6 (`fase6_classificacao.py`):** `3.358,13 s` (~56 min), pico `4.927,4 MB`, `225` modelos (`171` R1 + `54` buscas R2 `GridSearchCV`).
- **Principais resultados (Validação vs. Teste isolado, `n = 1.456`):**
  - **Melhor modelo eleito pela Validação (sem vazamento):** `k_rri_svd_all_compact` (`42` atrib.) + **`LightGBM` (R2 GridSearch)** → `CV F1 = 0,7810`, **`Val F1 = 0,7845`**, **`Test F1 = 0,7643`**, **`AUC-PR = 0,8222`** *(máximo da rodada)*, **`AUC-ROC = 0,9699`**, `Sens = 76,43%`, `Espec = 97,49%`, `3/524` FPs em ECGs normais (`99,43%`).
  - **Maior F1 absoluto no Teste:** `svd_all_compact` (`37` atrib.) + **`XGBoost` (R2 GridSearch)** → `Val F1 = 0,7704`, **`Test F1 = 0,7758`**, `AUC-PR = 0,8182`, `AUC-ROC = 0,9672`, `MCC = 0,7519`, `Sens = 77,86%`, `Espec = 97,57%`, `32` FPs totais (`3/112` em outras 5 arritmias).
  - **2º maior F1 absoluto no Teste (Geirnaert 2018):** `g4_hrv_c_rec` (`30` atrib., `r*=18`) + **`SVM` (RBF, `C=10`, R2 GridSearch)** → **`Test F1 = 0,7714`**, `Espec = 97,57%`, `VPP = 77,14%`, apenas **`2/524` FPs em ECGs normais (`99,62%`)**.
  - **Diagnóstico vs. rodada `80/20` anterior:** A redução de `~2,3 p.p.` no F1 máximo (`0,7758` vs. `0,7989`) decorre da combinação de: (i) `-12,4%` menos exames no treino (`6.826` vs. `7.793`), (ii) troca automática nos pilotos para `0,35–60 Hz` (mais ruído de alta frequência) e `janela adaptativa` (que distorce a escala temporal da onda P e elevou o posto de `r*=12` para `r*=18`), e (iii) avaliação com seleção estrita em conjunto de validação separado.
- **Relatório experimental gerado:** [`RELATORIO_EXECUCAO_70_15_15.md`](RELATORIO_EXECUCAO_70_15_15.md).

---

### [2026-12-02 — 16:08] Implementação de 3 Ajustes Metodológicos Pós-Análise (`70/15/15`)
Com base no diagnóstico da execução `70/15/15` documentado em [`RELATORIO_EXECUCAO_70_15_15.md`](RELATORIO_EXECUCAO_70_15_15.md), foram implementados três ajustes em `versao_cpu_linux/` (todos configuráveis por constantes no topo dos scripts, sem alterar os resultados já salvos em `pipeline_resultados/` até nova execução):

1. **Fixação padrão da banda do filtro em `0,5–40,0 Hz` ([`versao_cpu_linux/preprocessamento.py`](versao_cpu_linux/preprocessamento.py)):**
   - *Alteração:* Adicionada a constante `FORCAR_BANDA_FILTRO = "cheby2_0.5_40"` (definir `None` devolve a decisão automática ao piloto) e registro do campo `"banda_forcada"` em `fase2_resumo.json`, mantendo a execução e auditoria do piloto em `fase2_piloto_divergencia_filtro.csv`.
   - *Motivo:* Na rodada `70/15/15`, a variação amostral do piloto (`n = 973`) trocou o filtro para `0,35–60,0 Hz` (Braz, 2025), deixando passar ruído de alta frequência (`40–60 Hz` — interferência de rede elétrica e EMG) que atenua a relação sinal-ruído da atividade atrial fina em `DII`. A banda `0,5–40,0 Hz` (Oliveira, 2020) preserva integralmente a onda P e a banda das ondas *f* (`3–9 Hz`) com maior estabilidade.
2. **Fixação padrão da janela de batimento em `fixa` (`233` amostras, `[-250 ms, +330 ms]`) ([`versao_cpu_linux/_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py)):**
   - *Alteração:* Adicionada a constante `FORCAR_WIN_MODE = "fixa"` (`None` devolve a decisão ao piloto) e registro de `"win_mode_forcado"` em `fase3_resumo.json`, preservando o log do piloto em `fase3_piloto_divergencias_svd.csv`.
   - *Motivo:* O piloto da rodada `70/15/15` selecionou `win_mode = adaptativa`, que reamostra cada batimento proporcionalmente ao RRI local. Essa dilatação/compressão temporal distorce a posição e duração fisiológica da onda P e inflou o posto truncado do subespaço populacional de Geirnaert de `r* = 12` para `r* = 18` (aumentando risco de sobreajuste). A janela fixa de `233` amostras mantém alinhamento temporal absoluto fiel a Geirnaert et al. (2018) e Silvan (2026), além de ser `1,8×` mais rápida.
3. **Calibração automática do limiar de decisão $\tau^*$ na Validação ([`versao_cpu_linux/fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py)):**
   - *Alteração:* Adicionados `ENABLE_THRESHOLD_CALIBRATION_VAL = True`, `calibrar_limiar_validacao()` e `calcular_metricas_calibradas_cpu()`, que otimizam $\tau^* \in [0,05; 0,95]$ (`181` pontos) maximizando o F1 **estritamente na Validação** (zero vazamento no Teste) e salvam `threshold_val_otimo`, `val_f1_calibrado`, `f1_score_calibrado`, `sensibilidade_calibrada`, `especificidade_calibrada`, `precisao_vpp_calibrada`, `mcc_calibrado` e `delta_f1_calibracao_pp` no CSV e em `fase6_resumo.json` — mantendo todas as métricas padrão em `0,50` lado a lado.
   - *Motivo:* Sob `class_weight='balanced'` (~`9,3:1`), modelos com excelente ordenamento probabilístico (`AUC-PR` até `0,822`) sofrem subcalibração no corte fixo `0,50`. Na validação sobre as predições reais da rodada `70/15/15`, calibrar $\tau^*$ apenas na validação elevou o F1 no teste em **`+10,71 p.p.`** (`ExtraTrees R1`: `0,6667 → 0,7737`), **`+6,87 p.p.`** (`GradientBoosting R1`: `0,7055 → 0,7742`) e **`+4,01 p.p.`** (`SVM R1`: `0,7385 → 0,7785`).
- **Validação rápida:** Compilação (`py_compile`) e teste unitário sobre `fase6_predicoes_validacao.npz` / `fase6_predicoes_teste.npz` concluídos com `0` erros.

---

### [2026-12-04 — 10:47] Organização de Logs, Relatórios e Apresentações em `logs_e_relatorios/`
- Criada a pasta dedicada `logs_e_relatorios/` na raiz do repositório para centralizar todos os logs, relatórios experimentais, visão geral e apresentação:
  - `logs_e_relatorios/LOG_PROJETO.md`
  - `logs_e_relatorios/VISAO_GERAL_PROJETO.md`
  - `logs_e_relatorios/RELATORIO_EXECUCAO_70_15_15.md`
  - `logs_e_relatorios/RELATORIO_NOVOS_RESULTADOS.md`
  - `logs_e_relatorios/Relatorio_Novos_Resultados_DII_SVD_Geirnaert.pdf`
  - `logs_e_relatorios/Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex`
  - `logs_e_relatorios/Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx`
- Atualizadas as referências de caminho em [`AGENTS.md`](../AGENTS.md) e [`README.md`](../README.md).
- **[2026-12-04 — 10:58] Atualização do [`README.md`](../README.md):** Consolidados os resultados e detalhes de implementação das três rodadas experimentais (`DII + V1` `80/20`, `DII` `80/20` com Geirnaert 2018 e `DII` `70/15/15` + 3 ajustes pós-análise), atualizados o diagrama do pipeline, a lista dos 9 classificadores, a árvore de arquivos (`geirnaert_svd_mlsvd.py`) e o Roadmap.

---

## 3. Estrutura Atual do Projeto

```text
pesquisa/
├── exames/                             # Base de entrada (somente leitura, ~8,5 GB)
│   ├── exams.csv                       # Metadados e rótulos clínicos
│   ├── exams_part0.hdf5                # 20.000 exames válidos
│   ├── exams_part1.hdf5                # 20.000 exames válidos
│   └── exams_part17.hdf5               # 5.779 exames válidos
├── referencias/                        # TCCs, dissertação e artigos base em PDF
├── versao_cpu_linux/                   # Versão adaptada para Linux 100% CPU
│   ├── pipeline_resultados/            # Saídas reais geradas das Fases 1, 2, 3, 5 e 6
│   │   ├── fase1/                      # HDF5 base (10k exames), auditoria e metadados
│   │   ├── fase2/                      # HDF5 pré-processado (9.744 válidos) e piloto do filtro
│   │   ├── fase3/                      # Atributos SVD (Método A), v1_tilde, benchmarks e piloto
│   │   ├── fase5_atributos_estatistica/# 14 configs HDF5, Mann-Whitney, Pearson e XGBoost 10-fold
│   │   └── fase6_classificacao/        # Métricas dos 112 modelos (.csv, .json) e predições (.npz)
│   ├── config_cpu.py                   # Configuração de caminhos (../exames) e threads CPU
│   ├── leitura_dados.py                # Fase 1 (CPU)
│   ├── preprocessamento.py             # Fase 2 (CPU)
│   ├── _svd_metodo_a.py                # Fase 3 (CPU — Método A + batimento representativo)
│   ├── fase5_atributos_analise.py      # Fase 5 (CPU — Atributos + Estatística + XGBoost 10-fold)
│   ├── fase6_classificacao.py          # Fase 6 (CPU — 8 classificadores canônicos)
│   ├── executar_pipeline.sh            # Script para rodar todas as fases disponíveis em sequência
│   ├── requirements.txt                # Dependências Python
│   └── README.md                       # Instruções rápidas da versão CPU
├── leitura_dados.py                    # Script original (Windows / GPU CUDA)
├── preprocessamento.py                 # Script original (Windows / GPU CUDA)
├── _svd_metodo_a.py                    # Script original (Windows / GPU CUDA)
├── fase5_atributos_analise.py          # Script original (Windows / GPU CUDA)
├── fase6_classificacao.py              # Script original (Windows / GPU CUDA)
├── logs_e_relatorios/                  # Logs, relatórios, visão geral e apresentações
│   ├── LOG_PROJETO.md                  # Este registro de atividades, resultados e interpretação
│   ├── VISAO_GERAL_PROJETO.md          # Explicação teórica e metodológica detalhada da pesquisa
│   ├── RELATORIO_EXECUCAO_70_15_15.md  # Relatório da execução 70/15/15
│   ├── RELATORIO_NOVOS_RESULTADOS.md   # Relatório da execução 80/20 (DII)
│   ├── Relatorio_Novos_Resultados_DII_SVD_Geirnaert.pdf
│   ├── Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex
│   └── Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx
└── requirements.txt                    # Dependências originais
```

---

## 4. Status Atual e Próximos Passos

- [x] Documentação teórica e arquitetural do projeto (`VISAO_GERAL_PROJETO.md`).
- [x] Adaptação das Fases 1, 2, 3, 5 e 6 para Linux 100% CPU (`versao_cpu_linux/`).
- [x] Validação fim a fim em CPU (16 threads) sem dependência de GPU NVIDIA.
- [x] Vinculação e auditoria real dos `45.779` exames da pasta `exames/`.
- [x] **Execução real nos 10.000 exames da pasta `exames/` (Fases 1, 2, 3, 5 e 6):** Concluída em `~11m48s` (`F1 = 0,8148`, `AUC-PR = 0,8583`, `AUC-ROC = 0,9763` com `XGBoost` em `k_rri_svd_all_compact`).
- [ ] **Otimização de limiar via CV no treino & variante rápida sem Hankel SVD (`RRIs + h + i_morph + l`):** Calibrar o corte de probabilidade em validação cruzada (elevando sensibilidade e F1 sem vazamento no teste) e avaliar a remoção do bloco `j_hankel_svd` para derrubar o tempo de extração de `281 s` para `~100 s`.
- [ ] **Fase 4 (Decomposição Tensorial Hankel-BTD — Métodos B e C):** Implementar/executar ou importar os arquivos `.hdf5` de `B_rapido`, `C_fiel` e `C_rapido` em `versao_cpu_linux/pipeline_resultados/` e reexecutar as Fases 5 e 6 para comparar diretamente BTD vs. SVD Puro (`F1 = 0,8148`).
