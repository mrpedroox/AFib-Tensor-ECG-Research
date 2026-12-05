# Log do Projeto — Detecção de FA em ECG (SVD & Hankel-BTD)

**Última atualização:** 04/12/2026  
**Diretório raiz:** `/home/pedro/Área de trabalho/pesquisa` *(também executado em Windows CPU: `D:\Faculdade\AFib-Tensor-ECG-Research`)*

---

## 1. Ambiente de Hardware e Software Verificado

| Item | Especificação |
| :--- | :--- |
| **Sistema Operacional** | Linux (ambiente principal) / Windows CPU (Rodadas 4 e 5) |
| **Processador (CPU)** | AMD Ryzen 7 7730U (8 núcleos / 16 threads) / AMD64 Family 25 Model 33 (12 threads) |
| **Memória RAM** | ~15,0–15,9 GB total |
| **Placa de Vídeo NVIDIA** | Ausente no pipeline ativo (execução 100% CPU multi-core) |
| **Ambiente Python** | Python `3.12.3` em `.venv/` |
| **Bibliotecas Principais** | `torch 2.15.0+cpu`, `numpy 2.5.5`, `scipy 1.18.1`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `lightgbm 4.7.0`, `h5py 3.16.0`, `pandas 3.1.2`, `pyarrow 26.0.1` |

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
- Criada a pasta dedicada [`versao_cpu_linux/`](../versao_cpu_linux/) preservando os scripts GPU originais intactos.
- **Mudanças técnicas aplicadas por arquivo:**
  1. **[`versao_cpu_linux/config_cpu.py`](../versao_cpu_linux/config_cpu.py):**
     - Criado módulo central para resolução de diretórios, configuração automática de threads da CPU (`torch.set_num_threads`) e medição nativa de uso e pico de memória RAM.
  2. **[`versao_cpu_linux/leitura_dados.py`](../versao_cpu_linux/leitura_dados.py) *(Fase 1)*:**
     - Removidos `torch.cuda.is_available()`, `torch.cuda.Stream`, `.pin_memory()` e transferências assíncronas CUDA.
     - Mantido *prefetching* de I/O em thread dedicada com validação numérica vetorizada sem cópia extra (`torch.from_numpy`) e zero vazamento de `patient_id` entre treino, piloto e teste (`StratifiedGroupKFold`).
  3. **[`versao_cpu_linux/preprocessamento.py`](../versao_cpu_linux/preprocessamento.py) *(Fase 2)*:**
     - Substituídos `torch.cuda.Event` e `torch.cuda.synchronize` por cronometragem síncrona via `time.perf_counter()`.
     - Mantidos o projeto analítico do filtro Chebyshev Tipo II fase-zero via FFT multi-thread, detector Pan-Tompkins com *search-back* e seleção das janelas de 5 RRIs, ajustando `BATCH_SIZE = 128` para melhor localidade de cache em CPU.
  4. **[`versao_cpu_linux/_svd_metodo_a.py`](../versao_cpu_linux/_svd_metodo_a.py) *(Fase 3)*:**
     - Adaptados os benchmarks numéricos (`svd` completo vs. `eigh` da matriz de Gram `6×6` vs. SVD Randomizado de Halko et al.) e o ensaio piloto para BLAS/LAPACK multi-thread em CPU (`HANKEL_MAX_MEM_BYTES = 200 MB`).
  5. **[`versao_cpu_linux/fase5_atributos_analise.py`](../versao_cpu_linux/fase5_atributos_analise.py) *(Fase 5)*:**
     - Adaptado o cálculo de importância de atributos em 10 dobras (`StratifiedGroupKFold`) para `XGBClassifier(device="cpu", tree_method="hist")`.
     - Adicionada tolerância automática (`EXIGIR_TODOS_BANCOS_BTD = False`): processa integralmente `shared` + `metodo_A_svd` quando a Fase 4 não está presente e inclui automaticamente os bancos BTD assim que disponíveis.
  6. **[`versao_cpu_linux/fase6_classificacao.py`](../versao_cpu_linux/fase6_classificacao.py) *(Fase 6)*:**
     - Substituídas as emulações em CUDA pelas **implementações canônicas oficiais em CPU multi-core**: `RandomForestClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, `LogisticRegression` e `GaussianNB` (`scikit-learn`), `XGBClassifier` (`xgboost` CPU `hist`), `LGBMClassifier` (`lightgbm` oficial) e `KNN` ponderado.
  7. **Scripts auxiliares e guia:** Criados [`versao_cpu_linux/executar_pipeline.sh`](../versao_cpu_linux/executar_pipeline.sh), [`versao_cpu_linux/requirements.txt`](../versao_cpu_linux/requirements.txt) e [`versao_cpu_linux/README.md`](../versao_cpu_linux/README.md).

---

### [2026-12-01 — 20:15] Teste de Integração Fim a Fim (Validação em CPU)
- Executado teste automatizado completo com `CUDA_VISIBLE_DEVICES=""` sobre dataset sintético no formato exato da CODE-15%:
  - **Cenário 1 (Sem Fase 4):** Fases `1 → 2 → 3 → 5 → 6` concluídas com `0` erros (14 configurações × 8 classificadores = 112 modelos).
  - **Cenário 2 (Com simulação dos 3 bancos HDF5 da Fase 4):** Fases `5 → 6` concluídas com `0` erros (35 configurações × 8 classificadores = 280 modelos em ~21 s, pico de RAM de **742,7 MB**).
- Diretório temporário de teste limpo após a verificação.

---

### [2026-12-01 — 21:33] Vinculação e Auditoria Real da Pasta `exames/`
- Configurado [`versao_cpu_linux/config_cpu.py`](../versao_cpu_linux/config_cpu.py) e [`versao_cpu_linux/leitura_dados.py`](../versao_cpu_linux/leitura_dados.py) para ler **exclusivamente** da pasta [`exames/`](../exames/) e gravar resultados isolados em `versao_cpu_linux/pipeline_resultados/`.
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

### [2026-12-01 — 21:52] Execução Real Fim a Fim (Fases 1 a 6) — Rodada 1 (`DII + V1`, `80/20`)
- Execução concluída em `708,25 s` (~`11m48s`, pico RAM `2.242,99 MB`, `9.744` exames válidos retidos: `7.800` treino / `1.944` teste, `0` vazamento).
- **Melhor resultado (Teste, `n = 1.944`):** `k_rri_svd_all_compact` (`135` atrib.) + **`XGBoost`** → **`F1 = 0,8148`**, **`AUC-PR = 0,8583`**, **`AUC-ROC = 0,9763`**, **`MCC = 0,7982`**, `Sens = 76,88%`, `Espec = 98,75%`, `VPP = 86,67%`, `1/698` FP em ECG Normal (`99,86%`), tempo Fases 2+3 = `281,04 s`.
- **Achados fisiológicos (Fase 5):** `V1_asvc_res_aa_band_ratio` (`|r_rb| = 0,8134`) e `DII_asvc_res_aa_band_ratio` (`0,7783`) lideraram o poder discriminativo; `j_hankel_svd` apresentou baixo poder isolado (`F1 = 0,3701`) e alto custo (`180,97 s`).

---

### [2026-12-01 — 22:42] Configuração para 1 Derivação (`DII`, `K=1`) + `StratifiedGroupKFold` e `GridSearchCV` na Fase 6
- Centralizada `DEFAULT_LEADS = ("DII",)` em [`versao_cpu_linux/config_cpu.py`](../versao_cpu_linux/config_cpu.py) (com suporte opcional a `PESQUISA_LEADS`).
- Adicionados `StratifiedGroupKFold(n_splits=5)` no Regime 1 e `GridSearchCV` no Regime 2 em [`versao_cpu_linux/fase6_classificacao.py`](../versao_cpu_linux/fase6_classificacao.py).

---

### [2026-12-02 — 01:08] Implementação Integral dos Conceitos de Geirnaert et al. (2018) + Foco Exclusivo em SVD
- Criado o módulo [`versao_cpu_linux/geirnaert_svd_mlsvd.py`](../versao_cpu_linux/geirnaert_svd_mlsvd.py) (Eq. 1 SVD para `K=1`, Eq. 2 MLSVD para `K>1`, projeção $\mathbf{c}_{\text{rec}}$, versão normalizada $\tilde{\mathbf{c}}_{\text{rec}}$, scores de similaridade ponderada nos $W=15$ vizinhos com mascaramento de `patient_id`, seleção do posto $r^*$ por CV, HRV da Tabela I e Distância de Toeplitz).
- Desativado o SVD de Hankel por padrão (`ENABLE_HANKEL_SVD = False`) na Fase 3 e adicionados `SVM` (`linear`/`rbf`) e `GeirnaertFoldFeatureExtractor` na Fase 6.
- **Rodada 2 (`80/20`, `DII`, `K=1`):** Documentada em [`RELATORIO_NOVOS_RESULTADOS.md`](RELATORIO_NOVOS_RESULTADOS.md) (`g4_hrv_c_rec` + `XGBoost R2` atingiu `F1 = 0,7989`, `AUC-PR = 0,8668` [`0,8819` LGBM], `AUC-ROC = 0,9797` [`0,9807` LGBM], tempo Fases 2+3 = `15,14 s`).

---

### [2026-12-02 — 10:34] Separação Explícita Treino / Validação / Teste (`70/15/15`) + `GridSearchCV` nos 9 Classificadores
- Substituída a divisão 80/20 por `_melhor_split_3vias_group_stratified` (`VAL_SIZE = 0.15`, `TEST_SIZE = 0.15`, `0` sobreposição de `patient_id`) em [`leitura_dados.py`](../versao_cpu_linux/leitura_dados.py) e propagados `split_code` e `is_val` por todas as fases.
- Garantido `GridSearchCV` nos **9 classificadores** com seleção de configurações e melhor modelo orientadas estritamente pela Validação (`auto_top`).

---

### [2026-12-02 — 11:45] Atualização da Apresentação (`.pptx`) e Relatório Experimental em LaTeX (`.tex`)
- Atualizada [`Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx`](Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx) (14 slides) e gerado [`Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex`](Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex).

---

### [2026-12-02 — 15:19] Execução Real Completa com Split `70/15/15` — Rodada 3 (`DII`, pré-ajustes)
- Executada sobre `9.737` exames válidos (`6.826` treino / `1.455` val / `1.456` teste, `0` vazamento). Pilotos selecionaram `cheby2_0.35_60` e `win_mode = adaptativa` ($r^* = 18$).
- **Resultados (Teste, corte `0,50`):** Eleito pela Validação: `k_rri_svd_all_compact` + `LightGBM R2` (`Val F1 = 0,7845`, `Test F1 = 0,7643`, `AUC-PR = 0,8222`, `AUC-ROC = 0,9699`); maior F1 no teste: `svd_all_compact` + `XGBoost R2` (`Test F1 = 0,7758`); melhor Geirnaert: `g4_hrv_c_rec` + `SVM RBF R2` (`Test F1 = 0,7714`).
- Relatório gerado: [`RELATORIO_EXECUCAO_70_15_15.md`](RELATORIO_EXECUCAO_70_15_15.md).

---

### [2026-12-02 — 16:08] Implementação de 3 Ajustes Metodológicos Pós-Análise (`70/15/15`)
1. `FORCAR_BANDA_FILTRO = "cheby2_0.5_40"` em [`preprocessamento.py`](../versao_cpu_linux/preprocessamento.py) (evita ruído `40–60 Hz` por variação amostral do piloto).
2. `FORCAR_WIN_MODE = "fixa"` (`233` amostras, `[-250 ms, +330 ms]`) em [`_svd_metodo_a.py`](../versao_cpu_linux/_svd_metodo_a.py) (preserva escala temporal absoluta da onda P).
3. `ENABLE_THRESHOLD_CALIBRATION_VAL = True` em [`fase6_classificacao.py`](../versao_cpu_linux/fase6_classificacao.py) (calibra $\tau^* \in [0{,}05;\ 0{,}95]$ estritamente na Validação).

---

### [2026-12-04 — 10:47] Organização de Logs, Relatórios e Apresentações em `logs_e_relatorios/`
- Centralizados todos os logs, relatórios e apresentações em `logs_e_relatorios/` e atualizados os caminhos em `AGENTS.md` e `README.md`.

---

### [2026-12-04 — 23:55] Reexecução Completa `70/15/15` em `DII` com os 3 Ajustes Pós-Análise Ativos — Rodada 4 (Novo Recorde em 1 Canal)
- **Configuração:** Canal único `DII` (`K=1`), split 3 vias por `patient_id` (`6.825` treino [`662` FA] / `1.455` validação [`142` FA] / `1.456` teste [`140` FA], `0` vazamento), filtro fixo `cheby2_0.5_40`, janela fixa de `233` amostras (`ENABLE_HANKEL_SVD = False`) e calibração de limiar $\tau^*$ na Validação (`ENABLE_THRESHOLD_CALIBRATION_VAL = True`).
- **Desempenho computacional (12 threads CPU):**
  - **Fases 2 + 3 (Extração):** **`10,88 s`** (`f2 = 9,523 s`, `f3_beats = 1,355 s`, `f3_hankel = 0,0 s`) — redução de `-38%` frente à Rodada 3 (`17,54 s`).
  - **Fase 5 (Geirnaert):** `145,573 s` (posto truncado selecionado: **`r* = 17`**).
  - **Fase 6 (`fase6_classificacao.py`):** `2.543,65 s` (~`42,4 min`; `14m55s` R1 `171` modelos + `27m27s` R2 `54` buscas `GridSearchCV`), pico RAM `4.693,0 MB`.
- **Principais resultados (Validação vs. Teste isolado, `n = 1.456`):**
  - **Melhor modelo eleito pela Validação (R2 `GridSearchCV`, sem vazamento):** `k_rri_svd_all_compact` (`42` atrib., Método A) + **`XGBoost`** (`learning_rate=0.1, max_depth=6, n_estimators=250, subsample=0.8`) → `CV F1 = 0,8051`, **`Val F1 = 0,8175`**, **`Test F1 = 0,8266`**, $\tau^* = 0{,}510$ (`Val F1 cal = 0,8205`, `Test F1 cal = 0,8253`), **`AUC-PR = 0,8661`**, **`AUC-ROC = 0,9760`**, **`MCC = 0,8093`**.
  - **Maior F1 e AUC-PR absolutos no Teste (R2 `GridSearchCV`):** `k_rri_svd_all_compact` (`42` atrib., Método A) + **`LightGBM`** (`learning_rate=0.15, n_estimators=250, num_leaves=15`) → `CV F1 = 0,8134`, `Val F1 = 0,8029`, **`Test F1 = 0,8286`**, **`AUC-PR = 0,8849`**.
  - **Melhor Regime 1 (Default, sem `GridSearchCV`):**
    - *Eleito pela Validação:* `k_rri_svd_all_compact` + **`XGBoost`** → `Val F1 = 0,8244`, `Test F1 = 0,8060` ($\tau^* = 0{,}525$: `0,8060`), `AUC-PR = 0,8661`, `AUC-ROC = 0,9745`, `MCC = 0,7873`.
    - *Maior F1 no Teste (R1):* `k_rri_svd_all_compact` + **`LightGBM`** → **`Test F1 = 0,8070`**, `AUC-PR = 0,8576`, `AUC-ROC = 0,9744`, `Sens = 82,14%`, `Espec = 97,72%`, `VPP = 79,31%`, tempo total ponta a ponta = **`11,00 s`**.
  - **Melhor Geirnaert 2018 (R2 `GridSearchCV`):** `g4_hrv_c_rec` (`29` atrib., `r*=17`) + **`XGBoost`** → `CV F1 = 0,7903`, `Val F1 = 0,7845`, **`Test F1 = 0,7879`**, **`AUC-PR = 0,8210`** (`+1,65 p.p.` em F1 e `+4,71 p.p.` em AUC-PR vs. Rodada 3).
- **Impacto:** Os 3 ajustes elevaram o F1 de teste em **`+5,08` a `+5,28 p.p.`** sobre a Rodada 3 (`0,7758 → 0,8266 / 0,8286`) e estabilizaram a calibração probabilística do XGBoost ($\tau^* \approx 0{,}51$).

---

### [2026-12-04 — 23:59] Avaliação MLSVD Multi-Derivação (`DII + V1`, `K=2`) sob Protocolo `70/15/15` Ajustado — Rodada 5 (Novo Recorde Absoluto)
- **Configuração:** `PESQUISA_LEADS="DII,V1"` (`K=2`), ativando automaticamente a formulação tensorial **MLSVD (Eq. 2 de Geirnaert et al., 2018)** em `geirnaert_svd_mlsvd.py`, com os 3 ajustes pós-análise ativos (`cheby2_0.5_40`, janela fixa `233` am., calibração $\tau^*$ na Validação) e `0` vazamento de `patient_id` (`6.830` treino [`663` FA] / `1.458` val [`144` FA] / `1.456` teste [`140` FA]; `9.744` válidos = `97,44%`).
- **Desempenho computacional (12 threads CPU):**
  - **Fase 1:** `3,93 s` (`237,6 MB`, shape `(10000, 4096, 2)`).
  - **Fases 2 + 3 (Extração):** **`19,17 s`** (`f2 = 16,70 s`, `f3_beats = 2,47 s`, `f3_hankel = 0,0 s`; `0` NaN/Inf).
  - **Fase 5 (MLSVD + Estatística):** `320,60 s` (`290,57 s` CV + projeção MLSVD; `rank = (2, 16, 16)`, **$r^* = 16$**, base $\mathbf{B} \in \mathbb{R}^{466 \times 16}$). No Mann-Whitney e XGBoost 10-fold, `V1_asvc_res_aa_band_ratio` atingiu $|r_{\text{rb}}| = 0,8134$ e concentrou **`24,33%` do *Gain*** no Método A.
  - **Fase 6 (`fase6_classificacao.py`):** `3.900,29 s` (`65,0 min`; `171` R1 + `45` buscas R2), pico RAM `3.612,7 MB`.
- **Principais resultados (Validação vs. Teste isolado, `n = 1.456`):**
  - **Maior F1 e MCC absolutos do projeto (R1 Default, também eleito pela Validação no R1):** `k_rri_svd_all_compact` (`79` atr., Método A) + **`LightGBM`** → `CV F1 = 0,8340`, `Val F1 = 0,8385`, **`Test F1 = 0,8459`**, `AUC-PR = 0,8772`, `AUC-ROC = 0,9810`, **`Sens = 84,29%`**, **`Espec = 98,40%`**, **`VPP = 84,89%`**, **`MCC = 0,8296`**, tempo total ponta a ponta = **`19,35 s`**.
  - **Eleito pela Validação no R2 `GridSearchCV` (Recordes de AUC-PR e AUC-ROC):** `k_rri_svd_all_compact` (`79` atr.) + **`XGBoost`** (`lr=0.1, max_depth=6, n_estimators=250, subsample=0.8`) → `CV F1 = 0,8358`, **`Val F1 = 0,8462`**, **`Test F1 = 0,8417`**, $\tau^* = 0,390$ (`Val F1 cal = 0,8514`, **`Test F1 cal = 0,8440`**), **`AUC-PR = 0,8906`**, **`AUC-ROC = 0,9822`**, `MCC = 0,8250`.
  - **Morfologia pura (sem RRIs — `svd_all_compact`, `74` atr.):** **`LightGBM (R2)`** alcançou **`Test F1 = 0,8413`** (`AUC-PR = 0,8771`), salto de `+4,55 p.p.` sobre `DII` puro (`0,7958`).
  - **Desempenho da MLSVD (Geirnaert 2018, $r^* = 16$):** `g6_hrv_sim_scores` (`15` atr.) + `ExtraTrees R1` obteve `Test F1 = 0,7732` (`AUC-PR = 0,8126`); `g4_hrv_c_rec` (`28` atr.) + `LightGBM R2` ficou em `Test F1 = 0,7551` (`AUC-PR = 0,7985`), abaixo do SVD 1-canal em `DII` (`0,7879`). A projeção global em apenas 16 modos dominados pelo QRS diluiu a variância atrial fina de `V1`, ao contrário do cancelamento ventricular local (ASVC) por derivação do Método A.

---

## 3. Estrutura Atual do Projeto

```text
pesquisa/
├── exames/                             # Base de entrada (somente leitura, ~8,5 GB)
├── referencias/                        # TCCs, dissertação e artigos base em PDF
├── scripts-windows-vic/                # Scripts legados (Windows + GPU CUDA)
├── versao_cpu_linux/                   # [CÓDIGO ATIVO] Pipeline 100% CPU
│   ├── pipeline_resultados/            # Saídas reais das Fases 1, 2, 3, 5 e 6
│   ├── config_cpu.py                   # Caminhos, threads CPU, RAM e DEFAULT_LEADS=('DII',)
│   ├── leitura_dados.py                # Fase 1: 10k exames, split 70/15/15 por paciente
│   ├── preprocessamento.py             # Fase 2: Chebyshev II (0,5–40 Hz), Pan-Tompkins, 5 RRIs
│   ├── _svd_metodo_a.py                # Fase 3: janela fixa 233 am., x_r + Método A
│   ├── geirnaert_svd_mlsvd.py          # Módulo SVD/MLSVD + HRV/Toeplitz (Geirnaert 2018)
│   ├── fase5_atributos_analise.py      # Fase 5: CV posto r*, 19 configs + estatística
│   ├── fase6_classificacao.py          # Fase 6: 9 classificadores, K-Fold, GridSearchCV, τ*
│   ├── executar_pipeline.sh            # Orquestrador sequencial
│   ├── requirements.txt                # Dependências Python CPU
│   └── README.md                       # Guia operacional da versão CPU
├── logs_e_relatorios/                  # Logs, relatórios, visão geral e apresentações
├── AGENTS.md                           # Regras de governança e invariantes
└── README.md                           # Visão geral do repositório
```

---

## 4. Status Atual e Próximos Passos

- [x] Documentação teórica e arquitetural do projeto (`VISAO_GERAL_PROJETO.md`).
- [x] Adaptação das Fases 1, 2, 3, 5 e 6 para Linux 100% CPU (`versao_cpu_linux/`).
- [x] Execução real nos 10.000 exames em `DII + V1` (`80/20`) e migração para canal único `DII` (`K=1`) + Geirnaert et al. (2018).
- [x] Separação 3 vias `70/15/15` por `patient_id` + `GridSearchCV` nos 9 classificadores + 3 ajustes pós-análise (`0,5–40 Hz`, janela fixa `233` am., calibração $\tau^*$).
- [x] **Reexecução completa `70/15/15` em `DII` com os 3 ajustes ativos:** `F1 = 0,8266` eleito pela Validação com `XGBoost R2`; `F1 = 0,8286` / `AUC-PR = 0,8849` com `LightGBM R2`; extração em `10,88 s`.
- [x] **Avaliar MLSVD multi-derivação (`K=2`: `DII + V1`)** via `PESQUISA_LEADS="DII,V1"` em `geirnaert_svd_mlsvd.py` sob o mesmo protocolo `70/15/15` ajustado: novo recorde absoluto (**`F1 = 0,8459` / `MCC = 0,8296`** com `LightGBM R1` em `19,35 s`; **`AUC-PR = 0,8906` / `AUC-ROC = 0,9822` / `F1 cal. = 0,8440`** com `XGBoost R2`).
- [ ] **Fase 4 (Decomposição Tensorial Hankel-BTD — Métodos B e C):** Implementar/importar os bancos `.hdf5` de `B_rapido`, `C_fiel` e `C_rapido` e comparar diretamente com o baseline de SVD (`F1 = 0,8286` em `DII` e `0,8459` em `DII + V1`).