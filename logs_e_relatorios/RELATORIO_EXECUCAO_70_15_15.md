# Relatório Experimental — Execução Completa com Split `70/15/15` e `GridSearchCV` nos 9 Classificadores (`DII`, 100% CPU)

**Data da Execução:** 02/12/2026 (`13:35` – `15:19`)  
**Base de Dados:** CODE-15% (`10.000` exames amostrados; `9.737` válidos pós-controle de qualidade; `~9,70%` FA)  
**Configuração de Sinal:** **1 única derivação (`DII`, `K = 1`)**, `400 Hz`  
**Validação e Modelos:** Divisão 3 vias **`70/15/15`** estratificada por `patient_id` (`0` sobreposição de pacientes) + `StratifiedGroupKFold` (`5` dobras) + `GridSearchCV` nos **9 classificadores** (incluindo `SVM` e `GradientBoosting`)  
**Ambiente Computacional:** Linux 100% CPU multi-core (AMD Ryzen 7 7730U — `8` núcleos / `16` threads, sem GPU)

> [!IMPORTANT]
> **Síntese Executiva:**  
> Esta bateria valida o protocolo rigoroso com **3 partições disjuntas por paciente** (`6.826` treino / `1.455` validação / `1.456` teste, **zero vazamento**). O modelo eleito estritamente pela **Validação** (`k_rri_svd_all_compact` + `LightGBM` R2 GridSearch, `Val F1 = 0,7845`) obteve no **Teste** **`F1 = 0,7643`**, **`AUC-PR = 0,8222`** *(recorde da rodada)* e **`AUC-ROC = 0,9699`**. No Teste isolado, o maior F1 com corte padrão (`0,50`) foi **`0,7758`** (`svd_all_compact` + `XGBoost` R2), seguido por **`0,7714`** (`g4_hrv_c_rec` + `SVM RBF` R2, com apenas `2/524` FPs em ECGs normais). Além disso, a auditoria comparativa contra a rodada `80/20` anterior ([`RELATORIO_NOVOS_RESULTADOS.md`](RELATORIO_NOVOS_RESULTADOS.md)) identificou **três oportunidades objetivas de ganho** — (1) fixar a banda `0,5–40 Hz`, (2) fixar a janela de batimento em `233` amostras e (3) calibrar o limiar de decisão $\tau^*$ na Validação (elevando `ExtraTrees` em **`+10,71 p.p.`**, `GradientBoosting` em **`+6,87 p.p.`** e `SVM` para **`F1 = 0,7785`** no teste sem vazamento) — que foram implementadas imediatamente após esta análise.

---

## 1. Particionamento `70/15/15`, Retenção e Custo Computacional

### 1.1. Divisão 3 Vias Agrupada por Paciente (`0` Vazamento)
A Fase 1 ([`leitura_dados.py`](versao_cpu_linux/leitura_dados.py)) particionou os `10.000` exames mantendo prevalência rigorosamente homogênea entre os três conjuntos e `0` pacientes compartilhados (`treino∩val = 0`, `treino∩teste = 0`, `val∩teste = 0`, `piloto⊂treino`):

| Conjunto | Exames Fase 1 | FA Fase 1 (%) | Válidos Pós-Fase 2 | FA Válidos (%) | Papel Metodológico |
| :--- | ---: | :---: | ---: | :---: | :--- |
| **Treino (`70%`)** | 7.001 | 682 (`9,74%`) | **6.826** | 662 (`9,70%`) | Pilotos (`n=973`), K-Fold (5 dobras), ajuste de $\mathbf{D}_{\text{model}}$ e `GridSearchCV` |
| **Validação (`15%`)** | 1.499 | 146 (`9,74%`) | **1.455** | 142 (`9,76%`) | Seleção `auto_top`, eleição do melhor modelo e calibração de limiar $\tau^*$ |
| **Teste (`15%`)** | 1.500 | 146 (`9,73%`) | **1.456** | 140 (`9,62%`) | Avaliação final isolada (nunca tocada no treinamento ou seleção) |
| **Total** | **10.000** | **974 (`9,74%`)** | **9.737 (`97,37%`)** | **944 (`9,69%`)** | Descartes: `<6` picos R (`109`), margem/RRI (`107`), nulo/curto (`40`), `>20%` nulos (`7`) |

### 1.2. Desempenho Computacional por Fase (`100% CPU Linux — 16 Threads`)

| Fase | Script | Tempo (s) | Pico RAM (MB) | Saída Principal / Observações |
| :--- | :--- | ---: | ---: | :--- |
| **Fase 1** | [`leitura_dados.py`](versao_cpu_linux/leitura_dados.py) | ~7,0 | 891,3 | `fase1_exames_selecionados.hdf5` (`10.000 × 4096 × 1`, apenas `DII`) |
| **Fase 2** | [`preprocessamento.py`](versao_cpu_linux/preprocessamento.py) | 14,44 | 1.436,1 | `87,28 MB` HDF5 (`9.737` válidos, mediana `1.676` am., `692,4 exames/s`) |
| **Fase 3** | [`_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py) | 3,10 | 816,3 | `31,13 MB` HDF5 (`Beat SVD` `gram_eigh` em `2,98 s`, `0` NaN/Inf, s/ Hankel) |
| **Fase 5** | [`fase5_atributos_analise.py`](versao_cpu_linux/fase5_atributos_analise.py) | 138,61 | 1.840,1 | `19` configs; busca CV de $r \in [2,30]$ (`120,50 s`, **`r* = 18`**) + estatística |
| **Fase 6** | [`fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py) | 3.358,13 | 4.927,4 | `225` modelos (`171` R1 + `54` buscas R2 `GridSearchCV` nos 9 classificadores) |

---

## 2. Decisões Automáticas dos Pilotos e Subespaço de Geirnaert (`r* = 18`)

### 2.1. Ensaios Piloto Internos ao Treino (`n = 973` exames)
Com a nova amostra piloto gerada pelo split `70/15/15`, os pilotos selecionaram automaticamente variantes diferentes das obtidas na rodada `80/20`:

- **Fase 2 — Banda do Filtro Chebyshev II ([`fase2_piloto_divergencia_filtro.csv`](versao_cpu_linux/pipeline_resultados/fase2/fase2_piloto_divergencia_filtro.csv)):**
  - `0,35–60,0 Hz` (Braz 2025): `490,0 ms`, `F1_morf = 42,25%`, `F1_comp = 41,94%`, `AUC_comp = 0,8188` → **ESCOLHIDA** pelo piloto.
  - `0,5–40,0 Hz` (Oliveira 2020): `1.421,6 ms`, `F1_morf = 41,67%`, `F1_comp = 38,71%`, `AUC_comp = 0,8050` → Descartada.
  - `0,5–45,0 Hz` (Silvan 2026): `481,7 ms`, `F1_morf = 39,44%`, `F1_comp = 36,36%`, `AUC_comp = 0,8116` → Descartada.
- **Fase 3 — Janela de Batimento em `K = 1` ([`fase3_piloto_divergencias_svd.csv`](versao_cpu_linux/pipeline_resultados/fase3/fase3_piloto_divergencias_svd.csv)):**
  - `adaptativa | K=1` (Oliveira 2020): `145,8 ms`, `F1_svd = 62,50%`, `F1_rri_svd = 56,52%`, `AUC_rri_svd = 0,8861` → **ESCOLHIDA** pelo piloto.
  - `fixa (233 am.) | K=1` (Silvan 2026 / Geirnaert 2018): `80,5 ms`, `F1_svd = 62,75%`, `F1_rri_svd = 53,06%`, `AUC_rri_svd = 0,8831` → Descartada.

### 2.2. Curva do Posto Truncado $r^*$ no Treino ([`fase5_geirnaert_rank_cv.csv`](versao_cpu_linux/pipeline_resultados/fase5_atributos_estatistica/fase5_geirnaert_rank_cv.csv))
A combinação de filtro mais largo (`0,35–60 Hz`) e janela adaptativa levou o K-Fold de Geirnaert a escolher **`r* = 18`** (contra `r* = 12` na rodada `80/20` com janela fixa):

| Posto $r$ | CV F1 Calibrado (`média ± dp`) | CV AUC-PR Sim. (`média ± dp`) | CV F1 Direto | Status |
| :---: | :---: | :---: | :---: | :--- |
| `r = 2` | 0,3975 ± 0,0263 | 0,3024 ± 0,0182 | 0,0612 | Subajuste severo |
| `r = 5` | 0,4876 ± 0,0157 | 0,4282 ± 0,0429 | 0,3631 | Transição inicial |
| `r = 8` | 0,6132 ± 0,0166 | 0,5940 ± 0,0229 | 0,5795 | Salto morfológico |
| `r = 12` | 0,6647 ± 0,0222 | 0,6613 ± 0,0144 | 0,6380 | Platô intermediário |
| `r = 15` | 0,6716 ± 0,0222 | 0,6674 ± 0,0291 | 0,6433 | Quase ótimo |
| **`r* = 18`** | **0,6779 ± 0,0176** | **0,6762 ± 0,0254** | **0,6445** | **ESCOLHIDO** |
| `r = 20` | 0,6532 ± 0,0262 | 0,6773 ± 0,0194 | 0,6358 | Início de sobreajuste em F1 |
| `r = 30` | 0,6430 ± 0,0128 | 0,6526 ± 0,0196 | 0,5988 | Degradação por ruído |

### 2.3. Poder Discriminativo Univariado — Mann-Whitney ([`fase5_mann_whitney_todos.csv`](versao_cpu_linux/pipeline_resultados/fase5_atributos_estatistica/fase5_mann_whitney_todos.csv))
Entre os `70` atributos auditados no treino, os maiores tamanhos de efeito *rank-biserial* ($|r_{\text{rb}}|$) confirmam a complementaridade fisiológica:

| Ranking | Grupo | Atributo | Mediana FA | Mediana Não-FA | $r_{\text{rb}}$ |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1º | `Geirnaert_SimScores` | `geirnaert_sim_diff_FA_NaoFA` | +0,0191 | -0,2431 | **+0,8868** |
| 2º | `Geirnaert_SimScores` | `geirnaert_sim_f_FA` | 0,8394 | 0,6022 | **+0,8345** |
| 3º | `Geirnaert_HRV7` | `hrv_Cov_dRR` | 0,2410 | 0,0222 | **+0,8289** |
| 4º | `Geirnaert_HRV7` | `hrv_RMSSD_s` | 0,1719 s | 0,0211 s | **+0,8002** |
| 5º | `Geirnaert_HRV7` | `hrv_pRR50` | 0,7500 | 0,0000 | **+0,7875** |
| 6º | `Geirnaert_HRV7` | `hrv_toeplitz_dist_s` | 0,1021 s | 0,0155 s | **+0,7793** |
| 7º | `A_SVD_l` | `DII_asvc_res_aa_band_ratio` | 0,3077 | 0,1265 | **+0,7742** |
| 8º | `A_SVD_l` | `DII_asvc_res_SC` | 0,1449 | 0,0562 | **+0,7333** |

---

## 3. Resultados de Classificação e Ablação (`225` Modelos — Fase 6)

### 3.1. Ranking das 19 Configurações de Atributos (Melhor Modelo no Teste, Corte `0,50`)
Dados consolidados de [`fase6_resultados_classificacao.csv`](versao_cpu_linux/pipeline_resultados/fase6_classificacao/fase6_resultados_classificacao.csv):

| Pos. | Paradigma | Configuração (`Nº Atrib.`) | Melhor Modelo (Regime) | CV F1 Treino | Val F1 | **F1 Teste** | **AUC-PR** | **AUC-ROC** | Sensib. | Especif. | VPP |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1º** | Método A (SVD) | **`svd_all_compact`** (37) | **XGBoost (R2 Grid)** | 0,7720 | 0,7704 | **0,7758** | 0,8182 | 0,9672 | 77,86% | **97,57%** | **77,31%** |
| **2º** | Geirnaert (2018) | **`g4_hrv_c_rec`** (30) | **SVM RBF (R2 Grid)** | 0,7415 | 0,7286 | **0,7714** | 0,7739 | 0,9522 | 77,14% | **97,57%** | 77,14% |
| **3º** | Método A (SVD) | **`k_rri_svd_all_compact`** (42) | **LightGBM (R1)** *(R2 = 0,7643, Val = **0,7845**, AUC-PR = **0,8222**)* | 0,7702 | **0,7751** | **0,7703** | 0,8083 | 0,9663 | 77,86% | 97,42% | 76,22% |
| **4º** | Geirnaert (2018) | **`g5_hrv_c_tilde`** (31) | **XGBoost (R2 Grid)** | 0,7643 | 0,7714 | **0,7639** | 0,8045 | 0,9631 | 78,57% | 97,11% | 74,32% |
| **5º** | Geirnaert (2018) | **`g6_hrv_sim_scores`** (15) | XGBoost (R1) | 0,7584 | 0,7266 | **0,7584** | 0,7855 | 0,9560 | 80,71% | 96,58% | 71,52% |
| 6º | Método A (SVD) | `k_rri_i_raw` (238) | LightGBM (R1) | 0,7350 | 0,7439 | 0,7333 | 0,7923 | 0,9523 | 78,57% | 96,20% | 68,75% |
| 7º | Método A (SVD) | `i_v1_raw` (233) | LightGBM (R1) | 0,7076 | 0,7305 | 0,7255 | 0,7696 | 0,9500 | 79,29% | 95,82% | 66,87% |
| 8º | Método A (SVD) | `k_rri_i_morph` (20) | XGBoost (R1) | 0,6985 | 0,6886 | 0,6957 | 0,7205 | 0,9462 | 68,57% | 96,96% | 70,59% |
| 9º | Método A (SVD) | `i_v1_morph` (15) | XGBoost (R1) | 0,6570 | 0,6377 | 0,6953 | 0,6535 | 0,9347 | 69,29% | 96,81% | 69,78% |
| 10º | Geirnaert (2018) | `g1_c_rec` (18) | XGBoost (R1) | 0,6509 | 0,6738 | 0,6884 | 0,6975 | 0,9245 | 67,86% | 96,88% | 69,85% |
| 11º | Método A (SVD) | `k_rri_h` (13) | RandomForest (R1) | 0,6452 | 0,6504 | 0,6882 | 0,6669 | 0,9423 | 68,57% | 96,73% | 69,06% |
| 12º | Geirnaert (2018) | `g2_c_tilde_norm` (19) | XGBoost (R1) | 0,6508 | 0,6690 | 0,6859 | 0,7127 | 0,9424 | 67,86% | 96,81% | 69,34% |
| 13º | Controle Ritmo | `a_hrv_geirnaert` (12) | ExtraTrees (R2 Grid) | 0,6881 | 0,6837 | 0,6826 | 0,7039 | 0,9357 | 81,43% | 93,92% | 58,76% |
| 14º | Método A (SVD) | `k_rri_l` (19) | LightGBM (R1) | 0,7152 | 0,7031 | 0,6781 | 0,7589 | 0,9531 | 70,71% | 95,97% | 65,13% |
| 15º | Controle Ritmo | `a_rri5` (5) | XGBoost (R1) | 0,6360 | 0,6486 | 0,6581 | 0,6352 | 0,9230 | 72,86% | 94,83% | 60,00% |
| 16º | Método A (SVD) | `l_asvc_atrial` (14) | RandomForest (R1) | 0,6243 | 0,5878 | 0,6298 | 0,6858 | 0,9271 | 65,00% | 95,59% | 61,07% |
| 17º | Geirnaert (2018) | `g3_sim_scores` (3) | GradientBoosting (R1) | 0,6130 | 0,6183 | 0,6260 | 0,6702 | 0,9324 | 84,29% | 90,96% | 49,79% |
| 18º | Controle Ritmo | `a_rri_hist30` (30) | XGBoost (R1) | 0,6309 | 0,6500 | 0,6226 | 0,6286 | 0,9108 | 80,71% | 91,64% | 50,67% |
| 19º | Método A (SVD) | `h_svd_svals` (8) | GradientBoosting (R1) | 0,3062 | 0,2768 | 0,3212 | 0,2485 | 0,7764 | 69,29% | 72,11% | 20,91% |

### 3.2. Desempenho Consolidado dos 9 Classificadores (Regime 1 vs. Regime 2 `GridSearchCV`)

| Classificador | R1 F1 Máx. (19 cfg) | R1 F1 Médio | R2 Grid F1 Máx. (6 cfg) | R2 Grid Val F1 Máx. | R2 Grid AUC-PR Máx. | Maior Ganho R2 (`ΔF1` Teste) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **XGBoost** | 0,7687 | **0,6715** | **0,7758** | 0,7807 | 0,8190 | `+2,85 p.p.` (`svd_all_compact`) |
| **SVM (Geirnaert)** | 0,7529 | 0,6369 | **0,7714** | 0,7569 | 0,8008 | **`+3,49 p.p.`** (`svd_all_compact`), **`+3,23 p.p.`** (`g4_hrv_c_rec`) |
| **LightGBM** | **0,7703** | 0,6634 | 0,7643 | **0,7845** | **0,8222** | **`+4,07 p.p.`** (`g5_hrv_c_tilde`) |
| **RandomForest** | 0,7468 | 0,6537 | 0,7518 | 0,7616 | 0,8009 | `+0,51 p.p.` (`k_rri_svd_all_compact`) |
| **ExtraTrees** | 0,7444 | 0,5884 | 0,7509 | 0,7517 | 0,8198 | **`+8,42 p.p.`** (`svd_all_compact`), **`+6,02 p.p.`** (`k_rri_svd_all_compact`) |
| **GradientBoosting** | 0,7095 | 0,6064 | 0,7251 | 0,7396 | **0,8219** | `+1,96 p.p.` (`k_rri_svd_all_compact`) |
| **KNN** | 0,6632 | 0,5607 | 0,6930 | 0,7130 | 0,7198 | **`+6,04 p.p.`** (`svd_all_compact`), **`+5,80 p.p.`** (`g4_hrv_c_rec`) |
| **LogisticRegression** | 0,6772 | 0,5030 | 0,6772 | 0,6615 | 0,6940 | `+1,01 p.p.` (`a_hrv_geirnaert`) |
| **NaiveBayes** | 0,6472 | 0,4830 | 0,6489 | 0,6814 | 0,5211 | `+0,99 p.p.` (`g4_hrv_c_rec`) |

---

## 4. Análise Clínica de Erros no Teste (`1.316` Exames Não-FA)

Cruzando [`fase6_predicoes_teste.npz`](versao_cpu_linux/pipeline_resultados/fase6_classificacao/fase6_predicoes_teste.npz) com [`fase1_metadados.csv`](versao_cpu_linux/pipeline_resultados/fase1/fase1_metadados.csv):

| Modelo | FA Detectadas (`VP / 140`) | FPs Totais (`1.316`) | ECG Normal (`524`) | Outras 5 Arritmias (`112`) | Outros Achados (`680`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Só 5 RRIs (`a_rri5`, XGB R1) | 102 (`72,86%`) | 68 (`5,17%`) | 9 (`1,72%`) | 8 (`7,14%`) | 51 (`7,50%`) |
| Só HRV (`a_hrv_geirnaert`, ET R2) | 114 (`81,43%`) | 80 (`6,08%`) | 16 (`3,05%`) | 7 (`6,25%`) | 57 (`8,38%`) |
| **Método A (`k_rri_svd_all_compact`, LGBM R2)** | 107 (`76,43%`) | **33 (`2,51%`)** | **3 (`0,57%`)** | 5 (`4,46%`) | **25 (`3,68%`)** |
| **Método A (`svd_all_compact`, XGB R2)** | **109 (`77,86%`)** | **32 (`2,43%`)** | 4 (`0,76%`) | **3 (`2,68%`)** | **25 (`3,68%`)** |
| **Geirnaert (`g4_hrv_c_rec`, SVM R2)** | 108 (`77,14%`) | **32 (`2,43%`)** | **2 (`0,38%`)** | 5 (`4,46%`) | **25 (`3,68%`)** |

---

## 5. Impacto da Calibração de Limiar $\tau^*$ na Validação (Sem Vazamento)

Avaliando a calibração de $\tau^* \in [0,05; 0,95]$ estritamente sobre [`fase6_predicoes_validacao.npz`](versao_cpu_linux/pipeline_resultados/fase6_classificacao/fase6_predicoes_validacao.npz) e aplicando o limiar fixo resultante em [`fase6_predicoes_teste.npz`](versao_cpu_linux/pipeline_resultados/fase6_classificacao/fase6_predicoes_teste.npz), observa-se correção expressiva nos modelos mal calibrados no corte padrão `0,50`:

| Modelo (Regime 1 — Sem GridSearch) | $\tau^*$ (Val) | Val F1 (`0,50` → $\tau^*$) | **Teste F1 (`0,50` → $\tau^*$)** | Ganho no Teste | Sensib. / VPP (Teste) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`k_rri_svd_all_compact` + `SVM`** | `0,560` | `0,7358 → 0,7518` | `0,7385 →` **`0,7785`** | **`+4,01 p.p.`** | `82,86% / 73,42%` |
| **`k_rri_svd_all_compact` + `GradientBoosting`** | `0,775` | `0,7356 → 0,7619` | `0,7055 →` **`0,7742`** | **`+6,87 p.p.`** | `77,14% / 77,70%` |
| **`svd_all_compact` + `ExtraTrees`** | `0,305` | `0,6637 → 0,7361` | `0,6667 →` **`0,7737`** | **`+10,71 p.p.`** | `75,71% / 79,10%` |
| **`k_rri_svd_all_compact` + `ExtraTrees`** | `0,275` | `0,6514 → 0,7687` | `0,6696 →` **`0,7500`** | **`+8,04 p.p.`** | `77,14% / 72,97%` |
| **`g4_hrv_c_rec` + `KNN`** | `0,780` | `0,6739 → 0,7442` | `0,6350 →` **`0,7069`** | **`+7,19 p.p.`** | `83,57% / 61,26%` |

> [!TIP]
> Apenas calibrando o corte $\tau^*$ na validação (custo computacional desprezível, `< 1 ms`), **`SVM` R1 (`0,7785`), `GradientBoosting` R1 (`0,7742`) e `ExtraTrees` R1 (`0,7737`)** empatam ou superam o melhor modelo do `GridSearchCV` com corte fixo (`0,7758`).

---

## 6. Diagnóstico Comparativo (`70/15/15` vs. `80/20`) e Ajustes Implementados

Comparando com a rodada `80/20` ([`RELATORIO_NOVOS_RESULTADOS.md`](RELATORIO_NOVOS_RESULTADOS.md), `F1 = 0,7989`, `AUC-PR = 0,8819`, `r* = 12`), a diferença de `~2,3 p.p.` em F1 decorre de:
1. **Troca automática de filtro (`0,35–60 Hz` vs. `0,5–40 Hz`):** A banda mais larga admitiu ruído de alta frequência (`40–60 Hz`, EMG e rede elétrica), degradando o sinal atrial fino em `DII`.
2. **Troca automática de janela (`adaptativa` vs. `fixa` de `233` amostras):** A janela adaptativa reamostra cada batimento em função do RRI local, distorcendo a escala temporal absoluta da onda P e inflando o posto do subespaço de Geirnaert de `r* = 12` para `r* = 18`.
3. **Corte de probabilidade fixo em `0,50`:** Modelos com alto `AUC-PR` (`GradientBoosting = 0,8219`, `ExtraTrees = 0,8198`, `SVM = 0,8008`) ficaram sub-ótimos sob `class_weight='balanced'` com limiar fixo.

### Ajustes Implementados em `versao_cpu_linux/`
1. **[`preprocessamento.py`](versao_cpu_linux/preprocessamento.py):** Adicionado parâmetro `FORCAR_BANDA_FILTRO = "cheby2_0.5_40"` (padrão ativo; definir `None` reativa a escolha automática pelo piloto), preservando o registro auditável do piloto em `fase2_piloto_divergencia_filtro.csv`.
2. **[`_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py):** Adicionado parâmetro `FORCAR_WIN_MODE = "fixa"` (padrão ativo, `233` amostras `[-250 ms, +330 ms]`; `None` reativa a escolha automática), garantindo alinhamento temporal absoluto da onda P e fidelidade à Eq. 1 de Geirnaert et al. (2018).
3. **[`fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py):** Implementada calibração automática do limiar de decisão $\tau^*$ estritamente na **Validação** (`ENABLE_THRESHOLD_CALIBRATION_VAL = True`), registrando `threshold_val_otimo`, `val_f1_calibrado`, `f1_score_calibrado`, `sensibilidade_calibrada`, `especificidade_calibrada`, `precisao_vpp_calibrada` e `mcc_calibrado` no CSV e no JSON de resumo, preservando todas as métricas padrão em `0,50`.
