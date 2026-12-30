# AFib-Tensor-ECG
 
### Detecção de Fibrilação Atrial a partir de ECG usando SVD e Decomposição Tensorial (Hankel-BTD) com Batimentos Representativos
 
![Python](https://img.shields.io/badge/Python-3.12-blue)
![Plataforma](https://img.shields.io/badge/Plataforma-Windows%20CUDA%20%2B%20Linux%20CPU-lightgrey)
![Base de dados](https://img.shields.io/badge/Dataset-CODE--15%25-green)
![Status](https://img.shields.io/badge/Status-comparação%20concluída-brightgreen)
 
---
 
## Sobre o projeto
 
A **Fibrilação Atrial (FA)** é a arritmia cardíaca sustentada mais comum na prática clínica e uma das principais causas de AVC. Este projeto investiga a **detecção automática de FA** em exames curtos de ECG (≈ 7 a 10 s) combinando **Aprendizado de Máquina clássico** com **Álgebra Linear e Multilinear** (decomposições matriciais e tensoriais).
 
O repositório implementa um **pipeline experimental completo** de engenharia de atributos, estudo de ablação e *benchmarking* sobre a base clínica brasileira **CODE-15%**, usando 10.000 exames selecionados (prevalência realista de FA de ≈ 9,7%, razão ≈ 9,3:1). O objetivo é responder a três perguntas:
 
1. Os metadados de convergência de uma decomposição tensorial (BTD) conseguem detectar FA em uma base hospitalar real, ruidosa e desbalanceada?
2. Comprimir vários batimentos em um único **batimento representativo** via SVD antes da BTD mantém (ou melhora) o desempenho reduzindo o custo computacional?
3. **Estudo de ablação:** é realmente necessário usar a BTD iterativa, ou os atributos extraídos apenas por SVD já entregam o mesmo poder preditivo por uma fração do custo?
 
### Linhagem científica
 
O trabalho dá continuidade a pesquisas do grupo da **Universidade Federal do Ceará (UFC, Campus Sobral)**: Oliveira (2020), Geirnaert et al. (2018), Cardoso (2024), Braz (2025) e Silvan (2026). Este projeto unifica e compara os três paradigmas no mesmo protocolo de classificação no Windows.
 
---
 
## Comparação concluída

Em 29/12/2026, a execução no Windows comparou os três métodos nas derivações **DII e V1**. Dos 10.000 exames selecionados, 9.744 entraram na classificação. A divisão por paciente seguiu o protocolo 70/15/15, com 6.830 exames de treino, 1.458 de validação e 1.456 de teste.

Para cada método ou variante, a seleção usou o maior F1 de validação e, em caso de empate, o F1 médio das cinco dobras de treino. A tabela mostra o F1 antes da calibração do limiar.

| Método | Classificador | F1 validação | F1 teste | AUC-PR teste |
|---|---|---:|---:|---:|
| A · SVD local + RRI | LightGBM | 83,52% | **84,64%** | 0,8848 |
| Geirnaert (2018) · MLSVD + HRV | ExtraTrees | 80,99% | 76,38% | 0,8336 |
| B · Hankel-BTD rápido + RRI | RandomForest | 68,94% | 63,31% | 0,6271 |
| C · SVD + Hankel-BTD fiel + RRI | LightGBM | 70,78% | 61,18% | 0,6149 |
| C · SVD + Hankel-BTD rápido + RRI | RandomForest | 67,46% | 61,54% | 0,6086 |

O **SVD local combinado aos intervalos R-R** obteve o maior F1 de validação e de teste nesta rodada. Entre as variantes BTD, o C fiel liderou na validação e o B rápido teve o maior F1 observado no teste. A comparação é descritiva e inclui diferenças de classificador. Consulte os [detalhes da execução no Windows](scripts-windows-vic/README.md#resultados-da-comparação).

## A ideia central
 
Na FA ocorrem duas alterações simultâneas no ECG:
 
- **Ritmo:** os intervalos R-R (RRIs) tornam-se "irregularmente irregulares".
- **Morfologia:** a onda P desaparece e surgem ondas fibrilatórias (ondas *f*, 3–9 Hz).
 
Usar apenas RRIs gera falsos positivos, pois outras arritmias também tornam o ritmo irregular. Por isso o projeto combina **ritmo + morfologia**.
 
Na abordagem Hankel-BTD, o sinal é mapeado em um tensor de Hankel e decomposto por um otimizador não linear iterativo. Os **atributos de ML são as próprias métricas de convergência** do otimizador (`iter`, `fval`, `relfval`, `relstep`, `delta`, `rho`, `relerr` e as trajetórias de `fval`/`delta` nas primeiras 150 iterações), já que a decomposição tende a ser bem-posta em FA e mal-posta em não-FA.
 
## Métodos comparados
 
| Método | Nome | O que faz antes do classificador |
| :--- | :--- | :--- |
| **A** | **SVD Puro local** (baseline matricial) | Extrai atributos por exame via SVD dos 6 batimentos alinhados (`eigh` na matriz de Gram `6×6`), batimento representativo $\mathbf{x}_r$ (`233` amostras), espectro singular (`h`), morfologia de $\mathbf{x}_r$ (`i_morph`/`i_raw`) e cancelamento ventricular ASVC + índices atriais (`l`). *(`j_hankel_svd` desativado por padrão.)* |
| **Geirnaert (2018)** | **Subespaço Populacional SVD / MLSVD + HRV** | Implementado em [`versao_cpu_linux/geirnaert_svd_mlsvd.py`](versao_cpu_linux/geirnaert_svd_mlsvd.py): constrói no treino a matriz $\mathbf{D}_{\text{model}}$ (Eq. 1 para `K=1`) ou tensor MLSVD $\mathcal{D}_{\text{model}}$ (Eq. 2 para `K>1`), seleciona o posto truncado $r^{\ast} \in [2, 30]$ por CV, projeta exames inéditos em $\mathbf{c}_{\text{rec}}$ / $\tilde{\mathbf{c}}_{\text{rec}}$, calcula *scores* de similaridade nos $W=15$ vizinhos por classe (mascarando `patient_id`) e combina com HRV + Distância de Toeplitz. |
| **B** | **Hankel-BTD direto** | Ajuste por FFT nos cinco RRIs. O piloto do treino compara os postos (5, 17) e (2, 70). |
| **C** | **SVD + Hankel-BTD** | Ajuste sobre `x_rep_233` (117 × 117 × K) nos modos fiel e rápido com posto (2, 20). |
 
---
 
## Pipeline

O diagrama mostra a execução completa no Windows. No Linux, a Fase 3 segue diretamente para a Fase 5, com 19 configurações e `ENABLE_BTD = False` por padrão.
 
```mermaid
flowchart TD
    DB["CODE-15% (exams.csv + HDF5)"] --> F1["Fase 1: leitura_dados.py<br/>Seleção de 10.000 exames, split 70/15/15 por paciente + piloto"]
    F1 --> F2["Fase 2: preprocessamento.py<br/>Filtro Chebyshev II (0,5–40 Hz), Pan-Tompkins, janela de 5 RRIs"]
    F2 --> F3["Fase 3: _svd_metodo_a.py<br/>Atributos do Método A (SVD Gram 6x6) + batimento representativo x_r"]
    F2 --> F4B["Fase 4 (Windows): Hankel-BTD direto"]
    F3 --> F4C["Fase 4 (Windows): SVD-Hankel-BTD"]
    F3 --> F5["Fase 5: posto por CV, 19 a 40 configurações e estatística"]
    F4B --> F5
    F4C --> F5
    F5 --> F6["Fase 6: fase6_classificacao.py<br/>9 classificadores, K-Fold + GridSearchCV, calibração τ* na Validação e Teste"]
```
 
| Fase | Script | Descrição |
| :--- | :--- | :--- |
| 1 | `leitura_dados.py` | Auditoria da base, amostragem de 10.000 exames em derivação configurável (`DII` no Linux e `DII + V1` no Windows por padrão), split 3 vias `70/15/15` (treino/validação/teste) por `patient_id` (`StratifiedGroupKFold`) e subconjunto piloto interno ao treino. |
| 2 | `preprocessamento.py` | Remoção de *zero-padding*, filtro Chebyshev II de fase zero (padrão fixo em `0,5–40,0 Hz` com auditoria do piloto), detector Pan-Tompkins e seleção da janela de 5 RRIs (6 picos R). |
| 3 | `_svd_metodo_a.py` | Benchmarks de SVD (`eigh` Gram `6×6` com speedup de ≈ 13,5×), ensaio piloto e extração dos atributos do Método A (`h`, `i_morph`, `i_raw`, `l` / ASVC) com janela fixa padrão de `233` amostras (`[-250 ms, +330 ms]`). |
| 4 | [fase4_hankel_btd.py](scripts-windows-vic/fase4_hankel_btd.py) + [hankel_btd_torch.py](scripts-windows-vic/hankel_btd_torch.py) | Piloto, benchmark e bancos B rápido, C fiel e C rápido em CPU ou CUDA. |
| 5 | `fase5_atributos_analise.py` + `geirnaert_svd_mlsvd.py` | Seleção do posto por CV no treino, 19 configurações de base mais 7 por banco BTD no Windows e análises de Mann-Whitney, Pearson e importância XGBoost em 10 dobras. |
| 6 | `fase6_classificacao.py` | Classificação supervisionada com **9 modelos**, validação cruzada por paciente (Regime 1), `GridSearchCV` (Regime 2), reajuste de $\mathbf{D}_{\text{model}}$ dentro de cada dobra (`GeirnaertFoldFeatureExtractor`), calibração do limiar $\tau^{\ast}$ na Validação e avaliação final no Teste isolado. |
 
### Classificadores avaliados
 
`SVM` (linear e RBF), `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `KNN`, `LogisticRegression` e `NaiveBayes`.
 
**Métricas:** matriz de confusão, F1, AUC-PR, AUC-ROC, MCC, Kappa, sensibilidade, especificidade, VPP, VPN, acurácia (balanceada), métricas calibradas em $\tau^{\ast}$ e custo computacional ponta a ponta.
 
---
 
## Protocolo e diferenças entre ambientes
 
- O treino, a validação e o teste têm pacientes distintos. O piloto é um subconjunto do treino. Na Fase 6, o subespaço de Geirnaert é reajustado em cada dobra e a similaridade exclui exames do mesmo paciente.
- Os dois ambientes usam divisão 70/15/15 por paciente e `StratifiedGroupKFold` com cinco dobras no treino. O Regime 1 avalia nove classificadores por configuração. O Regime 2 usa `GridSearchCV`. O limiar de decisão é calibrado na validação.
- **Windows.** Na comparação publicada acima, a seleção usa F1 de validação e desempata pelo F1 médio da validação cruzada. O XGBoost recalcula o peso da classe positiva em cada ajuste.
- **Linux.** Para escolher configurações do Regime 2, o código original ordena por F1 de validação, AUC-PR de validação e F1 médio das dobras. Na busca do XGBoost, o peso da classe positiva é calculado com todo o treino antes da divisão em dobras.
- **Limitação dos relatórios Linux.** Alguns quadros ordenam modelos pelo teste e o resumo usa o F1 de teste como último desempate. Na Fase 5, algumas análises de Mann-Whitney e Pearson incluem todas as partições. Use esses resultados apenas para descrição e mantenha o teste fora da seleção de modelos e atributos.
- A versão Windows usa CUDA na auditoria, processamento dos sinais, SVD local, BTD, estatísticas, XGBoost e KNN. A MLSVD populacional e os demais classificadores continuam em CPU.
 
---
 
## Resultados experimentais e como foram implementados
 
As cinco rodadas em CPU abaixo documentam a evolução do projeto antes da [comparação com Hankel-BTD no Windows](#comparação-concluída). Os relatórios históricos estão em [logs_e_relatorios/](logs_e_relatorios/).
 
### 1. Evolução das implementações
 
1. **Rodada 1 — Baseline `2 Derivações (DII + V1)` com SVD de Hankel (`80/20`, 8 classificadores):**
   - Implementou a migração completa dos scripts GPU Windows para Linux 100% CPU (`versao_cpu_linux/`), validando Fases `1 → 2 → 3 → 5 → 6` com `14` configurações (`112` modelos) e provando o ganho de combinar ritmo + morfologia SVD/ASVC.
2. **Rodada 2 — Canal Único `DII (K=1)` + Geirnaert et al. (2018) + `SVM` + `GridSearchCV` (`80/20`, 9 classificadores):**
   - **Canal único (`DII`):** reconfigurado em [`config_cpu.py`](versao_cpu_linux/config_cpu.py), [`leitura_dados.py`](versao_cpu_linux/leitura_dados.py) e [`preprocessamento.py`](versao_cpu_linux/preprocessamento.py) para viabilizar dispositivos vestíveis (*wearables*) sem eletrodo precordial `V1`, reduzindo em **`12,0×`** o armazenamento em disco (`2.779 MB → 232 MB`).
   - **Remoção do SVD de Hankel (`ENABLE_HANKEL_SVD = False`):** eliminou o gargalo que consumia 92% da Fase 3, acelerando a extração (Fases 2 + 3) em **`18,6×`** (`281,04 s → 15,14 s`).
   - **Módulo Geirnaert et al. (2018) ([`geirnaert_svd_mlsvd.py`](versao_cpu_linux/geirnaert_svd_mlsvd.py)):** implementou Eq. 1 (SVD matricial para `K=1`), Eq. 2 (MLSVD para `K>1`), projeção $\mathbf{c}_{\text{rec}}$, versão normalizada $\tilde{\mathbf{c}}_{\text{rec}}$, *scores* de similaridade nos $W=15$ vizinhos por classe, HRV da Tabela I + Distância de Toeplitz e `GeirnaertFoldFeatureExtractor` dentro do `Pipeline` de CV (zero vazamento).
   - **Expansão da Fase 6:** inclusão do `SVM` (`linear`/`rbf`) e `GridSearchCV` (`19` configs × `9` classificadores = `171` R1 + `48` buscas R2).
   - *Relatório completo:* [`logs_e_relatorios/RELATORIO_NOVOS_RESULTADOS.md`](logs_e_relatorios/RELATORIO_NOVOS_RESULTADOS.md) (também em `.tex`, `.pdf` e `.pptx`).
3. **Rodada 3 — Protocolo 3 Vias `70/15/15` + `GridSearchCV` nos 9 Classificadores (`DII`, `K=1`) e Ajustes Pós-Análise:**
   - **Split 3 vias por `patient_id`:** implementado `_melhor_split_3vias_group_stratified` em [`leitura_dados.py`](versao_cpu_linux/leitura_dados.py) (`6.826` treino / `1.455` validação / `1.456` teste válidos pós-Fase 2, `0` sobreposição de pacientes), com seleção de modelos estritamente pela validação (`auto_top`) e `GridSearchCV` em todos os 9 classificadores (`225` modelos: `171` R1 + `54` R2).
   - **Ajustes implementados após o diagnóstico da rodada `70/15/15`:**
     - `FORCAR_BANDA_FILTRO = "cheby2_0.5_40"` em [`preprocessamento.py`](versao_cpu_linux/preprocessamento.py);
     - `FORCAR_WIN_MODE = "fixa"` (`233` amostras) em [`_svd_metodo_a.py`](versao_cpu_linux/_svd_metodo_a.py);
     - `ENABLE_THRESHOLD_CALIBRATION_VAL = True` em [`fase6_classificacao.py`](versao_cpu_linux/fase6_classificacao.py).
   - *Relatório completo:* [`logs_e_relatorios/RELATORIO_EXECUCAO_70_15_15.md`](logs_e_relatorios/RELATORIO_EXECUCAO_70_15_15.md).
4. **Rodada 4 — Reexecução `70/15/15` Ajustada em `DII (K=1)` (`6.825` treino / `1.455` val / `1.456` teste, `0` vazamento):**
   - Com os 3 ajustes ativos, o F1 de teste saltou **`+5,08` a `+5,28 p.p.`** sobre a Rodada 3: `k_rri_svd_all_compact` (`42` atr.) atingiu **`F1 = 0,8266`** (`XGBoost R2`, eleito pela Validação, $\tau^{\ast}=0{,}510$: `0,8253`, `MCC = 0,8093`) e **`F1 = 0,8286` / `AUC-PR = 0,8849`** (`LightGBM R2`) em apenas **`10,88 s`** de extração.
5. **Rodada 5 — Avaliação MLSVD Multi-Derivação `DII + V1 (K=2)` sob `70/15/15` Ajustado (`6.830` treino / `1.458` val / `1.456` teste, `0` vazamento):**
   - Acionou automaticamente a formulação tensorial **MLSVD (Eq. 2)** em `geirnaert_svd_mlsvd.py` (`rank = (2, 16, 16)`, $r^{\ast}=16$).
   - Na rodada 5, `k_rri_svd_all_compact` (`79` atr., Método A) alcançou **`F1 = 0,8459` / `MCC = 0,8296`** (`LightGBM R1`, `Sens = 84,29%`, `Espec = 98,40%`, `19,35 s`) e **`AUC-PR = 0,8906` / `AUC-ROC = 0,9822` / `F1 cal. = 0,8440`** (`XGBoost R2`, eleito pela Validação, $\tau^{\ast}=0{,}390$). A morfologia pura sem RRIs (`svd_all_compact`, `74` atr.) saltou para **`F1 = 0,8413`** (`+4,55 p.p.` vs. `DII`). Já a MLSVD de Geirnaert ficou em `F1 = 0,7732` (`g6`, `ExtraTrees R1`) e `0,7551` (`g4`, `LightGBM R2`).
 
### 2. Comparativo consolidado das cinco rodadas (Conjunto de Teste isolado)
 
| Rodada / Protocolo | Derivações | Melhor Config (`Nº Atrib.`) | Melhor Modelo | F1 Teste | AUC-PR | AUC-ROC | Sensib. | Especif. | FPs em ECG Normal | Tempo Fases 2+3 |
| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **1. `80/20`** *(c/ Hankel)* | `DII + V1` (`K=2`) | `k_rri_svd_all_compact` (135) | XGBoost (R1) | 0,8148 | 0,8583 | 0,9763 | 76,88% | **98,75%** | 1 / 698 (`0,14%`) | 281,04 s |
| **2. `80/20`** *(s/ Hankel)* | `DII` (`K=1`) | `g4_hrv_c_rec` (24, Geirnaert) | XGBoost (R2) | 0,7989 | 0,8668 *(0,8819 LGBM)* | 0,9797 *(0,9807 LGBM)* | 81,62% | 97,61% | 2 / 698 (`0,29%`) | 15,14 s |
| **2. `80/20`** *(s/ Hankel)* | `DII` (`K=1`) | `k_rri_svd_all_compact` (42, Mét. A) | LightGBM (R2) | 0,7966 | 0,8568 | 0,9794 | 76,22% | 98,41% | **0 / 698 (`0,00%`)** | 15,14 s |
| **3. `70/15/15`** *(corte `0,50`)* | `DII` (`K=1`) | `svd_all_compact` (37, Mét. A) | XGBoost (R2) | 0,7758 | 0,8182 | 0,9672 | 77,86% | 97,57% | 4 / 524 (`0,76%`) | 17,54 s |
| **3. `70/15/15`** *(eleito Val)* | `DII` (`K=1`) | `k_rri_svd_all_compact` (42, Mét. A) | LightGBM (R2) | 0,7643 *(Val 0,7845)* | 0,8222 | 0,9699 | 76,43% | 97,49% | 3 / 524 (`0,57%`) | 17,54 s |
| **3. `70/15/15`** *(corte `0,50`)* | `DII` (`K=1`) | `g4_hrv_c_rec` (30, Geirnaert) | SVM RBF (R2) | 0,7714 | 0,7739 | 0,9522 | 77,14% | 97,57% | 2 / 524 (`0,38%`) | 17,54 s |
| **3. `70/15/15`** *(c/ $\tau^{\ast}$ Val)* | `DII` (`K=1`) | `k_rri_svd_all_compact` (42, Mét. A) | SVM (R1, $\tau^{\ast}=0{,}560$) | 0,7785 *(+4,01 p.p.)* | — | — | 82,86% | 96,81% | — | 17,54 s |
| **4. `70/15/15`** *(ajustada, Val)* | **`DII` (`K=1`)** | `k_rri_svd_all_compact` (42, Mét. A) | **XGBoost (R2)** | **0,8266** *($\tau^{\ast}$: 0,8253)* | 0,8661 | 0,9760 | — | — | — | **10,88 s** |
| **4. `70/15/15`** *(ajustada, pico)* | **`DII` (`K=1`)** | `k_rri_svd_all_compact` (42, Mét. A) | **LightGBM (R2)** | **0,8286** | 0,8849 | — | — | — | — | **10,88 s** |
| **5. `70/15/15`** *(MLSVD, pico)* | **`DII + V1` (`K=2`)** | **`k_rri_svd_all_compact`** (79, Mét. A) | **LightGBM (R1)** | **0,8459** *(MCC 0,8296)* | 0,8772 | 0,9810 | **84,29%** | 98,40% | — | **19,17 s** |
| **5. `70/15/15`** *(MLSVD, Val)* | **`DII + V1` (`K=2`)** | **`k_rri_svd_all_compact`** (79, Mét. A) | **XGBoost (R2)** | **0,8417** *($\tau^{\ast}$: **0,8440**)* | **0,8906** | **0,9822** | — | — | — | **19,17 s** |
| **5. `70/15/15`** *(MLSVD, Geirn.)* | `DII + V1` (`K=2`) | `g6_hrv_sim_scores` (15, $r^{\ast}=16$) | ExtraTrees (R1) | 0,7732 | 0,8126 | 0,9579 | 74,29% | 98,10% | — | 19,17 s *(+290,6 s F5)* |
 
### 3. Principais achados clínicos, estatísticos e de ablação
 
- **Canal único (`DII`) competitivo com 2 derivações (`DII + V1`):** sob o mesmo protocolo `70/15/15` ajustado, operar apenas em `DII` (`k_rri_svd_all_compact`, `42` atr.) atingiu **`F1 = 0,8286`** e **`AUC-PR = 0,8849`** em **`10,88 s`**, ficando a apenas **`-1,73 p.p.`** do F1 da rodada 5 em `DII + V1` (`F1 = 0,8459`, `AUC-PR = 0,8906`, `19,17 s`).
- **Vitória do SVD Local (Método A) sobre a MLSVD (Geirnaert 2018) em `K=2`:** em `DII + V1`, o cancelamento ventricular local (ASVC) por derivação fez `V1_asvc_res_aa_band_ratio` concentrar **`24,33%` do *Gain*** no XGBoost (`|r_rb| = 0,8134`), elevando a morfologia pura sem RRIs (`svd_all_compact`) para **`F1 = 0,8413`** (`+4,55 p.p.` vs. `DII`). Já a MLSVD global (`rank=(2,16,16)`) ficou em `F1 = 0,7551–0,7732`.
- **Eliminação drástica de falsos positivos (Ritmo + Morfologia vs. Só Ritmo):**
  - Na rodada `80/20` (`DII`), `a_rri5` isolado gerou `78` FPs em `1.758` negativos (`F1 = 0,6717`). Adicionar morfologia SVD (`k_rri_svd_all_compact`, LightGBM R2) derrubou os FPs para **`28` (`-64,1%`)**, com **`0/698` FPs em ECGs normais (`100%` de especificidade)** e redução de **`80%`** na confusão com outras 5 arritmias/bloqueios (`15 → 3`).
  - Na rodada `70/15/15`, `g4_hrv_c_rec` + `SVM RBF` e `svd_all_compact` + `XGBoost` reduziram os FPs totais de `68–80` (só ritmo/HRV) para **`32`** (`-53%` a `-60%`), com apenas `2/524` FPs em ECGs normais (`99,62%`) no SVM.
- **Análise exploratória de Mann-Whitney nas rodadas em CPU:** os atributos de maior tamanho de efeito *rank-biserial* ($\lvert r_{\text{rb}} \rvert$) são compatíveis com os dois mecanismos da FA — irregularidade de ritmo (`hrv_Cov_dRR` $+0{,}834$, `hrv_RMSSD_s` $+0{,}804$, `hrv_toeplitz_dist_s` $+0{,}782$) e atividade atrial/supressão da onda P (`V1_asvc_res_aa_band_ratio` $+0{,}813$, `geirnaert_sim_diff_FA_NaoFA` $+0{,}804$ a $+0{,}887$, `DII_asvc_res_aa_band_ratio` $+0{,}778$, queda de `52%–57%` na energia pré-QRS da onda P em `DII`).
- **Impacto da calibração de limiar $\tau^{\ast}$ na Validação (`70/15/15`, sem vazamento):** apenas ajustando $\tau^{\ast}$ sobre `fase6_predicoes_validacao.npz`, modelos R1 ganharam até **`+10,71 p.p.`** na Rodada 3 (`ExtraTrees`: `0,6667 → 0,7737`), e na Rodada 5 (`DII + V1`) elevou o `XGBoost R2` eleito pela Validação de `0,8417` para **`0,8440`** ($\tau^{\ast}=0{,}390$).
 
---
 
## Estrutura do repositório
 
```text
.
├── exames/                       # Base de entrada (não versionada; ver "Base de dados")
│   ├── CODE-15_dataset.md        # Documentação do dataset
│   ├── exams.csv
│   └── exams_part*.hdf5
├── referencias/                  # Artigos, TCCs e dissertação de base (PDF, não versionados)
├── scripts-windows-vic/          # Pipeline Windows em CUDA e CPU
│   ├── config_gpu.py             # Dispositivo, threads, caminhos e partições
│   ├── leitura_dados.py          # Fase 1
│   ├── preprocessamento.py       # Fase 2
│   ├── _svd_metodo_a.py          # Fase 3
│   ├── fase4_hankel_btd.py       # Piloto, benchmark e bancos BTD
│   ├── hankel_btd_torch.py       # Motor NLS Dogleg em CUDA ou CPU
│   ├── geirnaert_svd_mlsvd.py    # SVD/MLSVD e HRV
│   ├── fase5_atributos_analise.py
│   ├── fase6_classificacao.py
│   ├── pipeline_resultados/      # Saídas exclusivas do Windows por padrão
│   └── README.md                 # Execução completa no PowerShell
├── versao_cpu_linux/             # Fases 1, 2, 3, 5 e 6 em CPU
│   ├── pipeline_resultados/      # Saídas por fase (não versionadas)
│   ├── config_cpu.py             # Caminhos, threads e monitoramento de RAM
│   ├── leitura_dados.py          # Fase 1
│   ├── preprocessamento.py       # Fase 2
│   ├── _svd_metodo_a.py          # Fase 3
│   ├── geirnaert_svd_mlsvd.py    # SVD/MLSVD e HRV
│   ├── fase5_atributos_analise.py
│   ├── fase6_classificacao.py
│   ├── executar_pipeline.sh      # Executa as Fases 1, 2, 3, 5 e 6 em CPU
│   ├── requirements.txt
│   └── README.md                 # Guia rápido da versão CPU
├── logs_e_relatorios/            # Logs, relatórios, visão geral e apresentações
│   ├── LOG_PROJETO.md            # Registro de atividades e resultados
│   ├── VISAO_GERAL_PROJETO.md    # Fundamentação teórica e metodológica
│   ├── RELATORIO_EXECUCAO_70_15_15.md
│   ├── RELATORIO_NOVOS_RESULTADOS.md
│   ├── Relatorio_Novos_Resultados_DII_SVD_Geirnaert.pdf
│   ├── Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex
│   └── Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx
└── requirements.txt              # Dependências do Windows (instale também psutil)
```
 
> A pasta `exames/` e os resultados em `pipeline_resultados/` não são versionados (ver `.gitignore`).
 
## Como executar

Os dois ambientes usam o protocolo 70/15/15 por paciente e o mesmo conjunto de nove classificadores. Cada ambiente usa seu próprio diretório de saída por padrão.

| Ambiente | Scripts | Derivações padrão | Execução |
|---|---|---|---|
| [Windows](scripts-windows-vic/README.md) | `scripts-windows-vic/`, Fases 1 a 6 | DII e V1 | CPU e CUDA, conforme `PESQUISA_DEVICE` |
| [Linux](versao_cpu_linux/README.md) | `versao_cpu_linux/`, Fases 1–3 e 5–6 | DII | CPU, BTD desativada por padrão |

Para executar tudo no Windows ou retomar na Fase 4, siga o [guia do PowerShell](scripts-windows-vic/README.md). No Windows, `config_gpu.py` lê os exames de `exames/` e grava as saídas em `scripts-windows-vic/pipeline_resultados/`. Se `PESQUISA_OUTPUT_DIR` estiver definida, ela prevalece nos dois ambientes. Use uma pasta por rodada.

Para executar no Linux em CPU com Python 3.12, a partir da raiz do repositório, use os comandos abaixo.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r versao_cpu_linux/requirements.txt psutil
export PYTHONUTF8=1

# Pipeline Linux completo com DII por padrão
./versao_cpu_linux/executar_pipeline.sh
```

Para escolher outras derivações, use uma das alternativas abaixo. Defina `PESQUISA_OUTPUT_DIR` com um caminho absoluto diferente para cada rodada que quiser preservar.

```bash
PESQUISA_LEADS="V1" ./versao_cpu_linux/executar_pipeline.sh
PESQUISA_LEADS="DII,V1" ./versao_cpu_linux/executar_pipeline.sh
```

Para executar fase por fase, use os comandos abaixo na raiz do repositório com a `.venv` ativa.

```bash
python versao_cpu_linux/leitura_dados.py
python versao_cpu_linux/preprocessamento.py
python versao_cpu_linux/_svd_metodo_a.py
python versao_cpu_linux/fase5_atributos_analise.py
python versao_cpu_linux/fase6_classificacao.py
```

A [versão Linux](versao_cpu_linux/README.md) gera 19 configurações por padrão. A comparação com 40 configurações e os três bancos BTD foi realizada integralmente no Windows.


## Base de dados
 
> **A base não está incluída no repositório** (≈ 8,5 GB para as partes usadas). Baixe o CODE-15% (Zenodo) e coloque `exams.csv` e os arquivos `exams_part*.hdf5` na pasta `exames/`. O pipeline descobre automaticamente os `.hdf5` presentes, ignorando partes ausentes. Detalhes do formato em [`exames/CODE-15_dataset.md`](exames/CODE-15_dataset.md).
 
Utiliza o **CODE-15%** (345.779 exames de 233.770 pacientes, ECGs de 12 derivações a 400 Hz, coletados pela Telehealth Network of Minas Gerais entre 2010 e 2016):
 
> Ribeiro, A. H. et al. "Automatic Diagnosis of the 12-Lead ECG Using a Deep Neural Network." *Nature Communications* 11, 1760 (2020). https://doi.org/10.1038/s41467-020-15432-4
 
## Roadmap
 
- [x] Pipeline Fases 1, 2, 3, 5 e 6 em Linux 100% CPU
- [x] Execução real em 10.000 exames com `DII + V1` (`80/20`)
- [x] Migração para canal único (`DII`), desativação de Hankel SVD e módulo fiel de Geirnaert et al. (2018) (`geirnaert_svd_mlsvd.py`)
- [x] `StratifiedGroupKFold` + `GridSearchCV` nos 9 classificadores (com `SVM`) + split 3 vias `70/15/15` por paciente
- [x] Fixação padrão de filtro (`0,5–40 Hz`), janela (`233` am.) e calibração de limiar $\tau^{\ast}$ na Validação
- [x] Reexecutar o pipeline `70/15/15` completo em `DII` com os 3 ajustes pós-análise ativos (`F1 = 0,8266` XGBoost Val / `0,8286` LightGBM Teste)
- [x] Avaliar MLSVD multi-derivação (`K=2`: `DII + V1`) via `geirnaert_svd_mlsvd.py` (`F1 = 0,8459` LightGBM R1 / `AUC-PR = 0,8906` XGBoost R2)
- [x] Implementar a Fase 4 com os Métodos B e C e integrar as seis fases no Windows.
- [x] Executar e comparar Hankel-BTD, SVD local e Geirnaert (2018) no mesmo protocolo. [Resultados em DII + V1](#comparação-concluída).
 
## Referências principais
 
- Geirnaert et al. (2018). *Tensor-based ECG Signal Processing.*
- Oliveira (2020). Tese, UFC.
- Cardoso (2024). Dissertação, UFC.
- Braz (2025). TCC, UFC.
- Silvan (2026). TCC, UFC.
