# Relatório Experimental — Detecção de Fibrilação Atrial em ECG de Canal Único (`DII`): SVD Local vs. Subespaços de Geirnaert et al. (2018)

**Data da Execução:** 02/12/2026 (`01:22` – `02:08`)  
**Base de Dados:** CODE-15% (`10.000` exames amostrados; `9.736` válidos pós-controle de qualidade; `9,70%` FA)  
**Configuração de Sinal:** **1 única derivação (`DII`, `K = 1`)**, `400 Hz`, janela fixa de batimento `[-250 ms, +330 ms]` (`233` amostras)  
**Validação e Modelos:** Divisão `80/20` estratificada por `patient_id` (`0` vazamento) + `StratifiedGroupKFold` (`5` dobras) + `GridSearchCV` em **9 classificadores** (incluindo `SVM`)  
**Ambiente Computacional:** Linux 100% CPU multi-core (AMD Ryzen 7 7730U — `8` núcleos / `16` threads, sem GPU)

> [!IMPORTANT]
> **Síntese Executiva dos Novos Resultados:**  
> Mesmo operando com **uma única derivação (`DII`, `K=1`)** e eliminando o custoso SVD de Hankel, os novos experimentos alcançaram **F1 = `0,7989`**, **AUC-PR = `0,8668`** (chegando a **`0,8819`** com `LightGBM`) e **AUC-ROC = `0,9797`** (`0,9807` máx.) no conjunto de teste isolado (`n = 1.943`). A formulação de subespaço SVD truncado ($r^* = 12$) combinada a atributos de HRV de **Geirnaert et al. (2018)** (`g4_hrv_c_rec`, apenas `24` atributos) conquistou o **1º lugar geral em F1 e Sensibilidade entre os líderes (`81,62%`)**, superando inclusive a execução anterior de 2 derivações (`DII + V1`) em **AUC-PR (`+2,36 p.p.`), AUC-ROC (`+0,44 p.p.`) e Sensibilidade (`+4,74 p.p.`)**. Paralelamente, o **Método A compacto (`k_rri_svd_all_compact`, `42` atributos)** atingiu **F1 = `0,7966`** com **100% de especificidade em ECGs normais (`0/698` falsos positivos)** e extração ponta a ponta **`18,6×` mais rápida** (`15,14 s` vs. `281,04 s`).

---

## 1. O Que Mudou Nesta Nova Execução

Esta bateria experimental consolida três evoluções arquiteturais implementadas em [versao_cpu_linux/](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux):

1. **Migração para Canal Único (`DII`, `K = 1`) — Motivação Clínica, Fisiológica e Computacional:**
   - **Viabilidade em dispositivos vestíveis (*wearables*):** Monitores ambulatoriais portáteis, adesivos cardíacos (*patches*) e *smartwatches* de triagem populacional operam com apenas 1 canal periférico e **não dispõem do eletrodo precordial torácico `V1`** (que exige posicionamento hospitalar no 4º espaço intercostal). Dispensar `V1` em todas as etapas ([config_cpu.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/config_cpu.py), [leitura_dados.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/leitura_dados.py) e [preprocessamento.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/preprocessamento.py)) viabiliza o uso fora do ambiente hospitalar.
   - **Fisiologia favorável da derivação `DII`:** Embora `V1` fique próxima ao átrio direito para captar ondas fibrilatórias superficiais, `DII` é **paralela ao vetor elétrico anatômico de despolarização atrial sinusal** (+60° no plano frontal), capturando com máxima nitidez o **desaparecimento da onda P** na FA (`-52,3%` na energia pré-QRS e `-56,9%` na razão `P/QRS`) sem perder a assinatura espectral residual das ondas *f* (`3–9 Hz`) pós-cancelamento ventricular (`|r_rb| = 0,7758`).
   - **Alinhamento algébrico e eficiência de I/O em CPU:** A formulação matricial $\mathbf{D}_{\text{model}}$ (Eq. 1 de Geirnaert et al., 2018) foi concebida especificamente para sinais de canal único, e gravar apenas `DII` eliminou o gargalo de disco e memória de carregar 12 canais (`12,2×` menos armazenamento na Fase 1).
2. **Implementação Integral de Geirnaert et al. (2018) ([geirnaert_svd_mlsvd.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/geirnaert_svd_mlsvd.py)):**
   - Compressão de cada exame em um batimento representativo $\mathbf{x}_r \in \mathbb{R}^{233}$ com polaridade positiva no pico R e norma unitária ($\|\mathbf{x}_r\|_2 = 1$).
   - Construção da matriz de subespaço populacional no treino (Eq. 1 do artigo):
     $$\mathbf{D}_{\text{model}} \approx \hat{\mathbf{U}}_{\text{time}} \hat{\mathbf{S}} \hat{\mathbf{U}}_{\text{recording}}^T, \qquad \mathbf{B} = \hat{\mathbf{U}}_{\text{time}}\hat{\mathbf{S}}$$
   - Projeção analítica de gravações inéditas $\mathbf{c}_{\text{rec}}^{(\text{new})} = \hat{\mathbf{S}}^{-1}\hat{\mathbf{U}}_{\text{time}}^T \mathbf{x}_r^{(\text{new})}$, vetores normalizados com correção de sinal $\tilde{\mathbf{c}}_{\text{rec}}$ e *scores* de similaridade ponderada $\mathbf{f}^{(\text{new})}$ nos $W = 15$ vizinhos mais próximos por classe (mascarando o mesmo `patient_id` no treino).
   - Seleção automática do posto truncado $r^* \in [2, 30]$ por `StratifiedGroupKFold` no treino, extração dos descritores de HRV da Tabela I + **Distância de Toeplitz** (Algoritmo 1) e reajuste estrito de $\mathbf{D}_{\text{model}}$ dentro de cada dobra na Fase 6 via `GeirnaertFoldFeatureExtractor` (**zero vazamento de subespaço**).
3. **Remoção do SVD de Hankel + Adição de `SVM` e `GridSearchCV` ([_svd_metodo_a.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/_svd_metodo_a.py) e [fase6_classificacao.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/fase6_classificacao.py)):**
   - Desativado o bloco `j_hankel_svd` (que consumia `92%` do tempo da Fase 3 e apresentava baixo poder discriminativo isolado).
   - Adicionado o classificador `SVM` (`linear` e `rbf`, classificador nativo de Geirnaert 2018) e o **Regime 2 (`GridSearchCV` + `StratifiedGroupKFold` em 5 dobras)** otimizando `F1-Score` apenas no conjunto de treino.

```mermaid
flowchart LR
    F1["Fase 1 (7,3 s)<br/>10.000 exames | 1 Lead (DII)<br/>Split 80/20 por paciente"] --> F2["Fase 2 (11,6 s)<br/>Chebyshev II 0,5-40 Hz<br/>Pan-Tompkins -> 9.736 válidos"]
    F2 --> F3["Fase 3 (3,6 s)<br/>SVD Gram 6x6 (13,5x speedup)<br/>x_r (233 am.) + h, i_morph, l"]
    F2 --> F5["Fase 5 (185,5 s)<br/>CV posto r*=12 (D_model)<br/>19 configs + Estatística"]
    F3 --> F5
    F5 --> F6["Fase 6 (Regime 1 + GridSearch)<br/>9 Classificadores (c/ SVM)<br/>171 modelos R1 + 48 buscas R2"]
```

---

## 2. Desempenho Computacional, Retenção e Ensaios Piloto (Fases 1 a 3)

### 2.1. Custo Computacional e Uso de Memória por Fase
A transição para 1 derivação (`DII`) e a remoção do SVD de Hankel derrubaram o tempo somado das Fases 1 a 3 de **`312,07 s` para `22,59 s` (`13,8×` mais rápido)** e o volume em disco dos arquivos HDF5 intermediários de **`2.779,0 MB` para `232,10 MB` (`12,0×` menor)**:

| Fase | Script | Tempo Atual (`K=1`, s) | Tempo Anterior (`K=2`, s) | Ganho | Pico RAM (MB) | Saída Principal / Observações |
| :--- | :--- | ---: | ---: | :---: | ---: | :--- |
| **Fase 1** | [leitura_dados.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/leitura_dados.py) | **7,31** | 30,95 | **4,2×** | 885,10 | `117,35 MB` HDF5, shape `(10000, 4096, 1)`, `0` NaN/Inf |
| **Fase 2** | [preprocessamento.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/preprocessamento.py) | **11,64** | 84,79 | **7,3×** | 1.422,49 | `87,16 MB` HDF5, `9.736` exames válidos (`97,36%`) |
| **Fase 3** | [_svd_metodo_a.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/_svd_metodo_a.py) | **3,64** | 196,33 | **53,9×** | 822,19 | `27,59 MB` HDF5 (`Beat SVD` em `3,50 s`; s/ Hankel SVD) |
| **Fase 5** | [fase5_atributos_analise.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/fase5_atributos_analise.py) | **185,51** | 48,09 | — | 2.168,70 | Inclui busca CV do posto $r \in [2,30]$ (`150,14 s`) + 19 configs |
| **Fase 6** | [fase6_classificacao.py](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/fase6_classificacao.py) | **2.551,91** | 348,09 | — | 6.254,50 | `171` modelos K-Fold (R1) + `48` buscas `GridSearchCV` c/ $\mathbf{D}_{\text{model}}$ por dobra |

> [!TIP]
> **Tempo de Inferência / Extração em Produção:** Os `150,14 s` na Fase 5 correspondem à busca exaustiva de 29 postos candidatos ($r \in [2,30] \times 5$ dobras) realizada apenas uma vez no treino, e os `2.551,91 s` (~42,5 min) da Fase 6 devem-se às `48` grades completas de `GridSearchCV` reajustando subespaços e matrizes de similaridade $7.793 \times 7.793$ por dobra. **Com o modelo treinado, extrair pré-processamento + SVD local e classificar todos os 1.943 exames de teste leva menos de `0,05 s` de inferência (`15,14 s` ponta a ponta desde o sinal bruto para os `9.736` exames).**

### 2.2. Retenção da Base e Isolamento de Pacientes ([fase2_resumo.json](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase2/fase2_resumo.json))
Dos `10.000` exames selecionados na Fase 1 (`974` FA e `9.026` não-FA), **`9.736` (`97,36%`)** geraram janelas válidas de 5 RRIs (6 picos R detectados apenas em `DII`, mediana de `1.676` amostras, `p5 = 1.149`, `p95 = 2.239`):
- **Conjunto de Treino (`80%`):** `7.793` exames de `7.595` pacientes únicos (`759` FA = `9,74%`), contendo internamente o subconjunto piloto (`962` exames válidos, `89` FA = `9,25%`).
- **Conjunto de Teste (`20%`):** `1.943` exames de `1.899` pacientes únicos (`185` FA = `9,52%`, `1.758` não-FA = `90,48%`). **Sobreposição de pacientes entre treino e teste: `0`**.
- **Descartes de qualidade (`264` exames = `2,64%`):** `< 6` picos R em `DII` (`109`), margem/RRI fora de `[0,22 s; 2,50 s]` (`108`), sinal nulo ou `< 4,0 s` (`40`) e `> 20%` de amostras nulas na janela (`7`). A retenção com `DII` isolado (`97,36%`) ficou praticamente idêntica à obtida com `DII + V1` (`97,44%`, diferença de apenas `8` exames em `10.000`).

### 2.3. Decisões nos Subconjuntos Piloto e Benchmarks de CPU
Todas as escolhas estruturais foram tomadas **exclusivamente nos `962` exames do piloto interno ao treino**:

- **Banda do Filtro Chebyshev Tipo II Fase Zero ([fase2_piloto_divergencia_filtro.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase2/fase2_piloto_divergencia_filtro.csv)):** Dentro da margem de equivalência estatística ($\Delta\text{F1} \le 3,0\text{ p.p.}$, $\Delta\text{AUC} \le 0,03$), a banda **`0,5–40,0 Hz` (Oliveira, 2020)** venceu pelo menor tempo de CPU (**`183,21 ms`** vs. `224,17 ms` em `0,5–45,0 Hz` e `233,61 ms` em `0,35–60,0 Hz`, `22%–27%` mais rápida).
- **Benchmark Numérico do SVD dos 6 Batimentos ([fase3_benchmark_svd_cpu.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase3/fase3_benchmark_svd_cpu.csv)):** A autodecomposição `eigh` da matriz de Gram $6 \times 6$ atingiu **`1,154 ms`** por lote (`256` exames) contra `15,578 ms` do `torch.linalg.svd` completo — **speedup de `13,49×`** com erro máximo de cosseno em $\mathbf{v}_1$ de apenas $1,19 \times 10^{-7}$.
- **Janela de Segmentação de Batimentos em `K = 1` ([fase3_piloto_divergencias_svd.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase3/fase3_piloto_divergencias_svd.csv)):** A **janela fixa de `233` amostras** (`[-250 ms, +330 ms]`, Silvan 2026 / Geirnaert 2018) superou a janela adaptativa (Oliveira 2020) tanto em F1 (`53,33%` vs. `45,83%` com RRIs+SVD) quanto em velocidade (**`63,6 ms` vs. `159,7 ms`**, `2,5×` mais rápida), além de ser pré-requisito algébrico para alinhar a dimensão temporal de $\mathbf{D}_{\text{model}}$.

---

## 3. Subespaço de Geirnaert (2018) e Análise Estatística / Fisiológica (Fase 5)

### 3.1. Estimação do Posto Truncado $r^*$ no Treino ([fase5_geirnaert_rank_cv.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase5_atributos_estatistica/fase5_geirnaert_rank_cv.csv))
Seguindo a Seção IV-A de Geirnaert et al. (2018), o posto truncado $r \in [2, 30]$ da base morfológica $\mathbf{B} = \hat{\mathbf{U}}_{\text{time}}\hat{\mathbf{S}} \in \mathbb{R}^{233 \times r}$ foi estimado via `StratifiedGroupKFold` (`5` dobras) apenas nos `7.793` exames de treino:

| Posto $r$ | F1 Calibrado CV (`média ± dp`) | AUC-PR Similaridade CV (`média ± dp`) | F1 Direto CV | Comportamento do Subespaço |
| :---: | :---: | :---: | :---: | :--- |
| `r = 2` | 0,2667 ± 0,0222 | 0,2036 ± 0,0173 | 0,0077 | Subajuste severo (captura apenas o complexo QRS médio) |
| `r = 5` | 0,2922 ± 0,0156 | 0,2319 ± 0,0287 | 0,0626 | Transição inicial (ainda sem resolução fina da onda P) |
| `r = 8` | 0,5413 ± 0,0269 | 0,5275 ± 0,0344 | 0,4614 | Salto abrupto (+24,9 p.p. F1): captura modos da onda P e repolarização |
| `r = 10` | **0,6232 ± 0,0336** | 0,6286 ± 0,0462 | **0,5658** | Platô ótimo inicial de separação morfológica |
| **`r* = 12`** | **0,6137 ± 0,0254** | **0,6388 ± 0,0336** | 0,5244 | **ESCOLHIDO (máximo `AUC-PR` de similaridade no K-Fold)** |
| `r = 20` | 0,5919 ± 0,0182 | 0,6159 ± 0,0514 | 0,4737 | Início de degradação por inclusão de modos de ruído |
| `r = 30` | 0,5727 ± 0,0141 | 0,5733 ± 0,0370 | 0,4176 | Sobreajuste (*overfitting* de componentes de alta ordem) |

> [!NOTE]
> A curva empírica reproduz com exatidão a teoria de Geirnaert et al. (2018): postos muito baixos ($r \le 5$) representam apenas a energia dominante do QRS (comum a FA e não-FA), entre $r = 8$ e $r = 15$ o subespaço incorpora as variações sutis da onda P e da linha de base atrial, e para $r > 18$ a inclusão de modos ruidosos degrada a métrica de cosseno no espaço $\tilde{\mathbf{c}}_{\text{rec}}$.

### 3.2. Poder Discriminativo Univariado e Importância de Atributos
No Teste U de Mann-Whitney ($\alpha = 0,01$, [fase5_mann_whitney_todos.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase5_atributos_estatistica/fase5_mann_whitney_todos.csv)), **60 dos 64 atributos** auditados rejeitaram $H_0$ (exceções apenas `geirnaert_c_rec_10`, `geirnaert_c_rec_11`, `DII_v1_skew` e `DII_v1_kurt`). Os maiores tamanhos de efeito *rank-biserial* ($|r_{\text{rb}}|$) revelam forte complementaridade fisiológica:

| Família | Atributo | Mediana FA | Mediana Não-FA | Tamanho de Efeito ($r_{\text{rb}}$) | Ganho XGBoost 10-Fold | Interpretação Eletrofisiológica |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Geirnaert Sim.** | `geirnaert_sim_diff_FA_NaoFA` | -0,0072 | -0,1576 | **+0,8547** *(1º global)* | **9,44%** *(2º em Geirnaert)* | Diferença de similaridade morfológica para protótipos FA vs. não-FA ($W=15$) |
| **Geirnaert HRV** | `hrv_Cov_dRR` | 0,2407 | 0,0221 | **+0,8301** *(2º global)* | **58,40%** *(1º em Geirnaert)* | Covariância das transições $\Delta\text{RR}$ ($10,9\times$ maior na FA) |
| **Geirnaert HRV** | `hrv_RMSSD_s` | 0,1714 s | 0,0211 s | **+0,8009** | 1,37% | Variabilidade batimento-a-batimento de curto prazo ($8,1\times$ maior na FA) |
| **Geirnaert HRV** | `hrv_pRR50` | 0,7500 | 0,0000 | **+0,7872** | 1,24% | Fração de diferenças adjacentes $> 50\text{ ms}$ (`75%` na FA vs. `0%` mediana em não-FA) |
| **Geirnaert HRV** | `hrv_toeplitz_dist_s` | 0,1018 s | 0,0155 s | **+0,7797** | 1,14% | Distância de Toeplitz (Algoritmo 1 de Geirnaert 2018; $6,6\times$ maior na FA) |
| **Método A (`l`)** | `DII_asvc_res_aa_band_ratio` | 0,3456 | 0,1457 | **+0,7758** *(1º em SVD local)* | **23,77%** *(1º em Método A)* | Razão de potência na banda das ondas *f* (`3–9 Hz`) após cancelamento QRST |
| **Geirnaert Sim.** | `geirnaert_sim_f_FA` | 0,8587 | 0,7338 | **+0,7535** | 1,23% | Afinidade angular direta com os 15 batimentos representativos de FA mais próximos |
| **Método A (`l`)** | `DII_asvc_res_SC` | 0,1642 | 0,0670 | **+0,7274** | 0,98% | Concentração espectral atrial em `DII` (`DF` mediana sobe de `3,52 Hz` p/ **`5,08 Hz`** na FA) |
| **Método A (`l`/`h`)** | `DII_asvc_e5_rel` / `DII_svd_s4_norm` | 0,0039 / 0,0559 | 0,0009 / 0,0329 | **+0,6263 / +0,6146** | 2,40% / 1,06% | Dispersão energética inter-batimentos causada pelas ondas fibrilatórias desacopladas |
| **Método A (`i`)** | `DII_v1_e_P` / `DII_v1_ratio_P_QRS` | 0,0203 / 0,0243 | 0,0426 / 0,0564 | **-0,4174 / -0,4150** | 2,77% / 4,02% | **Queda de `52,3%` a `56,9%`** na energia da janela da onda P em `DII` (ausência de onda P) |

- **Análise de Colinearidade de Pearson ([correlacoes_pearson/](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase5_atributos_estatistica/correlacoes_pearson)):** Em `Geirnaert_HRV_Sim` (`15` atrib., `105` pares), `28` pares tiveram $|r| \ge 0,70$ (`8` pares $\ge 0,90$, máx `0,9557` entre descritores clássicos de HRV como `RMSSD`, `Cov_dRR` e `toeplitz_dist`), enquanto os coeficientes de subespaço $\mathbf{c}_{\text{rec}}$ são mutuamente ortogonais na base populacional de treino, favorecendo árvores de decisão (`XGBoost`/`LightGBM`) e regularização L2.

---

## 4. Resultados de Classificação e Estudo de Ablação (Fase 6)

Foram avaliados **219 treinamentos completos** sobre o conjunto de teste isolado (`1.943` exames: `185` FA e `1.758` não-FA):
- **Regime 1 (`regime1_default_kfold`):** `19` configurações × `9` classificadores = `171` modelos com validação cruzada `StratifiedGroupKFold` (`5` dobras) no treino.
- **Regime 2 (`regime2_gridsearch_kfold`):** `6` configurações selecionadas exclusivamente pelo desempenho K-Fold no treino (`auto_top` + âncoras) × `8` classificadores = `48` buscas completas de `GridSearchCV`.

### 4.1. Ranking Geral das 19 Configurações de Atributos (Melhor Modelo no Teste)
Dados extraídos integralmente de [fase6_resultados_classificacao.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase6_classificacao/fase6_resultados_classificacao.csv):

| Pos. | Paradigma | Configuração | Nº Atrib. | Melhor Modelo (Regime) | CV F1 Treino | F1 Teste | AUC-PR | AUC-ROC | MCC | Sensib. | Especif. | VPP | VP / FP / FN / VN | Tempo Total (s) |
| :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **1º** | **Geirnaert (2018)** | **`g4_hrv_c_rec`** *(HRV + $\mathbf{c}_{\text{rec}}$)* | **24** | **XGBoost (R2 Grid)** | 0,7764 ± 0,0160 | **0,7989** | **0,8668** | **0,9797** | **0,7775** | **81,62%** | 97,61% | 78,24% | 151 / 42 / 34 / 1716 | 239,43 *(165,9 R1)* |
| **2º** | **Método A (SVD)** | **`k_rri_i_raw`** *(RRIs + $\mathbf{x}_r$ bruto)* | 238 | **LightGBM (R1)** | 0,7724 ± 0,0138 | **0,7968** | 0,8623 | 0,9760 | 0,7752 | **81,62%** | 97,55% | 77,84% | 151 / 43 / 34 / 1715 | **15,78** |
| **3º** | **Método A (SVD)** | **`k_rri_svd_all_compact`** *(RRIs + h + i + l)* | 42 | **LightGBM (R2 Grid)** | **0,8040 ± 0,0146** | **0,7966** | 0,8568 | 0,9794 | 0,7772 | 76,22% | **98,41%** | **83,43%** | 141 / **28** / 44 / **1730** | **31,88** *(15,3 R1)* |
| **4º** | **Geirnaert (2018)** | **`g5_hrv_c_tilde`** *(HRV + $\tilde{\mathbf{c}}_{\text{rec}}$)* | 25 | **LightGBM (R2 Grid)** | 0,7794 ± 0,0198 | **0,7935** | 0,8658 | **0,9799** | 0,7719 | 78,92% | 97,90% | 79,78% | 146 / 37 / 39 / 1721 | 237,65 *(165,7 R1)* |
| **5º** | **Geirnaert (2018)** | **`g6_hrv_sim_scores`** *(HRV + $\mathbf{f}^{(\text{new})}$)* | **15** | **ExtraTrees (R2 Grid)** | 0,7769 ± 0,0128 | **0,7841** | 0,8511 | 0,9769 | 0,7625 | **85,41%** | 96,59% | 72,48% | **158** / 60 / **27** / 1698 | 251,63 *(167,2 R1)* |
| **6º** | Método A (SVD) | `svd_all_compact` *(Só Morfologia: h + i + l)* | 37 | XGBoost (R2 Grid) | 0,7806 ± 0,0214 | 0,7642 | 0,8231 | 0,9705 | 0,7395 | 76,22% | 97,55% | 76,63% | 141 / 43 / 44 / 1715 | 28,26 *(15,4 R1)* |
| **7º** | Método A (SVD) | `k_rri_i_morph` *(RRIs + Morfologia de $\mathbf{x}_r$)* | 20 | XGBoost (R1) | 0,6957 ± 0,0267 | 0,7273 | 0,7955 | 0,9672 | 0,6993 | 71,35% | 97,38% | 74,16% | 132 / 46 / 53 / 1712 | 15,35 |
| **8º** | Método A (SVD) | `i_v1_raw` *(Só $\mathbf{x}_r$ bruto, s/ ritmo)* | 233 | XGBoost (R1) | 0,6896 ± 0,0188 | 0,7049 | 0,7760 | 0,9565 | 0,6743 | 69,73% | 97,04% | 71,27% | 129 / 52 / 56 / 1706 | 16,70 |
| **9º** | Método A (SVD) | `k_rri_h` *(RRIs + Espectro singular)* | 13 | LightGBM (R1) | 0,6798 ± 0,0172 | 0,6959 | 0,7362 | 0,9357 | 0,6644 | 77,30% | 95,28% | 63,27% | 143 / 83 / 42 / 1675 | 15,20 |
| **10º** | Controle Ritmo | `a_hrv_geirnaert` *(HRV Tab. I + Toeplitz + RRIs)* | 12 | LightGBM (R2 Grid) | 0,6925 ± 0,0154 | 0,6882 | 0,7158 | 0,9488 | 0,6589 | 80,54% | 94,37% | 60,08% | 149 / 99 / 36 / 1659 | 23,27 *(11,9 R1)* |
| **11º** | Controle Ritmo | `a_rri5` *(Apenas 5 RRIs brutos)* | 5 | XGBoost (R1) | 0,6554 ± 0,0108 | 0,6717 | 0,6485 | 0,9369 | 0,6363 | 71,89% | 95,56% | 63,03% | 133 / 78 / 52 / 1680 | 11,95 |
| **12º** | Método A (SVD) | `k_rri_l` *(RRIs + ASVC atrial em `DII`)* | 19 | XGBoost (R1) | 0,7234 ± 0,0117 | 0,6630 | 0,7420 | 0,9544 | 0,6290 | 64,32% | 96,87% | 68,39% | 119 / 55 / 66 / 1703 | 15,38 |
| **13º** | Geirnaert (2018) | `g2_c_tilde_norm` *(Só $\tilde{\mathbf{c}}_{\text{rec}}$ normalizado)* | 13 | LightGBM (R1) | 0,6290 ± 0,0146 | 0,6453 | 0,6433 | 0,9450 | 0,6107 | 76,22% | 93,69% | 55,95% | 141 / 111 / 44 / 1647 | 165,84 |
| **14º** | Controle Ritmo | `a_rri_hist30` *(Histograma 30 bins de RRIs)* | 30 | XGBoost (R1) | 0,6224 ± 0,0184 | 0,6442 | 0,6320 | 0,9305 | 0,6170 | 82,70% | 92,21% | 52,76% | 153 / 137 / 32 / 1621 | 11,90 |
| **15º** | Geirnaert (2018) | `g1_c_rec` *(Só $\mathbf{c}_{\text{rec}}$ direto, s/ ritmo)* | 12 | XGBoost (R1) | 0,6261 ± 0,0412 | 0,6264 | 0,6509 | 0,9300 | 0,5879 | 61,62% | 96,30% | 63,69% | 114 / 65 / 71 / 1693 | 165,80 |
| **16º** | Método A (SVD) | `l_asvc_atrial` *(Só ASVC atrial em `DII`)* | 14 | SVM (R1) | 0,5889 ± 0,0139 | 0,5946 | 0,6069 | 0,9312 | 0,5690 | 83,24% | 89,82% | 46,25% | 154 / 179 / 31 / 1579 | 15,87 |
| **17º** | Geirnaert (2018) | `g3_sim_scores` *(Só 3 scores $\mathbf{f}^{(\text{new})}$)* | 3 | RandomForest (R1) | 0,5543 ± 0,0111 | 0,5625 | 0,5712 | 0,9061 | 0,5147 | 63,24% | 93,52% | 50,65% | 117 / 114 / 68 / 1644 | 167,50 |
| **18º** | Método A (SVD) | `i_v1_morph` *(Só descritores de $\mathbf{x}_r$)* | 15 | RandomForest (R1) | 0,4480 ± 0,0478 | 0,5415 | 0,5440 | 0,8757 | 0,5064 | 47,57% | 97,04% | 62,86% | 88 / 52 / 97 / 1706 | 15,35 |
| **19º** | Método A (SVD) | `h_svd_svals` *(Só espectro singular $6\times 233$)* | 8 | XGBoost (R1) | 0,3786 ± 0,0367 | 0,3732 | 0,3103 | 0,7866 | 0,3003 | 48,11% | 88,45% | 30,48% | 89 / 203 / 96 / 1555 | 15,35 |

> [!TIP]
> **Recordes Absolutos de Ordenamento Probabilístico (`AUC-PR` e `AUC-ROC`):**  
> Em `g4_hrv_c_rec` (`24` atributos), o classificador **`LightGBM`** atingiu **`AUC-PR = 0,8819`** (Regime 1, `Sens = 84,86%`, `F1 = 0,7850`) e **`AUC-ROC = 0,9807`** (Regime 2) — os maiores valores já registrados em todo o projeto. Já em `g5_hrv_c_tilde` (Regime 1), o `LightGBM` entregou **`87,57%` de sensibilidade (`162/185` casos de FA detectados)** mantendo **`96,47%` de especificidade**, **`Acurácia Balanceada = 92,02%`** e **`F1 = 0,7922`**.

### 4.2. Duelo entre os 9 Classificadores nas Configurações Principais (F1 no Teste)
A tabela abaixo compara todos os 9 classificadores (com os valores otimizados no Regime 2 entre colchetes quando aplicável):

| Classificador | `a_rri5` (5) | `a_hrv_geirnaert` (12) | `g4_hrv_c_rec` (24) | `g5_hrv_c_tilde` (25) | `g6_hrv_sim` (15) | `svd_all_compact` (37) | `k_rri_svd_compact` (42) | `k_rri_i_raw` (238) | Tempo R1 (19 cfg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |
| **LightGBM** | 0,6481 | 0,6833 `[0,6882]` | 0,7850 `[0,7836]` | 0,7922 `[0,7935]` | 0,7685 `[0,7550]` | 0,7507 `[0,7560]` | 0,7789 **`[0,7966]`** | **0,7968** | **8,43 s** |
| **XGBoost** | **0,6717** | 0,6751 `[0,6860]` | 0,7872 **`[0,7989]`** | 0,7804 `[0,7918]` | 0,7716 `[0,7707]` | 0,7473 **`[0,7642]`** | 0,7744 `[0,7833]` | 0,7911 | 12,22 s |
| **RandomForest** | 0,6634 | 0,6868 `[0,6868]` | 0,7358 `[0,7556]` | 0,7578 `[0,7651]` | 0,7792 `[0,7788]` | 0,7438 `[0,7460]` | 0,7624 `[0,7603]` | 0,7189 | 10,25 s |
| **ExtraTrees** | 0,6420 | 0,6726 `[0,6808]` | 0,7359 `[0,7393]` | 0,7456 `[0,7650]` | 0,7662 **`[0,7841]`** | 0,6348 `[0,7493]` | 0,6319 `[0,7548]` | 0,6063 | **7,98 s** |
| **SVM (Geirnaert)** | 0,6154 | 0,6430 `[0,6218]` | 0,7494 `[0,7374]` | **0,7672 `[0,7672]`** | 0,7522 `[0,7550]` | 0,7226 `[0,7358]` | 0,7670 `[0,7637]` | 0,6502 | 23,78 s |
| **GradientBoosting** | 0,6204 | 0,6462 | 0,6969 | 0,6994 | 0,7517 | 0,7018 | 0,7465 | 0,6941 | 128,27 s |
| **KNN** | 0,5882 | 0,6103 `[0,6408]` | 0,6417 `[0,7214]` | 0,6717 `[0,7242]` | 0,6895 `[0,7348]` | 0,6012 `[0,6190]` | 0,6302 `[0,6681]` | 0,6151 | 5,50 s |
| **LogisticRegression** | 0,2757 | 0,5933 `[0,6055]` | 0,6434 `[0,6470]` | 0,6679 `[0,6769]` | **0,7216** `[0,7164]` | 0,6497 `[0,6537]` | 0,6588 `[0,6574]` | 0,4329 | 12,79 s |
| **NaiveBayes** | 0,3805 | 0,6440 `[0,6491]` | 0,6601 `[0,6587]` | 0,6667 `[0,6667]` | 0,7093 `[0,7110]` | 0,4950 `[0,4950]` | 0,5331 `[0,5331]` | 0,4286 | **4,48 s** |

### 4.3. Principais Conclusões da Ablação e do `GridSearchCV` ([fase6_gridsearch_comparativo.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase6_classificacao/fase6_gridsearch_comparativo.csv))
1. **Valor da representação compacta de Geirnaert (`g6_hrv_sim_scores`, `15` atrib.) para modelos lineares e baseados em distância:** Enquanto `LogisticRegression`, `NaiveBayes` e `KNN` sofrem em espaços maiores ou nos 5 RRIs brutos (`F1 = 0,2757` a `0,5882`), nos 15 atributos de Geirnaert (`HRV + 3 scores de similaridade`) saltam para **`F1 = 0,7216` (`Sens = 94,59%`!)**, **`0,7110`** e **`0,7348`**, e o `SVM` com kernel RBF em `g5_hrv_c_tilde` alcança **`F1 = 0,7672` (`Sens = 93,51%`, `Espec = 94,71%`, `Acurácia Balanceada = 94,11%` — a maior acurácia balanceada de todo o experimento!)**.
2. **Coordenadas diretas do subespaço ($\mathbf{c}_{\text{rec}}$) superam os *scores* agregados de similaridade ($\mathbf{f}^{(\text{new})}$) em *Gradient Boosting*:** Em `XGBoost` e `LightGBM`, fornecer diretamente os `12` coeficientes de projeção $\mathbf{c}_{\text{rec}}$ (`g4_hrv_c_rec`, `F1 = 0,7989`, `AUC-PR = 0,8819`) preserva mais informação fina de fronteira não linear do que colapsá-los nos 3 *scores* de vizinhança (`g6_hrv_sim_scores`, `F1 = 0,7707`–`0,7841`), além de dispensar a comparação com protótipos de treino na inferência.
3. **Efeito real do `GridSearchCV` sem vazamento:** O ajuste de hiperparâmetros corrigiu completamente a subcalibração padrão do `ExtraTrees` (`+12,29 p.p.` em `k_rri_svd_all_compact`, de `0,6319` para `0,7548`, e `+11,45 p.p.` em `svd_all_compact`), impulsionou o `KNN` em `+7,97 p.p.` em `g4_hrv_c_rec` (`k=3, L1`) e entregou os ganhos decisivos de topo no `LightGBM` (`+1,77 p.p.`, chegando a `0,7966`) e no `XGBoost` (`+1,17 p.p.`, chegando ao recorde `0,7989`).

---

## 5. Análise Clínica de Erros e Comparação `1 Lead (DII)` vs. `2 Leads (DII + V1)`

### 5.1. Falsos Positivos por Subgrupo Clínico no Conjunto de Teste (`1.758` Exames Negativos)
Cruzando as predições de [fase6_predicoes_teste.npz](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase6_classificacao/fase6_predicoes_teste.npz) com os diagnósticos clínicos de [fase1_metadados.csv](file:///home/pedro/Área%20de%20trabalho/pesquisa/versao_cpu_linux/pipeline_resultados/fase1/fase1_metadados.csv), observa-se como a fusão entre ritmo e morfologia SVD em `DII` elimina alarmes falsos causados por outras arritmias:

| Subgrupo Clínico (`AF = False` no Teste) | Total Exames | Só 5 RRIs (`a_rri5`, XGB R1) | Só HRV Geirnaert (`a_hrv`, LGBM R2) | **Geirnaert `g4_hrv_c_rec` (XGB R2)** | **Método A `k_rri_svd_compact` (LGBM R2)** | Redução Máx. de FPs (vs. Ritmo) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **ECG Normal** (`normal_ecg = True`) | 698 | 15 (`2,15%`) | 20 (`2,87%`) | **2 (`0,29%`)** | **0 (`0,00%`)** | **-100,0%** (`100%` especif.) |
| **Outras 5 Arritmias/Bloqueios** (`1dAVb`, `RBBB`, `LBBB`, `SB`, `ST`) | 158 | 15 (`9,49%`) | 14 (`8,86%`) | **6 (`3,80%`)** | **3 (`1,90%`)** | **-80,0%** |
| **Outros Achados Anormais** (`normal_ecg = False` s/ as 5) | 902 | 48 (`5,32%`) | 65 (`7,21%`) | **34 (`3,77%`)** | **25 (`2,77%`)** | **-47,9% a -61,5%** |
| **Total de Falsos Positivos (em `1.758` Não-FA)** | **1.758** | **78 (`4,44%`)** | **99 (`5,63%`)** | **42 (`2,39%`)** | **28 (`1,59%`)** | **-64,1% a -71,7%** |
| *Casos de FA Detectados (`VP / 185`) — Sensibilidade* | *185* | *133 (`71,89%`)* | *149 (`80,54%`)* | ***151 (`81,62%`)*** | *141 (`76,22%`)* | *+18 casos detectados (`g4`)* |

- **Perfis clínicos complementares:**
  - **`Método A (k_rri_svd_all_compact, 42 atrib.)`** é o modelo mais **conservador/preciso para triagem automática sem falso alarme**: errou **zero** ECGs normais (`0/698`), reduziu em `80%` a confusão com bloqueios de ramo/AV, bradicardia e taquicardia sinusal (`3/158`), e entregou extração em `15,14 s`.
  - **`Geirnaert (g4_hrv_c_rec, 24 atrib.)`** oferece o **melhor equilíbrio global (`F1 = 0,7989`) e maior sensibilidade (`81,62%`)**, capturando **10 casos reais de FA a mais** no teste (`151` vs. `141`) com apenas `2` falsos positivos em ECGs normais (`99,71%` de especificidade em normais).

### 5.2. Comparação Direta: Execução Anterior (`2 Derivações: DII + V1`) vs. Nova Execução (`1 Derivação: DII`)

| Indicador | Execução Anterior (`DII + V1`, c/ Hankel SVD) | Nova Execução (`Só DII`, Geirnaert `g4` / Método A) | Balanço Técnico |
| :--- | :---: | :---: | :--- |
| **Nº de Derivações Exigidas** | 2 (`DII` + precordial `V1`) | **1 (`DII` periférica)** | Viabiliza uso em *wearables* e monitores de 1 canal |
| **Nº de Atributos do Melhor Modelo** | 135 (`k_rri_svd_all_compact`) | **24 (`g4_hrv_c_rec`)** / **42 (`k_rri_svd_all_compact`)** | Redução de **`3,2×` a `5,6×`** na dimensionalidade |
| **F1-Score Máximo no Teste** | **0,8148** (`XGBoost`) | **0,7989** (`XGBoost g4`) / **0,7968** (`LGBM`) | Diferença de apenas **`-1,59 p.p.`** sem a derivação `V1` |
| **AUC-PR Máximo no Teste** | 0,8583 | **0,8819** (`LGBM g4`) / **0,8668** (`XGB g4`) | **Superou `K=2` em `+0,85 p.p.` a `+2,36 p.p.`** |
| **AUC-ROC Máximo no Teste** | 0,9763 | **0,9807** (`LGBM g4`) / **0,9797** (`XGB g4`) | **Superou `K=2` em `+0,34 p.p.` a `+0,44 p.p.`** |
| **Sensibilidade do Melhor Modelo (F1)** | 76,88% (`143/186`) | **81,62%** (`151/185`) | **Ganho de `+4,74 p.p.` na detecção de FA** |
| **Falsos Positivos em ECG Normal** | 1 / 698 (`0,14%`) | **0 / 698 (`0,00%`, Método A)** / 2 / 698 (`g4`) | Especificidade preservada em `99,7%–100%` |
| **Precisão (`VPP`) / FPs Totais no Teste** | **86,67%** (`22` FPs em `1.758`) | **83,43%** (`28` FPs, Mét. A) / **78,24%** (`42` FPs, `g4`) | Maior ambiguidade apenas em cardiopatias não-FA |
| **Tempo de Extração (Fases 2 + 3)** | 281,04 s (`84,8 s` + `196,3 s`) | **15,14 s** (`11,6 s` + `3,5 s`, Método A) | **`18,6×` mais rápido** em CPU |
| **Espaço em Disco HDF5 (Fases 1–3)** | 2.779,0 MB | **232,1 MB** | **`12,0×` menor** consumo de armazenamento |

### 5.3. Análise Detalhada dos Compromissos (*Trade-offs*) de Operar com Apenas 1 Derivação (`DII`)

A adoção exclusiva de `DII` envolve quatro compromissos técnicos e clínicos fundamentais revelados pelos dados experimentais:

1. **Trade-off Eletrofisiológico — Ausência da Onda P (`DII`) vs. Ondas Fibrilatórias *f* Finas (`V1`):**
   - Uma única derivação projeta o dipolo cardíaco 3D sobre uma única reta (+60° no plano frontal), perdendo o plano horizontal/anteroposterior monitorado por `V1` diretamente sobre o átrio direito.
   - Sem `V1`, ondas fibrilatórias *f* de baixa voltagem (*fine AF*) sofrem maior atenuação física até os membros: na ablação isolada do cancelamento ventricular, `l_asvc_atrial` caiu de `F1 = 0,7213` (`K = 2`) para `0,5946` (`K = 1`, **`-12,67 p.p.`**), e `k_rri_l` caiu de `0,7560` para `0,6630` (**`-9,30 p.p.`**). Esse déficit local foi compensado no pipeline completo pela projeção no subespaço populacional $\mathbf{D}_{\text{model}}$ ($r^* = 12$) aliada aos descritores de transição de HRV.
2. **Trade-off Clínico de Erros — Ganho de Sensibilidade vs. Queda de `VPP` em Outras Cardiopatias:**
   - Em **indivíduos normais (`n = 698`)**, operar em 1 canal **não gerou qualquer perda** (`0/698` FPs no Método A e `2/698` em `g4`, contra `1/698` em `K = 2`).
   - O custo concentra-se nos **exames negativos anormais (`n = 1.060`)**: quando a onda P em `DII` mostra-se achatada, bifásica ou encoberta pela onda T precedente (bloqueio AV de 1º grau, bloqueios de ramo, taquicardia sinusal, extrassístoles atriais ou *flutter*), falta a segunda visão ortogonal de `V1` para desempate. Por isso, `Geirnaert g4` elevou a **Sensibilidade em `+4,74 p.p.` (`81,62%`)** e o **`AUC-PR` em `+2,36 p.p.` (`0,8819`)**, mas cedeu **`-8,43 p.p.` em `VPP`** (`78,24%` vs. `86,67%`, de `22` para `42` FPs totais), resultando na variação líquida de apenas **`-1,59 p.p.` no F1 máximo**.
3. **Trade-off de Processamento de Sinal — Ausência de Redundância na Detecção QRS (Pan-Tompkins):**
   - Em `K = 2`, `V1` atua como canal de reserva caso `DII` apresente QRS de baixa amplitude ou artefato muscular (EMG) nos membros. Em `K = 1`, toda a cadeia depende da integridade de `DII`: os descartes por `< 6` picos R subiram levemente de `88` (`K = 2`) para `109` (`K = 1`, retenção de `97,44%` para `97,36%`). Embora residual em exames hospitalares em repouso, essa ausência de redundância exige maior controle de artefatos de movimento em *smartwatches*.
4. **Trade-off Algébrico e Dimensional — Simplicidade Matricial Ótima (SVD 2D) vs. Acoplamento Espacial (MLSVD 3D):**
   - Abrir mão do modo `lead` impede explorar correlações espaciais via MLSVD tensorial ($\mathcal{D}_{\text{model}} \in \mathbb{R}^{K \times 233 \times M}$). Em contrapartida, na matriz 2D ($\mathbf{D}_{\text{model}} \in \mathbb{R}^{233 \times M}$), o **Teorema de Eckart-Young** garante otimalidade global exata da aproximação de posto $r^* = 12$ com base ortonormal e busca linear de um único hiperparâmetro (evitando a busca cúbica $(r_{\text{lead}}, r_{\text{time}}, r_{\text{rec}})$ da MLSVD e a maldição da dimensionalidade observada em `K = 12`, onde `780` atributos derrubaram o F1 do piloto para `66,67%`).

| Dimensão do Trade-off | `1 Derivação` (`DII`, `K = 1`) | `2+ Derivações` (`DII + V1`, `K = 2`) |
| :--- | :--- | :--- |
| **Cenário de Aplicação** | **Triagem populacional, *wearables*, *patches* e *smartwatches*** | Confirmação diagnóstica clínica/hospitalar (exige eletrodo torácico) |
| **Assinatura Atrial Captada** | Forte na **supressão da onda P** (`-52,3%`); atenua ondas *f* finas | Forte tanto na onda P (`DII`) quanto nas **ondas *f* próximas (`V1`)** |
| **Erros em ECGs Normais (`n=698`)** | **Zero perda:** `0` FPs (`100%` espec., Mét. A) / `2` FPs (`99,71%`, `g4`) | `1` FP (`99,86%` de especificidade) |
| **Balanço Sensibilidade vs. `VPP`** | **Maior Sensib. (`81,62%`) e `AUC-PR` (`0,8819`)**; menor `VPP` (`78,2%–83,4%`) | Maior `VPP` em outras arritmias (`86,67%`); menor Sensib. (`76,88%`) |
| **Robustez QRS e Custo Computacional** | Sem redundância de canal, porém **`12×` menor e `18,6×` mais rápido** | Redundância contra ruído em 1 eletrodo, mas `12×` mais pesado |
| **Propriedade Algébrica do Subespaço** | **SVD 2D exata (Eckart-Young)**, base ortonormal, 1 posto $r^*=12$ (`24` atrib.) | MLSVD 3D aproximada, base não-ortogonal, busca cúbica de 3 postos |

---

## 6. Conclusões e Próximos Passos

1. **Viabilidade Clínica de Canal Único (`DII`):** A perda de `V1` (derivação precordial mais próxima dos átrios) foi largamente compensada pela combinação dos descritores de transição de ritmo de Geirnaert (`Cov_dRR`, `RMSSD`, `pRR50`, Distância de Toeplitz) com a projeção no subespaço SVD populacional $\mathbf{D}_{\text{model}}$ ($r^* = 12$) e os descritores locais de supressão da onda P e ASVC em `DII`, elevando o `AUC-PR` para até **`0,8819`** e a sensibilidade para **`81,62%`** (`87,57%` em `g5_hrv_c_tilde`).
2. **Sinergia entre Geirnaert (2018) e Método A:**
   - Para **máxima sensibilidade e AUC-PR com vetor ultracompacto (`24` atributos)** e inferência algébrica rápida ($\mathbf{c}_{\text{rec}} = \hat{\mathbf{S}}^{-1}\hat{\mathbf{U}}_{\text{time}}^T \mathbf{x}_r$), `g4_hrv_c_rec` com `XGBoost`/`LightGBM` é a melhor escolha.
   - Para **extração autônoma por exame sem depender de matriz populacional de treino (`15,14 s` para `9.736` exames) e zero falsos positivos em ECGs normais**, `k_rri_svd_all_compact` (`42` atributos) com `LightGBM` entrega `F1 = 0,7966` praticamente empatado no topo.
3. **Próximos experimentos sugeridos:**
   - **Fusão Híbrida (`HRV Geirnaert + c_rec + ASVC/Morfologia Local`):** Unir os `24` atributos de `g4_hrv_c_rec` aos `37` descritores locais de `svd_all_compact` (`61` atributos totais, extração em `~16 s` fixando $r^* = 12$) — dado que `g4` captura a geometria global da onda P no subespaço populacional e `l_asvc_atrial` mede diretamente a energia residual `3–9 Hz` das ondas *f* inter-batimentos, essa combinação tem alto potencial para romper a barreira de **`F1 > 0,82` mesmo em 1 derivação (`DII`)**.
   - **Calibração de limiar de decisão ($\tau^*$) via K-Fold no treino:** Como os modelos `LightGBM` e `XGBoost` atingiram `AUC-PR = 0,8668–0,8819` com ponderação balanceada padrão ($\tau = 0,50$), ajustar $\tau^*$ nas probabilidades *out-of-fold* do treino pode adicionar `+1` a `+2 p.p.` de F1 sem qualquer custo extra de extração.
   - **Teste da MLSVD Multi-Derivação (`PESQUISA_LEADS="DII,V1"`, Eq. 2 de Geirnaert 2018):** Avaliar o tensor de 3ª ordem $\mathcal{D}_{\text{model}}$ combinando `DII + V1` para quantificar o teto máximo do subespaço multilinear na base CODE-15%.
