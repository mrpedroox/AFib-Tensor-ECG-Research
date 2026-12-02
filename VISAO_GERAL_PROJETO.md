# Visão Geral do Projeto e da Pesquisa

> **Tema da Pesquisa:** Detecção de Fibrilação Atrial a Partir de ECG Usando a Decomposição Tensorial BTD com Batimentos Representativos  
> **Base de Dados:** CODE-15% (10.000 exames selecionados, 12 derivações, 400 Hz)  
> **Execução Computacional:** Pipeline 100% acelerado em GPU (PyTorch CUDA + XGBoost CUDA)

---

## 1. Visão Geral: O que é este projeto?

Este projeto investiga a **detecção automática de Fibrilação Atrial (FA)** — a arritmia cardíaca sustentada mais comum na prática clínica e uma das principais causas de AVC — a partir de exames curtos (~7 a 10 segundos) de **Eletrocardiograma (ECG)** usando **Aprendizado de Máquina clássico aliado a Álgebra Linear e Multilinear (Decomposições Matriciais e Tensoriais)**.

Em termos de Machine Learning, este repositório implementa um **pipeline experimental completo de engenharia de atributos (*feature engineering*), estudo de ablação e *benchmarking*** projetado para responder a três grandes perguntas científicas:

1. **Os metadados de convergência de uma decomposição tensorial (BTD) conseguem detectar FA em uma base hospitalar real, ruidosa e severamente desbalanceada?**
2. **Comprimir vários batimentos em um único "batimento representativo" via SVD antes da decomposição tensorial mantém ou melhora a performance preditiva derrubando o tempo de execução?**
3. **Estudo de Ablação (pergunta central inédita):** *Será que realmente precisamos da decomposição tensorial iterativa pesada (BTD), ou os atributos extraídos apenas pelo SVD matricial já entregam o mesmo poder preditivo por uma fração do custo computacional?*

### Linhagem Científica do Projeto
A pesquisa dá continuidade direta aos trabalhos desenvolvidos no grupo de pesquisa da **Universidade Federal do Ceará (UFC — Campus Sobral)**:
- **Oliveira (Tese, 2020)** e **Geirnaert et al. (2018)** ([Geirnaer2018_Tensor-based_ECG_Signal_Processing.pdf](referencias/Geirnaer2018_Tensor-based_ECG_Signal_Processing.pdf)): Decomposições matriciais (SVD) e tensoriais para processamento de ECG, cancelamento ventricular (ASVC) e análise espectral atrial.
- **Cardoso (Dissertação, 2024)** ([2024_dis_rhcardoso.pdf](referencias/2024_dis_rhcardoso.pdf)): Propôs usar a trajetória e os indicadores de convergência da decomposição **Hankel-BTD** como atributos discriminativos para detectar FA.
- **Lucas Braz (TCC, 2025)** ([TCC___Lucas_Braz.pdf](referencias/TCC___Lucas_Braz.pdf)): Expandiu a Hankel-BTD aplicada diretamente a janelas de 5 intervalos RR (**Método B**), introduzindo vetores de histórico das primeiras 150 iterações e avaliando 8 classificadores tradicionais e RNNs.
- **Francisco Silvan (TCC, 2026)** ([TCC_Silvan_Felipe.pdf](referencias/TCC_Silvan_Felipe.pdf)): Propôs comprimir os batimentos da janela em um único **batimento representativo via SVD** antes da Hankel-BTD (**Método C: SVD-Hankel-BTD**), reduzindo drasticamente o tamanho do tensor.
- **Este Projeto:** Unifica e compara de forma justa os três paradigmas (**SVD Puro vs. Hankel-BTD vs. SVD-Hankel-BTD**), resolve divergências metodológicas entre os trabalhos anteriores sem vazamento de dados, migra toda a matemática (antes restrita ao MATLAB/Tensorlab em CPU) para **100% GPU (CUDA)** e valida tudo em larga escala na base clínica brasileira **CODE-15%**.

---

## 2. A Intuição da Pesquisa (Fisiologia → Tensores → Features de ML)

### 2.1. O que a Fibrilação Atrial faz no sinal de ECG?
Em um coração em **Ritmo Sinusal Normal (RSN)**, cada ciclo cardíaco possui um disparo elétrico organizado nos átrios (formando a **onda P**), seguido da despolarização rápida dos ventrículos (**complexo QRS**, cujo ápice é o **pico R**) e da repolarização ventricular (**onda T**). O intervalo de tempo entre dois picos R consecutivos — chamado de **RRI (*R-R Interval*)** — mantém-se relativamente regular.

Na **Fibrilação Atrial (FA)**, ocorrem **duas alterações fisiológicas simultâneas**:
1. **Alteração de Ritmo:** Os intervalos entre batimentos (**RRIs**) tornam-se caóticos ("irregularmente irregulares").
2. **Alteração de Morfologia:** Os átrios fibrilam de maneira desorganizada; **a onda P desaparece** e dá lugar às **ondas fibrilatórias (*ondas f*)** — pequenas oscilações contínuas tipicamente entre **3 e 9 Hz** (especialmente visíveis na derivação `V1`, enquanto `DII` destaca a morfologia clássica de onda P e QRS).

> **Por que não usar apenas RRIs?** Em um cenário hospitalar real (`FA` vs. `não-FA`), o grupo negativo contém outras arritmias (extrassístoles, bloqueios de condução, bradicardia/taquicardia sinusal) que também tornam o ritmo irregular. Combinar **ritmo + morfologia** é fundamental para reduzir falsos positivos e falsos negativos.

---

### 2.2. O "Pulo do Gato": Convergência da Hankel-BTD como Feature
Tradicionalmente, decomposições matriciais ou tensoriais são usadas em ECG para **separação cega de fontes (*Blind Source Separation* — BSS)**, isto é, separar fisicamente o sinal atrial do sinal ventricular.

A abordagem Hankel-BTD adotada aqui muda completamente o foco:
1. **Hankelização (Série Temporal → Tensor 3D):** Para cada derivação do ECG (ex.: `DII` e `V1`), mapeia-se o sinal em uma **Matriz de Hankel** (onde as anti-diagonais contêm as amostras temporais atrasadas). Empilhando as matrizes das $K$ derivações, obtém-se um **Tensor de 3ª ordem** $\mathcal{T} \in \mathbb{R}^{I \times J \times K}$.
2. **Decomposição BTD (*Block-Term Decomposition*):** Aplica-se um algoritmo de otimização não-linear iterativo (*Nonlinear Least Squares* — NLS com região de confiança) para aproximar o tensor por uma soma de $R$ blocos de posto-$(L_r, L_r, 1)$.
3. **Por que a dinâmica do otimizador separa FA de não-FA?**
   - **Nos exames com FA:** As ondas fibrilatórias atriais contínuas comportam-se bem como uma soma de exponenciais complexas amortecidas (modelo só-polos). Quando mapeadas em matrizes de Hankel, admitem fatoração de Vandermonde com posto completo nas colunas, garantindo **unicidade matemática** da BTD. Isso configura um **problema bem-posto**: o otimizador converge **rápido (menos iterações)** e de forma limpa.
   - **Nos exames sem FA:** O sinal não se conforma consistentemente a esse modelo de polos contínuos, tornando a decomposição um **problema mal-posto** (sem garantia de unicidade). O otimizador encontra dificuldade em estabilizar os fatores, gastando **muito mais iterações** e apresentando trajetória de passos e resíduos distinta.

Portanto, **os atributos entregues aos modelos de ML são as próprias métricas do algoritmo de otimização**:

- **7 Indicadores Escalares Finais (`BTD-7`):**
  - `iter`: número total de iterações até o critério de parada;
  - `fval`: valor da função objetivo (*loss* quadrática) na última iteração;
  - `relfval`: variação relativa da função objetivo na última iteração;
  - `relstep`: norma relativa do passo de atualização dos fatores;
  - `delta`: raio final da região de confiança (*trust-region radius*);
  - `rho`: taxa de concordância entre o decréscimo real da função objetivo e o previsto pelo modelo quadrático local;
  - `relerr`: erro relativo final de reconstrução $\|\mathcal{T} - \hat{\mathcal{T}}\|_F / \|\mathcal{T}\|_F$.
- **Vetores de Trajetória (`hist_fval` e `hist_delta`):** Os valores de `fval` e `delta` passo a passo ao longo das primeiras **150 iterações** (preenchidos com zeros caso o algoritmo convirja antes de 150 iterações).

---

### 2.3. Os 3 Métodos Comparados no Projeto

| Método | Nome Conceitual | O que faz antes do classificador de ML? | Origem / Papel na Pesquisa |
| :--- | :--- | :--- | :--- |
| **Método A** | **SVD Puro** *(Baseline Matricial)* | **Não usa BTD.** Extrai atributos diretamente via SVD dos 6 batimentos alinhados, do batimento representativo $\tilde{v}_1$, do SVD da matriz de Hankel e do resíduo atrial (ASVC). | **Proposta própria deste projeto** (estudo de ablação: testa se o SVD isolado já entrega performance equivalente à BTD). |
| **Método B** | **Hankel-BTD Direto** | Constrói o tensor de Hankel diretamente sobre o trecho contínuo de **5 RRIs** (~1.600 amostras) e extrai os indicadores de convergência da BTD. | **Cardoso (2024) / Braz (2025)** (tensores grandes ~800×800; maior custo computacional, captura ritmo e morfologia acoplados). |
| **Método C** | **SVD + Hankel-BTD** *(Batimento Representativo)* | Recorta os 6 batimentos da janela, alinha-os, **comprime em 1 batimento representativo de 233 amostras via SVD** e aplica a Hankel-BTD nesse sinal compacto (tensor ~116×118). Avaliado nos modos **Fiel** e **Rápido**. | **Silvan (2026)** (reduz drasticamente a dimensão do tensor antes da BTD; combinado aos RRIs preserva ritmo + morfologia). |

---

## 3. Arquitetura do Pipeline (As 6 Fases e os Códigos)

```mermaid
flowchart TD
    DB["CODE-15% Bruto (exams.csv + HDF5)"] --> F1["FASE 1: leitura_dados.py<br/>Auditoria, 10.000 exames, Split por Paciente + Piloto"]
    F1 --> F2["FASE 2: preprocessamento.py<br/>Filtro Chebyshev II (Piloto), Pan-Tompkins, Janela 5 RRIs"]
    F2 --> F3["FASE 3: _svd_metodo_a.py<br/>Features Método A (SVD) + Batimento Representativo (v1)"]
    F2 --> F4B["FASE 4: Método B (Hankel-BTD Rápido)<br/>Tensor direto na janela de 5 RRIs"]
    F3 --> F4C["FASE 4: Método C (SVD-Hankel-BTD Fiel e Rápido)<br/>Tensor sobre o Batimento Representativo (v1)"]
    F3 --> F5["FASE 5: fase5_atributos_analise.py<br/>35 Configurações (a–l) + Mann-Whitney, Pearson e XGBoost Importance"]
    F4B --> F5
    F4C --> F5
    F5 --> F6["FASE 6: fase6_classificacao.py<br/>8 Classificadores × 35 Configs (Métricas + Tempo Ponta a Ponta)"]
```

### Fase 1 — Seleção da Base, Auditoria e Splits sem Vazamento ([leitura_dados.py](leitura_dados.py))
- ** Cruzamento e Auditoria:** Mapeia os arquivos HDF5 (`exams_part0`, `part1`, `part17`), remove linhas fantasmas de *padding* (`exam_id == 0`) e cruza com `exams.csv`.
- **Amostragem Controlada (10.000 exames):** Seleciona todos os casos positivos de FA disponíveis e completa até 10.000 exames no modo `all_non_af` (cenário clínico real: FA contra todas as demais condições não-FA, gerando prevalência realista de **~9,7% de FA**, razão ~9,3 : 1).
- **Prevenção de *Data Leakage*:** Divide 80% treino / 20% teste usando `StratifiedGroupKFold` agrupado por `patient_id` (**zero pacientes compartilhados entre treino e teste**).
- **Subconjunto Piloto ("Regra de Divergências"):** Reserva ~1.000 exames **estritamente dentro do treino** (`pilot_train` 80% / `pilot_val` 20%, também separados por paciente) para decidir hiperparâmetros de pré-processamento nas Fases 2 a 4 sem tocar no teste.
- **I/O Assíncrono + Auditoria GPU:** Usa *threads* com memória *pinned* (DMA) para verificar NaNs, Infs e sinais zerados 100% na GPU enquanto grava `fase1_exames_selecionados.hdf5`.

### Fase 2 — Pré-processamento, Pan-Tompkins e Janelas de 5 RRIs ([preprocessamento.py](preprocessamento.py))
- **Remoção de *Zero-Padding*:** Identifica apenas o intervalo ativo real de cada gravação (exigindo ao menos 4,0 s úteis).
- **Ensaio Piloto da Banda do Filtro:** Compara no subconjunto piloto as 3 bandas divergentes da literatura para o filtro passa-banda **Chebyshev Tipo II de fase-zero** (implementado analiticamente via `cuFFT` com reflexão ímpar nas bordas):
  - `0,5–45 Hz` (Silvan, 2026)
  - `0,35–60 Hz` (Braz, 2025)
  - `0,5–40 Hz` (Oliveira, 2020)
  - *Regra de decisão:* Entre as variantes estatisticamente equivalentes no piloto ($\Delta \text{F1} \le 1{,}0$ p.p. e $\Delta \text{AUC} \le 0{,}01$), fixa-se a mais rápida na GPU.
- **Detector Pan-Tompkins Multi-Derivação em GPU:** Como a CODE-15% não possui picos R anotados, detecta os complexos QRS combinando `DII` e `V1` (passa-banda 5–15 Hz, derivada de 5 pontos, quadratura, janela móvel de 150 ms, período refratário de 200 ms, *search-back* para falhas > 1,66 × RR mediano e refinamento fiducial de ±50 ms).
- **Seleção da Janela de 5 RRIs (6 picos R):** Escolhe a janela contígua válida mais central do exame que respeite margens de recorte, limites fisiológicos de RRI (`[0,22 s; 2,50 s]`) e tenha **≤ 20% de amostras nulas**. Retém ~9.744 exames válidos e já extrai os **5 RRIs** e o **histograma de 30 bins** (`[0,20 s; 2,00 s]`).

### Fase 3 — Método A (SVD) e Batimento Representativo ([_svd_metodo_a.py](_svd_metodo_a.py))
- **Benchmarks e Piloto da Fase 3:**
  1. Compara velocidade e precisão numérica na GPU entre `torch.linalg.svd`, autovetores da matriz de Gram `6×6` (`eigh`) e SVD Randomizado (`rsvd`) para matrizes de Hankel.
  2. Avalia no subconjunto piloto **Janela Fixa** (`[-250 ms, +330 ms]` = 233 amostras) vs. **Janela Adaptativa** (`[-0,3·RRmin, +0,7·RRmin]`) e **`K=2` derivações (`DII`, `V1`)** vs. **`K=12` derivações**.
- **Síntese do Batimento Representativo ($\tilde{v}_1$):** Recorta os 6 batimentos, alinha-os ao batimento médio via correlação cruzada (`cuFFT`) formando a matriz $P_a$, calcula $P_a = U \Sigma V^T$ e extrai o 1º vetor singular à direita normalizado ($\tilde{v}_1$), salvando-o para alimentar o **Método C** na Fase 4.
- **Extração dos 5 Conjuntos de Atributos do Método A (SVD isolado):**
  - **`(h)` Espectro Singular dos Batimentos:** 6 valores singulares normalizados, razão de energia do 1º componente e entropia singular por derivação.
  - **`(i_raw)` Forma de Onda Representativa:** As 233 amostras temporais do batimento representativo $\tilde{v}_1$ por derivação.
  - **`(i_morph)` Descritores Morfológicos e Espectrais de $\tilde{v}_1$:** 15 atributos por derivação (energias nas janelas da onda P, QRS e ST-T, razão P/QRS, amplitudes máximas/médias, largura efetiva do QRS, assimetria, curtose, taxa de cruzamento por zero e PSD relativa em 4 sub-bandas).
  - **`(j)` SVD da Matriz de Hankel:** Top-20 valores singulares normalizados, energias acumuladas, razões $\sigma_k/\sigma_1$ e entropia espectral da matriz de Hankel dos 5 RRIs (28 atributos por derivação — contraparte matricial direta da BTD).
  - **`(l)` Cancelamento Ventricular (ASVC) + Índices Atriais:** Remove a projeção do 1º componente singular (atividade ventricular QRST) para isolar o resíduo atrial $R_{AA}$ e calcula energias residuais, Frequência Dominante (DF) em 3–9 Hz, Concentração Espectral (SC) e Curtose Espectral Complexa (14 atributos por derivação).

### Fase 4 — Decomposição Tensorial Hankel-BTD *(Bancos 4b e 4c)*
- Executa a decomposição tensorial **Hankel-BTD** gerando três bancos de atributos que alimentam a Fase 5:
  - **`fase4c_btd_rapido_metodo_B.hdf5`:** Método B (Hankel-BTD direto na janela de 5 RRIs, versão rápida em GPU).
  - **`fase4b_btd_fiel_metodo_C.hdf5`:** Método C Fiel (Hankel-BTD sobre o batimento representativo $\tilde{v}_1$, fiel à parametrização e tolerâncias originais de referência).
  - **`fase4c_btd_rapido_metodo_C.hdf5`:** Método C Rápido (Hankel-BTD acelerada sobre o batimento representativo $\tilde{v}_1$).

### Fase 5 — Consolidação dos Atributos `(a)`–`(l)` e Análise Estatística ([fase5_atributos_analise.py](fase5_atributos_analise.py))
- **Montagem das 35 Configurações de Atributos:** Consolida no arquivo `fase5_conjuntos_atributos.hdf5` todas as combinações experimentais sob a mesma divisão treino/teste:
  - **Compartilhadas (Ritmo):** `a_rri5` (5 atributos) e `a_rri_hist30` (30 atributos).
  - **Método A (SVD):** `h`, `i_raw`, `i_morph`, `j`, `l`, `svd_all_compact`, além das 6 combinações **`k_rri_*`** (concatenando os 5 RRIs a cada bloco SVD).
  - **Métodos B Rápido, C Fiel e C Rápido (7 configurações cada = 21 matrizes):**
    - `b_btd7` (7 escalares finais da BTD);
    - `c_rri_btd7` (5 RRIs + 7 BTD = 12 atributos) e `c_btd7_hist30` (37 atributos);
    - `d_fval150` (150 iterações de `fval`);
    - `e_fval_delta300` (150 `fval` + 150 `delta` = 300 atributos);
    - `f_fval_delta_rel301` (300 + `relerr` = 301 atributos);
    - `g_fval_hist180` (150 `fval` + 30 bins do histograma RRI = 180 atributos).
- **Análises Estatísticas Executadas 100% na GPU:**
  1. Estatísticas descritivas completas do número de iterações (`iter`) separadas por classe (`FA` vs. `Não-FA`);
  2. **Teste U de Mann-Whitney bicaudal** ($\alpha = 10^{-2}$) com correção de empates e tamanho de efeito *rank-biserial* para todos os atributos escalares;
  3. **Importância de Atributos via XGBoost CUDA** (*Gain* e *Weight*) com validação cruzada `10-fold StratifiedGroupKFold` por paciente apenas no conjunto de treino;
  4. **Matrizes de Correlação de Pearson** identificando pares fortemente colineares ($|r| \ge 0{,}70$).

### Fase 6 — Classificação Supervisionada e Avaliação Final ([fase6_classificacao.py](fase6_classificacao.py))
- **Modelos Avaliados (8 Classificadores Tradicionais — Regime 1):**
  1. `RandomForest` (`XGBRFClassifier` CUDA)
  2. `ExtraTrees` (`XGBRFClassifier` CUDA sem *bootstrap*, `max_bin=16`)
  3. `GradientBoosting` (`XGBClassifier` CUDA `depthwise`, `max_depth=3`)
  4. `XGBoost` (`XGBClassifier` CUDA `hist`)
  5. `LightGBM` (`XGBClassifier` CUDA `lossguide`, `max_leaves=31`)
  6. `KNN` (PyTorch CUDA exato, `k=5`, ponderação por distância inversa × peso de classe, Z-score ajustado apenas no treino)
  7. `LogisticRegression` (PyTorch CUDA L-BFGS *Strong Wolfe* em `float64` com regularização L2)
  8. `NaiveBayes` (PyTorch CUDA `GaussianNB` exato em `float64` com *priors* balanceadas)
- **Tratamento do Desbalanceamento:** Todos os modelos operam com ponderação balanceada de classes (`USE_CLASS_WEIGHT = True`) calculada exclusivamente sobre o conjunto de treino.
- **Métricas de Avaliação (no conjunto de Teste 20% intacto):**
  - Matriz de confusão absoluta e normalizada (`VP`, `VN`, `FP`, `FN`);
  - `F1-Score`, `AUC-PR` (*Average Precision* exata — métrica primordial em cenários desbalanceados), `AUC-ROC`, `MCC` (*Matthews Correlation Coefficient*) e `Kappa`;
  - `Sensibilidade`, `Especificidade`, `Precisão (VPP)`, `VPN`, `Acurácia` e `Acurácia Balanceada`;
  - **Custo Computacional Ponta a Ponta:** Soma exata do tempo de extração das fases anteriores + tempo de treino + tempo de inferência, além do pico de consumo de VRAM.

---

## 4. Boas Práticas de ML e Engenharia Adotadas no Código

1. **Isolamento Rigoroso contra *Data Leakage*:**
   - Nenhum `patient_id` cruza a fronteira entre treino e teste, nem entre `pilot_train` e `pilot_val`.
   - Toda escolha estrutural (banda do filtro, janela fixa vs. adaptativa, `K=2` vs. `K=12`) ocorre exclusivamente no subconjunto piloto dentro do treino.
   - Padronização Z-score ($\mu$, $\sigma$) e pesos de classe são estimados estritamente no treino antes de transformar o teste.
2. **Arquitetura 100% GPU (Zero Gargalo de CPU):**
   - Filtros digitais fase-zero, Pan-Tompkins, alinhamento por correlação cruzada, SVDs batelados, testes não-paramétricos, classificadores lineares/baseados em distância e integrais exatas das curvas ROC e Precision-Recall rodam inteiramente em tensores PyTorch/CUDA, respeitando um orçamento enxuto de VRAM (~8 GB).

---

## 5. Observações Práticas sobre o Repositório Atual

- **Configuração de Caminhos (`BASE_DIR`):** O script [leitura_dados.py](leitura_dados.py) já possui detecção automática para Linux/WSL (`/mnt/d/Faculdade/bolsa/base de dados`), enquanto [preprocessamento.py](preprocessamento.py), [_svd_metodo_a.py](_svd_metodo_a.py), [fase5_atributos_analise.py](fase5_atributos_analise.py) e [fase6_classificacao.py](fase6_classificacao.py) apontam para `Path(r"D:\Faculdade\bolsa\base de dados")`. Para executá-los nativamente no Linux, basta ajustar a constante `BASE_DIR` no topo de cada arquivo para o diretório onde estão os arquivos `.hdf5` e `exams.csv`.
- **Scripts da Fase 4:** Estão presentes nesta pasta os códigos das **Fases 1, 2, 3, 5 e 6**, além de [requirements.txt](requirements.txt) e das referências bibliográficas em `referencias/`. Os scripts geradores da **Fase 4** (`fase4b_btd_fiel` e `fase4c_btd_rapido`) não estão incluídos nesta pasta no momento, embora suas saídas HDF5 e JSON já estejam mapeadas e integradas nas Fases 5 e 6.
