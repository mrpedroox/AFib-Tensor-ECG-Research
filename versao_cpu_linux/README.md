# Versão Linux — 100% CPU (Foco em SVD & Geirnaert et al., 2018)

Esta pasta contém o pipeline completo adaptado para **Linux** utilizando **exclusivamente a CPU** (multi-core, sem placa NVIDIA), focado em **decomposição SVD**, **1 única derivação (`DII`, `K=1`)**, **validação cruzada `StratifiedGroupKFold`** + **`GridSearchCV`** e implementação integral dos conceitos de **Geirnaert et al. (2018)** (*"Tensor-based ECG Signal Processing Applied to Atrial Fibrillation Detection"*).

---

## Principais Componentes Implementados

1. **Módulo Dedicado [`geirnaert_svd_mlsvd.py`](geirnaert_svd_mlsvd.py) — Equações Exatas do Artigo:**
   - **Compressão por exame (Subseção II-A / III-A):** Segmentação fixa `[-250 ms, +330 ms]` (`233` amostras a `400 Hz`), alinhamento por correlação cruzada e SVD posto-1 com garantia de polaridade positiva no pico R e norma unitária ($\|\mathbf{x}_r\|_2 = 1$).
   - **Construção do modelo no treino (Subseção II-B e III-B):**
     - *1 Derivação (SVD truncado, Eq. 1):* $\mathbf{D}_{\text{model}} \approx \hat{\mathbf{U}}_{\text{time}} \hat{\mathbf{S}} \hat{\mathbf{U}}_{\text{recording}}^T$, base $\mathbf{B} = \hat{\mathbf{U}}_{\text{time}}\hat{\mathbf{S}}$.
     - *Caso Geral Multi-Derivação (MLSVD truncada, Eq. 2):* $\mathcal{D}_{\text{model}} \approx \hat{\mathcal{S}} \cdot_1 \hat{\mathbf{U}}_{\text{lead}} \cdot_2 \hat{\mathbf{U}}_{\text{time}} \cdot_3 \hat{\mathbf{U}}_{\text{recording}}$ e base $\mathbf{B} = \mathbf{B}_{(3)}^T = (\hat{\mathbf{U}}_{\text{time}} \otimes \hat{\mathbf{U}}_{\text{lead}})\hat{\mathbf{S}}_{(3)}^T$.
   - **Projeção e classificação de novas gravações (Subseção II-C e III-D):**
     - Projeção analítica $\mathbf{c}_{\text{rec}}^{(\text{new})} = \hat{\mathbf{S}}^{-1}\hat{\mathbf{U}}_{\text{time}}^T \mathbf{x}_r^{(\text{new})}$ (e $\mathbf{B}^\dagger \operatorname{vec}(\mathbf{X}_r^{(\text{new})})$ no caso multi-lead).
     - Vetores normalizados $\tilde{\mathbf{c}}_{\text{rec}} = \operatorname{sign}(c_{\text{rec},1}) \frac{\mathbf{c}_{\text{rec}}}{\|\mathbf{c}_{\text{rec}}\|_2}$ e **scores de similaridade ponderada por classe** $\mathbf{f}^{(\text{new})}$ sobre os $W=15$ vizinhos mais próximos (mascarando o mesmo `patient_id` no treino).
   - **Estimação do posto truncado $r \in [2, 30]$ via K-Fold CV no treino (Seção IV-A)** e **HRV da Tabela I + Distância de Toeplitz (Algoritmo 1)**.
2. **Modo de Canal Único (`1 Lead = DII`, `K=1`) Centralizado:**
   - Definido em `DEFAULT_LEADS = ("DII",)` em [`config_cpu.py`](config_cpu.py) (alterável para qualquer derivação ou múltiplas derivações via `PESQUISA_LEADS="V1"` ou `PESQUISA_LEADS="DII,V1"` — quando $K > 1$, o módulo ativa automaticamente a formulação tensorial MLSVD da Eq. 2!).
3. **Separação Treino / Validação / Teste (`70/15/15`) + `StratifiedGroupKFold` + `GridSearchCV` + `SVM` sem Vazamento ([`leitura_dados.py`](leitura_dados.py) e [`fase6_classificacao.py`](fase6_classificacao.py)):**
   - A Fase 1 divide o dataset em **3 conjuntos disjuntos por `patient_id`** (`70%` treino / `15%` validação / `15%` teste, estratificados por `AF`, com `0` sobreposição de pacientes e subconjunto piloto estritamente dentro do treino).
   - Inclui **9 classificadores** no Regime 1 e no **`GridSearchCV` (Regime 2)**: `SVM` (`linear` e `rbf`, classificador principal de Geirnaert 2018), `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `KNN`, `LogisticRegression` e `NaiveBayes`.
   - O `GridSearchCV` (`StratifiedGroupKFold` 5 dobras) otimiza hiperparâmetros exclusivamente no treino; o conjunto de **validação** orienta a seleção de configurações/modelos e a **calibração do limiar de decisão $\tau^*$** (`ENABLE_THRESHOLD_CALIBRATION_VAL = True`), mantendo o conjunto de **teste** isolado até a avaliação final.
   - Para estabilidade metodológica em `DII`, os padrões atuais fixam a banda `0,5–40,0 Hz` (`FORCAR_BANDA_FILTRO = "cheby2_0.5_40"` em `preprocessamento.py`) e a janela fixa de `233` amostras (`FORCAR_WIN_MODE = "fixa"` em `_svd_metodo_a.py`), preservando a auditoria dos pilotos (defina `None` para delegar a escolha automaticamente ao piloto).
   - Para as configurações `geirnaert_2018`, usa `GeirnaertFoldFeatureExtractor` dentro do `Pipeline` para **reajustar $\mathbf{D}_{\text{model}}$ estritamente nos pacientes de treino de cada dobra** durante o K-Fold e o `GridSearchCV` (zero vazamento de subespaço!).

---

## Como Executar no Linux

```bash
./versao_cpu_linux/executar_pipeline.sh
```

Ou fase por fase:

```bash
cd "versao_cpu_linux"
source ../.venv/bin/activate

python leitura_dados.py            # Fase 1: Seleção 10k exames (1 lead: DII) + split 70/15/15 por paciente
python preprocessamento.py         # Fase 2: Piloto do filtro, Pan-Tompkins (DII) e janela de 5 RRIs
python _svd_metodo_a.py            # Fase 3: Batimento representativo x_r + blocos locais de SVD
python fase5_atributos_analise.py  # Fase 5: CV do posto r*, subespaço Geirnaert (2018) + estatística
python fase6_classificacao.py      # Fase 6: 9 classificadores (c/ SVM) + K-Fold + GridSearchCV + Val/Teste
```
