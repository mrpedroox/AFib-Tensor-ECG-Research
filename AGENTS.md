# AGENTS.md — Guia de Contexto e Regras para Agentes

Este arquivo orienta qualquer agente de IA que atue neste repositório (**AFib-Tensor-ECG**), garantindo continuidade científica, rigor metodológico e alinhamento com o estado atual do projeto.

---

## 1. Regra Obrigatória Antes e Depois de Qualquer Alteração

### Antes de alterar código, configurações ou experimentos
**Sempre consulte os logs e os arquivos `.md` do projeto antes de planejar ou aplicar qualquer modificação.** Não assuma que o estado atual corresponde apenas ao que está no `README.md` ou em um script isolado — o projeto evolui por ciclos experimentais documentados.

Leia, nesta ordem de prioridade:
1. **`logs_e_relatorios/LOG_PROJETO.md`** — Histórico cronológico de decisões técnicas, especificações de hardware/software, auditorias da base, execuções realizadas e status/próximos passos.
2. **`logs_e_relatorios/RELATORIO_EXECUCAO_70_15_15.md`** e **`logs_e_relatorios/RELATORIO_NOVOS_RESULTADOS.md`** — Relatórios experimentais mais recentes (execução em canal único `DII`, protocolo `70/15/15`, comparação SVD local vs. Geirnaert et al. 2018, trade-offs clínicos/computacionais e próximos experimentos sugeridos).
3. **`versao_cpu_linux/README.md`** — Documentação operacional da versão ativa do pipeline (Linux 100% CPU).
4. **`logs_e_relatorios/VISAO_GERAL_PROJETO.md`** — Fundamentação fisiológica, matemática e arquitetural das 6 fases do projeto *(nota: descreve originalmente a formulação em GPU e 2 derivações; cruze sempre com `logs_e_relatorios/LOG_PROJETO.md` e os relatórios em `logs_e_relatorios/` para o estado vigente)*.
5. **`README.md`** — Visão geral pública do repositório e estrutura de pastas.
6. **`exames/CODE-15_dataset.md`** — Estrutura do dataset CODE-15% (`exams.csv`, formato dos `.hdf5`, frequência de 400 Hz, zero-padding e ordem das 12 derivações).
7. **Logs e resumos de execução (quando relevantes):** Verifique eventuais arquivos `*.log` e os resumos JSON/CSV em `versao_cpu_linux/pipeline_resultados/` (ex.: `fase1/fase1_metadados.csv`, `fase2/fase2_resumo.json`, `fase5_atributos_estatistica/`, `fase6_classificacao/fase6_resultados_classificacao.csv`) antes de reexecutar fases pesadas ou interpretar métricas.

### Depois de concluir alterações relevantes
- **Registre no `logs_e_relatorios/LOG_PROJETO.md`** toda mudança significativa de código, configuração metodológica, correção de bug ou nova execução experimental (com data/hora, arquivos alterados, métricas e impacto).
- **Mantenha coerentes os demais `.md`** (`versao_cpu_linux/README.md`, `README.md` e relatórios) caso mude defaults, fluxos de execução, atributos ou resultados de referência.

---

## 2. O Que é Este Projeto

Projeto de pesquisa científica (linhagem do grupo da **UFC — Campus Sobral**: Geirnaert et al. 2018, Oliveira 2020, Cardoso 2024, Braz 2025, Silvan 2026) dedicado à **detecção automática de Fibrilação Atrial (FA)** em exames curtos de ECG (~7–10 s, 400 Hz) da base clínica brasileira **CODE-15%**.

- **Recorte experimental padrão:** `10.000` exames selecionados da pasta `exames/` (todos os positivos de FA disponíveis + amostra de não-FA no cenário clínico real `all_non_af`, prevalência de **~9,7% de FA**, razão ~9,3:1).
- **Princípio fisiológico:** Combinar **ritmo** (irregularidade dos intervalos R-R, HRV e Distância de Toeplitz) com **morfologia atrial/ventricular** (ausência de onda P e presença de ondas fibrilatórias *f* em 3–9 Hz).
- **Abordagens no repositório:**
  - **Método A (SVD local):** Extração por exame dos 6 batimentos alinhados (`[-250 ms, +330 ms]`, 233 amostras), batimento representativo $\mathbf{x}_r$ via SVD (`eigh` na matriz de Gram 6×6), espectro singular (`h`), morfologia de $\mathbf{x}_r$ (`i_morph`/`i_raw`) e cancelamento ventricular ASVC + índices atriais (`l`). O bloco `j_hankel_svd` foi desativado por padrão (`ENABLE_HANKEL_SVD = False`) pelo alto custo e baixo poder isolado.
  - **Geirnaert et al. (2018) (`geirnaert_svd_mlsvd.py`):** Subespaço populacional no treino via SVD truncado ($\mathbf{D}_{\text{model}}$, Eq. 1 para 1 derivação) ou MLSVD ($\mathcal{D}_{\text{model}}$, Eq. 2 para múltiplas derivações), projeção $\mathbf{c}_{\text{rec}}$, versão normalizada $\tilde{\mathbf{c}}_{\text{rec}}$, scores de similaridade ponderada nos $W=15$ vizinhos por classe $\mathbf{f}^{(\text{new})}$, seleção automática do posto $r^* \in [2, 30]$ por CV no treino e atributos de HRV + Distância de Toeplitz.
  - **Fase 4 (Hankel-BTD — Métodos B e C):** Mapeada nas Fases 5 e 6 (`ENABLE_BTD = False` por padrão), mas os scripts geradores da Fase 4 ainda não estão neste repositório.
- **Configuração ativa atual:** **1 única derivação (`DII`, `K=1`)**, **100% CPU**, split 3 vias **`70/15/15`** por `patient_id`, filtro fixo `FORCAR_BANDA_FILTRO = "cheby2_0.5_40"`, janela fixa `FORCAR_WIN_MODE = "fixa"` (`233` amostras), calibração de limiar na Validação (`ENABLE_THRESHOLD_CALIBRATION_VAL = True`) e 9 classificadores (`SVM`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `KNN`, `LogisticRegression`, `NaiveBayes`) avaliados em `StratifiedGroupKFold` (5 dobras) + `GridSearchCV`.

---

## 3. Estrutura do Repositório e Onde Atuar

```text
pesquisa/
├── versao_cpu_linux/          # [CÓDIGO ATIVO] Pipeline principal (100% CPU)
│   ├── config_cpu.py          # Caminhos, threads CPU, RAM e DEFAULT_LEADS=('DII',)
│   ├── leitura_dados.py       # Fase 1: auditoria, 10k exames, split 70/15/15 por paciente + piloto
│   ├── preprocessamento.py    # Fase 2: filtro Chebyshev II (0,5–40 Hz fixo), Pan-Tompkins, 5 RRIs
│   ├── _svd_metodo_a.py       # Fase 3: janela fixa 233 am., batimento representativo x_r + Método A
│   ├── geirnaert_svd_mlsvd.py # Módulo algébrico fiel a Geirnaert et al. (2018) (SVD/MLSVD/HRV)
│   ├── fase5_atributos_analise.py # Fase 5: CV do posto r*, montagem das 19 configs, estatística
│   ├── fase6_classificacao.py # Fase 6: 9 classificadores, K-Fold (R1), GridSearchCV (R2), τ* Val/Teste
│   ├── executar_pipeline.sh   # Orquestrador sequencial das fases
│   ├── requirements.txt       # Dependências da versão CPU Linux
│   ├── README.md              # Guia rápido da versão CPU
│   └── pipeline_resultados/   # Saídas reproduzíveis por fase (não versionado)
├── scripts-windows-vic/       # [LEGADO/REFERÊNCIA] Scripts originais Windows + GPU CUDA
├── exames/                    # [SOMENTE LEITURA] CODE-15% (exams.csv + exams_part*.hdf5)
├── referencias/               # [SOMENTE LEITURA] PDFs de artigos, TCCs e dissertação
├── logs_e_relatorios/         # Logs, relatórios, visão geral e apresentações do projeto
│   ├── LOG_PROJETO.md         # Log cronológico obrigatório
│   ├── VISAO_GERAL_PROJETO.md # Fundamentação teórica e metodológica
│   ├── RELATORIO_EXECUCAO_70_15_15.md # Relatório experimental (split 70/15/15)
│   ├── RELATORIO_NOVOS_RESULTADOS.md  # Relatório experimental (rodada 80/20 DII)
│   ├── Relatorio_Novos_Resultados_DII_SVD_Geirnaert.pdf
│   ├── Relatorio_Novos_Resultados_DII_SVD_Geirnaert.tex
│   └── Apresentacao_Novos_Resultados_DII_SVD_Geirnaert.pptx
├── README.md                  # Visão geral do repositório
└── AGENTS.md                  # Este arquivo
```

### Regras de Escopo de Edição
- **Edite apenas em `versao_cpu_linux/`** para evoluções do pipeline.
- **Não modifique `scripts-windows-vic/`**, `exames/` ou `referencias/`, salvo solicitação explícita do usuário.
- **Nunca versione** arquivos grandes (`.hdf5`, `.npz`, `.npy`, `.pkl`, `.joblib`, PDFs de referência) nem saídas de `pipeline_resultados/` (respeite o `.gitignore`).

---

## 4. Invariantes Metodológicas (Invioláveis)

Qualquer alteração deve preservar estritamente estas garantias científicas:

1. **Zero Vazamento de Dados (*Data Leakage*):**
   - A separação **treino (70%) / validação (15%) / teste (15%)** e o subconjunto piloto interno ao treino devem ser **sempre agrupados por `patient_id`** (`StratifiedGroupKFold`). Zero pacientes podem cruzar treino, validação ou teste.
   - O conjunto de **validação (15%)** orienta exclusivamente a seleção de configurações/modelos e a calibração do limiar de decisão ($\tau^*$ via `ENABLE_THRESHOLD_CALIBRATION_VAL = True`).
   - O conjunto de **teste (15%) nunca pode ser usado** para escolher banda de filtro, janela, posto $r^*$, hiperparâmetros, seleção de atributos ou limiar de decisão ($\tau^*$).
   - Transformações com estado (Z-score, pesos de classe, projeção $\mathbf{D}_{\text{model}}$ via `GeirnaertFoldFeatureExtractor` e calibração de limiar) devem ser ajustadas **exclusivamente dentro de cada dobra de treino** (ou na validação, no caso de $\tau^*$).
   - Na similaridade de Geirnaert ($W=15$ vizinhos no treino), manter o mascaramento de exames do mesmo `patient_id`.
2. **Compatibilidade 100% CPU:**
   - Nunca introduza chamadas dependentes de CUDA (`torch.cuda.*`, `.cuda()`, `.pin_memory()`, `device="cuda"`) em `versao_cpu_linux/`.
   - Centralize caminhos, seleção de derivações (`PESQUISA_LEADS`), threads (`PESQUISA_CPU_THREADS`) e monitoramento de RAM em `versao_cpu_linux/config_cpu.py`.
3. **Preservação de Resultados e Custo de Execução:**
   - A Fase 6 com `GridSearchCV` completo leva ~40+ minutos em CPU. Antes de sobrescrever `versao_cpu_linux/pipeline_resultados/` ou disparar reexecuções longas, verifique se o usuário solicitou a execução e considere testar primeiro com subconjuntos/flags ou validar sintaxe e testes rápidos.

---

## 5. Comandos Úteis de Execução

Use sempre o ambiente virtual `.venv/` do projeto:

```bash
# Ativar ambiente virtual
source .venv/bin/activate

# Executar pipeline completo (padrão: 1 derivação DII)
./versao_cpu_linux/executar_pipeline.sh

# Sobrescrever derivações (K > 1 ativa automaticamente MLSVD em geirnaert_svd_mlsvd.py)
PESQUISA_LEADS="V1" ./versao_cpu_linux/executar_pipeline.sh
PESQUISA_LEADS="DII,V1" ./versao_cpu_linux/executar_pipeline.sh

# Executar fase específica
cd versao_cpu_linux
python leitura_dados.py
python preprocessamento.py
python _svd_metodo_a.py
python fase5_atributos_analise.py
python fase6_classificacao.py
```