# AGENTS.md — Guia de Contexto e Regras para Agentes

Este arquivo orienta qualquer agente de IA que atue neste repositório (**AFib-Tensor-ECG**), garantindo continuidade científica, rigor metodológico e alinhamento com o estado atual do projeto.

---

## 1. Regra Obrigatória Antes e Depois de Qualquer Alteração

### Antes de alterar código, configurações ou experimentos
**Sempre consulte os logs e os arquivos `.md` do projeto antes de planejar ou aplicar qualquer modificação.** Não assuma que o estado atual corresponde apenas ao que está no `README.md` ou em um script isolado — o projeto evolui por ciclos experimentais documentados.

Leia, nesta ordem de prioridade:
1. **`logs_e_relatorios/LOG_PROJETO.md`** — Histórico cronológico de decisões técnicas, especificações de hardware/software, auditorias da base, execuções realizadas e status/próximos passos.
2. **`logs_e_relatorios/RELATORIO_EXECUCAO_70_15_15.md`** e **`logs_e_relatorios/RELATORIO_NOVOS_RESULTADOS.md`** — Relatórios experimentais mais recentes (execução em canal único `DII`, protocolo `70/15/15`, comparação SVD local vs. Geirnaert et al. 2018, trade-offs clínicos/computacionais e próximos experimentos sugeridos).
3. **`versao_cpu_linux/README.md` e `scripts-windows-vic/README.md`** — Guias operacionais dos dois ambientes. Confira a plataforma da rodada antes de escolher scripts e caminhos.
4. **`logs_e_relatorios/VISAO_GERAL_PROJETO.md`** — Fundamentação fisiológica, matemática e arquitetural das 6 fases do projeto *(nota: descreve originalmente a formulação em GPU e 2 derivações; cruze sempre com `logs_e_relatorios/LOG_PROJETO.md` e os relatórios em `logs_e_relatorios/` para o estado vigente)*.
5. **`README.md`** — Visão geral pública do repositório e estrutura de pastas.
6. **`exames/CODE-15_dataset.md`** — Estrutura do dataset CODE-15% (`exams.csv`, formato dos `.hdf5`, frequência de 400 Hz, zero-padding e ordem das 12 derivações).
7. Antes de interpretar métricas ou repetir fases pesadas, consulte os logs e resumos da rodada correspondente. Cada ambiente tem seu próprio `pipeline_resultados/` por padrão. `PESQUISA_OUTPUT_DIR` pode alterar esse caminho. Confira derivações, partições e configurações nos resumos das Fases 4 a 6, quando disponíveis.

### Depois de concluir alterações relevantes
- **Registre no `logs_e_relatorios/LOG_PROJETO.md`** toda mudança significativa de código, configuração metodológica, correção de bug ou nova execução experimental (com data/hora, arquivos alterados, métricas e impacto).
- **Mantenha coerentes os demais `.md`** (`versao_cpu_linux/README.md`, `scripts-windows-vic/README.md`, `README.md` e relatórios) caso mude defaults, fluxos de execução, atributos ou resultados de referência.

---

## 2. O Que é Este Projeto

Projeto de pesquisa científica (linhagem do grupo da **UFC — Campus Sobral**: Geirnaert et al. 2018, Oliveira 2020, Cardoso 2024, Braz 2025, Silvan 2026) dedicado à **detecção automática de Fibrilação Atrial (FA)** em exames curtos de ECG (~7–10 s, 400 Hz) da base clínica brasileira **CODE-15%**.

- **Recorte experimental padrão:** `10.000` exames selecionados da pasta `exames/` (todos os positivos de FA disponíveis + amostra de não-FA no cenário clínico real `all_non_af`, prevalência de **~9,7% de FA**, razão ~9,3:1).
- **Princípio fisiológico:** Combinar **ritmo** (irregularidade dos intervalos R-R, HRV e Distância de Toeplitz) com **morfologia atrial/ventricular** (ausência de onda P e presença de ondas fibrilatórias *f* em 3–9 Hz).
- **Abordagens no repositório:**
  - **Método A (SVD local):** Extração por exame dos 6 batimentos alinhados (`[-250 ms, +330 ms]`, 233 amostras), batimento representativo $\mathbf{x}_r$ via SVD (`eigh` na matriz de Gram 6×6), espectro singular (`h`), morfologia de $\mathbf{x}_r$ (`i_morph`/`i_raw`) e cancelamento ventricular ASVC + índices atriais (`l`). O bloco `j_hankel_svd` foi desativado por padrão (`ENABLE_HANKEL_SVD = False`) pelo alto custo e baixo poder isolado.
  - **Geirnaert et al. (2018) (`geirnaert_svd_mlsvd.py`):** Subespaço populacional no treino via SVD truncado ($\mathbf{D}_{\text{model}}$, Eq. 1 para 1 derivação) ou MLSVD ($\mathcal{D}_{\text{model}}$, Eq. 2 para múltiplas derivações), projeção $\mathbf{c}_{\text{rec}}$, versão normalizada $\tilde{\mathbf{c}}_{\text{rec}}$, scores de similaridade ponderada nos $W=15$ vizinhos por classe $\mathbf{f}^{(\text{new})}$, seleção automática do posto $r^* \in [2, 30]$ por CV no treino e atributos de HRV + Distância de Toeplitz.
  - **Fase 4 — Hankel-BTD** implementada no Windows. O Método B usa o ECG filtrado entre o primeiro e o sexto pico R. O Método C usa o batimento representativo `x_rep_233`. Os bancos são `B_rapido`, `C_fiel` e `C_rapido`.
- **Linux** preserva o pipeline de referência em CPU com DII, Fases 1–3 e 5–6, `ENABLE_BTD = False` e 19 configurações por padrão.
- **Windows** executa as seis fases em CPU e CUDA com DII + V1 por padrão. Cada banco BTD adiciona sete configurações às 19 de base, totalizando 40 com os três bancos.
- **Protocolo comum** com divisão **`70/15/15`** por `patient_id`, filtro fixo `FORCAR_BANDA_FILTRO = "cheby2_0.5_40"`, janela fixa `FORCAR_WIN_MODE = "fixa"` (`233` amostras), calibração de limiar na Validação (`ENABLE_THRESHOLD_CALIBRATION_VAL = True`) e 9 classificadores (`SVM`, `RandomForest`, `ExtraTrees`, `GradientBoosting`, `XGBoost`, `LightGBM`, `KNN`, `LogisticRegression`, `NaiveBayes`) avaliados em `StratifiedGroupKFold` (5 dobras) + `GridSearchCV`.

### Comparação concluída em 29/12/2026

A rodada Windows comparou SVD local, Geirnaert (2018) e Hankel-BTD nos mesmos 9.744 exames, com 6.830 no treino, 1.458 na validação e 1.456 no teste. A Fase 6 registrou 360 avaliações no Regime 1 e 108 buscas no Regime 2. Consulte a [comparação no README](README.md#comparação-concluída) e o [guia Windows](scripts-windows-vic/README.md#resultados-da-comparação). Os tempos e resultados dessa rodada pertencem ao Windows. A comparação termina na Fase 6.

---

## 3. Estrutura do Repositório e Onde Atuar

```text
pesquisa/
├── versao_cpu_linux/          # Referência em CPU, DII por padrão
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
├── scripts-windows-vic/       # Pipeline Windows, DII + V1 por padrão
│   ├── config_gpu.py          # Dispositivo, caminhos, threads e partições
│   ├── leitura_dados.py       # Fase 1
│   ├── preprocessamento.py    # Fase 2
│   ├── _svd_metodo_a.py       # Fase 3
│   ├── fase4_hankel_btd.py    # Piloto, benchmark e extração B e C
│   ├── hankel_btd_torch.py    # Otimizador da BTD
│   ├── geirnaert_svd_mlsvd.py # Subespaço populacional e HRV
│   ├── fase5_atributos_analise.py
│   ├── fase6_classificacao.py
│   ├── README.md              # Guia PowerShell
│   └── pipeline_resultados/   # Saídas locais do Windows
├── requirements.txt           # Dependências Windows, instalar também psutil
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
- Trabalhe no ambiente indicado pelo usuário. Para Hankel-BTD, use `scripts-windows-vic/`. Preserve a versão Linux de referência e seu `executar_pipeline.sh` ao modificar o Windows. Só replique mudanças entre ambientes quando solicitado.
- Mantenha `exames/` e `referencias/` em modo de leitura, salvo solicitação explícita do usuário.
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
   - Na comparação Windows, selecione pelo F1 de validação e desempate pelo F1 médio das dobras de treino. Aplique essa regra antes de consultar o desempenho no teste.
   - **Cuidados com a versão Linux original.** Alguns resumos usam o F1 de teste no desempate e algumas análises estatísticas incluem todas as partições. Use esses quadros apenas para descrição. Na busca do XGBoost, o Linux calcula o peso com todo o treino antes das dobras. Considere essa diferença ao interpretar a CV.
2. **Compatibilidade por ambiente**
   - Nunca introduza chamadas dependentes de CUDA (`torch.cuda.*`, `.cuda()`, `.pin_memory()`, `device="cuda"`) em `versao_cpu_linux/`.
   - Centralize caminhos, seleção de derivações (`PESQUISA_LEADS`), threads (`PESQUISA_CPU_THREADS`) e monitoramento de RAM em `versao_cpu_linux/config_cpu.py`.
   - No Windows, centralize essas opções em `scripts-windows-vic/config_gpu.py`. Preserve os modos `PESQUISA_DEVICE=auto`, `cuda` e `cpu`. A MLSVD populacional e parte dos classificadores usam CPU mesmo com CUDA ativa.
3. **Preservação de Resultados e Custo de Execução:**
   - Antes de iniciar uma execução longa ou sobrescrever resultados, verifique se o usuário solicitou essa ação. Prefira uma pasta nova por rodada e mantenha o mesmo diretório ao longo das fases. Não misture saídas do Linux e do Windows.

---

## 5. Comandos Úteis de Execução

Use a `.venv/` do projeto e comece na raiz do repositório. Consulte o guia do ambiente para instalar as dependências.

### Linux em Bash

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

### Windows em PowerShell

Para uma nova rodada completa com CUDA, use uma pasta de saída própria. O [guia Windows](scripts-windows-vic/README.md) explica como retomar uma rodada existente.

```powershell
. .\.venv\Scripts\Activate.ps1
Set-Location .\scripts-windows-vic
$env:PYTHONUTF8 = "1"
$env:PESQUISA_LEADS = "DII,V1"
$env:PESQUISA_DEVICE = "cuda"
$env:PESQUISA_OUTPUT_DIR = Join-Path $PWD ("pipeline_resultados_" + (Get-Date -Format yyyyMMdd_HHmmss))
python leitura_dados.py
if ($LASTEXITCODE) { throw "Falha na Fase 1" }
python preprocessamento.py
if ($LASTEXITCODE) { throw "Falha na Fase 2" }
python _svd_metodo_a.py
if ($LASTEXITCODE) { throw "Falha na Fase 3" }
python fase4_hankel_btd.py --precision mixed --batch-b 64
if ($LASTEXITCODE) { throw "Falha na Fase 4" }
python fase5_atributos_analise.py
if ($LASTEXITCODE) { throw "Falha na Fase 5" }
python fase6_classificacao.py
```
