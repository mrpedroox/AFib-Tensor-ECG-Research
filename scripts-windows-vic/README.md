# Windows — pipeline completo de ECG em CPU e CUDA

As seis fases são executadas nesta pasta. A entrada padrão é `../exames/` e a saída padrão é `scripts-windows-vic/pipeline_resultados/`. [config_gpu.py](config_gpu.py) centraliza caminhos, derivações, threads, dispositivo e verificações das partições.

A configuração inicial usa DII e V1, 400 Hz, 10.000 exames, divisão 70/15/15 por paciente, filtro Chebyshev II de 0,5–40 Hz e janela fixa de 233 amostras. O piloto usa apenas pacientes do treino. A validação orienta seleção e calibração do limiar. O teste fica reservado à avaliação.

| Fase | Script | Trabalho acelerado com CUDA | Trabalho em CPU |
|---|---|---|---|
| 1 | `leitura_dados.py` | Auditoria dos sinais em stream CUDA | HDF5, seleção e partições |
| 2 | `preprocessamento.py` | FFT, Pan-Tompkins, janelas e piloto | Leitura e gravação |
| 3 | `_svd_metodo_a.py` | Alinhamento, SVD, representante e ASVC | Leitura e gravação |
| 4 | `fase4_hankel_btd.py` | NLS Dogleg e PCG em [hankel_btd_torch.py](hankel_btd_torch.py) | Inicialização por exame, XGBoost do piloto e referência do benchmark |
| 5 | `fase5_atributos_analise.py` | Mann-Whitney, Pearson e importância XGBoost | [Geirnaert SVD/MLSVD](geirnaert_svd_mlsvd.py), HRV e consolidação |
| 6 | `fase6_classificacao.py` | Treino XGBoost e distâncias do KNN | SVM, RandomForest, ExtraTrees, GradientBoosting, LightGBM, LogisticRegression, NaiveBayes, métricas e organização da CV |

As buscas de XGBoost em CUDA e de KNN usam um candidato por vez para evitar concorrência na mesma placa. O subespaço de Geirnaert é reajustado dentro das dobras, com mascaramento do mesmo paciente nas similaridades. Os resumos de memória PyTorch excluem as alocações próprias do XGBoost.

## Resultados da comparação

Em 29/12/2026, as seis fases foram concluídas com **DII + V1** em CPU e CUDA (RTX 4060). A [tabela comparativa](../README.md#comparação-concluída) reúne os resultados dos mesmos 9.744 exames, com 6.830 no treino, 1.458 na validação e 1.456 no teste.

O piloto interno ao treino escolheu o posto (5, 17) para B. A Fase 5 selecionou o posto 16 para a MLSVD. A Fase 6 avaliou 40 configurações com nove classificadores no Regime 1 e realizou 108 buscas em 12 configurações no Regime 2, com cinco dobras por paciente. A Fase 6 levou 1 h 41 min 51 s.

| Banco | Tempo de ajuste na Fase 4 | Configuração selecionada | Classificador | F1 teste |
|---|---:|---|---|---:|
| B_rapido | 40 min 24 s | `c_rri_btd7` | RandomForest | 63,31% |
| C_fiel | 49 min 30 s | `c_rri_btd7` | LightGBM | 61,18% |
| C_rapido | 1 min 30 s | `c_rri_btd7` | RandomForest | 61,54% |

Cada banco combina cinco intervalos R-R com sete atributos do otimizador na configuração selecionada. O ajuste de C rápido levou cerca de 1/33 do tempo de C fiel. Em C fiel, 2.338 exames chegaram ao limite de 1.000 iterações sem satisfazer o critério de parada. Os tempos excluem piloto, benchmark e as outras fases.

O maior F1 de validação foi do Método A com `k_rri_svd_all_compact` e LightGBM no Regime 2. O F1 de teste foi de 84,64% antes da calibração e 84,67% com o limiar 0,20 escolhido na validação.

Para consultar a rodada localmente, abra `pipeline_resultados/fase6_classificacao/fase6_resultados_classificacao.csv` e `fase6_resumo.json`. A comparação termina na Fase 6. A auditoria numérica adicional é opcional e não foi executada com o script `auditar_btd.py` nesta rodada.

## Execução no PowerShell do Antigravity

Use a `.venv` do projeto. Para um ambiente novo, instale as dependências da raiz e o monitor de memória com `python -m pip install -r requirements.txt psutil`. A execução em CUDA requer driver NVIDIA e builds de PyTorch e XGBoost com CUDA. Os comandos abaixo apontam explicitamente para a pasta de saída do Windows, mesmo se o terminal tiver variáveis de uma execução anterior.

Escolha uma pasta nova em `PESQUISA_OUTPUT_DIR` para preservar uma rodada anterior. As fases substituem arquivos de mesmo nome no destino selecionado.

### Do zero

```powershell
Set-Location 'D:\Faculdade\AFib-Tensor-ECG-Research'
. .\.venv\Scripts\Activate.ps1
Set-Location .\scripts-windows-vic
$env:PYTHONUTF8 = '1'
$env:PESQUISA_LEADS = 'DII,V1'
$env:PESQUISA_DEVICE = 'cuda'
$env:PESQUISA_OUTPUT_DIR = Join-Path $PWD 'pipeline_resultados'

python leitura_dados.py
if ($LASTEXITCODE) { throw 'Falha na Fase 1' }
python preprocessamento.py
if ($LASTEXITCODE) { throw 'Falha na Fase 2' }
python _svd_metodo_a.py
if ($LASTEXITCODE) { throw 'Falha na Fase 3' }
python fase4_hankel_btd.py --precision mixed --batch-b 64
if ($LASTEXITCODE) { throw 'Falha na Fase 4' }
python fase5_atributos_analise.py
if ($LASTEXITCODE) { throw 'Falha na Fase 5' }
python fase6_classificacao.py
```

### Retomar na Fase 4

Use a mesma pasta da rodada correspondente. Os HDF5 das Fases 2 e 3 precisam de `split_code`, partições por paciente e `x_rep_233` da janela fixa. Os bancos Windows antigos de 80/20 exigem uma nova execução desde a Fase 1.

```powershell
Set-Location 'D:\Faculdade\AFib-Tensor-ECG-Research'
. .\.venv\Scripts\Activate.ps1
Set-Location .\scripts-windows-vic
$env:PYTHONUTF8 = '1'
$env:PESQUISA_LEADS = 'DII,V1'
$env:PESQUISA_DEVICE = 'cuda'
$env:PESQUISA_OUTPUT_DIR = Join-Path $PWD 'pipeline_resultados'
python fase4_hankel_btd.py --precision mixed --batch-b 64
if ($LASTEXITCODE) { throw 'Falha na Fase 4' }
python fase5_atributos_analise.py
if ($LASTEXITCODE) { throw 'Falha na Fase 5' }
python fase6_classificacao.py
```

### Configuração e comparação com Linux

- `PESQUISA_DEVICE` aceita `auto` (padrão, prefere CUDA se o PyTorch a detectar), `cuda` ou `cpu`. A opção `--device` sobrescreve essa variável apenas na Fase 4. Se uma execução CUDA detectar treino XGBoost em CPU nas Fases 5 ou 6, ela informa o problema.
- `PESQUISA_BASE_DIR` seleciona outra pasta da base. `PESQUISA_CPU_THREADS` ajusta o paralelismo. Use caminhos absolutos se trocar de diretório entre as fases.
- Para reproduzir o cenário Linux de uma derivação, use `$env:PESQUISA_LEADS = 'DII'`, uma saída nova e pule a geração da Fase 4. Com duas derivações, use a mesma ordem em todas as fases.
- Para comparar tempo e desempenho, fixe as derivações, precisão, posto de B e parâmetros. Confira os mesmos `exam_id`, `patient_id` e `split_code` após o pré-processamento. Arredondamentos em CPU e GPU podem alterar picos, convergência e árvores. As escolhas do piloto também podem mudar com os tempos medidos.

## Como interpretar a Fase 4

| Banco | Sinal de entrada | R, Lr | Limite | tol_fun | Lote padrão |
|---|---|---|---:|---:|---:|
| `C_fiel` | `x_rep_233` da Fase 3 | 2, 20 | 1000 | 1e-12 | 256 |
| `C_rapido` | `x_rep_233` da Fase 3 | 2, 20 | 150 | 1e-6 | 512 |
| `B_rapido` | Do primeiro ao sexto pico R, inclusive | 5, 17 ou 2, 70 | 150 | 1e-6 | 64 |

O Método C usa a janela fixa de Geirnaert et al. (2018) e a parametrização de Silvan (2026). A Fase 3 já alinha os seis batimentos por correlação cruzada e calcula o representante via SVD. O baseline populacional MLSVD permanece nas Fases 5 e 6. A mistura multiderivada de Oliveira (2020) permite colunas não colineares em C. Duas derivações são uma condição necessária nesse modelo, sem garantir unicidade ou velocidade de convergência em uma classe.

O motor gera fatores normais padrão por exame com semente `[42, exam_id]`. Usa raio inicial igual à norma dos fatores, PCG de até 12 passos por iteração externa, região de confiança Dogleg, `tol_x=1e-6` e compactação a cada 8 iterações. A versão fiel segue os parâmetros indicados para o ajuste em precisão dupla. Não há equivalência numérica demonstrada com Tensorlab. O histórico guarda a função objetivo e o raio após cada tentativa, inclusive rejeições, com zeros após a parada e limite de 150 posições (Braz, 2025, seção 5.3).

- `--device auto` prefere CUDA quando disponível. `--device cuda` exige GPU e `--device cpu` força CPU. O XGBoost do piloto permanece em CPU.
- `--precision mixed` usa FFT e multiplicações longas em float32 nos bancos rápidos. Gramianos, Cholesky, objetivo e escalares do otimizador usam float64. `--precision double` também usa float64 nos produtos longos. C fiel sempre usa float64 no ajuste. A inicialização independe da ordem e do lote, mas o arredondamento dos kernels pode alterar trajetórias.
- `--batch-b` e `--batch-c` definem tetos. O segundo vale para os dois modos C. Em B, janelas agrupadas em faixas de 128 amostras recebem máscaras de comprimento exato e um limite adicional estimado por memória. Em falta de memória CUDA, o lote cai pela metade até um exame. O resumo registra o pico alocado pelo PyTorch em MiB.
- `--allow-1lead` libera o caso exploratório com uma derivação. Para o protocolo principal use `DII,V1` em todas as fases.
- O piloto compara os postos de Cardoso/Braz e Silvan no modo rápido. O XGBoost treina em `pilot_train` e mede F1 e AUC-ROC em `pilot_val` com BTD-7 e RRIs + BTD-7. A combinação decide a elegibilidade por diferenças de até 1 p.p. de F1 e 0,01 de AUC em relação aos máximos. Sem interseção, usa a soma das métricas em porcentagem com tolerância de 2 pontos. Entre elegíveis vence o mais rápido, com desempate por desempenho em tempos até 2% do mínimo. `FORCAR_POSTO_METODO_B` permite fixar um dos pares. `--skip-pilot` usa o par fixado ou (5, 17).
- Com CUDA, o benchmark usa até 64 exames do piloto, os mesmos IDs, postos e limites em CPU e GPU, após aquecimento. `--skip-bench` pula essa etapa. O tempo CPU extrapolado depende da amostra e da ocupação dos lotes. CSVs de etapas puladas em rodadas anteriores podem permanecer no diretório.

### Saídas e comparação

- `fase4b_btd_fiel/` recebe `fase4b_btd_fiel_metodo_C.hdf5` e `fase4b_resumo.json`.
- `fase4c_btd_rapido/` recebe `fase4c_btd_rapido_metodo_B.hdf5`, `fase4c_btd_rapido_metodo_C.hdf5`, `fase4c_resumo.json` e, quando executados, `fase4_piloto_divergencia_btd.csv` e `fase4_benchmark_gpu_cpu.csv`.
- Na Fase 5, com SVD de Hankel desligado, são 19 configurações de base e 7 por banco (40 com os três). Confira `fase5_catalogo_configuracoes.csv`, `fase5_btd_iter_estatisticas.csv` (DP amostral, IQR e percentual no limite), `fase5_mann_whitney_todos.csv` (α = 0,01), `fase5_xgboost_importancia_10fold.csv` e `correlacoes_pearson/`. As análises usam apenas o treino.
- A Fase 6 inclui `c_rri_btd7` e `c_btd7_hist30` de cada banco presente no GridSearchCV. O ranking usa F1 de validação e, no empate, F1 médio da CV. O tempo de extração soma Fase 2 e o ajuste do banco, mais a primeira passagem da Fase 3 apenas para C. O ajuste inclui a preparação dos lotes e transferências, exclui leitura e gravação dos HDF5, piloto e benchmark da Fase 4. Sem resumo compatível, vale a soma de `seg_amortized_s` registrada em `bancos_btd_meta`.
