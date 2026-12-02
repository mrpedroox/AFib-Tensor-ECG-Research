# CODE-15%: a large scale annotated dataset of 12-lead ECGs

**Publicado em:** 9 de junho de 2021 | **Versão:** 1.0.0
**Tipo:** Dataset (Open Access)

**Autores:** Ribeiro, Antônio H.; Paixão, Gabriela M.M.; Lima, Emilly M.; Horta Ribeiro, Manoel; Pinto Filho, Marcelo M.; Gomes, Paulo R.; Oliveira, Derick M.; Meira Jr, Wagner; Schon, Thomas B.; Ribeiro, Antonio Luiz P.

---

## Descrição

Um dataset de ECGs de 12 derivações com anotações. O dataset contém **345.779 exames** de **233.770 pacientes**. Foi obtido por amostragem estratificada do dataset CODE (15% dos pacientes). Os dados foram coletados pela Telehealth Network of Minas Gerais no período entre 2010 e 2016.

Este repositório contém os arquivos `exams.csv` e os arquivos `exams_part{i}.zip` para i = 0, 1, 2, ... 17.

## `exams.csv`

Arquivo de valores separados por vírgula (CSV) contendo as colunas:

| Coluna | Descrição |
|---|---|
| `exam_id` | ID usado para identificar o exame |
| `age` | Idade do paciente em anos no momento do exame |
| `is_male` | Verdadeiro se o paciente é do sexo masculino |
| `nn_predicted_age` | Idade prevista por uma rede neural para o paciente, conforme descrito no artigo "Deep neural network estimated electrocardiographic-age as a mortality predictor" |
| `1dAVb` | Se o paciente tem bloqueio atrioventricular de 1º grau |
| `RBBB` | Se o paciente tem bloqueio de ramo direito |
| `LBBB` | Se o paciente tem bloqueio de ramo esquerdo |
| `SB` | Se o paciente tem bradicardia sinusal |
| `AF` | Se o paciente tem fibrilação atrial |
| `ST` | Se o paciente tem taquicardia sinusal |
| `patient_id` | ID usado para identificar o paciente |
| `normal_ecg` | Verdadeiro se o sistema de anotação automática considera o ECG normal |
| `death` | Verdadeiro se o paciente morre no acompanhamento (follow-up). Disponível apenas no primeiro exame do paciente; os demais exames têm campo vazio |
| `timey` | Se o paciente morreu, é o tempo até a morte; senão, é o tempo de follow-up. Disponível apenas no primeiro exame do paciente; os demais exames têm campo vazio |
| `trace_file` | Identifica em qual arquivo hdf5 está o traçado correspondente ao paciente |

## `exams_part{i}.hdf5`

O arquivo HDF5 contém dois datasets: `tracings` e `exam_id`.

- **`exam_id`**: tensor de dimensão `(N,)` contendo o ID do exame (o mesmo do arquivo csv).
- **`tracings`**: tensor `(N, 4096, 12)` contendo os traçados de ECG na mesma ordem.
  - 1ª dimensão: os diferentes exames;
  - 2ª dimensão: as 4096 amostras do sinal;
  - 3ª dimensão: as 12 derivações do ECG, na seguinte ordem: `{DI, DII, DIII, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6}`.

Os sinais são amostrados a 400 Hz. Alguns sinais originalmente tinham duração de 10 segundos (10 * 400 = 4000 amostras) e outros de 7 segundos (7 * 400 = 2800 amostras). Para que todos tenham o mesmo tamanho (4096 amostras), foram preenchidos com zeros em ambos os lados. Por exemplo, para um sinal de ECG de 7 segundos com 2800 amostras, incluem-se 648 amostras no início e 648 no final, resultando em 4096 amostras salvas no dataset hdf5.

### Leitura em Python

```python
import h5py
import numpy as np

f = h5py.File(path_to_file, 'r')
# Get ids
traces_ids = np.array(self.f['id_exam'])
x = f['signal']
```

O dataset `signal` é grande demais para caber na memória, então não o converta para um array numpy de uma só vez. É possível acessar um trecho dele usando: `x[start:end, :, :]`.

## Origem dos dados

O dataset CODE foi coletado pela Telehealth Network of Minas Gerais (TNMG) no período entre 2010 e 2016. A TNMG é um sistema público de telessaúde que atende 811 dos 853 municípios do estado de Minas Gerais, Brasil. O dataset é descrito em:

> Ribeiro, Antônio H., Manoel Horta Ribeiro, Gabriela M. M. Paixão, Derick M. Oliveira, Paulo R. Gomes, Jéssica A. Canazart, Milton P. S. Ferreira, et al. "Automatic Diagnosis of the 12-Lead ECG Using a Deep Neural Network." *Nature Communications* 11, no. 1 (2020): 1760. https://doi.org/10.1038/s41467-020-15432-4

O dataset CODE 15% é obtido por amostragem estratificada do dataset CODE. Este subconjunto é descrito e usado na avaliação de desempenho de modelo em:

> "Deep neural network estimated electrocardiographic-age as a mortality predictor"
> Emilly M Lima, Antônio H Ribeiro, Gabriela MM Paixão, Manoel Horta Ribeiro, Marcelo M Pinto Filho, Paulo R Gomes, Derick M Oliveira, Ester C Sabino, Bruce B Duncan, Luana Giatti, Sandhi M Barreto, Wagner Meira Jr, Thomas B Schön, Antonio Luiz P Ribeiro. MedRXiv (2021) https://www.doi.org/10.1101/2021.02.19.21251232

O código para reproduzir os experimentos dos dois artigos pode ser encontrado, respectivamente, em:

- https://github.com/antonior92/automatic-ecg-diagnosis
- https://github.com/antonior92/ecg-age-prediction

**Nota sobre autoria:** Antônio H. Ribeiro, Emilly M. Lima e Gabriela M.M. Paixão contribuíram igualmente para este trabalho.

---

## Arquivos

Tamanho total: 46,3 GB

### Pré-visualização de `exams.csv`

| exam_id | age | is_male | nn_predicted_age | 1dAVb | RBBB | LBBB | SB | ST | AF | patient_id | death | timey | normal_ecg |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1169160 | 38 | True | 40.160484 | False | False | False | False | False | False | 523632 | False | 2.098628 | True |
| 2873686 | 73 | True | 67.05944 | False | False | False | False | False | False | 1724173 | False | 6.657529 | False |
| 168405 | 67 | True | 79.62174 | False | False | False | False | False | True | 51421 | False | 4.282188 | False |
| 271011 | 41 | True | 69.75026 | False | False | False | False | False | False | 1737282 | False | 4.038353 | True |
| 384368 | 73 | True | 78.87346 | False | False | False | False | False | False | 331652 | False | 3.786298 | False |
| 2950575 | 61 | True | 70.905174 | False | False | False | False | False | False | 17423 | | | False |
| 1467619 | 33 | False | 48.628563 | False | False | False | False | False | False | 1351337 | False | 1.498629 | False |
| 1537328 | 24 | True | 29.179337 | False | False | False | False | False | False | 1519774 | False | 1.367122 | True |
| 981735 | 82 | True | 82.22461 | False | False | False | False | False | False | 1192754 | False | 2.468491 | False |
| 132538 | 85 | False | 87.51289 | False | False | False | False | False | True | 60291 | | | False |
| 1237983 | 81 | False | 80.735916 | False | False | False | False | False | False | 485601 | False | 1.978081 | False |
| 2854912 | 63 | True | 41.02366 | False | False | False | False | False | False | 1594408 | False | 5.778077 | False |
| 864626 | 72 | False | 64.32823 | False | False | False | False | False | False | 763487 | False | 2.753422 | False |
| 2893691 | 61 | True | 51.417866 | False | False | False | False | False | False | 1727731 | False | 6.109584 | False |
| 1323712 | 57 | True | 58.60163 | False | False | False | False | False | False | 779246 | False | 1.810957 | True |
| 1409062 | 42 | False | 39.22655 | False | False | False | False | False | False | 1669878 | | | True |
| 2976758 | 27 | True | 23.89674 | False | False | False | False | False | False | 754558 | False | 6.380817 | False |
