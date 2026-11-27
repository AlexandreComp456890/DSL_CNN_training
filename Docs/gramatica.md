# DSL YOLO — Manual da linguagem e referência da gramática

**Extensão dos programas:** `.dsl`  
**Área de aplicação:** treinamento, avaliação e comparação de modelos YOLO para **detecção de objetos**  
**Ponto de entrada:** `main.py`

Este documento ensina **como escrever e executar programas na DSL YOLO**. Ele funciona como referência de sintaxe, parâmetros, regras de uso e exemplos para quem deseja utilizar a linguagem.

A apresentação do projeto, sua arquitetura, as bibliotecas utilizadas e o desenvolvimento da implementação ficam no [`README.md`](README.md).

> **Escopo atual:** a DSL permite experimentos de **detecção de objetos** com modelos YOLO. Ela não possui comandos para classificação, segmentação ou criação manual de camadas de redes neurais.

## Sumário

1. [Comece aqui: seu primeiro programa](#1-comece-aqui-seu-primeiro-programa)
2. [Como escrever código na DSL](#2-como-escrever-código-na-dsl)
3. [Referência dos comandos](#3-referência-dos-comandos)
4. [Regras de organização de um programa](#4-regras-de-organização-de-um-programa)
5. [Como preparar os datasets](#5-como-preparar-os-datasets)
6. [Exemplos completos para copiar e adaptar](#6-exemplos-completos-para-copiar-e-adaptar)
7. [Como executar pelo `main.py`](#7-como-executar-pelo-mainpy)
8. [Gramática formal da linguagem](#8-gramática-formal-da-linguagem)
9. [Mensagens de erro e dúvidas frequentes](#9-mensagens-de-erro-e-dúvidas-frequentes)
10. [Limites e cuidados de uso](#10-limites-e-cuidados-de-uso)

---

## 1. Comece aqui: seu primeiro programa

Um programa `.dsl` descreve **o que deve ser treinado, com quais dados e configurações, como será avaliado e qual relatório será produzido**. Não é necessário escrever chamadas da biblioteca de treinamento em Python.

Crie um arquivo chamado `Code/meu_primeiro_yolo.dsl` e escreva:

```dsl
# Treinamento simples de deteccao de objetos
TASK detection;

DATASET path="datasets/coco8" format=yolo yaml="data.yaml";

MODEL name=yolo version=11 size=n pretrained=true;

TRAIN epochs=1 batch=2 imgsz=320;

EVALUATE validation;

REPORT format=xlsx path="outputs/meu_primeiro_yolo.xlsx";
```

**O que esse programa solicita?**

| Instrução | Significado |
|---|---|
| `TASK` | Define detecção de objetos como tarefa. |
| `DATASET` | Usa um conjunto de dados YOLO que já possui `data.yaml`. |
| `MODEL` | Seleciona YOLO11 Nano com pesos pré-treinados. |
| `TRAIN` | Define uma época, lotes de duas imagens e tamanho `320`. Como `device` não foi informado, o dispositivo é selecionado automaticamente pelo backend. |
| `EVALUATE` | Solicita métricas sobre o conjunto de validação. |
| `REPORT` | Solicita um relatório Excel com os resultados disponíveis. |

Para verificar se o programa está escrito corretamente, abra o terminal na **raiz do projeto** e execute:

```powershell
python main.py Code/meu_primeiro_yolo.dsl --check
```

Para efetivamente preparar os dados e iniciar o treinamento:

```powershell
python main.py Code/meu_primeiro_yolo.dsl --run
```

> **Importante:** `--check` verifica a linguagem sem treinar. `--run` executa operações reais, pode consumir tempo e recursos e, com pesos pré-treinados, pode precisar baixar arquivos. Antes de executar, confira se o dataset existe.

---

## 2. Como escrever código na DSL

### 2.1. Estrutura das instruções

Um arquivo `.dsl` contém uma ou mais instruções. Cada instrução começa por um **comando reservado** e termina obrigatoriamente com **ponto e vírgula** (`;`).

A forma mais comum é:

```text
COMANDO parametro=valor parametro=valor;
```

Por exemplo:

```dsl
TRAIN epochs=10 batch=4 imgsz=640;
```

Nesse exemplo, `TRAIN` é o comando, `epochs`, `batch` e `imgsz` são parâmetros, `=` associa cada parâmetro ao seu valor e `;` encerra a instrução. **Não são usadas vírgulas entre os parâmetros.**

Duas instruções possuem sintaxe especial, sem `=`:

```dsl
TASK detection;
EVALUATE validation;
```

A instrução `TRAIN` também aceita a forma sem parâmetros:

```dsl
TRAIN;
```

Nesse caso, as opções de treinamento omitidas usam os padrões definidos pelo ambiente de execução, que podem variar conforme a versão instalada das dependências. Para experiências reproduzíveis, prefira informar explicitamente as opções importantes, especialmente `epochs`.

### 2.2. Quebras de linha e espaços

É possível dividir uma instrução em várias linhas, desde que o `;` apareça ao final:

```dsl
MODEL name=yolo
      version=11
      size=n
      pretrained=true;
```

As duas formas abaixo são equivalentes:

```dsl
TRAIN epochs=1 batch=2 imgsz=320;
```

```dsl
TRAIN epochs=1
      batch=2
      imgsz=320;
```

### 2.3. Comentários

A DSL aceita comentários iniciados por `#` ou `//`, até o fim da linha:

```dsl
# Este comentario ocupa uma linha inteira
TASK detection;

MODEL name=yolo version=11 size=n; // Modelo Nano
```

Comentários servem para documentar o código e não alteram a configuração do experimento.

### 2.4. Tipos de valores

| Tipo | Exemplos | Uso comum |
|---|---|---|
| Inteiro | `1`, `8`, `320`, `-2` | Versão, épocas, lote e índice de dispositivo. |
| Decimal | `0.7`, `0.25`, `1e-3` | Proporções e taxa de aprendizado. |
| Texto entre aspas duplas | `"datasets/coco8"`, `"data.yaml"` | Caminhos e listas de versões. |
| Identificador | `yolo`, `cpu`, `validation`, `xlsx` | Nomes de opções fixas. |
| Booleano | `true`, `false` | Ativar ou desativar pesos pré-treinados. |

Um valor ser reconhecido pela linguagem **não significa que ele seja permitido para todos os parâmetros**. Por exemplo, `version=99` é um inteiro válido, mas não é uma versão YOLO aceita.

### 2.5. Regras de escrita importantes

- Os comandos são **sensíveis a maiúsculas e minúsculas**: use `MODEL`, não `model`.
- Use `true` e `false` em minúsculas.
- Caminhos devem ficar entre **aspas duplas**: `path="datasets/coco8"`.
- Use caminhos relativos com `/` mesmo no Windows. Exemplo: `"datasets/coco8"`.
- Listas de versões do `COMPARE` também ficam entre aspas: `versions="8,11"`.
- Não repita um mesmo parâmetro na instrução: `TRAIN epochs=1 epochs=2;` é inválido.
- Não utilize chaves `{}`, parênteses ou vírgulas para separar parâmetros.

### 2.6. Os oito comandos disponíveis

| Comando | Finalidade | Obrigatoriedade |
|---|---|---|
| `TASK` | Define a tarefa. | Obrigatório |
| `DATASET` | Informa os dados. | Obrigatório |
| `SPLIT` | Divide um dataset ainda não separado. | Obrigatório apenas para datasets sem YAML |
| `MODEL` | Seleciona o modelo YOLO. | Obrigatório |
| `TRAIN` | Configura o treinamento. | Obrigatório |
| `EVALUATE` | Solicita avaliação. | Opcional; exigido por `COMPARE` |
| `COMPARE` | Compara duas ou mais versões. | Opcional |
| `REPORT` | Exporta os resultados. | Opcional |

Cada comando pode ser declarado **no máximo uma vez** por programa.

---

## 3. Referência dos comandos

Esta seção apresenta a **sintaxe de uso**, os parâmetros aceitos e os comportamentos esperados de cada comando.

### 3.1. `TASK` — definir a tarefa

**Sintaxe:**

```dsl
TASK detection;
```

A única tarefa suportada atualmente é `detection` (detecção de objetos). A palavra vem imediatamente após `TASK`, sem `=`.

| Exemplo | Resultado |
|---|---|
| `TASK detection;` | Válido. |
| `TASK classification;` | Inválido: tarefa não suportada. |
| `TASK tipo=detection;` | Inválido: sintaxe incorreta para `TASK`. |

### 3.2. `DATASET` — selecionar os dados

**Sintaxe para dataset já dividido:**

```dsl
DATASET path="datasets/coco8" format=yolo yaml="data.yaml";
```

**Sintaxe para dataset que será dividido:**

```dsl
DATASET path="datasets/objetos" format=yolo classes="classes.txt";
```

| Parâmetro | Obrigatório? | Valor esperado |
|---|---|---|
| `path` | Sim | Texto não vazio com o caminho do dataset. |
| `format` | Não | `yolo`. Se omitido, o formato considerado é YOLO. |
| `yaml` | Condicional | Nome de um arquivo `.yaml` ou `.yml` de um dataset já dividido. |
| `classes` | Condicional | Nome do arquivo de classes de um dataset ainda não dividido. |

**Escolha exatamente uma forma de informar o dataset:**

- **Com `yaml`**: o dataset já define os conjuntos `train` e `val`. Não use `SPLIT`.
- **Com `classes`**: o dataset será dividido pela DSL. Inclua um comando `SPLIT` após `DATASET`.

Não informe `yaml` e `classes` juntos.

**Como são interpretados os caminhos:**

- `DATASET path="datasets/objetos"` aponta para uma pasta relativa à raiz do projeto.
- `yaml="data.yaml"` e `classes="classes.txt"` apontam para arquivos relativos à pasta informada em `path`.

O exemplo `datasets/coco8` pressupõe que essa pasta esteja disponível no projeto. A validação `--check` não confirma a existência física das imagens e anotações.

### 3.3. `SPLIT` — dividir um dataset

**Sintaxe:**

```dsl
SPLIT train=0.7 validation=0.2 test=0.1 seed=42;
```

O comando só pode ser usado quando `DATASET` fornece `classes`, sem `yaml`.

| Parâmetro | Obrigatório? | Regra |
|---|---|---|
| `train` | Sim | Proporção entre `0` e `1`, sem incluir os extremos. |
| `validation` | Sim | Proporção entre `0` e `1`, sem incluir os extremos. |
| `test` | Não | Se informado, proporção entre `0` e `1`, sem incluir os extremos. |
| `seed` | Não | Inteiro maior ou igual a zero, para controlar o sorteio. |

A soma das proporções deve ser **1**, respeitada uma pequena tolerância numérica.

**Com teste:**

```dsl
SPLIT train=0.7 validation=0.2 test=0.1 seed=42;
```

**Sem teste:**

```dsl
SPLIT train=0.8 validation=0.2 seed=42;
```

Se você quiser escrever `EVALUATE test;`, o conjunto `test` precisa existir. Sem esse conjunto, use `EVALUATE validation;`.

Durante a execução, a divisão gera uma cópia organizada dos dados em `outputs/datasets_preparados/`, preservando os arquivos originais. Uma divisão anterior não é sobrescrita automaticamente. Proporções que produzam um conjunto vazio também podem impedir a preparação do dataset.

### 3.4. `MODEL` — escolher um modelo YOLO

**Sintaxe:**

```dsl
MODEL name=yolo version=11 size=n pretrained=true backend=ultralytics;
```

| Parâmetro | Obrigatório? | Valores aceitos |
|---|---|---|
| `name` | Sim | `yolo` |
| `version` | Sim | `5`, `8`, `11`, `12` ou `26` |
| `size` | Sim | `n`, `s`, `m`, `l` ou `x` |
| `pretrained` | Não | `true` (padrão) ou `false` |
| `backend` | Não | `ultralytics` |

**Tamanhos disponíveis:**

| Valor | Nome | Característica geral |
|---|---|---|
| `n` | Nano | Menor porte; normalmente mais leve. |
| `s` | Small | Pequeno porte. |
| `m` | Medium | Porte intermediário. |
| `l` | Large | Maior porte. |
| `x` | Extra Large | Porte elevado; normalmente exige mais recursos. |

**Pesos pré-treinados:**

- `pretrained=true` seleciona arquivos de pesos `.pt`.
- `pretrained=false` seleciona arquivos de definição `.yaml` para inicialização sem pesos pré-treinados.

Exemplos de nomes solicitados pela linguagem:

| Configuração | Arquivo |
|---|---|
| `version=5 size=n pretrained=true` | `yolov5nu.pt` |
| `version=8 size=n pretrained=true` | `yolov8n.pt` |
| `version=11 size=n pretrained=true` | `yolo11n.pt` |
| `version=12 size=n pretrained=true` | `yolo12n.pt` |
| `version=26 size=n pretrained=true` | `yolo26n.pt` |
| `version=11 size=n pretrained=false` | `yolo11n.yaml` |

Esses nomes são selecionados conforme a configuração do programa. A disponibilidade do arquivo e sua compatibilidade com a versão instalada do Ultralytics precisam ser confirmadas na execução.

### 3.5. `TRAIN` — configurar o treinamento

**Sintaxe:**

```dsl
TRAIN epochs=10 batch=4 imgsz=640 optimizer=adamw device=cpu seed=42;
```

Também é permitido:

```dsl
TRAIN;
```

| Parâmetro | Obrigatório? | Tipo e restrição | Para que serve |
|---|---|---|---|
| `epochs` | Não | Inteiro positivo | Quantidade máxima de épocas solicitadas. |
| `batch` | Não | Inteiro positivo | Quantidade de imagens por lote. |
| `imgsz` | Não | Inteiro positivo | Tamanho da imagem de entrada. |
| `optimizer` | Não | Ver lista abaixo | Algoritmo de otimização. |
| `lr` | Não | Número positivo | Taxa inicial de aprendizado. |
| `device` | Não | Inteiro não negativo ou texto não vazio | Dispositivo para treinamento. Quando omitido, a escolha fica com o Ultralytics. |
| `seed` | Não | Inteiro maior ou igual a zero | Semente de aleatoriedade. |
| `patience` | Não | Inteiro positivo | Paciência para parada antecipada. |

**Otimizadores aceitos:** `auto`, `sgd`, `adam`, `adamw`, `rmsprop`, `nadam`, `radam`. O nome do otimizador não diferencia maiúsculas e minúsculas.

**Seleção automática de CPU ou GPU**

O parâmetro `device` é **opcional**. Quando não é informado, a DSL **não força CPU nem GPU**: ela deixa o Ultralytics escolher o dispositivo. Na configuração padrão de treinamento, ele usa a **primeira GPU CUDA disponível** (`device=0`) ou, caso não haja uma GPU CUDA utilizável, a **CPU**.

```dsl
# Recomendado para quem nao sabe qual placa de video possui
TRAIN epochs=10 batch=4 imgsz=640 optimizer=auto;
```

| Forma de escrever na DSL | Comportamento |
|---|---|
| `TRAIN epochs=10;` | Seleção automática pelo Ultralytics: CUDA disponível → primeira GPU; caso contrário → CPU. |
| `TRAIN epochs=10 device=cpu;` | Usa a CPU, mesmo que exista GPU compatível. |
| `TRAIN epochs=10 device=0;` | Solicita a primeira GPU CUDA (índice 0). |
| `TRAIN epochs=10 device=1;` | Solicita a segunda GPU CUDA (índice 1), quando existir. |
| `TRAIN epochs=10 device=mps;` | Solicita aceleração MPS em ambiente Apple compatível. |

**Importante:** `optimizer=auto` escolhe o otimizador, **não** o dispositivo. Omitir o parâmetro `device` é diferente de escrever `device=auto`. Para a seleção automática padrão, **simplesmente não escreva `device`**. `device=0` solicita uma GPU específica e pode provocar erro se o PyTorch não tiver CUDA disponível; nesse caso, omitir `device` permite que a execução utilize a CPU. Ter uma placa de vídeo instalada não basta: o **PyTorch, os drivers e o ambiente** precisam oferecer suporte ao acelerador.

A seleção é feita pelo **Ultralytics/PyTorch durante a execução**, não por um comando especial da DSL. No terminal, as mensagens de inicialização do treinamento indicam o dispositivo usado. O comportamento detalhado depende das versões instaladas das bibliotecas. A documentação oficial do Ultralytics descreve a [seleção de dispositivo no treinamento](https://docs.ultralytics.com/modes/train).

A DSL verifica o tipo de `device`, mas não garante que o dispositivo escolhido exista na máquina. `lr` é traduzido para a taxa inicial de aprendizado do treinamento; quando `optimizer=auto`, o algoritmo pode escolher outra taxa.

> **Boa prática:** para um primeiro teste, use `epochs=1`, `size=n` no `MODEL` e `imgsz=320` no `TRAIN`. Se quiser portabilidade entre computadores, omita `device`; se quiser garantir o uso do processador, informe `device=cpu`.

### 3.6. `EVALUATE` — avaliar o modelo

**Sintaxe:**

```dsl
EVALUATE validation;
```

Ou, se houver um conjunto de teste:

```dsl
EVALUATE test;
```

O comando solicita uma avaliação após o treinamento. Ele é **opcional** em programas de um único modelo, mas **obrigatório quando existe `COMPARE`**.

| Valor | Conjunto utilizado |
|---|---|
| `validation` | Conjunto de validação (`val` no formato YOLO). |
| `test` | Conjunto de teste, se definido nos dados. |

**Métricas de avaliação:**

| Métrica | O que indica |
|---|---|
| `mAP50` | Precisão média das detecções com limiar de IoU 0,50. |
| `mAP50-95` | Média sobre limiares de IoU de 0,50 a 0,95. |
| `precision` | Proporção de detecções positivas que estão corretas. |
| `recall` | Proporção de objetos existentes que foram encontrados. |

`EVALUATE` mede o desempenho do modelo. Ele **não é a mesma coisa** que a opção `--check` do `main.py`, que verifica a escrita e as regras do programa `.dsl`.

### 3.7. `COMPARE` — comparar versões YOLO

**Sintaxe:**

```dsl
COMPARE versions="5,8,11,12,26";
```

O único parâmetro é `versions`, que recebe uma **string com versões separadas por vírgula**.

Regras obrigatórias:

1. Informar **no mínimo duas versões distintas**.
2. Utilizar apenas as versões `5`, `8`, `11`, `12` e `26`.
3. Não repetir versões.
4. Incluir a versão definida no comando `MODEL`.
5. Escrever `EVALUATE validation;` ou `EVALUATE test;` antes de `COMPARE`.

**Exemplo válido:**

```dsl
MODEL name=yolo version=11 size=n;
TRAIN epochs=1;
EVALUATE validation;
COMPARE versions="8,11";
```

As quatro linhas acima exemplificam a combinação de comandos; em um programa executável, adicione também `TASK` e `DATASET`.

`COMPARE` **não compara apenas arquivos já existentes**: ele solicita treinamento e avaliação das versões informadas, de maneira sequencial, utilizando as opções de porte e de treinamento do programa.

**Atenção à sintaxe:**

```dsl
COMPARE versions="8,11";  // Correto
```

```dsl
COMPARE versions=8,11;    // Incorreto: faltam aspas
```

### 3.8. `REPORT` — exportar os resultados

**Excel:**

```dsl
REPORT format=xlsx path="outputs/comparacao.xlsx";
```

**JSON:**

```dsl
REPORT format=json path="outputs/comparacao.json";
```

| Parâmetro | Obrigatório? | Regra |
|---|---|---|
| `format` | Sim | `xlsx` ou `json` |
| `path` | Sim | Texto com caminho e extensão correspondente ao formato. |

O caminho de saída relativo é interpretado a partir da raiz do projeto. O relatório precisa ser salvo **dentro do projeto**.

| Formato | Resultado |
|---|---|
| `xlsx` | Planilha de resultados, com formatação visual, explicação das métricas e gráficos quando disponíveis. O gerador também pode salvar gráficos PNG em `outputs/graficos/`. |
| `json` | Arquivo com resultados estruturados para leitura por outros programas. |

O formato `csv` **não é aceito** pelo comando `REPORT`. O arquivo interno `results.csv` que pode ser produzido durante o treinamento não é um relatório solicitado pela DSL.

Apenas **um** `REPORT` pode aparecer por programa. Se a avaliação não tiver sido solicitada, o relatório usa somente os dados disponíveis, sem inventar métricas.

---

## 4. Regras de organização de um programa

Além da sintaxe, a DSL verifica as **dependências entre comandos**.

### 4.1. Ordem recomendada e exigida pelo uso

```text
TASK
  |
DATASET
  |
SPLIT       (somente para dataset sem YAML)
  |
MODEL
  |
TRAIN
  |
EVALUATE    (opcional; exigido por COMPARE)
  |
COMPARE     (opcional)
  |
REPORT      (opcional)
```

Use essa sequência ao escrever programas. A análise de regras da linguagem impede declarações fora das relações de ordem exigidas.

### 4.2. Regras essenciais

- `TASK`, `DATASET`, `MODEL` e `TRAIN` devem aparecer **uma vez cada**.
- `SPLIT` é necessário quando `DATASET` informa `classes` em vez de `yaml`.
- `SPLIT` é proibido quando `DATASET` já informa `yaml`.
- `EVALUATE` é necessário para utilizar `COMPARE`.
- `COMPARE` deve vir após `EVALUATE` e conter a versão do `MODEL`.
- `REPORT`, quando usado, deve ficar após os comandos de treinamento e resultados aplicáveis.
- Não é permitido repetir comandos nem parâmetros dentro do mesmo comando.
- Um programa não precisa conter todos os oito comandos para ser válido.

### 4.3. O que é considerado válido?

Existem duas verificações diferentes:

**Validade da linguagem:** as instruções possuem a sintaxe correta, os parâmetros conhecidos e as relações de uso são respeitadas.

**Possibilidade de execução:** o dataset existe, seus arquivos são válidos, o dispositivo de processamento está disponível e o ambiente consegue carregar e treinar os modelos selecionados.

Um programa pode passar no `--check` e ainda assim apresentar erro no `--run` se, por exemplo, o caminho do dataset estiver incorreto.

---

## 5. Como preparar os datasets

A linguagem utiliza anotações no **formato YOLO de detecção de objetos**. Existem duas maneiras principais de fornecer os dados.

### 5.1. Dataset que já possui `data.yaml`

Exemplo de organização:

```text
datasets/
└── coco8/
    ├── data.yaml
    ├── images/
    │   ├── train/
    │   └── val/
    └── labels/
        ├── train/
        └── val/
```

Exemplo ilustrativo de `data.yaml` para um dataset próprio com duas classes:

```yaml
path: .
train: images/train
val: images/val
names:
  0: pessoa
  1: carro
```

O conteúdo do `data.yaml` deve corresponder ao **dataset real utilizado**. O exemplo de duas classes acima **não representa o arquivo de classes do COCO8**, que possui outras categorias.

Na DSL:

```dsl
DATASET path="datasets/coco8" format=yolo yaml="data.yaml";
```

Se quiser avaliar sobre o conjunto de teste (`EVALUATE test;`), ele deverá existir e ser definido no dataset.

### 5.2. Dataset sem divisões prontas

Exemplo de organização:

```text
datasets/
└── objetos/
    ├── classes.txt
    ├── images/
    │   ├── imagem_01.jpg
    │   ├── imagem_02.jpg
    │   └── ...
    └── labels/
        ├── imagem_01.txt
        ├── imagem_02.txt
        └── ...
```

O arquivo `classes.txt` contém uma classe por linha, na ordem de seus índices:

```text
pessoa
carro
```

Nesse caso, a anotação `0` significa `pessoa` e `1` significa `carro`.

Um arquivo de label YOLO possui linhas com o formato:

```text
indice_da_classe centro_x centro_y largura altura
```

Por exemplo:

```text
0 0.50 0.50 0.40 0.30
```

O exemplo indica um objeto da classe `0` com centro em `(0.50, 0.50)`, largura `0.40` e altura `0.30`. As coordenadas são normalizadas de `0` a `1`.

Na DSL:

```dsl
DATASET path="datasets/objetos" format=yolo classes="classes.txt";
SPLIT train=0.7 validation=0.2 test=0.1 seed=42;
```

**Requisitos práticos:** imagens devem ser legíveis; os índices de classe devem existir; labels precisam respeitar o formato YOLO; e não deve haver um arquivo de label sem imagem correspondente. Uma imagem sem arquivo de label pode representar um fundo sem objetos.

---

## 6. Exemplos completos para copiar e adaptar

Os três exemplos a seguir demonstram usos diferentes. Cada exemplo é um **programa independente** e deve ser salvo em seu próprio arquivo `.dsl` dentro de `Code/`.

### 6.1. Exemplo A — treinamento simples com Excel

**Arquivo:** `Code/treino_simples.dsl`

```dsl
# Treina e avalia somente o YOLO11 Nano
TASK detection;

DATASET path="datasets/coco8" format=yolo yaml="data.yaml";

MODEL name=yolo version=11 size=n pretrained=true;

TRAIN epochs=1 batch=2 imgsz=320 optimizer=auto;

EVALUATE validation;

REPORT format=xlsx path="outputs/treino_simples.xlsx";
```

**Quando usar:** para verificar a execução completa com um único modelo, sem a duração de uma comparação entre versões. Como o exemplo omite `device`, o Ultralytics seleciona automaticamente CPU ou GPU compatível.

### 6.2. Exemplo B — comparação de cinco versões com Excel

**Arquivo:** `Code/trainYolo.dsl`

```dsl
# Compara cinco versoes YOLO utilizando o mesmo dataset
TASK detection;

DATASET path="datasets/coco8" format=yolo yaml="data.yaml";

MODEL name=yolo version=11 size=n pretrained=true backend=ultralytics;

TRAIN epochs=1 batch=2 imgsz=320 optimizer=auto seed=42;

EVALUATE validation;

COMPARE versions="5,8,11,12,26";

REPORT format=xlsx path="outputs/trainYolo.xlsx";
```

**Quando usar:** para obter métricas e tempos de diferentes versões com configurações equivalentes. **Esse programa executa cinco treinamentos reais** quando iniciado com `--run`. O dispositivo também é escolhido automaticamente porque `device` foi omitido.

### 6.3. Exemplo C — divisão de dataset e relatório JSON

**Arquivo:** `Code/treino_com_split.dsl`

```dsl
# Exige um dataset proprio na pasta datasets/objetos
TASK detection;

DATASET path="datasets/objetos" format=yolo classes="classes.txt";

SPLIT train=0.7 validation=0.2 test=0.1 seed=42;

MODEL name=yolo version=8 size=n pretrained=true;

TRAIN epochs=1 batch=2 imgsz=320 device=cpu;

EVALUATE test;

REPORT format=json path="outputs/treino_com_split.json";
```

**Quando usar:** para datasets ainda não divididos em treino, validação e teste. O diretório `datasets/objetos` e o arquivo `classes.txt` precisam existir antes da execução real.

---

## 7. Como executar pelo `main.py`

O arquivo **`main.py` é a entrada oficial para utilizar a DSL**. Ele recebe o arquivo `.dsl`, reconhece sua escrita, verifica as regras da linguagem e, quando solicitado, executa as operações descritas. **Não é necessário executar arquivos internos do projeto individualmente.**

Os comandos abaixo devem ser utilizados no terminal, a partir da **raiz do projeto**.

### 7.1. Abrir o menu interativo

```powershell
python main.py
```

No menu principal, escolha a opção de **programas da pasta `Code/`**. O sistema lista os arquivos `.dsl` encontrados e permite selecionar um deles.

Após selecionar o programa, você pode escolher:

| Opção do menu do programa | Operação |
|---|---|
| `1` | Mostrar os tokens reconhecidos. |
| `2` | Mostrar a árvore sintática (AST). |
| `3` | Validar a escrita e as regras da DSL. |
| `4` | Mostrar o plano de execução, sem treinar. |
| `5` | Executar o treinamento real (solicita confirmação). |
| `0` | Voltar à lista de arquivos. |

O menu principal também oferece acesso aos testes automatizados. Esses recursos são opcionais para quem quer apenas escrever e executar programas `.dsl`.

### 7.2. Executar um arquivo diretamente

Não é obrigatório passar pelo menu. Você também pode fornecer o caminho do programa:

| Comando | Resultado | Treina? |
|---|---|---|
| `python main.py Code/trainYolo.dsl --tokens` | Mostra os tokens da entrada. | Não |
| `python main.py Code/trainYolo.dsl --ast` | Mostra a AST, após validação da linguagem. | Não |
| `python main.py Code/trainYolo.dsl --check` | Verifica a sintaxe e as regras semânticas. | Não |
| `python main.py Code/trainYolo.dsl` | Mostra um resumo do experimento planejado. | Não |
| `python main.py Code/trainYolo.dsl --run` | Prepara dados, treina, avalia e gera relatório se solicitado. | **Sim** |

**Fluxo de uso recomendado:** primeiro `--check`, depois o planejamento e, somente quando estiver tudo configurado, `--run`.

### 7.3. Onde ficam os resultados?

Os nomes exatos dependem da configuração e podem receber sufixos para evitar sobrescrita.

| Resultado | Local habitual |
|---|---|
| Excel ou JSON solicitado por `REPORT` | Caminho indicado em `REPORT path="..."`. |
| Gráficos PNG do relatório Excel | `outputs/graficos/`. |
| Dados preparados por `SPLIT` | `outputs/datasets_preparados/`. |
| Treinamentos, pesos e arquivos auxiliares | `outputs/treinamentos/`. |
| Resultados de avaliação | `outputs/avaliacoes/`. |

Esses arquivos só estarão disponíveis quando as respectivas etapas da execução tiverem sido concluídas com sucesso.

---

## 8. Gramática formal da linguagem

Abaixo está a gramática das **estruturas sintáticas** da DSL em notação BNF. Ela é útil para consultar quais formatos de instrução são reconhecidos.

### 8.1. Como ler a BNF

| Notação | Significado |
|---|---|
| `<programa>` | Não terminal: estrutura definida por outra produção. |
| `::=` | “É formado por”. |
| `\|` | Alternativa: “ou”. |
| `TASK`, `ID`, `CTE_INT` | Tokens reconhecidos na entrada. |

### 8.2. Produções

```bnf
<programa> ::= <instrucoes>

<instrucoes> ::= <instrucao>
              | <instrucoes> <instrucao>

<instrucao> ::= <comando_task>
              | <comando_dataset>
              | <comando_split>
              | <comando_model>
              | <comando_train>
              | <comando_evaluate>
              | <comando_compare>
              | <comando_report>

<comando_task> ::= TASK ID PONTO_VIRGULA

<comando_dataset> ::= DATASET <parametros> PONTO_VIRGULA

<comando_split> ::= SPLIT <parametros> PONTO_VIRGULA

<comando_model> ::= MODEL <parametros> PONTO_VIRGULA

<comando_train> ::= TRAIN <parametros> PONTO_VIRGULA
                  | TRAIN PONTO_VIRGULA

<comando_evaluate> ::= EVALUATE ID PONTO_VIRGULA

<comando_compare> ::= COMPARE <parametros> PONTO_VIRGULA

<comando_report> ::= REPORT <parametros> PONTO_VIRGULA

<parametros> ::= <parametro>
               | <parametros> <parametro>

<parametro> ::= ID IGUAL <valor>

<valor> ::= CTE_INT
          | CTE_FLOAT
          | CTE_STRING
          | ID
          | TRUE
          | FALSE
```

### 8.3. Tokens reconhecidos

| Token | Exemplo |
|---|---|
| `TASK`, `DATASET`, `SPLIT`, `MODEL`, `TRAIN`, `EVALUATE`, `COMPARE`, `REPORT` | Comandos reservados. |
| `ID` | `epochs`, `yolo`, `validation`, `cpu`. |
| `CTE_INT` | `11`, `0`, `-2`. |
| `CTE_FLOAT` | `0.7`, `.5`, `1e-3`. |
| `CTE_STRING` | `"data.yaml"`, `"5,8,11"`. |
| `TRUE`, `FALSE` | `true`, `false`. |
| `IGUAL` | `=`. |
| `PONTO_VIRGULA` | `;`. |

A gramática descreve a **forma** das instruções. As regras descritas nas seções [3](#3-referência-dos-comandos) e [4](#4-regras-de-organização-de-um-programa) determinam **quais valores e combinações são permitidos**.

Por exemplo, a estrutura `MODEL name=yolo version=99 size=n;` pode ser reconhecida sintaticamente, mas é rejeitada porque a versão `99` não é suportada. Parâmetros duplicados também são rejeitados durante a interpretação sintática dos parâmetros.

---

## 9. Mensagens de erro e dúvidas frequentes

### 9.1. Exemplos de erros

| Código ou situação | Problema | Como corrigir |
|---|---|---|
| `TRAIN epochs=10` | Falta `;` no final. | `TRAIN epochs=10;` |
| `TRAIN epochs 10;` | Falta `=`. | `TRAIN epochs=10;` |
| `TASK classification;` | Tarefa não suportada. | Use `TASK detection;`. |
| `MODEL name=yolo version=99 size=n;` | Versão não suportada. | Use `5`, `8`, `11`, `12` ou `26`. |
| `TRAIN epochs=1 epochs=2;` | Parâmetro repetido. | Informe `epochs` uma só vez. |
| `COMPARE versions=8,11;` | A lista precisa estar entre aspas. | `COMPARE versions="8,11";` |
| `COMPARE versions="8,11";` sem `EVALUATE` | Falta avaliação antes da comparação. | Adicione `EVALUATE validation;` antes de `COMPARE`. |
| `DATASET` com `yaml` e `SPLIT` | Duas formas incompatíveis de divisão. | Mantenha `yaml` **ou** use `classes` com `SPLIT`. |
| `REPORT format=csv path="saida.csv";` | CSV não é formato aceito. | Use `xlsx` ou `json`. |
| `--check` passa, mas `--run` falha | Dataset, pesos ou recursos indisponíveis. | Confira os caminhos e o ambiente de execução. |

### 9.2. Perguntas frequentes

**Posso usar `.dcl` em vez de `.dsl`?**  
A convenção da linguagem é **`.dsl`**, inclusive para os arquivos exibidos pelo menu. Use essa extensão para manter o projeto padronizado.

**Posso escrever `train` em letras minúsculas?**  
Não. Os nomes dos comandos reservados devem ser escritos em maiúsculas, como `TRAIN`.

**Posso colocar dois comandos `REPORT`?**  
Não. Cada programa aceita no máximo um `REPORT`, escolhendo `xlsx` ou `json`.

**Por que preciso de `EVALUATE` para usar `COMPARE`?**  
Porque a comparação utiliza as métricas de avaliação produzidas pelos modelos. Sem avaliação, a configuração de comparação é rejeitada.

**Posso usar `SPLIT` no COCO8 com `data.yaml`?**  
Não. Quando há `yaml`, as divisões já são descritas pelo dataset. Use `SPLIT` somente com um dataset bruto informado por `classes`.

**O que acontece se eu não informar `epochs`?**  
O treinamento usa os padrões da versão instalada do ambiente. Para controlar a duração, especifique `epochs` explicitamente.

**Preciso saber qual placa de vídeo tenho para treinar?**  
Não. Basta **omitir `device`** no `TRAIN`: o Ultralytics tentará usar a primeira GPU CUDA disponível e, caso contrário, utilizará a CPU. Se você informar `device=0`, porém, a execução exigirá uma GPU CUDA acessível. Veja a [tabela de dispositivos](#35-train--configurar-o-treinamento).

**Preciso escrever `device=auto`?**  
Não. O modo de seleção automática padrão é ativado **pela ausência do parâmetro** `device`.

**`--check` faz o treinamento?**  
Não. Para executar o experimento, utilize `--run` pelo `main.py`.

---

## 10. Limites e cuidados de uso

- A linguagem oferece somente a tarefa **`detection`**.
- As versões YOLO configuráveis são **5, 8, 11, 12 e 26**, nos tamanhos `n`, `s`, `m`, `l` e `x`.
- O formato de dataset aceito é **YOLO**. As anotações e as classes devem estar corretas.
- O comando `REPORT` oferece **XLSX ou JSON**, não CSV.
- `COMPARE` inicia treinamentos reais para cada versão informada quando se utiliza `--run`.
- O dispositivo é escolhido automaticamente quando `TRAIN` não informa `device`; o uso de GPU depende do PyTorch, drivers e hardware compatíveis.
- Nem todos os modelos, dispositivos ou arquivos de pesos estarão necessariamente disponíveis na versão local do Ultralytics.
- O COCO8, com poucas imagens e treinamento curto, serve para demonstrar o funcionamento. Seus resultados não devem ser tratados como uma comparação científica conclusiva entre modelos.
- Antes de iniciar um experimento longo, verifique o programa com `--check` e confira o planejamento pelo `main.py`.

---

**Onde continuar?** Para configurar experimentos, consulte a [referência dos comandos](#3-referência-dos-comandos). Para executar, siga a seção [Como executar pelo `main.py`](#7-como-executar-pelo-mainpy). Para conhecer o desenvolvimento e a organização do projeto, consulte o [`README.md`](README.md).
