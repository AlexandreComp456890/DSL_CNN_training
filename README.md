# DSL CNN Training — Linguagem para experimentos com YOLO

**DSL CNN Training** é um projeto em Python que implementa uma **linguagem específica de domínio (DSL)** para configurar e executar experimentos de **detecção de objetos** com modelos YOLO. Em vez de escrever um script Python para cada experimento, o usuário descreve o dataset, o modelo, o treinamento, a avaliação e o relatório em um arquivo de texto com extensão `.dsl`.

O projeto utiliza **PLY** na implementação das análises léxica e sintática e **Ultralytics** como backend de treinamento dos modelos. O fluxo é integrado por um interpretador e pode ser utilizado por meio do `main.py`, tanto em um menu interativo quanto por comandos diretos no terminal.

> **Documentação da linguagem:** para aprender a **escrever programas `.dsl`**, consultar a gramática formal, os parâmetros aceitos e as regras de cada comando, acesse o **[Manual da DSL YOLO — `gramatica.md`](gramatica.md)**. Este README descreve o projeto, sua implementação, instalação e utilização geral.

## Sumário

1. [O que o projeto faz](#1-o-que-o-projeto-faz)
2. [Tecnologias e dependências](#2-tecnologias-e-dependências)
3. [Como baixar e instalar](#3-como-baixar-e-instalar)
4. [Estrutura do repositório](#4-estrutura-do-repositório)
5. [Como o código funciona](#5-como-o-código-funciona)
6. [Como utilizar a DSL](#6-como-utilizar-a-dsl)
7. [Datasets e resultados](#7-datasets-e-resultados)
8. [CPU, GPU e seleção do dispositivo](#8-cpu-gpu-e-seleção-do-dispositivo)
9. [Testes automatizados](#9-testes-automatizados)
10. [Problemas comuns](#10-problemas-comuns)
11. [Escopo e limitações](#11-escopo-e-limitações)
12. [Documentação e referências](#12-documentação-e-referências)

---

## 1. O que o projeto faz

A DSL permite descrever um experimento completo de detecção de objetos em um arquivo `.dsl`:

- **Definir a tarefa:** detecção de objetos (`TASK detection`).
- **Selecionar e validar um dataset:** dados YOLO já divididos por um arquivo YAML ou dados brutos a serem divididos com `SPLIT`.
- **Escolher o modelo:** versões YOLO **5, 8, 11, 12 ou 26** e tamanhos **n, s, m, l ou x**.
- **Configurar o treinamento:** número de épocas, tamanho do lote, tamanho das imagens, otimizador, dispositivo, entre outras opções suportadas.
- **Avaliar o modelo:** obter métricas como mAP50, mAP50-95, precisão e recall.
- **Comparar modelos:** treinar e avaliar diferentes versões YOLO sob uma configuração de experimento comum.
- **Gerar relatórios:** exportar resultados em **Excel (`.xlsx`)** ou **JSON (`.json`)**. O relatório Excel inclui uma apresentação visual dos resultados e gráficos.

A DSL é focada em **experimentos com detecção de objetos**. Não é uma linguagem de programação geral nem um editor de arquiteturas de redes neurais.

### Exemplo de programa

```dsl
# Comparacao de versoes YOLO com o COCO8
TASK detection;

DATASET path="datasets/coco8" format=yolo yaml="data.yaml";

MODEL name=yolo version=11 size=n pretrained=true;

TRAIN epochs=1 batch=2 imgsz=320 optimizer=auto;

EVALUATE validation;

COMPARE versions="5,8,11,12,26";

REPORT format=xlsx path="outputs/comparacao_yolo.xlsx";
```

O trecho acima **define** o experimento, mas não o executa por si só. Sua execução é iniciada pelo `main.py` usando `--run`. O comando `COMPARE` solicita novos treinamentos das versões indicadas; ele não compara automaticamente checkpoints de execuções anteriores.

Para a referência completa de sintaxe, exemplos com `SPLIT` e valores permitidos, consulte **[`gramatica.md`](gramatica.md)**.

---

## 2. Tecnologias e dependências

A implementação utiliza as seguintes tecnologias:

| Tecnologia | Função no projeto |
|---|---|
| **Python** | Linguagem utilizada para implementar o compilador/interpretador e o backend. |
| **PLY (Python Lex-Yacc)** | Implementação do analisador léxico e do analisador sintático. |
| **Ultralytics** | Treinamento e avaliação de modelos YOLO. |
| **PyTorch** | Execução dos modelos de aprendizado profundo em CPU ou GPU compatível. |
| **PyYAML** | Leitura e geração das configurações YAML dos datasets. |
| **Pillow** | Leitura e verificação de imagens dos datasets. |
| **openpyxl** | Criação e formatação das planilhas Excel e seus gráficos. |
| **Matplotlib** | Geração de gráficos em imagens PNG. |
| **unittest / unittest.mock** | Testes automatizados, incluindo simulações de treinamento; fazem parte da biblioteca padrão do Python. |

**Ambiente utilizado no desenvolvimento:** Windows e Python 3.12. Recomenda-se **Python 3.12** para reproduzir esse ambiente; outras versões exigem conferir a compatibilidade das bibliotecas instaladas.

As dependências podem instalar pacotes adicionais automaticamente. Por exemplo, o Ultralytics utiliza PyTorch e outras bibliotecas do ecossistema de visão computacional. Para utilizar GPU NVIDIA, consulte também a [seção 8](#8-cpu-gpu-e-seleção-do-dispositivo).

---

## 3. Como baixar e instalar

Os exemplos a seguir utilizam **Windows PowerShell**, mas a aplicação também se baseia em bibliotecas Python que podem funcionar em outros sistemas, conforme a disponibilidade de suas dependências.

### 3.1. Pré-requisitos

Instale:

1. **Python 3.12**, disponível em <https://www.python.org/downloads/>. No Windows, confirme que o comando `python` funciona no terminal.
2. **Git**, caso queira clonar o repositório: <https://git-scm.com/downloads>.
3. Um editor de código, como o **Visual Studio Code** (opcional): <https://code.visualstudio.com/>.
4. Espaço em disco para datasets, pesos pré-treinados e resultados de treinamento. A quantidade necessária depende dos modelos selecionados.

Confirme a instalação do Python e do Git:

```powershell
python --version
git --version
```

### 3.2. Baixar o projeto

**Opção A — clonar com Git:** na página do repositório no GitHub, clique em **Code**, copie a URL HTTPS e substitua `URL_DO_REPOSITORIO` no comando abaixo:

```powershell
git clone "URL_DO_REPOSITORIO"
cd DSL_CNN_training
```

> O endereço acima é um marcador de exemplo, **não é uma URL real**. Se o diretório criado pelo Git tiver outro nome, use esse nome no `cd`.

**Opção B — baixar ZIP:** na página do repositório, selecione **Code → Download ZIP**, extraia o conteúdo e abra a pasta do projeto no terminal.

Os comandos seguintes devem ser executados **na raiz do projeto**, onde está o arquivo `main.py`.

### 3.3. Criar um ambiente virtual (recomendado)

Um ambiente virtual mantém as bibliotecas deste projeto separadas das demais instalações de Python:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Ao ativar, o terminal geralmente passa a exibir `(.venv)` antes do caminho.

Se o PowerShell bloquear a ativação de scripts, você pode liberar a execução **apenas no terminal atual** e tentar novamente:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Alternativamente, execute diretamente ` .\.venv\Scripts\python.exe ` no lugar de `python`, sem ativar o ambiente.

### 3.4. Instalar as bibliotecas

Com o ambiente virtual ativado, instale as dependências usadas pelos módulos do projeto:

```powershell
python -m pip install ply ultralytics pyyaml pillow openpyxl matplotlib
```

Esse comando instala os pacotes principais; o `pip` resolve as dependências adicionais de cada um. Para a instalação inicial mais simples, pode-se começar com a configuração padrão do PyTorch. **Quem pretende usar CUDA deve configurar uma versão compatível do PyTorch**, conforme a seção 8.

Se o repositório passar a incluir um arquivo `requirements.txt`, também será possível instalar as versões especificadas nele:

```powershell
python -m pip install -r requirements.txt
```

> Use o comando `-r requirements.txt` **somente se esse arquivo existir no repositório**. Os comandos de instalação direta acima não dependem dele.

### 3.5. Verificar a instalação

Execute:

```powershell
python -c "import ply, ultralytics, torch, yaml, PIL, openpyxl, matplotlib; print('Dependencias importadas com sucesso!')"
```

Para conferir o próprio programa:

```powershell
python main.py --help
```

Se esses comandos funcionarem, as bibliotecas principais estarão disponíveis. Para realizar treinamento real, ainda é necessário preparar um dataset e, quando aplicável, obter os pesos YOLO.

---

## 4. Estrutura do repositório

Organização principal do projeto:

```text
DSL_CNN_training/
├── main.py                 # Entrada oficial e menu interativo
├── gramatica.md            # Manual e gramatica da linguagem
├── README.md               # Apresentacao tecnica e instalacao
│
├── Language/
│   ├── lexer.py            # Analise lexica
│   ├── parser.py           # Analise sintatica e construcao da AST
│   ├── nodes.py            # Tipos de nos da AST
│   ├── semantic.py         # Validacao semantica
│   └── interpreter.py      # Coordenacao da execucao
│
├── Backend/
│   ├── datasets.py         # Validacao e preparacao dos dados
│   ├── trainer.py          # Treinamento e avaliacao YOLO
│   ├── reports.py          # Exportacao XLSX e JSON
│   └── excel_relatorio.py  # Planilhas e graficos
│
├── Code/                   # Programas de exemplo (*.dsl)
│   └── trainYolo.dsl       # Exemplo de experimento, se incluido
│
├── Tests/                  # Testes automatizados (test_*.py)
│   └── apresentar_testes.py
│
├── datasets/               # Datasets locais fornecidos pelo usuario
│   └── coco8/              # Exemplo, se preparado localmente
│
└── outputs/                # Resultados criados durante a execucao
```

**Observações:** `Code/trainYolo.dsl` e `datasets/coco8/` são caminhos de exemplo usados na documentação; confira se eles existem na cópia do repositório. A pasta `outputs/` pode ser criada durante a execução, e seus conteúdos variam conforme o experimento.

Em geral, ambientes virtuais (`.venv/`), caches (`__pycache__/`), checkpoints `.pt` e resultados de treinamento grandes **não precisam ser versionados no Git**. Um `.gitignore` pode ser usado para excluí-los sem apagar os arquivos locais.

---

## 5. Como o código funciona

O projeto separa a **interpretação da linguagem** da **execução dos modelos YOLO**. Essa separação facilita a manutenção e os testes dos componentes.

### 5.1. Fluxo principal

```text
Arquivo .dsl
    |
    v
main.py
    |
    +-- lexer.py      -> identifica os tokens
    |
    +-- parser.py     -> verifica a estrutura e gera a AST
    |
    +-- semantic.py   -> valida parametros, valores e dependencias
    |
    |   (com --run)
    v
interpreter.py
    |
    +-- datasets.py        -> prepara e valida o dataset
    |
    +-- trainer.py         -> treina e avalia os modelos
    |
    +-- reports.py         -> exporta os resultados
             |
             +-- excel_relatorio.py -> cria Excel e graficos
```

### 5.2. Módulos da linguagem (`Language/`)

**`lexer.py` — análise léxica.** Usa PLY para reconhecer palavras reservadas, identificadores, números, strings, símbolos e comentários. A saída dessa etapa é uma sequência de tokens que será utilizada pelo parser.

**`parser.py` — análise sintática.** Aplica as produções da gramática implementada em PLY. Quando a sequência de tokens é reconhecida, constrói uma **AST** (*Abstract Syntax Tree*, ou Árvore Sintática Abstrata), que representa o programa em uma estrutura Python.

**`nodes.py` — representação da AST.** Define os nós usados para armazenar o programa e suas instruções, como `Programa`, `Comando` e `Modelo`. A AST evita que o restante da aplicação precise interpretar diretamente o texto original.

**`semantic.py` — análise semântica.** Verifica os requisitos que não dependem apenas da forma gramatical: parâmetros obrigatórios, valores permitidos, ordem dos comandos e dependências, como exigir `EVALUATE` antes de `COMPARE`.

**`interpreter.py` — interpretador.** Recebe a AST validada e coordena as operações do backend na ordem correspondente ao programa: preparação do dataset, treinamento/avaliação e, quando declarado, geração de relatório. O interpretador não substitui o parser nem implementa diretamente os algoritmos de treinamento.

### 5.3. Módulos de execução (`Backend/`)

**`datasets.py` — preparação dos dados.** Trabalha com datasets de detecção no formato YOLO. Verifica configurações YAML, imagens, anotações e classes. Quando o programa utiliza `SPLIT`, prepara divisões de treinamento, validação e, opcionalmente, teste, preservando os dados originais.

**`trainer.py` — execução dos modelos.** Traduz os parâmetros de `TRAIN` e `MODEL` para a API do Ultralytics, inicia os treinamentos e obtém métricas com `EVALUATE`. Quando existe `COMPARE`, processa as versões solicitadas em sequência. Registra caminhos de resultados, pesos e tempos de execução.

**`reports.py` — exportação.** Reúne os resultados de treinamento e produz o formato escolhido pelo comando `REPORT`: **XLSX** ou **JSON**. Há verificações de métricas, formatos e caminhos de saída.

**`excel_relatorio.py` — visualização.** Organiza as métricas em uma planilha Excel formatada e, quando aplicável, cria gráficos e arquivos PNG. O relatório visual também contém explicações para facilitar a leitura das métricas.

### 5.4. `main.py` — entrada única para o usuário

O `main.py` é a interface oficial da aplicação. Ele:

1. Recebe o caminho de um arquivo `.dsl` ou abre o menu interativo.
2. Lê o código-fonte e executa as análises da linguagem.
3. Permite examinar tokens, AST e resultados da validação sem treinar.
4. Mostra um plano de execução quando nenhum modo específico é solicitado para um arquivo.
5. Com `--run`, chama o interpretador e inicia o experimento real.
6. No menu, permite acessar os testes automatizados do projeto.

Não é necessário executar os módulos de `Language/` ou `Backend/` manualmente para utilizar a DSL.

---

## 6. Como utilizar a DSL

### 6.1. Pelo menu interativo

Abra o terminal na raiz do projeto e execute:

```powershell
python main.py
```

O menu principal oferece duas áreas: **programas da pasta `Code/`** e **testes da pasta `Tests/`**.

Na área de programas, o menu lista os arquivos `.dsl` disponíveis. Após escolher um arquivo, é possível visualizar tokens, visualizar a AST, validar a linguagem, mostrar o planejamento ou **executar o treinamento real**. A execução real pelo menu exige confirmação.

Na área de testes, é possível executar um arquivo `test_*.py` individualmente, selecionar uma etapa ou executar toda a suíte com o apresentador didático.

### 6.2. Diretamente pelo terminal

Se preferir, informe o programa e uma opção:

| Comando | Resultado | Treina modelos? |
|---|---|---|
| `python main.py Code/trainYolo.dsl --tokens` | Lista os tokens reconhecidos. | Não |
| `python main.py Code/trainYolo.dsl --ast` | Exibe a AST após a validação. | Não |
| `python main.py Code/trainYolo.dsl --check` | Verifica sintaxe e semântica. | Não |
| `python main.py Code/trainYolo.dsl` | Apresenta o plano de execução. | Não |
| `python main.py Code/trainYolo.dsl --run` | Prepara dados, treina, avalia e gera relatório, conforme a DSL. | **Sim** |

`--check` **não verifica se o dataset está presente nem executa YOLO**. A validação dos arquivos e a execução do modelo acontecem quando se utiliza `--run`.

### 6.3. Criar seu próprio programa

1. Crie um arquivo com extensão **`.dsl`** dentro da pasta `Code/`.
2. Escreva as instruções para `TASK`, `DATASET`, `MODEL` e `TRAIN`.
3. Quando necessário, adicione `SPLIT`, `EVALUATE`, `COMPARE` e `REPORT` de acordo com as regras da linguagem.
4. Valide com `python main.py Code/SEU_ARQUIVO.dsl --check`.
5. Execute com `--run` somente quando os dados e o ambiente estiverem preparados.

**O manual [`gramatica.md`](gramatica.md) é a referência para aprender a sintaxe, os tipos de dados, a ordem e os parâmetros de cada comando.**

---

## 7. Datasets e resultados

### 7.1. Como fornecer um dataset

O dataset **não é criado automaticamente pela instalação das bibliotecas**. O usuário precisa disponibilizar os arquivos de detecção de objetos no formato YOLO.

Para um dataset já dividido, a organização típica é:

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

A configuração `data.yaml` precisa indicar as divisões de treinamento/validação e as classes. O arquivo `.dsl` correspondente utiliza `DATASET ... yaml="data.yaml"`.

Para um dataset bruto, utilize imagens, anotações YOLO correspondentes e um arquivo `classes.txt`; o comando `SPLIT` pode criar as divisões de treino, validação e teste. **Não combine `SPLIT` com um dataset que já utiliza `yaml` na DSL.**

A estrutura detalhada dos datasets, o conteúdo das anotações e exemplos de `SPLIT` estão em **[`gramatica.md`](gramatica.md)**.

> **Sobre o COCO8:** é um dataset pequeno, útil para verificar se o fluxo de treinamento funciona. Ele pode não estar incluído no Git. Confira a pasta `datasets/coco8/` antes de executar os exemplos; usar poucas imagens e uma época não produz uma comparação científica conclusiva entre modelos.

### 7.2. Onde ficam os resultados

Os resultados são armazenados principalmente em `outputs/`, por exemplo:

```text
outputs/
├── treinamentos/          # Checkpoints, logs e imagens de cada treino
│   ├── yolo5n/
│   ├── yolo8n/
│   └── ...
├── avaliacoes/            # Arquivos das avaliacoes YOLO
├── datasets_preparados/   # YAML gerado e dados divididos, quando necessario
├── graficos/              # PNGs gerados pelo relatorio visual
└── comparacao_yolo.xlsx   # Relatorio, quando solicitado na DSL
```

Essa estrutura é ilustrativa: os arquivos efetivos dependem dos comandos utilizados. Os nomes dos diretórios podem ganhar sufixos numéricos quando já existem execuções anteriores.

O Ultralytics também pode criar um `results.csv` **interno** em uma pasta de treinamento. Isso não significa que a DSL ofereça `REPORT format=csv`: os formatos disponíveis para `REPORT` são somente **XLSX e JSON**.

---

## 8. CPU, GPU e seleção do dispositivo

A opção `device` de `TRAIN` permite escolher explicitamente o dispositivo de treinamento:

```dsl
TRAIN epochs=1 batch=2 imgsz=320 device=cpu;
```

Para solicitar a primeira GPU CUDA disponível:

```dsl
TRAIN epochs=1 batch=2 imgsz=320 device=0;
```

Para **deixar a seleção para o Ultralytics**, omita o parâmetro:

```dsl
TRAIN epochs=1 batch=2 imgsz=320;
```

Quando o dispositivo não é informado, o backend utiliza o comportamento padrão da instalação do Ultralytics/PyTorch. Em um ambiente com GPU compatível e configurada, ela pode ser selecionada automaticamente; caso contrário, a execução normalmente utiliza a CPU. **O código da DSL não instala drivers nem habilita CUDA por conta própria.**

### Como verificar se o PyTorch reconhece uma GPU NVIDIA

```powershell
python -c "import torch; print('CUDA disponivel:', torch.cuda.is_available()); print('Numero de GPUs:', torch.cuda.device_count())"
```

Se aparecer `CUDA disponivel: False`, o treinamento com `device=0` não funcionará nesse ambiente. Mesmo um computador com placa NVIDIA pode precisar de drivers apropriados e de uma distribuição do PyTorch com suporte a CUDA.

Para configurar corretamente, utilize o **[seletor oficial de instalação do PyTorch](https://pytorch.org/get-started/locally/)**, escolhendo sistema operacional, `pip`, Python e a plataforma de computação compatível. Para um PyTorch específico com suporte a GPU, é recomendável instalá-lo **antes** de instalar o Ultralytics, conforme a [documentação de instalação do Ultralytics](https://docs.ultralytics.com/quickstart).

> Modelos maiores e comparações com várias versões podem exigir bastante tempo e memória, principalmente na CPU. Comece com `size=n`, poucas épocas e `imgsz=320` para testar o ambiente.

---

## 9. Testes automatizados

O projeto possui testes independentes para os principais componentes da linguagem e do backend: lexer, parser, semântico, interpretador, preparação de datasets, treinador, relatórios, Excel e `main.py`.

Os testes de treinamento utilizam **simulações (`unittest.mock`)**, de modo que a suíte automatizada não precisa executar treinamentos reais nem baixar pesos dos cinco modelos.

### Executar a suíte completa com explicações

```powershell
python Tests/apresentar_testes.py
```

### Executar apenas o resumo

```powershell
python Tests/apresentar_testes.py --resumo
```

### Executar uma etapa específica

```powershell
python Tests/apresentar_testes.py --grupo interpreter
```

### Executar os testes com `unittest`

```powershell
python -m unittest discover -s Tests -p "test_*.py" -v
```

Também é possível acessar essas opções pelo **menu de testes** iniciado com `python main.py`.

> Uma suíte aprovada comprova os comportamentos cobertos pelos testes; não substitui uma execução real com os datasets, pesos e hardware do usuário.

---

## 10. Problemas comuns

### `ModuleNotFoundError: No module named 'ply'` ou outra biblioteca

Verifique se o ambiente virtual está ativo e instale as dependências nele:

```powershell
python -m pip install ply ultralytics pyyaml pillow openpyxl matplotlib
```

Confirme que `python` e `pip` pertencem ao mesmo ambiente utilizando sempre `python -m pip`.

### `--check` aprova, mas `--run` falha

É possível: `--check` valida a **linguagem**, enquanto `--run` também acessa arquivos, prepara o dataset, carrega modelos e executa o treinamento. Confira os caminhos informados em `DATASET`, as imagens, as anotações e os pesos necessários.

### Dataset ou `data.yaml` não encontrado

Confira a existência da pasta `datasets/` na raiz do projeto. Os caminhos relativos de `DATASET path` são interpretados a partir dessa raiz; `yaml` e `classes`, quando relativos, ficam dentro da pasta do dataset especificado.

### `CUDA` indisponível ou erro ao usar `device=0`

Verifique a disponibilidade com `torch.cuda.is_available()`. Para rodar sem GPU, escolha `device=cpu`. Para usar GPU NVIDIA, consulte as instruções oficiais do PyTorch na [seção 8](#8-cpu-gpu-e-seleção-do-dispositivo).

### Treinamento lento

Reduza `epochs`, `batch` ou `imgsz`, e utilize `size=n` para um teste inicial. A velocidade depende do hardware, do modelo e da quantidade de dados.

### Falha do Ultralytics ao salvar gráficos em caminhos com acentos no Windows

Algumas combinações de versões e dependências podem apresentar problemas com diretórios Unicode. A versão ajustada de `Backend/trainer.py` do projeto prevê gravar temporariamente os arquivos YOLO em um caminho sem acentos e copiar os resultados de volta, sem mover o projeto. Se esse erro ocorrer, confirme que o `trainer.py` instalado contém essa correção e que o diretório temporário do Windows permite gravação.

### `REPORT format=csv` é rejeitado

Isso é esperado: a DSL aceita **`xlsx` e `json`**. O arquivo `results.csv` gerado internamente pelo Ultralytics é diferente de um relatório solicitado por `REPORT`.

---

## 11. Escopo e limitações

- O objetivo atual é **detecção de objetos**. Não há comandos para classificação, segmentação nem criação livre de camadas de CNN.
- Os modelos aceitos pela **linguagem** são as versões YOLO **5, 8, 11, 12 e 26**, nos tamanhos **n, s, m, l e x**. A disponibilidade efetiva dos modelos depende da versão do Ultralytics e do ambiente instalado.
- A execução de `COMPARE` inicia os treinamentos dos modelos selecionados, um após o outro.
- Um programa contém **no máximo um `REPORT`**, em XLSX ou JSON; não há geração simultânea dos dois formatos em uma única instrução.
- `SPLIT` é destinado a datasets ainda não divididos e preserva os arquivos originais.
- Testes com COCO8 e poucas épocas demonstram o funcionamento do sistema, mas **não bastam para comparar rigorosamente a precisão de diferentes arquiteturas**.
- O treinamento pode exigir conexão à internet para obtenção inicial de pesos pré-treinados, além de tempo de processamento e espaço em disco.

---

## 12. Documentação e referências

### Documentação deste repositório

- **[gramatica.md](gramatica.md)** — manual da DSL: sintaxe, comandos, tipos de valores, regras semânticas, organização dos datasets, exemplos e gramática formal.
- **`Code/`** — programas `.dsl` que servem como exemplos de configuração de experimentos.
- **`Tests/`** — testes automatizados dos componentes da linguagem e do backend.

### Documentação das tecnologias utilizadas

- [Python](https://docs.python.org/3/)
- [PLY — Python Lex-Yacc](https://ply.readthedocs.io/)
- [Ultralytics — instalação e início rápido](https://docs.ultralytics.com/quickstart)
- [PyTorch — instalação e suporte a CPU/GPU](https://pytorch.org/get-started/locally/)
- [openpyxl](https://openpyxl.readthedocs.io/)
- [Matplotlib](https://matplotlib.org/stable/)

---

**Para começar:** instale as dependências da [seção 3](#3-como-baixar-e-instalar), leia a [documentação da DSL](gramatica.md), prepare um dataset e abra o menu com `python main.py`.
