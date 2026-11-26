"""Realiza a analise semantica da DSL para deteccao com YOLO."""

import math
from pathlib import Path
from .nodes import Comando, Modelo, Programa

# Geracoes e tamanhos de YOLO aceitos pela DSL
VERSOES_YOLO = (5, 8, 11, 12, 26)
TAMANHOS_YOLO = ("n", "s", "m", "l", "x")

class ErroSemantico(ValueError):
    """Representa um erro nas regras semanticas da DSL."""

# Gera um erro com a linha da instrucao
def _erro(no, mensagem):
    """Interrompe a analise e informa a localizacao do erro."""

    linha = getattr(no, "linha", 0)
    local = f"Linha {linha}" if linha else "Programa"

    raise ErroSemantico(f"{local}: {mensagem}")

# Verifica numeros finitos, sem aceitar booleanos
def _numero(valor):
    """Aceita numeros inteiros ou decimais finitos."""

    return (
        type(valor) in (int, float)
        and math.isfinite(valor)
    )

# Verifica inteiros positivos
def _inteiro_positivo(valor):
    """Aceita apenas inteiros maiores que zero."""

    return type(valor) is int and valor > 0

# Verifica nomes obrigatorios e desconhecidos
def _verificar_parametros(no, obrigatorios, opcionais=()):
    """Valida os nomes dos parametros declarados."""

    recebidos = set(no.parametros)

    ausentes = set(obrigatorios) - recebidos

    desconhecidos = (
        recebidos - set(obrigatorios) - set(opcionais)
    )

    if ausentes:
        _erro(
            no,
            "parametros obrigatorios ausentes: "
            + ", ".join(sorted(ausentes))
        )

    if desconhecidos:
        _erro(
            no,
            "parametros desconhecidos: "
            + ", ".join(sorted(desconhecidos))
        )

# Verifica se o campo contem texto nao vazio
def _verificar_texto(no, campo):
    """Valida textos utilizados em nomes e caminhos."""

    valor = no.parametros[campo]

    if type(valor) is not str or not valor.strip():
        _erro(
            no,
            f"{campo} deve ser um texto nao vazio"
        )

# Valida os comandos comuns da DSL
def _validar_comando(comando: Comando):
    """Valida os comandos e seus parametros."""

    nome = comando.nome
    p = comando.parametros

    # Valida a tarefa de aprendizado
    if nome == "TASK":
        _verificar_parametros(
            comando,
            {"tipo"}
        )

        if p["tipo"] != "detection":
            _erro(
                comando,
                "TASK aceita apenas detection"
            )

    # Valida o dataset fornecido pelo usuario
    elif nome == "DATASET":
        _verificar_parametros(
            comando,
            {"path"},
            {"format", "yaml", "classes"}
        )

        _verificar_texto(comando, "path")

        if p.get("format", "yolo") != "yolo":
            _erro(
                comando,
                "DATASET aceita apenas format=yolo"
            )

        if "yaml" in p and "classes" in p:
            _erro(
                comando,
                "informe yaml ou classes, nao ambos"
            )

        if "yaml" not in p and "classes" not in p:
            _erro(
                comando,
                "DATASET exige yaml ou classes"
            )

        for campo in ("yaml", "classes"):
            if campo in p:
                _verificar_texto(comando, campo)

        if "yaml" in p:
            extensao = Path(p["yaml"]).suffix.lower()

            if extensao not in (".yaml", ".yml"):
                _erro(
                    comando,
                    "yaml deve apontar para .yaml ou .yml"
                )

    # Valida as proporcoes de divisao dos dados
    elif nome == "SPLIT":
        _verificar_parametros(
            comando,
            {"train", "validation"},
            {"test", "seed"}
        )

        for campo in ("train", "validation"):
            valor = p[campo]

            if not _numero(valor) or not 0 < valor < 1:
                _erro(
                    comando,
                    f"{campo} deve estar entre 0 e 1"
                )

        if "test" in p:
            valor = p["test"]

            if not _numero(valor) or not 0 < valor < 1:
                _erro(
                    comando,
                    "test deve estar entre 0 e 1"
                )

        soma = (
            p["train"]
            + p["validation"]
            + p.get("test", 0)
        )

        if not math.isclose(
            soma,
            1.0,
            rel_tol=1e-9,
            abs_tol=1e-9
        ):
            _erro(
                comando,
                "a soma das proporcoes do SPLIT deve ser 1"
            )

        if "seed" in p:
            seed = p["seed"]

            if type(seed) is not int or seed < 0:
                _erro(
                    comando,
                    "seed deve ser um inteiro nao negativo"
                )

    # Valida os parametros de treinamento
    elif nome == "TRAIN":
        _verificar_parametros(
            comando,
            set(),
            {
                "epochs",
                "batch",
                "imgsz",
                "optimizer",
                "lr",
                "device",
                "seed",
                "patience"
            }
        )

        # Verifica os parametros inteiros positivos
        for campo in (
            "epochs",
            "batch",
            "imgsz",
            "patience"
        ):
            if campo in p:
                if not _inteiro_positivo(p[campo]):
                    _erro(
                        comando,
                        f"{campo} deve ser um inteiro positivo"
                    )

        # Verifica o otimizador
        if "optimizer" in p:
            otimizador = p["optimizer"]

            permitidos = (
                "auto",
                "sgd",
                "adam",
                "adamw",
                "rmsprop",
                "nadam",
                "radam"
            )

            if (
                type(otimizador) is not str
                or otimizador.lower() not in permitidos
            ):
                _erro(
                    comando,
                    "optimizer invalido"
                )

        # Verifica a taxa de aprendizado
        if "lr" in p:
            if not _numero(p["lr"]) or p["lr"] <= 0:
                _erro(
                    comando,
                    "lr deve ser um numero positivo"
                )

        # Verifica o dispositivo de treinamento
        if "device" in p:
            device = p["device"]

            if type(device) is int:
                if device < 0:
                    _erro(
                        comando,
                        "device deve ser cpu, mps ou indice de GPU"
                    )

            elif type(device) is str:
                if not device.strip():
                    _erro(
                        comando,
                        "device nao pode ser vazio"
                    )

            else:
                _erro(
                    comando,
                    "device deve ser texto ou indice de GPU"
                )

        # Verifica a semente de aleatoriedade
        if "seed" in p:
            seed = p["seed"]

            if type(seed) is not int or seed < 0:
                _erro(
                    comando,
                    "seed deve ser um inteiro nao negativo"
                )

    # Valida o conjunto usado na avaliacao
    elif nome == "EVALUATE":
        _verificar_parametros(
            comando,
            {"conjunto"}
        )

        if p["conjunto"] not in ("validation", "test"):
            _erro(
                comando,
                "EVALUATE aceita validation ou test"
            )

    # Valida as versoes escolhidas para comparacao
    elif nome == "COMPARE":
        _verificar_parametros(
            comando,
            {"versions"}
        )

        versoes_comparacao(comando)

    # Valida o formato e o caminho do relatorio
    elif nome == "REPORT":
        _verificar_parametros(
            comando,
            {"format", "path"}
        )

        _verificar_texto(comando, "format")
        _verificar_texto(comando, "path")

        formato = p["format"]

        if formato not in ("csv", "json"):
            _erro(
                comando,
                "REPORT aceita format=csv ou format=json"
            )

        extensao = Path(p["path"]).suffix.lower()

        if extensao != f".{formato}":
            _erro(
                comando,
                f"REPORT exige caminho terminado em .{formato}"
            )

    else:
        _erro(
            comando,
            f"comando desconhecido: {nome}"
        )

# Retorna as versoes escolhidas para comparacao
def versoes_comparacao(comando: Comando) -> list[int]:
    """Converte COMPARE versions em uma lista de geracoes YOLO."""

    if (
        not isinstance(comando, Comando)
        or comando.nome != "COMPARE"
    ):
        _erro(
            comando,
            "esperado um comando COMPARE"
        )

    _verificar_parametros(
        comando,
        {"versions"}
    )

    texto = comando.parametros["versions"]

    if type(texto) is not str or not texto.strip():
        _erro(
            comando,
            "COMPARE exige versions entre aspas"
        )

    # Converte "5,8,11,12,26" em uma lista de numeros
    partes = [
        parte.strip()
        for parte in texto.split(",")
    ]

    if not all(
        parte.isascii() and parte.isdecimal()
        for parte in partes
    ):
        _erro(
            comando,
            "COMPARE exige versoes separadas por virgulas"
        )

    versoes = [
        int(parte)
        for parte in partes
    ]

    # Verifica se todas as versoes sao suportadas
    for versao in versoes:
        if versao not in VERSOES_YOLO:
            _erro(
                comando,
                "COMPARE aceita apenas versoes 5, 8, 11, 12 e 26"
            )

    # Impede a comparacao repetida da mesma versao
    if len(set(versoes)) != len(versoes):
        _erro(
            comando,
            "COMPARE nao aceita versoes repetidas"
        )

    if len(versoes) < 2:
        _erro(
            comando,
            "COMPARE exige pelo menos duas versoes"
        )

    return versoes

# Valida a arquitetura YOLO escolhida
def _validar_modelo(modelo: Modelo):
    """Valida nome, geracao, tamanho e pesos do modelo YOLO."""

    if modelo.tipo != "YOLO":
        _erro(
            modelo,
            "somente modelos YOLO sao suportados"
        )

    _verificar_parametros(
        modelo,
        {"name", "version", "size"},
        {"pretrained", "backend"}
    )

    p = modelo.parametros

    # Verifica o nome do modelo
    if p["name"] != "yolo":
        _erro(
            modelo,
            "MODEL exige name=yolo"
        )

    # Verifica a geracao do YOLO
    if (
        type(p["version"]) is not int
        or p["version"] not in VERSOES_YOLO
    ):
        _erro(
            modelo,
            "version deve ser 5, 8, 11, 12 ou 26"
        )

    # Verifica o tamanho do modelo
    if (
        type(p["size"]) is not str
        or p["size"] not in TAMANHOS_YOLO
    ):
        _erro(
            modelo,
            "size deve ser n, s, m, l ou x"
        )

    # Verifica se usa pesos pre-treinados
    if "pretrained" in p:
        if type(p["pretrained"]) is not bool:
            _erro(
                modelo,
                "pretrained deve ser true ou false"
            )

    # Verifica o backend utilizado
    if "backend" in p:
        if p["backend"] != "ultralytics":
            _erro(
                modelo,
                "backend deve ser ultralytics"
            )

# Monta o arquivo usado para carregar o modelo YOLO
def arquivo_modelo_yolo(
    modelo: Modelo,
    versao: int | None = None
) -> str:
    """Retorna o arquivo .pt ou .yaml da geracao escolhida."""

    _validar_modelo(modelo)

    p = modelo.parametros

    escolhida = (
        p["version"]
        if versao is None
        else versao
    )

    if (
        type(escolhida) is not int
        or escolhida not in VERSOES_YOLO
    ):
        _erro(
            modelo,
            "version deve ser 5, 8, 11, 12 ou 26"
        )

    tamanho = p["size"]

    pretreinado = p.get(
        "pretrained",
        True
    )

    # YOLOv5 utiliza a variante atualizada YOLOv5u
    if escolhida == 5:
        if pretreinado:
            return f"yolov5{tamanho}u.pt"

        return f"yolov5{tamanho}.yaml"

    # YOLOv8 utiliza um prefixo diferente
    if escolhida == 8:
        prefixo = "yolov8"
    else:
        prefixo = f"yolo{escolhida}"

    extensao = ".pt" if pretreinado else ".yaml"

    return f"{prefixo}{tamanho}{extensao}"

# Verifica toda a organizacao do programa
def validar_programa(programa: Programa) -> bool:
    """Executa a validacao semantica completa da AST."""

    if not isinstance(programa, Programa):
        raise ErroSemantico(
            "Programa: entrada deve ser um objeto Programa"
        )

    posicoes = {}

    # Valida individualmente todas as instrucoes
    for indice, instrucao in enumerate(programa.instrucoes):

        if isinstance(instrucao, Modelo):
            nome = "MODEL"
            _validar_modelo(instrucao)

        elif isinstance(instrucao, Comando):
            nome = instrucao.nome
            _validar_comando(instrucao)

        else:
            raise ErroSemantico(
                "Programa: instrucao desconhecida na AST"
            )

        # Impede comandos duplicados
        if nome in posicoes:
            _erro(
                instrucao,
                f"comando {nome} declarado mais de uma vez"
            )

        posicoes[nome] = indice

    # Verifica os comandos obrigatorios
    obrigatorios = (
        "TASK",
        "DATASET",
        "MODEL",
        "TRAIN"
    )

    for nome in obrigatorios:
        if nome not in posicoes:
            raise ErroSemantico(
                f"Programa: comando obrigatorio ausente: {nome}"
            )

    tarefa_pos = posicoes["TASK"]
    dataset_pos = posicoes["DATASET"]
    modelo_pos = posicoes["MODEL"]
    treino_pos = posicoes["TRAIN"]

    # Verifica a ordem principal dos comandos
    if not (
        tarefa_pos < dataset_pos < modelo_pos < treino_pos
    ):
        _erro(
            programa.instrucoes[treino_pos],
            "ordem obrigatoria: TASK, DATASET, MODEL, TRAIN"
        )

    # SPLIT deve ficar entre DATASET e MODEL
    if "SPLIT" in posicoes:
        pos = posicoes["SPLIT"]

        if not dataset_pos < pos < modelo_pos:
            _erro(
                programa.instrucoes[pos],
                "SPLIT deve ficar entre DATASET e MODEL"
            )

    # Os comandos de resultados aparecem depois de TRAIN
    for nome in ("EVALUATE", "COMPARE", "REPORT"):
        if nome in posicoes:
            pos = posicoes[nome]

            if pos < treino_pos:
                _erro(
                    programa.instrucoes[pos],
                    f"{nome} deve aparecer depois de TRAIN"
                )

    # Verifica as dependencias da comparacao
    if "COMPARE" in posicoes:
        compare = programa.instrucoes[
            posicoes["COMPARE"]
        ]

        if "EVALUATE" not in posicoes:
            _erro(
                compare,
                "COMPARE exige EVALUATE para obter metricas"
            )

        if posicoes["COMPARE"] < posicoes["EVALUATE"]:
            _erro(
                compare,
                "COMPARE deve aparecer depois de EVALUATE"
            )

        modelo = programa.instrucoes[modelo_pos]
        versoes = versoes_comparacao(compare)

        # O modelo principal deve participar da comparacao
        if modelo.parametros["version"] not in versoes:
            _erro(
                compare,
                "COMPARE deve incluir a version do MODEL"
            )

    # REPORT deve ficar depois de EVALUATE e COMPARE
    if "REPORT" in posicoes:
        report = programa.instrucoes[
            posicoes["REPORT"]
        ]

        for nome in ("EVALUATE", "COMPARE"):
            if nome in posicoes:
                if posicoes["REPORT"] < posicoes[nome]:
                    _erro(
                        report,
                        f"REPORT deve aparecer depois de {nome}"
                    )

    # Recupera a configuracao do dataset
    dataset = programa.instrucoes[dataset_pos]

    tem_yaml = "yaml" in dataset.parametros
    tem_split = "SPLIT" in posicoes

    # Um YAML pronto ja informa a divisao do dataset
    if tem_yaml and tem_split:
        _erro(
            dataset,
            "dataset com yaml nao deve usar SPLIT"
        )

    # Dataset bruto exige classes e divisao configurada
    if not tem_yaml and not tem_split:
        _erro(
            dataset,
            "dataset sem yaml exige SPLIT"
        )

    # EVALUATE test exige um conjunto de teste no SPLIT
    if "EVALUATE" in posicoes and tem_split:
        avaliacao = programa.instrucoes[
            posicoes["EVALUATE"]
        ]

        split = programa.instrucoes[
            posicoes["SPLIT"]
        ]

        if (
            avaliacao.parametros["conjunto"] == "test"
            and "test" not in split.parametros
        ):
            _erro(
                avaliacao,
                "EVALUATE test exige test no comando SPLIT"
            )

    return True