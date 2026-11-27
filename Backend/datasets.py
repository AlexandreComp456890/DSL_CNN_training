"""Valida e prepara datasets de deteccao de objetos no formato YOLO."""

import hashlib
import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
import yaml
from PIL import Image, UnidentifiedImageError
from Language.nodes import Modelo, Programa
from Language.semantic import validar_programa

EXTENSOES_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

class ErroDataset(ValueError):
    """Representa um problema encontrado nos arquivos do dataset."""

@dataclass
class DatasetPreparado:
    """Guarda o arquivo YAML e os dados do dataset validado."""

    arquivo_yaml: Path
    classes: list[str]
    quantidades: dict[str, int]
    origem: Path
    dividido: bool

def _exigir(condicao, mensagem):
    """Interrompe a preparacao caso uma verificacao falhe."""

    if not condicao:
        raise ErroDataset(mensagem)

def _resolver(caminho, base):
    """Resolve um caminho absoluto ou relativo a uma pasta base."""

    caminho = Path(caminho).expanduser()
    return (caminho if caminho.is_absolute() else base / caminho).resolve()

def _classes_txt(arquivo):
    """Le as classes em ordem, uma por linha."""

    _exigir(arquivo.is_file(), f"Arquivo de classes inexistente: {arquivo}")
    nomes = [linha.strip() for linha in arquivo.read_text(encoding="utf-8-sig").splitlines()]
    nomes = [nome for nome in nomes if nome]
    _exigir(bool(nomes), f"Arquivo de classes vazio: {arquivo}")
    _exigir(len(nomes) == len(set(nomes)), "Existem nomes de classes repetidos")
    return nomes

def _classes_yaml(dados, arquivo):
    """Extrai classes da lista ou do dicionario names do YAML."""

    nomes = dados.get("names")

    if isinstance(nomes, dict):
        try:
            indices = {int(chave): valor for chave, valor in nomes.items()}
        except (TypeError, ValueError) as erro:
            raise ErroDataset(f"Indices de classes invalidos em {arquivo}") from erro

        _exigir(
            sorted(indices) == list(range(len(indices))),
            "Os indices de names devem comecar em 0, sem lacunas"
        )
        nomes = [indices[indice] for indice in range(len(indices))]

    _exigir(isinstance(nomes, list) and bool(nomes),
            f"O YAML precisa declarar names (lista ou dicionario): {arquivo}")
    _exigir(all(isinstance(nome, str) and nome.strip() for nome in nomes),
            "Os nomes de classes do YAML devem ser textos nao vazios")
    _exigir(len(nomes) == len(set(nomes)), "Existem classes repetidas no YAML")

    if "nc" in dados:
        _exigir(type(dados["nc"]) is int and dados["nc"] == len(nomes),
                "O campo nc nao corresponde a quantidade de classes em names")

    return nomes

def _imagens(pasta):
    """Lista imagens, recusando pastas inexistentes ou vazias."""

    _exigir(pasta.is_dir(), f"Pasta de imagens inexistente: {pasta}")
    arquivos = sorted(
        arquivo for arquivo in pasta.rglob("*")
        if arquivo.is_file() and arquivo.suffix.lower() in EXTENSOES_IMAGEM
    )
    _exigir(bool(arquivos), f"Nenhuma imagem encontrada em: {pasta}")
    return arquivos

def _label_da_imagem(imagem):
    """Localiza labels espelhando a pasta images como labels."""

    partes = list(imagem.parts)
    posicoes = [i for i, parte in enumerate(partes) if parte.lower() == "images"]
    _exigir(bool(posicoes), f"A imagem precisa estar em uma pasta images: {imagem}")
    partes[posicoes[-1]] = "labels"
    return Path(*partes).with_suffix(".txt")

def _validar_label(arquivo, quantidade_classes):
    """Valida IDs e caixas normalizadas de um arquivo YOLO."""

    if not arquivo.exists():
        return 0  # Imagem sem label pode representar apenas fundo

    _exigir(arquivo.is_file(), f"Label invalido: {arquivo}")

    try:
        linhas = arquivo.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeError as erro:
        raise ErroDataset(f"Nao foi possivel ler o label: {arquivo}") from erro

    total = 0
    for numero, linha in enumerate(linhas, 1):
        if not linha.strip():
            continue

        campos = linha.split()
        local = f"{arquivo} (linha {numero})"
        _exigir(len(campos) == 5,
                f"Label YOLO deve ter 5 valores: classe x y largura altura: {local}")

        try:
            indice = int(campos[0])
            valores = [float(campo) for campo in campos[1:]]
        except ValueError as erro:
            raise ErroDataset(f"Numero invalido no label: {local}") from erro

        _exigir(0 <= indice < quantidade_classes,
                f"Classe {indice} fora do intervalo 0..{quantidade_classes - 1}: {local}")
        _exigir(all(math.isfinite(v) and 0 <= v <= 1 for v in valores),
                f"Coordenadas devem estar entre 0 e 1: {local}")

        x, y, largura, altura = valores
        _exigir(largura > 0 and altura > 0,
                f"Largura e altura devem ser positivas: {local}")
        tolerancia = 1e-5
        _exigir(
            x - largura / 2 >= -tolerancia
            and x + largura / 2 <= 1 + tolerancia
            and y - altura / 2 >= -tolerancia
            and y + altura / 2 <= 1 + tolerancia,
            f"Caixa fora dos limites da imagem: {local}"
        )
        total += 1

    return total

def _validar_imagens(arquivos, quantidade_classes):
    """Verifica a leitura das imagens e seus respectivos labels."""

    anotacoes = 0
    labels_vistos = set()

    for arquivo in arquivos:
        try:
            with Image.open(arquivo) as imagem:
                imagem.verify()
        except (OSError, UnidentifiedImageError, ValueError) as erro:
            raise ErroDataset(f"Imagem invalida ou corrompida: {arquivo}") from erro

        label = _label_da_imagem(arquivo)
        _exigir(label not in labels_vistos,
                f"Duas imagens compartilham o mesmo label: {label}")
        labels_vistos.add(label)
        anotacoes += _validar_label(label, quantidade_classes)

    return anotacoes

def _verificar_labels_orfaos(pasta_labels, imagens):
    """Rejeita anotacoes que nao correspondem a imagens existentes."""

    if not pasta_labels.exists():
        return

    esperados = {_label_da_imagem(imagem) for imagem in imagens}
    for label in pasta_labels.rglob("*.txt"):
        _exigir(label in esperados, f"Label sem imagem correspondente: {label}")

def _salvar_yaml(caminho, raiz, pastas, nomes):
    """Gera YAML com caminho absoluto para o Ultralytics."""

    dados = {"path": str(raiz), "train": pastas["train"],
             "val": pastas["val"], "names": nomes}
    if "test" in pastas:
        dados["test"] = pastas["test"]

    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(yaml.safe_dump(dados, allow_unicode=True, sort_keys=False),
                       encoding="utf-8")

def _dataset_com_yaml(origem, configuracao, projeto, avaliar_test):
    """Valida um dataset ja dividido e normaliza seu arquivo YAML."""

    arquivo = _resolver(configuracao["yaml"], origem)
    _exigir(arquivo.is_file(), f"Arquivo YAML inexistente: {arquivo}")

    try:
        dados = yaml.safe_load(arquivo.read_text(encoding="utf-8-sig"))
    except (yaml.YAMLError, UnicodeError) as erro:
        raise ErroDataset(f"YAML invalido: {arquivo}") from erro

    _exigir(isinstance(dados, dict), "O YAML precisa conter um dicionario")
    nomes = _classes_yaml(dados, arquivo)

    # Nesta primeira versao, 'path' relativo e interpretado pelo YAML.
    raiz = _resolver(dados.get("path", "."), arquivo.parent)
    _exigir(raiz.is_dir(), f"Raiz do dataset inexistente: {raiz}")

    pastas = {}
    contagens = {}
    conjuntos = {}
    for chave in ("train", "val", "test"):
        if chave not in dados:
            continue
        _exigir(isinstance(dados[chave], str) and dados[chave].strip(),
                f"O campo {chave} deve apontar para uma pasta de imagens")
        pasta = _resolver(dados[chave], raiz)
        imagens = _imagens(pasta)
        _validar_imagens(imagens, len(nomes))
        pastas[chave] = str(pasta)
        contagens["validation" if chave == "val" else chave] = len(imagens)
        conjuntos[chave] = set(imagens)

    _exigir("train" in pastas and "val" in pastas,
            "O YAML precisa declarar train e val")
    _exigir(not avaliar_test or "test" in pastas,
            "EVALUATE test exige uma divisao test no YAML")
    _exigir(any(_validar_label(_label_da_imagem(img), len(nomes))
                for img in conjuntos["train"]),
            "Treinamento sem nenhuma anotacao de objeto")

    chaves = list(conjuntos)
    for indice, primeiro in enumerate(chaves):
        for segundo in chaves[indice + 1:]:
            _exigir(not conjuntos[primeiro].intersection(conjuntos[segundo]),
                    f"Imagens repetidas entre {primeiro} e {segundo}")

    codigo = hashlib.sha256(str(arquivo).encode()).hexdigest()[:8]
    yaml_final = projeto / "outputs" / "datasets_preparados" / "configs" / f"{origem.name}_{codigo}.yaml"
    _salvar_yaml(yaml_final, raiz, pastas, nomes)
    return DatasetPreparado(yaml_final, nomes, contagens, origem, False)

def _dataset_com_split(origem, configuracao, split, projeto):
    """Divide os dados em pastas YOLO sem modificar os originais."""

    nomes = _classes_txt(_resolver(configuracao["classes"], origem))
    pasta_imagens = origem / "images"
    imagens = _imagens(pasta_imagens)
    _verificar_labels_orfaos(origem / "labels", imagens)
    _validar_imagens(imagens, len(nomes))
    _exigir(any(_validar_label(_label_da_imagem(img), len(nomes)) for img in imagens),
            "Treinamento sem nenhuma anotacao de objeto")

    pesos = {"train": split["train"], "val": split["validation"]}
    if "test" in split:
        pesos["test"] = split["test"]

    # Distribui as sobras para que a quantidade final seja exata.
    brutos = {nome: len(imagens) * proporcao for nome, proporcao in pesos.items()}
    quantidades = {nome: math.floor(valor) for nome, valor in brutos.items()}
    faltantes = len(imagens) - sum(quantidades.values())
    maiores = sorted(pesos, key=lambda n: brutos[n] - quantidades[n], reverse=True)
    for nome in maiores[:faltantes]:
        quantidades[nome] += 1

    _exigir(all(quantidade > 0 for quantidade in quantidades.values()),
            "Poucas imagens para as proporcoes escolhidas no SPLIT")

    assinatura = hashlib.sha256(str(origem).encode()).hexdigest()[:8]
    destino = projeto / "outputs" / "datasets_preparados" / f"{origem.name}_{assinatura}"
    _exigir(not destino.exists(),
            f"Dataset preparado ja existe: {destino}. Remova-o para refazer o SPLIT")
    _exigir(not destino.is_relative_to(origem),
            "A pasta de destino nao pode ficar dentro do dataset original")

    embaralhadas = imagens.copy()
    random.Random(split.get("seed", 42)).shuffle(embaralhadas)

    # Garante que o treino contenha ao menos um objeto anotado.
    treino = quantidades["train"]
    tem_objeto = lambda img: _validar_label(_label_da_imagem(img), len(nomes)) > 0
    if not any(tem_objeto(img) for img in embaralhadas[:treino]):
        indice = next((i for i in range(treino, len(embaralhadas))
                       if tem_objeto(embaralhadas[i])), None)
        _exigir(indice is not None, "Nenhuma anotacao disponivel para o treino")
        embaralhadas[0], embaralhadas[indice] = embaralhadas[indice], embaralhadas[0]

    pastas = {nome: f"images/{nome}" for nome in pesos}
    contagens = {"validation" if nome == "val" else nome: quantidade
                 for nome, quantidade in quantidades.items()}

    destino.mkdir(parents=True)
    try:
        inicio = 0
        for conjunto, quantidade in quantidades.items():
            for imagem in embaralhadas[inicio:inicio + quantidade]:
                relativa = imagem.relative_to(pasta_imagens)
                nova_imagem = destino / "images" / conjunto / relativa
                nova_label = destino / "labels" / conjunto / relativa.with_suffix(".txt")
                nova_imagem.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(imagem, nova_imagem)

                label = _label_da_imagem(imagem)
                if label.is_file():
                    nova_label.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(label, nova_label)

            inicio += quantidade

        arquivo_yaml = destino / "data.yaml"
        _salvar_yaml(arquivo_yaml, destino.resolve(), pastas, nomes)
    except Exception:
        shutil.rmtree(destino)
        raise

    return DatasetPreparado(arquivo_yaml, nomes, contagens, origem, True)

def preparar_dataset(programa: Programa, raiz_projeto=None):
    """Valida a AST, verifica dados YOLO e prepara o YAML de treino."""

    validar_programa(programa)
    projeto = Path(raiz_projeto).resolve() if raiz_projeto else Path(__file__).resolve().parents[1]
    comandos = {"MODEL" if isinstance(i, Modelo) else i.nome: i
                for i in programa.instrucoes}

    config = comandos["DATASET"].parametros
    origem = _resolver(config["path"], projeto)
    _exigir(origem.is_dir(), f"Pasta do dataset inexistente: {origem}")

    avaliacao = comandos.get("EVALUATE")
    avaliar_test = bool(avaliacao and avaliacao.parametros["conjunto"] == "test")

    if "yaml" in config:
        return _dataset_com_yaml(origem, config, projeto, avaliar_test)

    return _dataset_com_split(origem, config, comandos["SPLIT"].parametros, projeto)