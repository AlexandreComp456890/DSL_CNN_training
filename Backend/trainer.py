"""Executa treinamentos YOLO e coleta metricas de avaliacao da DSL."""

import argparse
import math
import shutil
import sys
import tempfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable
from Backend.datasets import DatasetPreparado, preparar_dataset
from Language.nodes import Modelo, Programa
from Language.semantic import (arquivo_modelo_yolo, validar_programa, versoes_comparacao)

class ErroTreinamento(ValueError):
    """Representa um problema na execucao de um experimento YOLO."""

@dataclass
class ResultadoTreinamento:
    """Guarda informacoes do treinamento para XLSX, JSON e graficos."""

    modelo: str
    versao: int
    tamanho: str
    pretrained: bool
    arquivo_inicial: str
    arquivo_dataset: Path
    pasta_treinamento: Path
    pesos_melhores: Path | None
    tempo_treino_seg: float
    conjunto_avaliacao: str | None = None
    map50: float | None = None
    map50_95: float | None = None
    precisao: float | None = None
    recall: float | None = None
    tempo_avaliacao_seg: float | None = None

    def para_dict(self):
        """Converte o resultado para valores compativeis com Excel e JSON."""
        dados = asdict(self)
        for chave in ("arquivo_dataset", "pasta_treinamento", "pesos_melhores"):
            if dados[chave] is not None:
                dados[chave] = str(dados[chave])
        return dados

def _comandos(programa):
    """Organiza os comandos da AST pelo nome."""
    return {
        "MODEL" if isinstance(instrucao, Modelo) else instrucao.nome: instrucao
        for instrucao in programa.instrucoes
    }

def _argumentos_treino(parametros, arquivo_yaml, pasta_saida, nome):
    """Traduz os parametros da DSL para a API do Ultralytics."""
    argumentos = {
        "data": str(arquivo_yaml),
        "project": str(pasta_saida),
        "name": nome,
        "exist_ok": False,
        "workers": 0,
        "plots": True,
    }

    for chave in ("epochs", "batch", "imgsz", "device", "seed", "patience"):
        if chave in parametros:
            argumentos[chave] = parametros[chave]

    if "optimizer" in parametros:
        otimizadores = {
            "auto": "auto", "sgd": "SGD", "adam": "Adam", "adamw": "AdamW",
            "rmsprop": "RMSProp", "nadam": "NAdam", "radam": "RAdam",
        }
        argumentos["optimizer"] = otimizadores[parametros["optimizer"].lower()]

    if "lr" in parametros:
        argumentos["lr0"] = parametros["lr"]
        if parametros.get("optimizer", "auto").lower() == "auto":
            print("Aviso: optimizer=auto pode ignorar o lr definido na DSL.")

    return argumentos

def _localizar_pesos(modelo_yolo, pasta_padrao):
    """Localiza o best.pt ou last.pt salvo pelo treinamento."""
    treinador = getattr(modelo_yolo, "trainer", None)
    pasta = Path(getattr(treinador, "save_dir", pasta_padrao)).resolve()

    for atributo in ("best", "last"):
        caminho = getattr(treinador, atributo, None)
        if caminho and Path(caminho).is_file():
            return pasta, Path(caminho).resolve()

    for nome in ("best.pt", "last.pt"):
        caminho = pasta / "weights" / nome
        if caminho.is_file():
            return pasta, caminho.resolve()

    return pasta, None

def _valor_metrica(caixas, atributo, modelo):
    """Extrai um numero real e finito das metricas de deteccao."""
    try:
        valor = float(getattr(caixas, atributo))
    except (TypeError, ValueError, AttributeError) as erro:
        raise ErroTreinamento(
            f"A avaliacao de {modelo} nao retornou a metrica {atributo}"
        ) from erro

    if not math.isfinite(valor):
        raise ErroTreinamento(f"Metrica {atributo} invalida para {modelo}")
    return valor

def _carregar_ultralytics():
    """Carrega a dependencia somente quando um treino real e solicitado."""
    try:
        from ultralytics import YOLO
    except ImportError as erro:
        raise ErroTreinamento(
            "Ultralytics nao instalado. Execute: python -m pip install ultralytics"
        ) from erro
    return YOLO

def _copiar_execucao(pasta_origem, pasta_destino, nome):
    """Copia os arquivos de um treino sem sobrescrever execucoes anteriores."""
    pasta_origem = Path(pasta_origem)
    if not pasta_origem.is_dir():
        raise ErroTreinamento(
            f"Ultralytics nao criou a pasta de resultados: {pasta_origem}"
        )

    pasta_destino = Path(pasta_destino)
    pasta_destino.mkdir(parents=True, exist_ok=True)
    destino = pasta_destino / nome
    numero = 2
    while destino.exists():
        destino = pasta_destino / f"{nome}-{numero}"
        numero += 1

    shutil.copytree(pasta_origem, destino)
    return destino

def executar_treinamentos(
    programa: Programa,
    dados: DatasetPreparado,
    raiz_projeto=None,
    fabrica_yolo: Callable | None = None,
) -> list[ResultadoTreinamento]:
    """Treina os modelos e salva tudo no outputs original do projeto.

    No Windows, se a pasta do projeto tem acentos, grava inicialmente os
    arquivos do Ultralytics em uma pasta temporaria ASCII. Depois copia
    checkpoints e graficos para outputs, sem mover a pasta do projeto.
    Os testes simulados continuam usando os caminhos originais.
    """
    validar_programa(programa)
    if not isinstance(dados, DatasetPreparado):
        raise ErroTreinamento("O dataset deve ser um DatasetPreparado")

    arquivo_yaml = Path(dados.arquivo_yaml).resolve()
    if not arquivo_yaml.is_file():
        raise ErroTreinamento(f"YAML preparado nao encontrado: {arquivo_yaml}")

    projeto = (
        Path(raiz_projeto).resolve()
        if raiz_projeto is not None
        else Path(__file__).resolve().parents[1]
    )
    comandos = _comandos(programa)
    config_modelo = comandos["MODEL"]
    parametros = comandos["TRAIN"].parametros
    avaliacao = comandos.get("EVALUATE")

    versoes = [config_modelo.parametros["version"]]
    if "COMPARE" in comandos:
        versoes = versoes_comparacao(comandos["COMPARE"])

    fabrica = fabrica_yolo if fabrica_yolo is not None else _carregar_ultralytics()
    pasta_treinos = projeto / "outputs" / "treinamentos"
    pasta_avaliacoes = projeto / "outputs" / "avaliacoes"
    resultados = []

    # Somente treinos REAIS no Windows com caminho Unicode usam o desvio.
    # Os mocks de test_trainer.py permanecem exatamente como antes.
    usar_temporario = (
        sys.platform == "win32"
        and fabrica_yolo is None
        and not str(projeto).isascii()
    )

    if usar_temporario:
        raiz_temp = Path(tempfile.gettempdir())
        if not str(raiz_temp).isascii():
            raise ErroTreinamento(
                "A pasta temporaria do Windows tambem possui acentos: "
                f"{raiz_temp}. Configure TEMP/TMP para um caminho ASCII."
            )
        contexto = tempfile.TemporaryDirectory(prefix="dsl_yolo_", dir=raiz_temp)
        print(
            "\nCompatibilidade Windows: salvando temporariamente os arquivos "
            "YOLO em um caminho sem acentos."
        )
        print("O projeto continuara na pasta original.")
    else:
        contexto = nullcontext(None)

    with contexto as diretorio_temporario:
        if usar_temporario:
            raiz_saida_yolo = Path(diretorio_temporario)
            pasta_treinos_yolo = raiz_saida_yolo / "treinamentos"
            pasta_avaliacoes_yolo = raiz_saida_yolo / "avaliacoes"
        else:
            pasta_treinos_yolo = pasta_treinos
            pasta_avaliacoes_yolo = pasta_avaliacoes

        for indice, versao in enumerate(versoes, 1):
            tamanho = config_modelo.parametros["size"]
            nome = f"yolo{versao}{tamanho}"
            arquivo_modelo = arquivo_modelo_yolo(config_modelo, versao)
            pretreinado = config_modelo.parametros.get("pretrained", True)

            print(f"\n[{indice}/{len(versoes)}] Treinando {nome} ({arquivo_modelo})")
            try:
                modelo = fabrica(arquivo_modelo)
                argumentos = _argumentos_treino(
                    parametros, arquivo_yaml, pasta_treinos_yolo, nome
                )
                argumentos["pretrained"] = pretreinado

                inicio = perf_counter()
                modelo.train(**argumentos)
                tempo_treino = perf_counter() - inicio

                pasta_real, pesos = _localizar_pesos(
                    modelo, pasta_treinos_yolo / nome
                )

                if usar_temporario:
                    pasta_final = _copiar_execucao(pasta_real, pasta_treinos, nome)
                    pesos_final = (
                        pasta_final / pesos.relative_to(pasta_real)
                        if pesos is not None else None
                    )
                    print(f"Treinamento copiado para: {pasta_final}")
                else:
                    pasta_final = pasta_real
                    pesos_final = pesos

                resultado = ResultadoTreinamento(
                    modelo=nome,
                    versao=versao,
                    tamanho=tamanho,
                    pretrained=pretreinado,
                    arquivo_inicial=arquivo_modelo,
                    arquivo_dataset=arquivo_yaml,
                    pasta_treinamento=pasta_final,
                    pesos_melhores=pesos_final,
                    tempo_treino_seg=round(tempo_treino, 3),
                )

                if avaliacao is not None:
                    conjunto = avaliacao.parametros["conjunto"]
                    print(f"Avaliando {nome} no conjunto {conjunto}...")
                    # Para evitar caminhos Unicode durante o val(),
                    # o checkpoint temporario ainda existe neste momento.
                    modelo_avaliacao = fabrica(str(pesos)) if pesos is not None else modelo
                    inicio_avaliacao = perf_counter()
                    metricas = modelo_avaliacao.val(
                        data=str(arquivo_yaml),
                        split="test" if conjunto == "test" else "val",
                        imgsz=parametros.get("imgsz", 640),
                        batch=parametros.get("batch", 16),
                        **({"device": parametros["device"]} if "device" in parametros else {}),
                        project=str(pasta_avaliacoes_yolo),
                        name=nome,
                        exist_ok=False,
                        workers=0,
                        plots=True,
                    )
                    resultado.conjunto_avaliacao = conjunto
                    resultado.tempo_avaliacao_seg = round(
                        perf_counter() - inicio_avaliacao, 3
                    )
                    caixas = getattr(metricas, "box", None)
                    if caixas is None:
                        raise ErroTreinamento(
                            f"Avaliacao de {nome} sem metricas de deteccao"
                        )

                    resultado.map50 = _valor_metrica(caixas, "map50", nome)
                    resultado.map50_95 = _valor_metrica(caixas, "map", nome)
                    resultado.precisao = _valor_metrica(caixas, "mp", nome)
                    resultado.recall = _valor_metrica(caixas, "mr", nome)

                    if usar_temporario:
                        pasta_salva = getattr(metricas, "save_dir", None)
                        pasta_val_temp = (
                            Path(pasta_salva) if pasta_salva
                            else pasta_avaliacoes_yolo / nome
                        )
                        if not pasta_val_temp.is_dir():
                            pasta_val_temp = pasta_avaliacoes_yolo / nome
                        if pasta_val_temp.is_dir():
                            destino_val = _copiar_execucao(
                                pasta_val_temp, pasta_avaliacoes, nome
                            )
                            print(f"Avaliacao copiada para: {destino_val}")

                    print(
                        f"{nome}: mAP50={resultado.map50:.4f}, "
                        f"mAP50-95={resultado.map50_95:.4f}, "
                        f"precisao={resultado.precisao:.4f}, "
                        f"recall={resultado.recall:.4f}"
                    )

                print(f"Treinamento concluido: {resultado.pasta_treinamento}")
                resultados.append(resultado)
            except ErroTreinamento:
                raise
            except Exception as erro:
                raise ErroTreinamento(f"Erro ao executar {nome}: {erro}") from erro

    return resultados

def main(argv=None):
    """Executa treinamento YOLO diretamente pelo modulo trainer."""
    cli = argparse.ArgumentParser(
        description="Executa treinamento YOLO a partir da DSL."
    )
    cli.add_argument("arquivo", help="Caminho do arquivo .dsl")
    args = cli.parse_args(argv)

    projeto = Path(__file__).resolve().parents[1]
    arquivo = Path(args.arquivo)
    if not arquivo.is_absolute():
        arquivo = projeto / arquivo

    try:
        from Language.lexer import criar_lexer
        from Language.parser import criar_parser

        codigo = arquivo.read_text(encoding="utf-8")
        programa = criar_parser().parse(codigo, lexer=criar_lexer())
        validar_programa(programa)
        dados = preparar_dataset(programa, projeto)
        print(f"Dataset validado: {dados.quantidades} | classes: {len(dados.classes)}")
        resultados = executar_treinamentos(programa, dados, projeto)

        print("\nResumo dos experimentos:")
        for resultado in resultados:
            if resultado.map50_95 is None:
                print(f"- {resultado.modelo}: treino concluido sem EVALUATE")
            else:
                print(
                    f"- {resultado.modelo}: mAP50-95={resultado.map50_95:.4f}, "
                    f"tempo={resultado.tempo_treino_seg:.2f}s"
                )

        from Backend.reports import gerar_relatorio
        relatorio = gerar_relatorio(programa, resultados, projeto)
        if relatorio is not None:
            print(f"\nRelatorio gerado: {relatorio.arquivo}")
            for grafico in relatorio.graficos:
                print(f"Grafico gerado: {grafico}")
        return 0

    except (OSError, UnicodeError, SyntaxError, ValueError) as erro:
        print(f"Erro: {erro}", file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.exit(main())