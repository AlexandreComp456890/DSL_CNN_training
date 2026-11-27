"""Gera relatorios de treinamentos YOLO em Excel formatado ou JSON."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from Backend.excel_relatorio import gerar_excel_visual
from Language.nodes import Comando, Programa
from Language.semantic import validar_programa

if TYPE_CHECKING:
    from Backend.trainer import ResultadoTreinamento

class ErroRelatorio(ValueError):
    """Indica um erro na criacao ou nos resultados do relatorio."""

@dataclass
class RelatorioGerado:
    """Informa o arquivo criado pelo comando REPORT."""

    arquivo: Path
    graficos: list[Path]
    excel: Path | None = None

# Campos tecnicos guardados no JSON e recebidos do trainer
CAMPOS_RESULTADO = (
    "modelo",
    "versao",
    "tamanho",
    "pretrained",
    "arquivo_inicial",
    "arquivo_dataset",
    "pasta_treinamento",
    "pesos_melhores",
    "tempo_treino_seg",
    "conjunto_avaliacao",
    "map50",
    "map50_95",
    "precisao",
    "recall",
    "tempo_avaliacao_seg",
)

def _extrair_comando(programa, nome):
    """Busca um comando pelo nome dentro da AST."""

    return next(
        (
            item
            for item in programa.instrucoes
            if isinstance(item, Comando) and item.nome == nome
        ),
        None,
    )

def _validar_resultados(resultados, exige_metricas):
    """Verifica os resultados antes de salvar o relatorio."""

    if not resultados:
        raise ErroRelatorio(
            "REPORT exige pelo menos um treinamento concluido"
        )

    nomes = set()
    linhas = []

    for resultado in resultados:
        try:
            dados = resultado.para_dict()
        except (AttributeError, TypeError) as erro:
            raise ErroRelatorio(
                "Resultado de treinamento invalido"
            ) from erro

        if not isinstance(dados, dict) or any(
            campo not in dados for campo in CAMPOS_RESULTADO
        ):
            raise ErroRelatorio(
                "Resultado de treinamento incompleto"
            )

        modelo = dados["modelo"]

        if (
            not isinstance(modelo, str)
            or not modelo.strip()
            or modelo in nomes
        ):
            raise ErroRelatorio(
                "REPORT exige nomes de modelos distintos e validos"
            )

        nomes.add(modelo)

        # Metricas variam de 0 a 1 e exigem EVALUATE
        for campo in (
            "map50",
            "map50_95",
            "precisao",
            "recall"
        ):
            valor = dados[campo]

            if valor is None and not exige_metricas:
                continue

            if (
                type(valor) not in (int, float)
                or not math.isfinite(valor)
                or not 0 <= valor <= 1
            ):
                raise ErroRelatorio(
                    f"Metrica ausente ou invalida em {modelo}: {campo}"
                )

        # O tempo de avaliacao so existe se EVALUATE foi executado
        for campo in (
            "tempo_treino_seg",
            "tempo_avaliacao_seg"
        ):
            valor = dados[campo]

            if (
                valor is None
                and campo == "tempo_avaliacao_seg"
                and not exige_metricas
            ):
                continue

            if (
                type(valor) not in (int, float)
                or not math.isfinite(valor)
                or valor < 0
            ):
                raise ErroRelatorio(
                    f"Tempo invalido em {modelo}: {campo}"
                )

        linhas.append({
            campo: dados[campo]
            for campo in CAMPOS_RESULTADO
        })

    return linhas

def gerar_relatorio(
    programa: Programa,
    resultados: "list[ResultadoTreinamento]",
    raiz_projeto=None,
) -> RelatorioGerado | None:
    """Gera XLSX com graficos ou JSON, conforme a instrucao REPORT."""

    # Confere as regras da DSL
    validar_programa(programa)

    report = _extrair_comando(programa, "REPORT")

    # REPORT e opcional
    if report is None:
        return None

    # Identifica a pasta raiz do projeto
    projeto = (
        Path(raiz_projeto).resolve()
        if raiz_projeto is not None
        else Path(__file__).resolve().parents[1]
    )

    # Recupera o caminho definido pelo usuario
    destino = Path(report.parametros["path"])

    if not destino.is_absolute():
        destino = projeto / destino

    destino = destino.resolve()

    # Nao permite escrever arquivos fora da raiz do projeto
    if not destino.is_relative_to(projeto):
        raise ErroRelatorio(
            "REPORT path deve ficar dentro da pasta do projeto"
        )

    formato = report.parametros["format"]

    if formato not in ("xlsx", "json"):
        raise ErroRelatorio(
            "REPORT aceita apenas xlsx ou json"
        )

    # Valida as metricas antes de gerar o arquivo
    linhas = _validar_resultados(
        resultados,
        exige_metricas=(
            _extrair_comando(programa, "EVALUATE") is not None
        ),
    )

    # Recupera a quantidade de epocas
    treino = _extrair_comando(programa, "TRAIN")

    epocas = (
        treino.parametros.get("epochs", 100)
        if treino is not None
        else None
    )

    # Cria as pastas de saida
    destino.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Gera Excel colorido com graficos internos
    if formato == "xlsx":
        # Gera Excel e tambem salva os graficos PNG
        graficos = gerar_excel_visual(
            destino,
            linhas,
            epocas
        )

        return RelatorioGerado(
            arquivo=destino,
            graficos=graficos,
            excel=destino
        )

    # Gera JSON com detalhes completos
    conteudo = {
        "quantidade_modelos": len(linhas),
        "comparacao": (
            _extrair_comando(programa, "COMPARE") is not None
        ),
        "epocas": epocas,
        "resultados": linhas,
    }

    with destino.open(
        "w",
        encoding="utf-8"
    ) as arquivo:
        json.dump(
            conteudo,
            arquivo,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )

    return RelatorioGerado(
        arquivo=destino,
        graficos=[],
        excel=None
    )