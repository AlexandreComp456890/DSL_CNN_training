"""Gera Excel colorido com tabela, explicacoes e graficos, alem dos PNGs."""

import argparse
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import Workbook, load_workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins
from openpyxl.worksheet.pagebreak import Break
from openpyxl.worksheet.properties import PageSetupProperties

AZUL = "17324D"
AZUL_CLARO = "244767"
BRANCO = "FFFFFF"
FUNDO = "F2F6FA"
TEXTO = "253858"
BORDA = "DDE5ED"
CORES = ("16A085", "4189C5")

def _numero(valor):
    """Converte metricas e tempos para numeros validos."""

    if valor is None or valor == "":
        return None

    if isinstance(valor, bool):
        raise ValueError("Numero invalido no relatorio")

    numero = float(valor)

    if not math.isfinite(numero):
        raise ValueError("Numero nao finito no relatorio")

    return numero

def _cartao(ws, inicio, fim, rotulo, valor):
    """Desenha os cartoes de resumo do Excel."""

    ws.merge_cells(
        start_row=5,
        start_column=inicio,
        end_row=5,
        end_column=fim
    )

    ws.merge_cells(
        start_row=6,
        start_column=inicio,
        end_row=7,
        end_column=fim
    )

    for linha in (5, 6, 7):
        for coluna in range(inicio, fim + 1):
            cor = AZUL_CLARO if linha == 5 else "E8F5F2"

            ws.cell(linha, coluna).fill = PatternFill(
                "solid",
                fgColor=cor
            )

    titulo = ws.cell(5, inicio, rotulo)
    titulo.font = Font(
        name="Calibri",
        size=10,
        bold=True,
        color=BRANCO
    )
    titulo.alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    destaque = ws.cell(6, inicio, valor)
    destaque.font = Font(
        name="Calibri",
        size=15,
        bold=True,
        color=AZUL
    )
    destaque.alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

def _grafico_excel(
    ws,
    titulo,
    colunas,
    ultima,
    ancora,
    percentual=False
):
    """Insere grafico nativo do Excel sem sobreposicao."""

    grafico = BarChart()
    grafico.type = "col"
    grafico.style = 10
    grafico.title = titulo

    grafico.x_axis.title = "Modelo YOLO"
    grafico.y_axis.title = (
        "Proporcao" if percentual else "Segundos"
    )

    # Tamanho fixo para nao ultrapassar a largura da tabela
    grafico.width = 19.5
    grafico.height = 10

    if percentual:
        grafico.y_axis.scaling.min = 0
        grafico.y_axis.scaling.max = 1
        grafico.y_axis.numFmt = "0%"

    for coluna in colunas:
        dados = Reference(
            ws,
            min_col=coluna,
            min_row=11,
            max_row=ultima
        )

        grafico.add_data(
            dados,
            titles_from_data=True
        )

    categorias = Reference(
        ws,
        min_col=1,
        min_row=12,
        max_row=ultima
    )

    grafico.set_categories(categorias)

    for serie, cor in zip(grafico.series, CORES):
        serie.graphicalProperties.solidFill = cor
        serie.graphicalProperties.line.noFill = True

    if len(colunas) == 1:
        grafico.legend = None

    grafico.dLbls = DataLabelList()
    grafico.dLbls.showVal = True
    grafico.dLbls.numFmt = (
        "0%" if percentual else "0.0"
    )

    ws.add_chart(grafico, ancora)

def _grafico_png(
    destino,
    titulo,
    modelos,
    series,
    percentual
):
    """Gera uma imagem PNG independente do Excel."""

    fig, ax = plt.subplots(figsize=(10, 4.7))

    quantidade = len(series)
    largura = 0.64 / quantidade
    posicoes = list(range(len(modelos)))

    for indice, (rotulo, valores) in enumerate(series):
        alturas = [
            float(valor) * (100 if percentual else 1)
            for valor in valores
        ]

        deslocamento = (
            indice - (quantidade - 1) / 2
        ) * largura

        x = [
            posicao + deslocamento
            for posicao in posicoes
        ]

        barras = ax.bar(
            x,
            alturas,
            width=largura * 0.92,
            color=f"#{CORES[indice % len(CORES)]}",
            label=rotulo
        )

        for barra, valor in zip(barras, alturas):
            texto = (
                f"{valor:.1f}%"
                if percentual
                else f"{valor:.1f} s"
            )

            ax.annotate(
                texto,
                (
                    barra.get_x() + barra.get_width() / 2,
                    barra.get_height()
                ),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

    ax.set_title(
        titulo,
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    ax.set_xticks(posicoes, modelos)

    ax.set_ylabel(
        "Percentual (%)"
        if percentual
        else "Tempo (s)"
    )

    maior = max(
        float(valor) * (100 if percentual else 1)
        for _, valores in series
        for valor in valores
    )

    ax.set_ylim(
        0,
        105 if percentual else max(1, maior * 1.2)
    )

    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    if quantidade > 1:
        ax.legend(frameon=False)

    fig.tight_layout()

    fig.savefig(
        destino,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close(fig)

    return destino

def gerar_excel_visual(destino, linhas, epocas=None):
    """Salva Excel original corrigido e retorna os PNGs gerados."""

    if not 1 <= len(linhas) <= 5:
        raise ValueError(
            "O relatorio exige de 1 ate 5 modelos"
        )

    destino = Path(destino)

    if destino.suffix.lower() != ".xlsx":
        raise ValueError(
            "O relatorio exige extensao .xlsx"
        )

    destino.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    modelos = [
        str(dados["modelo"])
        for dados in linhas
    ]

    tempos = [
        _numero(dados.get("tempo_treino_seg"))
        for dados in linhas
    ]

    if any(
        tempo is None or tempo < 0
        for tempo in tempos
    ):
        raise ValueError(
            "Tempo de treinamento invalido"
        )

    campos = (
        "map50",
        "map50_95",
        "precisao",
        "recall"
    )

    presentes = [
        _numero(dados.get(campo)) is not None
        for dados in linhas
        for campo in campos
    ]

    if any(presentes) and not all(presentes):
        raise ValueError(
            "Metricas de avaliacao incompletas"
        )

    tem_avaliacao = all(presentes)

    # Cria a planilha original
    wb = Workbook()
    ws = wb.active

    ws.title = "Resumo YOLO"
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "C12"

    larguras = (
        21, 13, 16, 18,
        17, 17, 20, 21
    )

    for coluna, largura in enumerate(larguras, 1):
        letra = get_column_letter(coluna)
        ws.column_dimensions[letra].width = largura

    # Cabecalho principal
    ws.merge_cells("A1:H2")

    ws["A1"] = "RELATORIO DE EXPERIMENTOS YOLO"
    ws["A1"].font = Font(
        name="Calibri",
        size=20,
        bold=True,
        color=BRANCO
    )
    ws["A1"].alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    for linha in ws["A1:H2"]:
        for celula in linha:
            celula.fill = PatternFill(
                "solid",
                fgColor=AZUL
            )

    ws.row_dimensions[1].height = 25
    ws.row_dimensions[2].height = 19

    # Subtitulo
    conjuntos = sorted({
        str(dados.get("conjunto_avaliacao") or "-")
        for dados in linhas
    })

    ws.merge_cells("A3:H3")

    ws["A3"] = (
        f"Experimento com {len(linhas)} modelo(s) | "
        f"Avaliacao: {', '.join(conjuntos)}"
    )

    ws["A3"].font = Font(
        name="Calibri",
        size=11,
        italic=True,
        color=TEXTO
    )

    ws["A3"].alignment = Alignment(
        horizontal="center",
        vertical="center"
    )

    ws.row_dimensions[3].height = 24

    # Cartoes informativos
    quantidade = f"{len(linhas)} modelo"

    if len(linhas) != 1:
        quantidade += "s"

    _cartao(ws, 1, 2, "MODELOS", quantidade)
    _cartao(
        ws,
        3,
        4,
        "EPOCAS",
        "-" if epocas is None else str(epocas)
    )
    _cartao(
        ws,
        5,
        6,
        "TEMPO TOTAL",
        f"{sum(tempos):.2f} s"
    )
    _cartao(
        ws,
        7,
        8,
        "CONJUNTO",
        ", ".join(conjuntos)
    )

    for linha in (5, 6, 7):
        ws.row_dimensions[linha].height = 22

    # Titulo da tabela
    ws.merge_cells("A9:H9")

    ws["A9"] = "RESULTADOS DOS MODELOS"
    ws["A9"].font = Font(
        name="Calibri",
        size=13,
        bold=True,
        color=AZUL
    )

    ws.row_dimensions[9].height = 22

    cabecalhos = (
        "Modelo",
        "Epocas",
        "mAP50",
        "mAP50-95",
        "Precisao",
        "Recall",
        "Tempo treino (s)",
        "Conjunto avaliado"
    )

    for coluna, texto in enumerate(cabecalhos, 1):
        celula = ws.cell(11, coluna, texto)

        celula.fill = PatternFill(
            "solid",
            fgColor=AZUL
        )

        celula.font = Font(
            name="Calibri",
            bold=True,
            color=BRANCO
        )

        celula.alignment = Alignment(
            horizontal="center",
            vertical="center",
            wrap_text=True
        )

    ws.row_dimensions[11].height = 32

    # Uma linha para cada YOLO
    for indice, dados in enumerate(linhas):
        linha = 12 + indice

        valores = (
            modelos[indice],
            epocas,
            _numero(dados.get("map50")),
            _numero(dados.get("map50_95")),
            _numero(dados.get("precisao")),
            _numero(dados.get("recall")),
            tempos[indice],
            dados.get("conjunto_avaliacao") or "-"
        )

        ws.row_dimensions[linha].height = 26

        for coluna, valor in enumerate(valores, 1):
            celula = ws.cell(
                linha,
                coluna,
                valor
            )

            cor = (
                BRANCO
                if indice % 2 == 0
                else FUNDO
            )

            celula.fill = PatternFill(
                "solid",
                fgColor=cor
            )

            celula.font = Font(
                name="Calibri",
                color=TEXTO,
                bold=(coluna == 1)
            )

            celula.alignment = Alignment(
                horizontal="center",
                vertical="center"
            )

            celula.border = Border(
                bottom=Side(
                    style="hair",
                    color=BORDA
                )
            )

            if coluna in (3, 4, 5, 6):
                celula.number_format = "0.00%"

            elif coluna == 7:
                celula.number_format = '0.00" s"'

    ultima = 11 + len(linhas)
    ws.auto_filter.ref = f"A11:H{ultima}"

    # Mantem a secao original COMO LER AS METRICAS
    notas = (
        "mAP50: qualidade das deteccoes com IoU 0.50.",
        "mAP50-95: media de qualidade em diferentes limites de IoU.",
        "Precisao: proporcao de deteccoes positivas que estao corretas.",
        "Recall: proporcao de objetos reais que o modelo encontrou.",
        "COCO8: dataset pequeno para demonstracao; metricas nao sao conclusivas."
    )

    inicio_notas = ultima + 3

    ws.merge_cells(
        start_row=inicio_notas,
        start_column=1,
        end_row=inicio_notas,
        end_column=8
    )

    ws.cell(
        inicio_notas,
        1,
        "COMO LER AS METRICAS"
    ).font = Font(
        name="Calibri",
        bold=True,
        color=AZUL,
        size=12
    )

    for linha, frase in enumerate(
        notas,
        inicio_notas + 1
    ):
        ws.merge_cells(
            start_row=linha,
            start_column=1,
            end_row=linha,
            end_column=8
        )

        ws.cell(linha, 1, frase).font = Font(
            name="Calibri",
            color=TEXTO,
            size=10
        )

    # Os graficos ficam um abaixo do outro
    graficos_png = []

    pasta_png = destino.parent / "graficos"

    pasta_png.mkdir(
        parents=True,
        exist_ok=True
    )

    if tem_avaliacao:

        # Primeiro grafico: mAP
        _grafico_excel(
            ws,
            "mAP50 e mAP50-95",
            [3, 4],
            ultima,
            "B32",
            True
        )

        graficos_png.append(
            _grafico_png(
                pasta_png / f"{destino.stem}_map.png",
                "mAP50 e mAP50-95",
                modelos,
                [
                    (
                        "mAP50",
                        [d["map50"] for d in linhas]
                    ),
                    (
                        "mAP50-95",
                        [d["map50_95"] for d in linhas]
                    )
                ],
                True
            )
        )

        # Segundo grafico: precisao e recall
        _grafico_excel(
            ws,
            "Precisao e Recall",
            [5, 6],
            ultima,
            "B63",
            True
        )

        graficos_png.append(
            _grafico_png(
                pasta_png / f"{destino.stem}_precisao_recall.png",
                "Precisao e Recall",
                modelos,
                [
                    (
                        "Precisao",
                        [d["precisao"] for d in linhas]
                    ),
                    (
                        "Recall",
                        [d["recall"] for d in linhas]
                    )
                ],
                True
            )
        )

        linha_tempo = "B94"

    else:
        linha_tempo = "B32"

    # Terceiro grafico: tempo
    _grafico_excel(
        ws,
        "Tempo de treinamento",
        [7],
        ultima,
        linha_tempo
    )

    graficos_png.append(
        _grafico_png(
            pasta_png / f"{destino.stem}_tempo.png",
            "Tempo de treinamento",
            modelos,
            [
                ("Tempo", tempos)
            ],
            False
        )
    )

    # Configuracao de impressao para PDF
    ws.sheet_properties.pageSetUpPr = PageSetupProperties(
        fitToPage=True
    )

    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0

    ws.page_margins = PageMargins(
        left=0.25,
        right=0.25,
        top=0.35,
        bottom=0.35,
        header=0,
        footer=0
    )

    ws.print_options.horizontalCentered = True

    # Separa resumo e graficos na impressao
    ws.row_breaks.append(Break(id=28))

    if tem_avaliacao:
        ws.row_breaks.append(Break(id=59))
        ws.row_breaks.append(Break(id=90))
        ws.print_area = "A1:H121"

    else:
        ws.print_area = "A1:H59"

    wb.save(destino)

    return graficos_png

def corrigir_excel_existente(origem, destino=None):
    """Recria um Excel anterior sem treinar os modelos novamente."""

    origem = Path(origem)

    if not origem.is_file():
        raise FileNotFoundError(
            f"Planilha nao encontrada: {origem}"
        )

    saida = (
        Path(destino)
        if destino
        else origem.with_name(
            f"{origem.stem}_corrigido.xlsx"
        )
    )

    if origem.resolve() == saida.resolve():
        raise ValueError(
            "A saida deve ser diferente do Excel original"
        )

    wb = load_workbook(
        origem,
        read_only=True,
        data_only=True
    )

    try:
        ws = (
            wb["Resumo YOLO"]
            if "Resumo YOLO" in wb
            else wb.active
        )

        epocas = ws["B12"].value
        linhas = []

        for numero_linha in range(12, 17):
            nome = ws.cell(numero_linha, 1).value

            if not nome:
                break

            linhas.append({
                "modelo": str(nome),
                "map50": ws.cell(numero_linha, 3).value,
                "map50_95": ws.cell(numero_linha, 4).value,
                "precisao": ws.cell(numero_linha, 5).value,
                "recall": ws.cell(numero_linha, 6).value,
                "tempo_treino_seg": ws.cell(numero_linha, 7).value,
                "conjunto_avaliacao": ws.cell(numero_linha, 8).value
            })

    finally:
        wb.close()

    if not linhas:
        raise ValueError(
            "Nao encontrei os modelos em A12:H16"
        )

    graficos = gerar_excel_visual(
        saida,
        linhas,
        epocas
    )

    return saida, graficos

def main(argv=None):
    """Corrige uma planilha existente pelo terminal."""

    cli = argparse.ArgumentParser(
        description="Corrige graficos do Excel YOLO"
    )

    cli.add_argument(
        "excel",
        help="XLSX ja gerado pela DSL"
    )

    cli.add_argument(
        "--saida",
        help="Novo caminho para o XLSX corrigido"
    )

    args = cli.parse_args(argv)

    try:
        saida, graficos = corrigir_excel_existente(
            args.excel,
            args.saida
        )

        print(f"Excel corrigido: {saida}")

        for grafico in graficos:
            print(f"Imagem PNG: {grafico}")

        return 0

    except (OSError, ValueError, KeyError) as erro:
        print(f"Erro: {erro}")
        return 1

if __name__ == "__main__":
    raise SystemExit(main())