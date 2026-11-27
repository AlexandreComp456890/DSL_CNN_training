"""Interpretador da DSL para experimentos de deteccao YOLO."""

from dataclasses import dataclass
from pathlib import Path
from .nodes import Comando, Programa
from .semantic import validar_programa

@dataclass
class ResultadoInterpretacao:
    """Armazena os resultados da execucao da DSL."""

    dataset: object
    treinamentos: list
    relatorio: object | None

def interpretar(
    programa: Programa,
    raiz_projeto=None
) -> ResultadoInterpretacao:
    """Executa os comandos da AST utilizando os modulos do Backend.

    Fluxo:
    1. Validar o programa
    2. Preparar o dataset
    3. Executar TRAIN, EVALUATE e COMPARE
    4. Gerar REPORT quando solicitado
    """

    # A validacao acontece antes de qualquer treinamento
    validar_programa(programa)

    projeto = (
        Path(raiz_projeto).resolve()
        if raiz_projeto is not None
        else Path(__file__).resolve().parents[1]
    )

    # Importa as funcoes de execucao do Backend
    from Backend.datasets import preparar_dataset
    from Backend.trainer import executar_treinamentos

    # ETAPA 1: preparar dataset
    print("\n" + "=" * 60)
    print("ETAPA 1 - PREPARACAO DO DATASET")
    print("=" * 60)

    dataset = preparar_dataset(
        programa,
        projeto
    )

    print("Dataset validado com sucesso!")

    print(
        f"Quantidade de imagens: {dataset.quantidades}"
    )

    print(
        f"Quantidade de classes: {len(dataset.classes)}"
    )

    # ETAPA 2: executar o treinamento
    print("\n" + "=" * 60)
    print("ETAPA 2 - TREINAMENTO DOS MODELOS")
    print("=" * 60)

    treinamentos = executar_treinamentos(
        programa,
        dataset,
        projeto
    )

    # ETAPA 3: apresentar resultados
    print("\n" + "=" * 60)
    print("ETAPA 3 - RESULTADOS DOS EXPERIMENTOS")
    print("=" * 60)

    for resultado in treinamentos:

        print(f"\nModelo: {resultado.modelo}")

        print(
            f"Tempo de treinamento: "
            f"{resultado.tempo_treino_seg:.2f} segundos"
        )

        if resultado.map50_95 is not None:

            print(
                f"mAP50: {resultado.map50 * 100:.2f}%"
            )

            print(
                f"mAP50-95: "
                f"{resultado.map50_95 * 100:.2f}%"
            )

            print(
                f"Precisao: "
                f"{resultado.precisao * 100:.2f}%"
            )

            print(
                f"Recall: "
                f"{resultado.recall * 100:.2f}%"
            )

        else:
            print(
                "Modelo treinado sem etapa de avaliacao."
            )

    # ETAPA 4: gerar relatorio, se solicitado
    relatorio = None

    tem_report = any(
        isinstance(instrucao, Comando)
        and instrucao.nome == "REPORT"
        for instrucao in programa.instrucoes
    )

    if tem_report:

        from Backend.reports import gerar_relatorio

        print("\n" + "=" * 60)
        print("ETAPA 4 - GERACAO DO RELATORIO")
        print("=" * 60)

        relatorio = gerar_relatorio(
            programa,
            treinamentos,
            projeto
        )

        if relatorio is not None:

            print(
                f"\nRelatorio salvo em: "
                f"{relatorio.arquivo}"
            )

            if relatorio.graficos:
                print("\nImagens dos graficos:")

                for grafico in relatorio.graficos:
                    print(f"  - {grafico}")

    # Finalizacao
    print("\n" + "=" * 60)
    print("EXECUCAO DA DSL FINALIZADA COM SUCESSO!")
    print("=" * 60)

    return ResultadoInterpretacao(
        dataset=dataset,
        treinamentos=treinamentos,
        relatorio=relatorio
    )