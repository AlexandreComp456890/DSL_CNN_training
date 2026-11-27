"""Entrada principal da DSL para experimentos YOLO.

Sem argumentos, abre um menu interativo para executar programas DSL
ou escolher os testes automatizados do projeto.
"""

import argparse
import subprocess
import sys
from pathlib import Path
from pprint import pprint
from Language.lexer import criar_lexer
from Language.parser import criar_parser
from Language.nodes import Modelo
from Language.semantic import (arquivo_modelo_yolo, validar_programa, versoes_comparacao)

# Grupos existentes no Tests/apresentar_testes.py
GRUPOS_TESTES = [
    ("lexer", "Lexer - analise lexica"),
    ("parser", "Parser - analise sintatica"),
    ("semantic", "Semantico - regras da DSL"),
    ("interpreter", "Interpretador - execucao da AST"),
    ("datasets", "Dataset - preparacao dos dados"),
    ("trainer", "Treinador - execucao YOLO simulada"),
    ("reports", "Report - exportacao"),
    ("excel_relatorio", "Excel - apresentacao visual"),
    ("main", "Main - linha de comando"),
]

def escolher_opcao(maximo):
    """Solicita um numero entre zero e o limite informado."""

    while True:
        try:
            resposta = input(
                "\nEscolha uma opcao: "
            ).strip()
        except EOFError:
            return 0

        if (
            resposta.isdecimal()
            and 0 <= int(resposta) <= maximo
        ):
            return int(resposta)

        print(
            f"Opcao invalida. Digite um numero de 0 a {maximo}."
        )

def executar_testes(projeto, argumentos):
    """Executa os testes em outro processo Python."""

    comando = [sys.executable, *argumentos]

    print("\n" + "=" * 60)
    print("INICIANDO TESTES")
    print("=" * 60)

    try:
        resultado = subprocess.run(
            comando,
            cwd=projeto,
            check=False,
        )

    except OSError as erro:
        print(
            f"Nao foi possivel iniciar os testes: {erro}"
        )
        return 1

    if resultado.returncode == 0:
        print("\nTESTES APROVADOS")
    else:
        print("\nTESTES COM FALHAS")

    return resultado.returncode

def menu_arquivo_testes(projeto):
    """Permite escolher um arquivo test_*.py individualmente."""

    pasta = projeto / "Tests"

    while True:

        if pasta.is_dir():
            arquivos = sorted(
                pasta.glob("test_*.py"),
                key=lambda arq: arq.name.lower(),
            )
        else:
            arquivos = []

        print("\n" + "=" * 60)
        print("TESTES INDIVIDUAIS - PASTA Tests")
        print("=" * 60)

        if not arquivos:
            print(
                "Nenhum arquivo test_*.py encontrado."
            )
            return

        for indice, arquivo in enumerate(
            arquivos,
            1
        ):
            print(
                f"{indice}. {arquivo.name}"
            )

        print("0. Voltar")

        escolha = escolher_opcao(
            len(arquivos)
        )

        if escolha == 0:
            return

        arquivo = arquivos[escolha - 1]

        print(
            f"\nArquivo selecionado: {arquivo.name}"
        )

        executar_testes(
            projeto,
            [
                "-m",
                "unittest",
                "discover",
                "-s",
                "Tests",
                "-p",
                arquivo.name,
                "-v",
            ],
        )

def menu_grupos_testes(projeto):
    """Executa um grupo do apresentador didatico de testes."""

    while True:

        print("\n" + "=" * 60)
        print("TESTES POR ETAPA")
        print("=" * 60)

        for indice, (_, descricao) in enumerate(
            GRUPOS_TESTES,
            1
        ):
            print(
                f"{indice}. {descricao}"
            )

        print("0. Voltar")

        escolha = escolher_opcao(
            len(GRUPOS_TESTES)
        )

        if escolha == 0:
            return

        grupo = GRUPOS_TESTES[
            escolha - 1
        ][0]

        apresentar = (
            projeto
            / "Tests"
            / "apresentar_testes.py"
        )

        if not apresentar.is_file():
            print(
                "Nao encontrei Tests/apresentar_testes.py."
            )
            return

        executar_testes(
            projeto,
            [
                str(apresentar),
                "--grupo",
                grupo,
            ],
        )

def menu_testes(projeto):
    """Menu para executar testes individuais ou em conjunto."""

    while True:

        print("\n" + "=" * 60)
        print("MENU DE TESTES AUTOMATIZADOS")
        print("=" * 60)

        print(
            "1. Escolher um arquivo de teste (test_*.py)"
        )
        print(
            "2. Executar TODOS os testes com apresentacao didatica"
        )
        print(
            "3. Executar TODOS os testes (somente resumo)"
        )
        print(
            "4. Executar testes por etapa"
        )
        print(
            "0. Voltar ao menu principal"
        )

        escolha = escolher_opcao(4)

        if escolha == 0:
            return

        if escolha == 1:
            menu_arquivo_testes(projeto)
            continue

        apresentar = (
            projeto
            / "Tests"
            / "apresentar_testes.py"
        )

        if not apresentar.is_file():
            print(
                "Nao encontrei Tests/apresentar_testes.py."
            )
            continue

        if escolha == 2:
            executar_testes(
                projeto,
                [str(apresentar)]
            )

        elif escolha == 3:
            executar_testes(
                projeto,
                [
                    str(apresentar),
                    "--resumo",
                ],
            )

        elif escolha == 4:
            menu_grupos_testes(projeto)

def menu_arquivos_dsl(projeto):
    """Lista e executa programas .dsl encontrados na pasta Code."""

    pasta = projeto / "Code"

    while True:

        if pasta.is_dir():
            arquivos = sorted(
                (
                    arq
                    for arq in pasta.rglob("*")
                    if arq.is_file()
                    and arq.suffix.lower() == ".dsl"
                ),
                key=lambda arq: str(
                    arq.relative_to(pasta)
                ).lower(),
            )

        else:
            arquivos = []

        print("\n" + "=" * 60)
        print("PROGRAMAS DSL - PASTA Code")
        print("=" * 60)

        if not arquivos:
            print(
                "Nenhum arquivo .dsl encontrado na pasta Code."
            )
            return

        for indice, arquivo in enumerate(
            arquivos,
            1
        ):
            print(
                f"{indice}. {arquivo.relative_to(pasta)}"
            )

        print(
            "0. Voltar ao menu principal"
        )

        escolha = escolher_opcao(
            len(arquivos)
        )

        if escolha == 0:
            return

        arquivo = arquivos[escolha - 1]

        while True:

            print("\n" + "-" * 60)
            print(
                "ARQUIVO SELECIONADO: "
                f"{arquivo.relative_to(projeto)}"
            )
            print("-" * 60)

            print("1. Mostrar tokens (lexer)")
            print("2. Mostrar AST (parser)")
            print("3. Validar DSL (--check)")
            print("4. Mostrar plano sem treinar")
            print(
                "5. EXECUTAR treinamento real (--run)"
            )
            print("0. Escolher outro arquivo")

            acao = escolher_opcao(5)

            if acao == 0:
                break

            # Protege contra treinamento acidental.
            if acao == 5:

                try:
                    confirmacao = input(
                        "ATENCAO: isso inicia treinamento real. "
                        "Digite SIM para continuar: "
                    ).strip()

                except EOFError:
                    confirmacao = ""

                if confirmacao.upper() != "SIM":
                    print("Execucao cancelada.")
                    continue

            # Traduz a escolha do menu para os modos
            # ja existentes na linha de comando.
            modos = {
                1: ["--tokens"],
                2: ["--ast"],
                3: ["--check"],
                4: [],
                5: ["--run"],
            }

            print("\n" + "=" * 60)

            resultado = main(
                [
                    str(arquivo),
                    *modos[acao],
                ]
            )

            print(
                f"\nProcesso finalizado com codigo: {resultado}"
            )

def menu_principal(projeto):
    """Menu aberto ao executar python main.py sem argumentos."""

    while True:

        print("\n" + "=" * 60)
        print("DSL YOLO - MENU PRINCIPAL")
        print("=" * 60)

        print(
            "1. Selecionar um programa da pasta Code"
        )
        print(
            "2. Executar testes da pasta Tests"
        )
        print("0. Sair")

        escolha = escolher_opcao(2)

        if escolha == 0:
            print("Encerrando o menu da DSL.")
            return 0

        if escolha == 1:
            menu_arquivos_dsl(projeto)

        elif escolha == 2:
            menu_testes(projeto)

def mostrar_plano(programa):
    """Mostra o planejamento sem executar treinamento."""

    comandos = {}

    for instrucao in programa.instrucoes:

        nome = (
            "MODEL"
            if isinstance(instrucao, Modelo)
            else instrucao.nome
        )

        comandos[nome] = instrucao

    dataset = comandos["DATASET"].parametros
    modelo = comandos["MODEL"]
    treino = comandos["TRAIN"].parametros

    print("\n" + "=" * 60)
    print("PLANO DE EXECUCAO DA DSL YOLO")
    print("=" * 60)

    print(
        "\nAnalises lexica, sintatica e semantica: OK"
    )

    print(
        f"\nDataset: {dataset['path']}"
    )

    print(
        f"Formato: {dataset.get('format', 'yolo')}"
    )

    if "yaml" in dataset:

        print(
            f"Arquivo YAML: {dataset['yaml']}"
        )

        print(
            "Divisao: definida pelo dataset"
        )

    else:

        print(
            f"Classes: {dataset['classes']}"
        )

        print(
            "Divisao automatica: "
            f"{comandos['SPLIT'].parametros}"
        )

    print(
        f"\nConfiguracao de treinamento: {treino}"
    )

    if "EVALUATE" in comandos:

        print(
            "Conjunto de avaliacao: "
            f"{comandos['EVALUATE'].parametros['conjunto']}"
        )

    versoes = [
        modelo.parametros["version"]
    ]

    if "COMPARE" in comandos:
        versoes = versoes_comparacao(
            comandos["COMPARE"]
        )

    print("\nModelos previstos:")

    for versao in versoes:

        arquivo_modelo = arquivo_modelo_yolo(
            modelo,
            versao
        )

        print(
            f"  - {arquivo_modelo}"
        )

    if "REPORT" in comandos:

        relatorio = comandos[
            "REPORT"
        ].parametros

        print(
            f"\nRelatorio: {relatorio['path']}"
        )

    print("\n" + "=" * 60)
    print("MODO PLANEJAMENTO")
    print("Nenhum treinamento foi iniciado.")
    print("=" * 60)

def main(argv=None):
    """Abre o menu ou analisa e executa um arquivo DSL."""

    cli = argparse.ArgumentParser(
        description=(
            "Analisador e interpretador da DSL "
            "para experimentos YOLO."
        )
    )

    cli.add_argument(
        "arquivo",
        nargs="?",
        default=None,
        help="Caminho do arquivo .dsl"
    )

    # Os modos nao podem ser usados ao mesmo tempo
    modos = cli.add_mutually_exclusive_group()

    modos.add_argument(
        "--tokens",
        action="store_true",
        help="Exibe os tokens da analise lexica"
    )

    modos.add_argument(
        "--ast",
        action="store_true",
        help="Exibe a arvore sintatica abstrata"
    )

    modos.add_argument(
        "--check",
        action="store_true",
        help="Valida o programa sem treinamento"
    )

    modos.add_argument(
        "--run",
        action="store_true",
        help=(
            "Executa dataset, treinamento, "
            "avaliacao e relatorio"
        )
    )

    modos.add_argument(
        "--menu",
        action="store_true",
        help="Abre o menu interativo"
    )

    args = cli.parse_args(argv)

    projeto = Path(__file__).resolve().parent

    # Sem argumentos: abre o menu.
    # Com arquivo: mantem o funcionamento tradicional.
    if (
        args.menu
        or (
            args.arquivo is None
            and not (
                args.tokens
                or args.ast
                or args.check
                or args.run
            )
        )
    ):

        try:
            return menu_principal(projeto)

        except KeyboardInterrupt:
            print(
                "\nMenu interrompido pelo usuario.",
                file=sys.stderr
            )
            return 130

    # Mantem o caminho padrao anterior para
    # quem utilizar modos sem informar arquivo.
    arquivo = Path(
        args.arquivo or "Code/trainYolo.dsl"
    ).expanduser()

    if not arquivo.is_absolute():
        arquivo = projeto / arquivo

    try:

        # ETAPA 1: Leitura do codigo-fonte
        codigo = arquivo.read_text(
            encoding="utf-8-sig"
        )

        # ETAPA 2: Analise lexica
        lexer = criar_lexer()

        if args.tokens:

            lexer.input(codigo)

            for token in lexer:

                print(
                    f"Linha {token.lineno}: "
                    f"{token.type} = {token.value!r}"
                )

            return 0

        # ETAPA 3: Analise sintatica e AST
        programa = criar_parser().parse(
            codigo,
            lexer=lexer
        )

        # ETAPA 4: Analise semantica
        validar_programa(programa)

        if args.check:

            print(
                "DSL valida: analises lexica, "
                "sintatica e semantica OK."
            )

        elif args.ast:

            pprint(
                programa,
                sort_dicts=False
            )

        elif args.run:

            # ETAPA 5: Interpretacao e execucao real
            from Language.interpreter import interpretar

            interpretar(
                programa,
                raiz_projeto=projeto
            )

        else:

            # Sem modo: planejamento
            mostrar_plano(programa)

        return 0

    except (
        OSError,
        UnicodeError,
        SyntaxError,
        ValueError
    ) as erro:

        print(
            f"Erro: {erro}",
            file=sys.stderr
        )

        return 1

    except KeyboardInterrupt:

        print(
            "\nExecucao interrompida pelo usuario.",
            file=sys.stderr
        )

        return 130

if __name__ == "__main__":
    sys.exit(main())