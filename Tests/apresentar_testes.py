"""Executa os testes da DSL com explicacoes para apresentacao.

Organiza os testes pelas etapas da linguagem e mostra:
- O que cada etapa verifica;
- Uma explicacao de cada teste;
- Os resultados aprovados e reprovados;
- Um resumo final da execucao.

Nenhum treinamento real de YOLO e iniciado pelos testes simulados.
"""

import argparse
import sys
import unittest
from collections import Counter
from pathlib import Path

# Localiza a raiz do projeto e a pasta de testes
RAIZ = Path(__file__).resolve().parents[1]
PASTA_TESTES = RAIZ / "Tests"

if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

# Ordem e explicacao das etapas do projeto
ETAPAS = {
    "lexer": (
        "1. LEXER - ANALISE LEXICA",
        "Reconhece palavras, numeros, comentarios e simbolos.",
    ),

    "parser": (
        "2. PARSER - ANALISE SINTATICA",
        "Confere a gramatica e transforma comandos em AST.",
    ),

    "semantic": (
        "3. SEMANTICO - REGRAS DA DSL",
        "Verifica valores, ordem dos comandos e dependencias.",
    ),

    "interpreter": (
        "4. INTERPRETADOR - EXECUCAO DA AST",
        "Coordena o dataset, o treinamento e os relatorios.",
    ),

    "datasets": (
        "5. DATASET - PREPARACAO DOS DADOS",
        "Valida imagens, labels, classes e divisao dos dados.",
    ),

    "trainer": (
        "6. TREINADOR - EXECUCAO YOLO",
        "Testa os treinamentos usando modelos simulados.",
    ),

    "reports": (
        "7. REPORT - EXPORTACAO",
        "Confere XLSX, JSON e validacao das metricas.",
    ),

    "excel_relatorio": (
        "8. EXCEL - APRESENTACAO VISUAL",
        "Verifica cores, graficos, explicacoes e PNGs.",
    ),

    "main": (
        "9. MAIN - LINHA DE COMANDO",
        "Testa tokens, AST, validacao, planejamento e --run.",
    ),
}

# Explicacoes em linguagem simples para os testes
DESCRICOES = {

    # --------------------------------------
    # LEXER
    # --------------------------------------

    "test_comentarios":
        "Ignora comentarios # e // sem alterar os comandos.",

    "test_espacos_e_linhas":
        "Conta corretamente as linhas do codigo.",

    "test_palavras_reservadas":
        "Reconhece os comandos reservados da linguagem.",

    "test_caractere_invalido":
        "Rejeita caracteres nao permitidos.",

    "test_booleanos":
        "Reconhece valores true e false.",

    "test_string_compare_com_virgulas":
        "Reconhece listas de versoes usadas pelo COMPARE.",

    "test_decimais_e_notacao_cientifica":
        "Reconhece numeros decimais e notacao cientifica.",

    # --------------------------------------
    # PARSER
    # --------------------------------------

    "test_programa_completo":
        "Constroi a AST de um programa completo.",

    "test_falta_ponto_virgula":
        "Rejeita instrucoes sem ponto e virgula.",

    "test_parametros_duplicados":
        "Detecta parametros repetidos.",

    "test_parser_nao_valida_semantica":
        "Separa as regras sintaticas das regras semanticas.",

    "test_split":
        "Reconhece o comando de divisao do dataset.",

    "test_compare":
        "Reconhece o comando de comparacao entre modelos.",

    # --------------------------------------
    # SEMANTICO
    # --------------------------------------

    "test_programas_validos":
        "Aceita configuracoes corretas da DSL.",

    "test_comandos_obrigatorios":
        "Exige os comandos obrigatorios.",

    "test_compare_exige_evaluate":
        "Impede comparar sem avaliar os modelos.",

    "test_report_invalido":
        "Rejeita configuracoes invalidas do REPORT.",

    "test_compare_versoes_invalidas":
        "Rejeita versoes de YOLO nao suportadas.",

    "test_split_invalido":
        "Rejeita porcentagens invalidas na divisao dos dados.",

    "test_comandos_duplicados":
        "Nao permite repetir o mesmo comando na DSL.",

    # --------------------------------------
    # INTERPRETADOR
    # --------------------------------------

    "test_execucao_na_ordem_correta":
        "Executa dataset, treinamento e relatorio na ordem correta.",

    "test_report_opcional":
        "Permite executar o programa sem gerar relatorio.",

    "test_compare_encaminhado_ao_treinador":
        "Encaminha a comparacao de modelos ao treinador existente.",

    "test_erro_semantico_impede_treinamento":
        "Impede o treinamento quando existe um erro semantico.",

    "test_erro_dataset_interrompe_execucao":
        "Interrompe a execucao quando o dataset e invalido.",

    "test_exibe_metricas_e_graficos":
        "Mostra as metricas e os caminhos dos graficos PNG.",

    # --------------------------------------
    # DATASET
    # --------------------------------------

    "test_split_copia_sem_modificar_origem":
        "Divide o dataset sem alterar os arquivos originais.",

    "test_label_classe_invalida":
        "Rejeita uma anotacao com classe inexistente.",

    "test_label_coordenadas_invalidas":
        "Rejeita coordenadas invalidas nas anotacoes YOLO.",

    "test_imagem_corrompida":
        "Identifica imagens corrompidas.",

    "test_nao_sobrescreve_split_existente":
        "Impede sobrescrever uma divisao de dataset anterior.",

    # --------------------------------------
    # TREINADOR
    # --------------------------------------

    "test_compare_treina_todas_as_versoes_na_ordem":
        "Verifica a sequencia de treinamento das versoes YOLO.",

    "test_treina_um_modelo_com_avaliacao":
        "Simula treinamento e avaliacao de um modelo YOLO.",

    "test_avaliacao_em_test":
        "Confere a avaliacao usando o conjunto de teste.",

    "test_erro_de_treino_identifica_modelo":
        "Identifica qual modelo provocou um erro.",

    # --------------------------------------
    # REPORT
    # --------------------------------------

    "test_xlsx_com_cores_e_graficos":
        "Gera Excel formatado com graficos e PNGs.",

    "test_json_comparacao":
        "Exporta os resultados de varios modelos em JSON.",

    "test_csv_nao_e_mais_suportado":
        "Confirma que a DSL aceita apenas XLSX e JSON.",

    "test_sem_metricas_falha":
        "Rejeita relatorios com metricas obrigatorias ausentes.",

    # --------------------------------------
    # EXCEL
    # --------------------------------------

    "test_cria_excel_com_cores_e_tres_graficos":
        "Confere as cores e os tres graficos.",

    "test_como_ler_metricas_preservado":
        "Preserva a secao COMO LER AS METRICAS.",

    "test_graficos_empilhados":
        "Confere que os graficos ficam um abaixo do outro.",

    "test_configuracao_de_impressao":
        "Verifica a configuracao A4 horizontal.",

    "test_pngs_independentes":
        "Verifica que os tres PNGs sao imagens validas.",

    "test_sem_avaliacao_nao_inventa_metricas":
        "Sem EVALUATE, nao inventa metricas.",

    # --------------------------------------
    # MAIN
    # --------------------------------------

    "test_plano_com_modelos":
        "Mostra o plano sem treinar modelos.",

    "test_run_chama_interpretador":
        "Confirma que --run chama o interpretador.",

    "test_run_invalido_nao_chama_interpretador":
        "Impede executar --run com uma configuracao invalida.",

    "test_run_retorna_erro_do_backend":
        "Mostra erros de execucao ao usuario.",

    "test_check":
        "Valida a DSL sem iniciar treinamento.",

    "test_ast":
        "Mostra a arvore sintatica abstrata.",

    "test_tokens":
        "Mostra os tokens reconhecidos pelo lexer.",
}

def iterar_testes(suite):
    """Percorre os testes encontrados pelo unittest."""

    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iterar_testes(item)
        else:
            yield item

def identificar_grupo(teste):
    """Descobre a qual etapa um teste pertence."""

    nome = teste.id().lower()

    for grupo in ETAPAS:
        if f"test_{grupo}" in nome:
            return grupo

    return "outros"

def explicar_teste(teste):
    """Retorna uma explicacao compreensivel para o teste."""

    metodo = getattr(
        teste,
        "_testMethodName",
        ""
    )

    # Prioriza as descricoes explicativas
    if metodo in DESCRICOES:
        return DESCRICOES[metodo]

    # Usa a documentacao do metodo quando existir
    funcao = getattr(teste, metodo, None)

    descricao = getattr(
        funcao,
        "__doc__",
        None
    )

    if descricao and descricao.strip():
        return " ".join(
            descricao.strip().split()
        )

    # Converte o nome tecnico em texto legivel
    if metodo.startswith("test_"):
        return (
            metodo.removeprefix("test_")
            .replace("_", " ")
            .capitalize()
            + "."
        )

    return metodo or teste.id()

class ResultadoDidatico(unittest.TestResult):
    """Mostra resultados dos testes com explicacoes."""

    def __init__(self, detalhado=True):
        super().__init__()

        self.detalhado = detalhado
        self.contagem = Counter()
        self.grupo_atual = None

    def startTest(self, teste):
        """Apresenta o grupo antes dos testes."""

        super().startTest(teste)

        grupo = identificar_grupo(teste)

        if grupo != self.grupo_atual:

            self.grupo_atual = grupo

            titulo, descricao = ETAPAS.get(
                grupo,
                (
                    "OUTROS TESTES",
                    "Verificacoes adicionais."
                )
            )

            print("\n" + "=" * 65)
            print(titulo)
            print("O que verificamos:", descricao)
            print("-" * 65)

    def mostrar(self, teste, situacao):
        """Registra e exibe o resultado de um teste."""

        grupo = identificar_grupo(teste)

        self.contagem[(grupo, situacao)] += 1

        if self.detalhado:
            print(
                f"[{situacao}] {explicar_teste(teste)}"
            )

    def addSuccess(self, teste):
        super().addSuccess(teste)
        self.mostrar(teste, "OK")

    def addFailure(self, teste, erro):
        super().addFailure(teste, erro)
        self.mostrar(teste, "FALHOU")

    def addError(self, teste, erro):
        super().addError(teste, erro)
        self.mostrar(teste, "ERRO")

    def addSkip(self, teste, motivo):
        super().addSkip(teste, motivo)
        self.mostrar(teste, "PULOU")

    def addSubTest(self, teste, subteste, erro):
        """Registra falhas ocorridas dentro de subtestes."""

        super().addSubTest(
            teste,
            subteste,
            erro
        )

        if erro is not None:
            grupo = identificar_grupo(teste)

            self.contagem[
                (grupo, "FALHOU")
            ] += 1

            if self.detalhado:
                print(
                    f"[FALHOU] Caso adicional: {subteste}"
                )

def main(argv=None):
    """Descobre, executa e apresenta os testes por etapa."""

    cli = argparse.ArgumentParser(
        description="Apresentacao dos testes da DSL YOLO"
    )

    cli.add_argument(
        "--resumo",
        action="store_true",
        help="Mostra apenas o resumo dos testes",
    )

    cli.add_argument(
        "--grupo",
        choices=list(ETAPAS),
        help="Executa apenas uma categoria de testes",
    )

    args = cli.parse_args(argv)

    print("=" * 65)
    print("TESTES AUTOMATIZADOS DA DSL YOLO")
    print("=" * 65)

    print(
        "Validacao do Lexer, Parser, Semantico, "
        "Interpretador e Backend."
    )

    print(
        "Os testes utilizam simulacoes para "
        "nao executar treinamentos reais."
    )

    # Descobre automaticamente os arquivos test_*.py
    loader = unittest.TestLoader()

    encontrados = loader.discover(
        start_dir=str(PASTA_TESTES),
        pattern="test_*.py",
        top_level_dir=str(PASTA_TESTES),
    )

    # Agrupa os testes de acordo com a arquitetura
    grupos = {
        nome: []
        for nome in ETAPAS
    }

    grupos["outros"] = []

    for teste in iterar_testes(encontrados):
        grupo = identificar_grupo(teste)
        grupos[grupo].append(teste)

    # Cria a suite na ordem das etapas da DSL
    suite = unittest.TestSuite()

    for grupo in [*ETAPAS, "outros"]:

        if args.grupo and grupo != args.grupo:
            continue

        for teste in grupos[grupo]:
            suite.addTest(teste)

    if suite.countTestCases() == 0:
        print("Nenhum teste encontrado.")
        return 1

    # Executa os testes
    resultado = ResultadoDidatico(
        detalhado=not args.resumo
    )

    suite.run(resultado)

    # Resumo final
    print("\n" + "=" * 65)
    print("RESUMO DA EXECUCAO")
    print("-" * 65)

    for grupo, (titulo, _) in ETAPAS.items():

        if args.grupo and grupo != args.grupo:
            continue

        ok = resultado.contagem[
            (grupo, "OK")
        ]

        falhas = (
            resultado.contagem[(grupo, "FALHOU")]
            + resultado.contagem[(grupo, "ERRO")]
        )

        pulados = resultado.contagem[
            (grupo, "PULOU")
        ]

        if ok or falhas or pulados:

            nome = titulo.split(" - ")[0]

            print(
                f"{nome:22s} "
                f"OK: {ok:3d} | "
                f"Falhas: {falhas:2d} | "
                f"Pulados: {pulados}"
            )

    print("-" * 65)

    print(
        f"Testes executados: {resultado.testsRun}"
    )

    print(
        f"Falhas: {len(resultado.failures)} | "
        f"Erros: {len(resultado.errors)}"
    )

    situacao = (
        "APROVADO"
        if resultado.wasSuccessful()
        else "REPROVADO"
    )

    print("RESULTADO FINAL:", situacao)

    # Detalhes quando algum teste falha
    if not resultado.wasSuccessful():

        print("\nDETALHES DOS PROBLEMAS:")

        problemas = [
            *resultado.failures,
            *resultado.errors
        ]

        for teste, traceback in problemas:

            print("\n", teste.id())
            print(traceback[-2000:])

    return (
        0
        if resultado.wasSuccessful()
        else 1
    )

if __name__ == "__main__":
    raise SystemExit(main())
