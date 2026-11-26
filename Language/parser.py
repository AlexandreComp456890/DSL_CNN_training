"""Realiza a analise sintatica da DSL para deteccao com YOLO."""

import sys
import ply.yacc as yacc
from .lexer import tokens
from .nodes import Comando, Modelo, Programa

# Define o ponto inicial da gramatica e cria a AST do programa
def p_programa(p):
    "programa : instrucoes"

    p[0] = Programa(instrucoes=p[1])

# Inicia a lista de instrucoes com um unico comando
def p_instrucoes_uma(p):
    "instrucoes : instrucao"

    p[0] = [p[1]]

# Adiciona novas instrucoes a lista existente
def p_instrucoes_varias(p):
    "instrucoes : instrucoes instrucao"

    p[0] = p[1] + [p[2]]

# Define os tipos de instrucoes aceitos pela linguagem
def p_instrucao(p):
    """instrucao : comando_task
                | comando_dataset
                | comando_split
                | comando_model
                | comando_train
                | comando_evaluate
                | comando_compare
                | comando_report"""

    p[0] = p[1]

# Reconhece a tarefa de aprendizado
def p_comando_task(p):
    "comando_task : TASK ID PONTO_VIRGULA"

    p[0] = Comando(
        nome="TASK",
        parametros={
            "tipo": p[2]
        },
        linha=p.lineno(1)
    )

# Reconhece o dataset informado pelo usuario
def p_comando_dataset(p):
    "comando_dataset : DATASET parametros PONTO_VIRGULA"

    p[0] = Comando(
        nome="DATASET",
        parametros=p[2],
        linha=p.lineno(1)
    )

# Reconhece a configuracao de divisao dos dados
def p_comando_split(p):
    "comando_split : SPLIT parametros PONTO_VIRGULA"

    p[0] = Comando(
        nome="SPLIT",
        parametros=p[2],
        linha=p.lineno(1)
    )

# Reconhece a configuracao do modelo YOLO
def p_comando_model(p):
    "comando_model : MODEL parametros PONTO_VIRGULA"

    p[0] = Modelo(
        tipo="YOLO",
        parametros=p[2],
        linha=p.lineno(1)
    )

# Reconhece os parametros de treinamento
def p_comando_train(p):
    "comando_train : TRAIN parametros PONTO_VIRGULA"

    p[0] = Comando(
        nome="TRAIN",
        parametros=p[2],
        linha=p.lineno(1)
    )

# Reconhece o conjunto utilizado para avaliacao
def p_comando_evaluate(p):
    "comando_evaluate : EVALUATE ID PONTO_VIRGULA"

    p[0] = Comando(
        nome="EVALUATE",
        parametros={
            "conjunto": p[2]
        },
        linha=p.lineno(1)
    )

# Reconhece as versoes de YOLO escolhidas para comparacao
def p_comando_compare(p):
    "comando_compare : COMPARE parametros PONTO_VIRGULA"

    p[0] = Comando(
        nome="COMPARE",
        parametros=p[2],
        linha=p.lineno(1)
    )

# Reconhece a configuracao de geracao do relatorio
def p_comando_report(p):
    "comando_report : REPORT parametros PONTO_VIRGULA"

    p[0] = Comando(
        nome="REPORT",
        parametros=p[2],
        linha=p.lineno(1)
    )

# Inicia o dicionario de parametros com um unico elemento
def p_parametros_um(p):
    "parametros : parametro"

    nome, valor = p[1]

    p[0] = {
        nome: valor
    }

# Adiciona parametros e impede nomes duplicados
def p_parametros_varios(p):
    "parametros : parametros parametro"

    nome, valor = p[2]

    if nome in p[1]:
        raise ValueError(
            f"Parametro repetido: {nome!r}"
        )

    p[0] = {
        **p[1],
        nome: valor
    }

# Reconhece parametros no formato nome=valor
def p_parametro(p):
    "parametro : ID IGUAL valor"

    p[0] = (p[1], p[3])

# Reconhece valores inteiros, decimais, strings e identificadores
def p_valor(p):
    """valor : CTE_INT
             | CTE_FLOAT
             | CTE_STRING
             | ID"""

    p[0] = p[1]

# Converte valores booleanos para True ou False
def p_valor_booleano(p):
    """valor : TRUE
             | FALSE"""

    p[0] = (p[1] == "true")

# Identifica erros sintaticos e informa sua localizacao
def p_error(p):
    if p is None:
        raise SyntaxError(
            "Erro sintatico: fim inesperado do arquivo"
        )

    raise SyntaxError(
        f"Erro sintatico na linha {p.lineno}: "
        f"token {p.type} com valor {p.value!r}"
    )

# Cria e configura o analisador sintatico utilizando o PLY
def criar_parser():
    """Cria e retorna uma instancia do analisador sintatico."""

    return yacc.yacc(
        module=sys.modules[__name__],
        start="programa",
        write_tables=False,
        debug=False
    )