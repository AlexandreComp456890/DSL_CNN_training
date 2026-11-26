"""Realiza a analise lexica da DSL para deteccao de objetos com YOLO."""

import ast
import sys
import ply.lex as lex

# Palavras reservadas da linguagem
reserved = {
    "TASK": "TASK",              # Define a tarefa de aprendizado
    "DATASET": "DATASET",        # Informa o dataset utilizado
    "SPLIT": "SPLIT",            # Configura a divisao dos dados
    "MODEL": "MODEL",            # Define o modelo YOLO utilizado
    "TRAIN": "TRAIN",            # Configura o treinamento
    "EVALUATE": "EVALUATE",      # Configura a avaliacao do modelo
    "COMPARE": "COMPARE",        # Compara diferentes modelos YOLO
    "REPORT": "REPORT",          # Configura a geracao de relatorios

    # Valores booleanos
    "true": "TRUE",              # Representa verdadeiro
    "false": "FALSE",            # Representa falso
}

# Tokens reconhecidos pelo analisador lexico
tokens = [
    "ID",                       # Identificadores e parametros
    "CTE_INT",                  # Numeros inteiros
    "CTE_FLOAT",                # Numeros decimais
    "CTE_STRING",               # Textos e caminhos entre aspas
    "IGUAL",                    # Simbolo de atribuicao (=)
    "PONTO_VIRGULA",            # Final de uma instrucao (;)
] + list(reserved.values())

# Simbolos utilizados na linguagem
t_IGUAL = r"="
t_PONTO_VIRGULA = r";"

# Caracteres ignorados durante a analise
t_ignore = " \t\r"

# Ignora comentarios iniciados por # ou //
def t_COMENTARIO(t):
    r"\#[^\n]*|//[^\n]*"
    pass

# Reconhece strings e interpreta caracteres escapados
def t_CTE_STRING(t):
    r'"([^"\\\n]|\\["\\nt])*"'

    t.value = ast.literal_eval(t.value)
    return t

# Reconhece numeros decimais e notacao cientifica
def t_CTE_FLOAT(t):
    r"-?(?:(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)"

    t.value = float(t.value)
    return t

# Reconhece constantes numericas inteiras
def t_CTE_INT(t):
    r"-?\d+"

    t.value = int(t.value)
    return t

# Reconhece identificadores e palavras reservadas
def t_ID(t):
    r"[a-zA-Z_][a-zA-Z0-9_]*"

    t.type = reserved.get(t.value, "ID")
    return t

# Atualiza a contagem de linhas do codigo
def t_newline(t):
    r"\n+"

    t.lexer.lineno += len(t.value)

# Identifica caracteres invalidos e informa sua localizacao
def t_error(t):
    linha = t.lineno

    coluna = (
        t.lexpos
        - t.lexer.lexdata.rfind("\n", 0, t.lexpos)
    )

    raise SyntaxError(
        f"Erro lexico na linha {linha}, "
        f"coluna {coluna}: "
        f"caractere {t.value[0]!r}"
    )

# Cria uma nova instancia do analisador lexico
def criar_lexer():
    """Cria e retorna um analisador lexico configurado para a DSL."""

    analisador = lex.lex(module=sys.modules[__name__])
    analisador.lineno = 1

    return analisador