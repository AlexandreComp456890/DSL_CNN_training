"""Define as estruturas da arvore sintatica abstrata (AST) da DSL."""
from dataclasses import dataclass
from typing import TypeAlias

# Tipos de valores aceitos nos parametros da linguagem
Valor: TypeAlias = int | float | str | bool

@dataclass
class Comando:
    """Representa um comando da DSL e seus parametros."""

    nome: str                       
    parametros: dict[str, Valor]     
    linha: int = 0                  

@dataclass
class Camada:
    """Representa uma camada da rede neural convolucional."""

    nome: str                       
    parametros: dict[str, Valor]     
    linha: int = 0                  

@dataclass
class Modelo:
    """Representa a arquitetura de um modelo de inteligencia artificial."""

    tipo: str                       
    camadas: list[Camada]           
    linha: int = 0                  

@dataclass
class Programa:
    """Representa o programa completo na arvore sintatica abstrata."""

    instrucoes: list[Comando | Modelo] 
