
"""Testa a interface de linha de comando da DSL YOLO.

Verifica os modos:
- --tokens: analise lexica;
- --ast: arvore sintatica abstrata;
- --check: validacao da DSL;
- sem opcao: plano de treinamento;
- --run: execucao pelo interpretador.

Os testes de --run usam mocks e nao treinam modelos reais.
"""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from main import main

# Programa DSL usado nos testes
CODIGO = """TASK detection;
DATASET path="datasets/exemplo" yaml="data.yaml";
MODEL name=yolo version=11 size=n pretrained=true;
TRAIN epochs=1;
EVALUATE validation;
COMPARE versions="8,11";
REPORT format=xlsx path="outputs/comparacao.xlsx";
"""

class TestMain(unittest.TestCase):
    """Confere os modos de execucao e o tratamento de erros."""

    def executar(self, codigo, *opcoes):
        """Executa o main utilizando um arquivo DSL temporario."""

        with tempfile.TemporaryDirectory() as pasta:

            arquivo = Path(pasta) / "programa.dsl"

            arquivo.write_text(
                codigo,
                encoding="utf-8"
            )

            saida = io.StringIO()
            erros = io.StringIO()

            # Captura as mensagens exibidas no terminal
            with (
                redirect_stdout(saida),
                redirect_stderr(erros)
            ):
                retorno = main([
                    str(arquivo),
                    *opcoes
                ])

            return (
                retorno,
                saida.getvalue(),
                erros.getvalue()
            )

    # --------------------------------------------------
    # TESTES DOS MODOS DE ANALISE
    # --------------------------------------------------

    def test_check(self):
        """Valida um programa DSL sem executar treinamento."""

        retorno, saida, erros = self.executar(
            CODIGO,
            "--check"
        )

        self.assertEqual(retorno, 0)
        self.assertIn("DSL valida", saida)
        self.assertEqual(erros, "")

    def test_ast(self):
        """Mostra a AST produzida pela analise sintatica."""

        retorno, saida, _ = self.executar(
            CODIGO,
            "--ast"
        )

        self.assertEqual(retorno, 0)
        self.assertIn("Programa(", saida)
        self.assertIn("COMPARE", saida)

    def test_tokens(self):
        """Mostra os tokens reconhecidos pelo lexer."""

        retorno, saida, _ = self.executar(
            "TASK detection;",
            "--tokens"
        )

        self.assertEqual(retorno, 0)
        self.assertIn("TASK", saida)
        self.assertIn("ID", saida)

    def test_plano_com_modelos(self):
        """Mostra o plano sem iniciar treinamento real."""

        retorno, saida, _ = self.executar(
            CODIGO
        )

        self.assertEqual(retorno, 0)

        # Confere os modelos da comparacao
        self.assertIn("yolov8n.pt", saida)
        self.assertIn("yolo11n.pt", saida)

        # Confere o relatorio previsto
        self.assertIn(
            "outputs/comparacao.xlsx",
            saida
        )

        # Garante que foi exibido somente o planejamento
        self.assertIn(
            "MODO PLANEJAMENTO",
            saida
        )

        self.assertIn(
            "Nenhum treinamento foi iniciado.",
            saida
        )

    # --------------------------------------------------
    # TESTES DE ERROS
    # --------------------------------------------------

    def test_configuracao_invalida(self):
        """Rejeita uma versao YOLO nao suportada."""

        codigo_invalido = CODIGO.replace(
            "version=11",
            "version=99"
        )

        retorno, _, erros = self.executar(
            codigo_invalido
        )

        self.assertEqual(retorno, 1)

        self.assertIn(
            "version deve ser",
            erros
        )

    def test_arquivo_inexistente(self):
        """Informa um erro quando o arquivo DSL nao existe."""

        with tempfile.TemporaryDirectory() as pasta:

            arquivo = (
                Path(pasta) / "nao_existe.dsl"
            )

            with redirect_stderr(
                io.StringIO()
            ) as erros:

                retorno = main([
                    str(arquivo),
                    "--check"
                ])

            self.assertEqual(retorno, 1)

            self.assertIn(
                "Erro:",
                erros.getvalue()
            )

    # --------------------------------------------------
    # NOVOS TESTES DO MODO --run
    # --------------------------------------------------

    def test_run_chama_interpretador(self):
        """Confirma que --run inicia o interpretador da DSL."""

        # Substitui o interpretador por um objeto simulado.
        # Assim, nao ocorre treinamento real.
        with patch(
            "Language.interpreter.interpretar"
        ) as interpretador:

            retorno, saida, erros = self.executar(
                CODIGO,
                "--run"
            )

        # O programa deve terminar sem erros
        self.assertEqual(retorno, 0)
        self.assertEqual(erros, "")

        # O interpretador deve ser chamado uma unica vez
        interpretador.assert_called_once()

        # Confere se recebeu a AST
        programa = interpretador.call_args.args[0]

        self.assertTrue(
            hasattr(programa, "instrucoes")
        )

        # Confere se recebeu a raiz correta do projeto
        self.assertEqual(
            interpretador.call_args.kwargs["raiz_projeto"],
            Path(__file__).resolve().parents[1]
        )

    def test_run_invalido_nao_chama_interpretador(self):
        """Impede treinamento quando a DSL possui erro semantico."""

        # Modifica a versao do modelo para provocar um erro
        codigo_invalido = CODIGO.replace(
            "version=11",
            "version=99"
        )

        with patch(
            "Language.interpreter.interpretar"
        ) as interpretador:

            retorno, saida, erros = self.executar(
                codigo_invalido,
                "--run"
            )

        # Confere que o erro foi identificado
        self.assertEqual(retorno, 1)

        self.assertIn(
            "version deve ser",
            erros
        )

        # O interpretador nao pode executar um programa invalido
        interpretador.assert_not_called()

    def test_run_retorna_erro_do_backend(self):
        """Exibe erros do backend sem encerrar o Python abruptamente."""

        # Simula uma falha na execucao do interpretador
        with patch(
            "Language.interpreter.interpretar",
            side_effect=ValueError("falha de dataset")
        ):

            retorno, saida, erros = self.executar(
                CODIGO,
                "--run"
            )

        # O main deve retornar codigo de erro
        self.assertEqual(retorno, 1)

        # A mensagem deve explicar o problema
        self.assertIn(
            "falha de dataset",
            erros
        )

if __name__ == "__main__":
    unittest.main()