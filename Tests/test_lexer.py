"""Testa os tokens, os valores e os erros lexicos da DSL YOLO."""

import unittest
from Language.lexer import criar_lexer

def tokens_de(codigo):
    """Retorna todos os tokens de um trecho de codigo."""

    lexer = criar_lexer()
    lexer.input(codigo)

    return list(lexer)

class TestLexer(unittest.TestCase):
    """Verifica se cada elemento e reconhecido corretamente."""

    def test_palavras_reservadas(self):
        codigo = "TASK DATASET SPLIT MODEL TRAIN EVALUATE COMPARE REPORT"

        self.assertEqual(
            [t.type for t in tokens_de(codigo)],
            [
                "TASK", "DATASET", "SPLIT", "MODEL",
                "TRAIN", "EVALUATE", "COMPARE", "REPORT"
            ]
        )

    def test_parametros_sao_identificadores(self):
        codigo = "name version size pretrained epochs batch imgsz versions path"
        lista = tokens_de(codigo)

        self.assertTrue(all(t.type == "ID" for t in lista))
        self.assertEqual(lista[1].value, "version")

    def test_simbolos(self):
        lista = tokens_de("name=yolo;")

        self.assertEqual(
            [t.type for t in lista],
            ["ID", "IGUAL", "ID", "PONTO_VIRGULA"]
        )

    def test_inteiros_positivos_e_negativos(self):
        lista = tokens_de("26 -5 0")

        self.assertEqual(
            [t.type for t in lista],
            ["CTE_INT"] * 3
        )

        self.assertEqual(
            [t.value for t in lista],
            [26, -5, 0]
        )

    def test_decimais_e_notacao_cientifica(self):
        lista = tokens_de("0.001 -2.5 1e-3 2.0E+2 .5")

        self.assertTrue(
            all(t.type == "CTE_FLOAT" for t in lista)
        )

        self.assertEqual(
            [t.value for t in lista],
            [0.001, -2.5, 0.001, 200.0, 0.5]
        )

    def test_booleanos(self):
        lista = tokens_de("pretrained=true enabled=false")

        self.assertEqual(lista[2].type, "TRUE")
        self.assertEqual(lista[2].value, "true")
        self.assertEqual(lista[5].type, "FALSE")

    def test_string_caminho(self):
        lista = tokens_de(
            'DATASET path="datasets/hardhat_vest";'
        )

        self.assertEqual(lista[3].type, "CTE_STRING")
        self.assertEqual(
            lista[3].value,
            "datasets/hardhat_vest"
        )

    def test_string_compare_com_virgulas(self):
        lista = tokens_de(
            'COMPARE versions="5,8,11,12,26";'
        )

        self.assertEqual(lista[3].type, "CTE_STRING")
        self.assertEqual(
            lista[3].value,
            "5,8,11,12,26"
        )

    def test_string_com_escapes(self):
        lista = tokens_de(r'"linha\noutra"')

        self.assertEqual(
            lista[0].value,
            "linha\noutra"
        )

    def test_comentarios(self):
        codigo = (
            "# ignorar\n"
            "TASK detection; // ignorar tambem\n"
        )

        self.assertEqual(
            [t.type for t in tokens_de(codigo)],
            ["TASK", "ID", "PONTO_VIRGULA"]
        )

    def test_espacos_e_linhas(self):
        codigo = "\nTASK detection;\n\n  MODEL name=yolo;\n"
        lista = tokens_de(codigo)

        self.assertEqual(lista[0].lineno, 2)

        self.assertEqual(
            next(t.lineno for t in lista if t.type == "MODEL"),
            4
        )

    def test_lexer_novo_reinicia_linha(self):
        tokens_de("\n\nTASK detection;")

        self.assertEqual(
            tokens_de("TASK detection;")[0].lineno,
            1
        )

    def test_palavras_reservadas_sao_case_sensitive(self):
        lista = tokens_de("compare report TASK")

        self.assertEqual(
            [t.type for t in lista],
            ["ID", "ID", "TASK"]
        )

    def test_caractere_invalido(self):
        with self.assertRaisesRegex(
            SyntaxError,
            "linha 1, coluna 6"
        ):
            tokens_de("TASK @;")

    def test_chaves_removidas(self):
        with self.assertRaises(SyntaxError):
            tokens_de("MODEL {")

if __name__ == "__main__":
    unittest.main()