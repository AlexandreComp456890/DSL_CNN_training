"""Testa a gramatica e a construcao da AST para a DSL YOLO."""

import unittest
from Language.lexer import criar_lexer
from Language.nodes import Comando, Modelo, Programa
from Language.parser import criar_parser

CODIGO_COMPLETO = """# Configuracao completa
TASK detection;
DATASET path="datasets/hardhat" format=yolo yaml="data.yaml";
MODEL name=yolo version=11 size=n pretrained=true;
TRAIN epochs=30 batch=8 imgsz=640 optimizer=auto;
EVALUATE validation;
COMPARE versions="5,8,11,12,26";
REPORT format=xlsx path="outputs/comparacao.xlsx";
"""

def analisar(codigo):
    """Executa lexer e parser, sem validacao semantica."""

    return criar_parser().parse(
        codigo,
        lexer=criar_lexer()
    )

class TestParser(unittest.TestCase):
    """Verifica os comandos e os objetos gerados na AST."""

    def test_programa_completo(self):
        programa = analisar(CODIGO_COMPLETO)

        self.assertIsInstance(programa, Programa)
        self.assertEqual(len(programa.instrucoes), 7)

        nomes = [
            "MODEL" if isinstance(i, Modelo) else i.nome
            for i in programa.instrucoes
        ]

        self.assertEqual(
            nomes,
            [
                "TASK", "DATASET", "MODEL", "TRAIN",
                "EVALUATE", "COMPARE", "REPORT"
            ]
        )

    def test_task(self):
        tarefa = analisar("TASK detection;").instrucoes[0]

        self.assertIsInstance(tarefa, Comando)
        self.assertEqual(
            tarefa.parametros,
            {"tipo": "detection"}
        )

    def test_dataset(self):
        dataset = analisar(
            'DATASET path="imagens" format=yolo yaml="data.yml";'
        ).instrucoes[0]

        self.assertEqual(dataset.parametros["path"], "imagens")
        self.assertEqual(dataset.parametros["yaml"], "data.yml")

    def test_split(self):
        split = analisar(
            "SPLIT train=0.7 validation=0.2 test=0.1 seed=42;"
        ).instrucoes[0]

        self.assertAlmostEqual(split.parametros["train"], 0.7)
        self.assertAlmostEqual(split.parametros["test"], 0.1)
        self.assertEqual(split.parametros["seed"], 42)

    def test_model(self):
        modelo = analisar(
            "MODEL name=yolo version=26 size=s pretrained=false;"
        ).instrucoes[0]

        self.assertIsInstance(modelo, Modelo)
        self.assertEqual(modelo.tipo, "YOLO")
        self.assertEqual(modelo.parametros["version"], 26)
        self.assertEqual(modelo.parametros["size"], "s")
        self.assertIs(modelo.parametros["pretrained"], False)

    def test_train(self):
        treino = analisar(
            "TRAIN epochs=10 batch=4 imgsz=640 lr=0.001 device=cpu;"
        ).instrucoes[0]

        self.assertEqual(treino.parametros["batch"], 4)
        self.assertAlmostEqual(treino.parametros["lr"], 0.001)
        self.assertEqual(treino.parametros["device"], "cpu")

    def test_evaluate(self):
        comando = analisar("EVALUATE test;").instrucoes[0]

        self.assertEqual(
            comando.parametros,
            {"conjunto": "test"}
        )

    def test_compare(self):
        comando = analisar(
            'COMPARE versions="5,8,11,12,26";'
        ).instrucoes[0]

        self.assertEqual(comando.nome, "COMPARE")
        self.assertEqual(
            comando.parametros["versions"],
            "5,8,11,12,26"
        )

    def test_report(self):
        comando = analisar(
            'REPORT format=xlsx path="outputs/comparacao.xlsx";'
        ).instrucoes[0]

        self.assertEqual(comando.nome, "REPORT")

        self.assertEqual(
            comando.parametros["format"],
            "xlsx"
        )

        self.assertEqual(
            comando.parametros["path"],
            "outputs/comparacao.xlsx"
        )

    def test_numero_das_linhas(self):
        programa = analisar(CODIGO_COMPLETO)

        self.assertEqual(
            [i.linha for i in programa.instrucoes],
            [2, 3, 4, 5, 6, 7, 8]
        )

    def test_parametros_duplicados(self):
        for codigo in (
            "MODEL name=yolo version=11 version=8 size=n;",
            'REPORT format=xlsx format=json path="a.xlsx";',
        ):
            with self.subTest(codigo=codigo):
                with self.assertRaisesRegex(
                    ValueError,
                    "Parametro repetido"
                ):
                    analisar(codigo)

    def test_falta_ponto_virgula(self):
        with self.assertRaises(SyntaxError):
            analisar("MODEL name=yolo version=11 size=n")

    def test_falta_igual(self):
        with self.assertRaises(SyntaxError):
            analisar("MODEL name yolo version=11 size=n;")

    def test_save_removido(self):
        with self.assertRaises(SyntaxError):
            analisar('SAVE "modelo.pt";')

    def test_cnn_personalizada_removida(self):
        with self.assertRaises(SyntaxError):
            analisar("MODEL CNN { CONV filters=32; }")

    def test_parser_nao_valida_semantica(self):
        programa = analisar(
            "MODEL name=yolo version=99 size=z banana=123;"
        )

        modelo = programa.instrucoes[0]

        self.assertEqual(modelo.parametros["version"], 99)
        self.assertEqual(modelo.parametros["banana"], 123)

    def test_parser_nao_exige_ordem(self):
        programa = analisar(
            "TRAIN epochs=5; TASK detection;"
        )

        self.assertEqual(len(programa.instrucoes), 2)

if __name__ == "__main__":
    unittest.main()