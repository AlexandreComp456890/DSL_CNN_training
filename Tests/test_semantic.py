"""Testa as regras semanticas da DSL para deteccao com YOLO."""

import unittest
from Language.lexer import criar_lexer
from Language.nodes import Comando, Modelo, Programa
from Language.parser import criar_parser
from Language.semantic import (ErroSemantico, arquivo_modelo_yolo, validar_programa, versoes_comparacao)

# Exemplo valido com dataset ja dividido
YAML = """TASK detection;
DATASET path="datasets/hardhat" format=yolo yaml="data.yaml";
MODEL name=yolo version=11 size=n pretrained=true;
TRAIN epochs=30 batch=8 imgsz=640 optimizer=auto;
EVALUATE validation;
"""

# Exemplo valido com dataset bruto e divisao programada
SPLIT = """TASK detection;
DATASET path="datasets/objetos" format=yolo classes="classes.txt";
SPLIT train=0.7 validation=0.2 test=0.1 seed=42;
MODEL name=yolo version=8 size=s pretrained=false;
TRAIN epochs=10 batch=4 lr=0.001 optimizer=AdamW;
EVALUATE test;
"""

# Exemplo valido de comparacao e geracao de relatorio
COMPARACAO = (
    YAML
    + 'COMPARE versions="5,8,11,12,26";\n'
    + 'REPORT format=xlsx path="outputs/comparacao.xlsx";\n'
)

def analisar(codigo):
    """Executa as tres analises e devolve a AST validada."""

    programa = criar_parser().parse(
        codigo,
        lexer=criar_lexer()
    )

    validar_programa(programa)

    return programa

def substituir(codigo, original, novo):
    """Substitui um trecho existente para criar um caso de teste."""

    assert original in codigo, (
        f"Trecho ausente no teste: {original!r}"
    )

    return codigo.replace(original, novo, 1)

class TestSemantic(unittest.TestCase):
    """Verifica comandos validos, invalidos e suas dependencias."""

    def verificar_erro(self, codigo, mensagem):
        """Confere se um programa produz o erro esperado."""

        with self.assertRaisesRegex(
            ErroSemantico,
            mensagem
        ):
            analisar(codigo)

    def test_programas_validos(self):
        for codigo in (YAML, SPLIT, COMPARACAO):
            with self.subTest(codigo=codigo[:35]):
                self.assertIsInstance(
                    analisar(codigo),
                    Programa
                )

    def test_modelos_e_pesos(self):
        casos = [
            (5, "n", True, "yolov5nu.pt"),
            (8, "s", True, "yolov8s.pt"),
            (11, "m", True, "yolo11m.pt"),
            (12, "l", True, "yolo12l.pt"),
            (26, "x", True, "yolo26x.pt"),
            (11, "n", False, "yolo11n.yaml"),
            (8, "s", False, "yolov8s.yaml"),
        ]

        for versao, tamanho, pretrained, esperado in casos:
            with self.subTest(version=versao, size=tamanho):
                modelo = Modelo(
                    "YOLO",
                    {
                        "name": "yolo",
                        "version": versao,
                        "size": tamanho,
                        "pretrained": pretrained
                    },
                    linha=3
                )

                self.assertEqual(
                    arquivo_modelo_yolo(modelo),
                    esperado
                )

    def test_pretrained_e_backend_opcionais(self):
        codigo = substituir(
            YAML,
            "size=n pretrained=true",
            "size=n backend=ultralytics"
        )

        self.assertIsInstance(analisar(codigo), Programa)

    def test_arquivo_modelo_versao_alternativa(self):
        modelo = analisar(COMPARACAO).instrucoes[2]

        self.assertEqual(
            arquivo_modelo_yolo(modelo, 5),
            "yolov5nu.pt"
        )

        self.assertEqual(
            arquivo_modelo_yolo(modelo, 26),
            "yolo26n.pt"
        )

        with self.assertRaisesRegex(
            ErroSemantico,
            "version deve ser"
        ):
            arquivo_modelo_yolo(modelo, 99)

    def test_modelo_invalido(self):
        casos = [
            ("name=yolo", "name=outro", "MODEL exige name=yolo"),
            ("version=11", "version=99", "version deve ser"),
            ("version=11", "version=1.5", "version deve ser"),
            ("size=n", "size=z", "size deve ser"),
            ("pretrained=true", "pretrained=sim", "pretrained deve ser"),
            ("pretrained=true", "pretrained=1", "pretrained deve ser"),
            ("size=n", "size=n banana=10", "parametros desconhecidos"),
            ("version=11 ", "", "parametros obrigatorios ausentes"),
            ("size=n ", "", "parametros obrigatorios ausentes"),
            ("pretrained=true", "backend=timm", "backend deve ser"),
        ]

        for antigo, novo, mensagem in casos:
            with self.subTest(entrada=novo):
                self.verificar_erro(
                    substituir(YAML, antigo, novo),
                    mensagem
                )

    def test_task_invalida(self):
        self.verificar_erro(
            substituir(
                YAML,
                "TASK detection",
                "TASK classification"
            ),
            "TASK aceita apenas detection"
        )

    def test_dataset_invalido(self):
        casos = [
            ('path="datasets/hardhat"', 'path=""', "path deve ser"),
            ("format=yolo", "format=pdf", "format=yolo"),
            ('yaml="data.yaml"', 'yaml=""', "yaml deve ser"),
            (
                'yaml="data.yaml"',
                'yaml="data.txt"',
                "yaml deve apontar"
            ),
            (
                'yaml="data.yaml"',
                'classes="classes.txt"',
                "dataset sem yaml exige SPLIT"
            ),
            (
                'yaml="data.yaml"',
                '',
                "DATASET exige yaml ou classes"
            ),
            (
                'yaml="data.yaml"',
                'yaml="data.yaml" classes="x.txt"',
                "informe yaml ou classes, nao ambos"
            ),
            (
                'path="datasets/hardhat" ',
                '',
                "parametros obrigatorios ausentes: path"
            ),
        ]

        for antigo, novo, mensagem in casos:
            with self.subTest(entrada=novo):
                self.verificar_erro(
                    substituir(YAML, antigo, novo),
                    mensagem
                )

    def test_yaml_yml_valido(self):
        codigo = substituir(
            YAML,
            'yaml="data.yaml"',
            'yaml="data.yml"'
        )

        self.assertIsInstance(analisar(codigo), Programa)

    def test_split_invalido(self):
        casos = [
            ("train=0.7", "train=0", "train deve estar"),
            ("train=0.7", "train=1.2", "train deve estar"),
            (
                "validation=0.2",
                "validation=-0.2",
                "validation deve estar"
            ),
            ("test=0.1", "test=0", "test deve estar"),
            ("test=0.1", "test=0.2", "soma das proporcoes"),
            ("seed=42", "seed=-1", "seed deve ser"),
            ("seed=42", "seed=1.5", "seed deve ser"),
            (
                "seed=42",
                "banana=42",
                "parametros desconhecidos"
            ),
            (
                "train=0.7 ",
                "",
                "parametros obrigatorios ausentes"
            ),
        ]

        for antigo, novo, mensagem in casos:
            with self.subTest(entrada=novo):
                self.verificar_erro(
                    substituir(SPLIT, antigo, novo),
                    mensagem
                )

    def test_split_sem_test_e_avaliacao_validation(self):
        codigo = substituir(
            SPLIT,
            "train=0.7 validation=0.2 test=0.1",
            "train=0.8 validation=0.2"
        )

        codigo = substituir(
            codigo,
            "EVALUATE test",
            "EVALUATE validation"
        )

        self.assertIsInstance(analisar(codigo), Programa)

    def test_split_com_yaml_e_sem_yaml(self):
        com_split = substituir(
            YAML,
            "MODEL name=yolo",
            "SPLIT train=0.8 validation=0.2;\nMODEL name=yolo"
        )

        self.verificar_erro(
            com_split,
            "dataset com yaml nao deve usar SPLIT"
        )

        sem_split = substituir(
            SPLIT,
            "SPLIT train=0.7 validation=0.2 test=0.1 seed=42;\n",
            ""
        )

        self.verificar_erro(
            sem_split,
            "dataset sem yaml exige SPLIT"
        )

    def test_evaluate_test_sem_conjunto(self):
        codigo = substituir(
            SPLIT,
            "train=0.7 validation=0.2 test=0.1",
            "train=0.8 validation=0.2"
        )

        self.verificar_erro(
            codigo,
            "EVALUATE test exige test"
        )

    def test_treinamento_invalido(self):
        casos = [
            ("epochs=30", "epochs=0", "epochs deve ser"),
            ("epochs=30", "epochs=-1", "epochs deve ser"),
            ("batch=8", "batch=0", "batch deve ser"),
            ("imgsz=640", "imgsz=0", "imgsz deve ser"),
            ("optimizer=auto", "optimizer=xyz", "optimizer invalido"),
            ("optimizer=auto", "optimizer=5", "optimizer invalido"),
            ("optimizer=auto", "lr=0", "lr deve ser"),
            ("optimizer=auto", "lr=-0.01", "lr deve ser"),
            ("optimizer=auto", "device=-1", "device deve ser"),
            (
                "optimizer=auto",
                'device=""',
                "device nao pode ser vazio"
            ),
            ("optimizer=auto", "seed=-3", "seed deve ser"),
            ("optimizer=auto", "patience=0", "patience deve ser"),
            (
                "optimizer=auto",
                "banana=10",
                "parametros desconhecidos"
            ),
        ]

        for antigo, novo, mensagem in casos:
            with self.subTest(entrada=novo):
                self.verificar_erro(
                    substituir(YAML, antigo, novo),
                    mensagem
                )

    def test_treinamento_opcional_valido(self):
        codigo = substituir(
            YAML,
            "TRAIN epochs=30 batch=8 imgsz=640 optimizer=auto;",
            "TRAIN epochs=1 batch=2 lr=0.001 device=cpu seed=0 patience=10;"
        )

        self.assertIsInstance(analisar(codigo), Programa)

    def test_evaluate_invalido(self):
        self.verificar_erro(
            substituir(
                YAML,
                "EVALUATE validation",
                "EVALUATE train"
            ),
            "EVALUATE aceita validation ou test"
        )

    def test_compare_lista_valida(self):
        comando = analisar(COMPARACAO).instrucoes[5]

        self.assertEqual(
            versoes_comparacao(comando),
            [5, 8, 11, 12, 26]
        )

        lista_espacos = Comando(
            "COMPARE",
            {"versions": "5, 8, 11"}
        )

        self.assertEqual(
            versoes_comparacao(lista_espacos),
            [5, 8, 11]
        )

    def test_compare_versoes_invalidas(self):
        casos = [
            (
                '"5,8,11,12,26"',
                '"5,5,11"',
                "versoes repetidas"
            ),
            (
                '"5,8,11,12,26"',
                '"5,99,11"',
                "COMPARE aceita apenas"
            ),
            (
                '"5,8,11,12,26"',
                '"11"',
                "pelo menos duas versoes"
            ),
            (
                '"5,8,11,12,26"',
                '"5,8"',
                "incluir a version do MODEL"
            ),
            (
                '"5,8,11,12,26"',
                '"5,8,"',
                "separadas por virgulas"
            ),
            (
                '"5,8,11,12,26"',
                '"5,a,11"',
                "separadas por virgulas"
            ),
            (
                '"5,8,11,12,26"',
                '""',
                "versions entre aspas"
            ),
            (
                '"5,8,11,12,26"',
                '11',
                "versions entre aspas"
            ),
        ]

        for antigo, novo, mensagem in casos:
            with self.subTest(versions=novo):
                self.verificar_erro(
                    substituir(COMPARACAO, antigo, novo),
                    mensagem
                )

    def test_compare_parametros_extras(self):
        codigo = substituir(
            COMPARACAO,
            'COMPARE versions="5,8,11,12,26";',
            'COMPARE versions="5,8,11,12,26" extra=1;'
        )

        self.verificar_erro(
            codigo,
            "parametros desconhecidos: extra"
        )

    def test_compare_exige_evaluate(self):
        codigo = substituir(
            COMPARACAO,
            "EVALUATE validation;\n",
            ""
        )

        self.verificar_erro(
            codigo,
            "COMPARE exige EVALUATE"
        )

    def test_compare_deve_vir_depois_evaluate(self):
        codigo = substituir(
            COMPARACAO,
            'EVALUATE validation;\nCOMPARE versions="5,8,11,12,26";',
            'COMPARE versions="5,8,11,12,26";\nEVALUATE validation;'
        )

        self.verificar_erro(
            codigo,
            "COMPARE deve aparecer depois de EVALUATE"
        )

    def test_report_formatos_validos(self):
        self.assertIsInstance(
            analisar(COMPARACAO),
            Programa
        )

        codigo = substituir(
            COMPARACAO,
            'REPORT format=xlsx path="outputs/comparacao.xlsx";',
            'REPORT format=json path="outputs/comparacao.json";'
        )

        self.assertIsInstance(analisar(codigo), Programa)

    def test_report_invalido(self):
        casos = [
            (
                "format=xlsx",
                "format=pdf",
                "REPORT aceita format=xlsx ou format=json"
            ),
            (
                'path="outputs/comparacao.xlsx"',
                'path="arquivo.json"',
                "REPORT exige caminho terminado em .xlsx"
            ),
            (
                'path="outputs/comparacao.xlsx"',
                'path=""',
                "path deve ser um texto nao vazio"
            ),
            (
                "format=xlsx",
                "",
                "parametros obrigatorios ausentes"
            ),
            (
                "format=xlsx",
                "format=xlsx banana=1",
                "parametros desconhecidos"
            ),
        ]

        for antigo, novo, mensagem in casos:
            with self.subTest(entrada=novo):
                self.verificar_erro(
                    substituir(COMPARACAO, antigo, novo),
                    mensagem
                )

    def test_report_pode_existir_sem_compare(self):
        codigo = (
            YAML
            + 'REPORT format=xlsx path="outputs/resultado.xlsx";\n'
        )

        self.assertIsInstance(analisar(codigo), Programa)

    def test_report_depois_dos_resultados(self):
        codigo = substituir(
            COMPARACAO,
            'COMPARE versions="5,8,11,12,26";\n'
            'REPORT format=xlsx path="outputs/comparacao.xlsx";',
            'REPORT format=xlsx path="outputs/comparacao.xlsx";\n'
            'COMPARE versions="5,8,11,12,26";'
        )

        self.verificar_erro(
            codigo,
            "REPORT deve aparecer depois de COMPARE"
        )

    def test_comandos_duplicados(self):
        for comando in (
            "TASK detection;",
            "TRAIN epochs=30 batch=8 imgsz=640 optimizer=auto;",
            'COMPARE versions="5,8,11,12,26";',
            'REPORT format=xlsx path="outputs/comparacao.xlsx";',
        ):
            with self.subTest(comando=comando):
                self.verificar_erro(
                    COMPARACAO + comando + "\n",
                    "declarado mais de uma vez"
                )

    def test_comandos_obrigatorios(self):
        for nome, comando in (
            ("TASK", "TASK detection;\n"),
            (
                "DATASET",
                'DATASET path="datasets/hardhat" '
                'format=yolo yaml="data.yaml";\n'
            ),
            (
                "MODEL",
                "MODEL name=yolo version=11 size=n pretrained=true;\n"
            ),
            (
                "TRAIN",
                "TRAIN epochs=30 batch=8 imgsz=640 optimizer=auto;\n"
            ),
        ):
            with self.subTest(sem=nome):
                self.verificar_erro(
                    substituir(YAML, comando, ""),
                    f"comando obrigatorio ausente: {nome}"
                )

    def test_ordem_principal_invalida(self):
        codigo = """TASK detection;
MODEL name=yolo version=11 size=n;
DATASET path="datasets/hardhat" yaml="data.yaml";
TRAIN epochs=10;
"""

        self.verificar_erro(
            codigo,
            "ordem obrigatoria"
        )

    def test_split_fora_de_ordem(self):
        codigo = """TASK detection;
DATASET path="objetos" classes="classes.txt";
MODEL name=yolo version=11 size=n;
SPLIT train=0.8 validation=0.2;
TRAIN epochs=10;
"""

        self.verificar_erro(
            codigo,
            "SPLIT deve ficar entre DATASET e MODEL"
        )

    def test_evaluate_antes_de_train(self):
        codigo = substituir(
            YAML,
            "TRAIN epochs=30 batch=8 imgsz=640 optimizer=auto;\n"
            "EVALUATE validation;",
            "EVALUATE validation;\n"
            "TRAIN epochs=30 batch=8 imgsz=640 optimizer=auto;"
        )

        self.verificar_erro(
            codigo,
            "EVALUATE deve aparecer depois de TRAIN"
        )

    def test_compare_antes_de_train(self):
        codigo = """TASK detection;
DATASET path="datasets/hardhat" yaml="data.yaml";
MODEL name=yolo version=11 size=n;
COMPARE versions="8,11";
TRAIN epochs=10;
EVALUATE validation;
"""

        self.verificar_erro(
            codigo,
            "COMPARE deve aparecer depois de TRAIN"
        )

    def test_report_antes_de_train(self):
        codigo = """TASK detection;
DATASET path="datasets/hardhat" yaml="data.yaml";
MODEL name=yolo version=11 size=n;
REPORT format=xlsx path="outputs/resultado.xlsx";
TRAIN epochs=10;
"""

        self.verificar_erro(
            codigo,
            "REPORT deve aparecer depois de TRAIN"
        )

    def test_mensagem_com_linha(self):
        codigo = substituir(
            YAML,
            "version=11",
            "version=99"
        )

        self.verificar_erro(
            codigo,
            "Linha 3: version deve ser"
        )

    def test_ast_invalida(self):
        with self.assertRaises(ErroSemantico):
            validar_programa(None)

        with self.assertRaisesRegex(
            ErroSemantico,
            "instrucao desconhecida"
        ):
            validar_programa(Programa([123]))

        with self.assertRaisesRegex(
            ErroSemantico,
            "somente modelos YOLO"
        ):
            validar_programa(
                Programa([
                    Modelo("CNN", {"name": "yolo"})
                ])
            )

    def test_evaluate_test_com_yaml_validacao_estatica(self):
        codigo = substituir(
            YAML,
            "EVALUATE validation",
            "EVALUATE test"
        )

        # A existencia real do split test sera verificada no backend
        self.assertIsInstance(analisar(codigo), Programa)

if __name__ == "__main__":
    unittest.main()