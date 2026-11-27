"""Testes do REPORT XLSX e JSON sem executar treinamento real."""

import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile
from openpyxl import load_workbook
from Backend.reports import ErroRelatorio, gerar_relatorio
from Backend.trainer import ResultadoTreinamento
from Language.nodes import Comando, Modelo, Programa
from Language.semantic import ErroSemantico

class TestReports(unittest.TestCase):
    """Verifica exportacao, graficos, validacao e comparacao."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.projeto = Path(self.temp.name)
        self.yaml = self.projeto / "data.yaml"

        self.yaml.write_text(
            "names: [objeto]\n",
            encoding="utf-8",
        )

    def programa(
        self,
        formato="xlsx",
        *,
        avaliar=True,
        comparar=False,
        report=True,
        caminho=None,
    ):
        """Cria uma AST para testar os comandos."""

        instrucoes = [
            Comando(
                "TASK",
                {"tipo": "detection"},
                1,
            ),
            Comando(
                "DATASET",
                {
                    "path": "datasets/coco8",
                    "format": "yolo",
                    "yaml": "data.yaml",
                },
                2,
            ),
            Modelo(
                "YOLO",
                {
                    "name": "yolo",
                    "version": 11,
                    "size": "n",
                    "pretrained": True,
                },
                3,
            ),
            Comando(
                "TRAIN",
                {"epochs": 3, "batch": 2},
                4,
            ),
        ]

        if avaliar:
            instrucoes.append(
                Comando(
                    "EVALUATE",
                    {"conjunto": "validation"},
                    5,
                )
            )

        if comparar:
            instrucoes.append(
                Comando(
                    "COMPARE",
                    {"versions": "8,11"},
                    6,
                )
            )

        if report:
            instrucoes.append(
                Comando(
                    "REPORT",
                    {
                        "format": formato,
                        "path": (
                            caminho
                            or f"outputs/resultado.{formato}"
                        ),
                    },
                    7,
                )
            )

        return Programa(instrucoes)

    def resultado(
        self,
        modelo="yolo11n",
        versao=11,
        avaliar=True,
    ):
        """Simula os resultados de um treinamento YOLO."""

        pasta = (
            self.projeto
            / "outputs"
            / "treinamentos"
            / modelo
        )

        return ResultadoTreinamento(
            modelo=modelo,
            versao=versao,
            tamanho="n",
            pretrained=True,
            arquivo_inicial=f"{modelo}.pt",
            arquivo_dataset=self.yaml,
            pasta_treinamento=pasta,
            pesos_melhores=pasta / "weights" / "best.pt",
            tempo_treino_seg=30.79,
            conjunto_avaliacao=(
                "validation" if avaliar else None
            ),
            map50=0.6755 if avaliar else None,
            map50_95=0.4087 if avaliar else None,
            precisao=0.5251 if avaliar else None,
            recall=0.5833 if avaliar else None,
            tempo_avaliacao_seg=2.5 if avaliar else None,
        )

    def test_xlsx_com_cores_e_graficos(self):
        """Gera uma planilha formatada e tres PNGs."""

        relatorio = gerar_relatorio(
            self.programa(),
            [self.resultado()],
            self.projeto,
        )

        self.assertEqual(relatorio.arquivo.suffix, ".xlsx")
        self.assertEqual(
            relatorio.excel,
            relatorio.arquivo,
        )
        self.assertEqual(len(relatorio.graficos), 3)

        with ZipFile(relatorio.arquivo) as arquivo:
            self.assertIsNone(arquivo.testzip())
            self.assertIn(
                "xl/styles.xml",
                arquivo.namelist(),
            )

        ws = load_workbook(relatorio.arquivo).active

        self.assertEqual(ws["A12"].value, "yolo11n")
        self.assertEqual(ws["B12"].value, 3)
        self.assertAlmostEqual(ws["D12"].value, 0.4087)
        self.assertEqual(
            ws["D12"].number_format,
            "0.00%",
        )
        self.assertEqual(len(ws._charts), 3)

        self.assertTrue(
            all(p.is_file() for p in relatorio.graficos)
        )
        self.assertFalse(
            (self.projeto / "outputs/resultado.csv").exists()
        )

    def test_xlsx_comparacao(self):
        """Gera uma linha para cada modelo comparado."""

        relatorio = gerar_relatorio(
            self.programa(comparar=True),
            [
                self.resultado("yolo8n", 8),
                self.resultado(),
            ],
            self.projeto,
        )

        ws = load_workbook(relatorio.arquivo).active

        self.assertEqual(ws["A12"].value, "yolo8n")
        self.assertEqual(ws["A13"].value, "yolo11n")
        self.assertEqual(ws["A6"].value, "2 modelos")

    def test_xlsx_sem_avaliacao(self):
        """Sem EVALUATE, gera apenas o grafico de tempo."""

        relatorio = gerar_relatorio(
            self.programa(avaliar=False),
            [self.resultado(avaliar=False)],
            self.projeto,
        )

        ws = load_workbook(relatorio.arquivo).active

        self.assertIsNone(ws["C12"].value)
        self.assertEqual(ws["H12"].value, "-")
        self.assertEqual(len(ws._charts), 1)

        self.assertEqual(len(relatorio.graficos), 1)
        self.assertTrue(
            relatorio.graficos[0].is_file()
        )

    def test_json_individual(self):
        """Exporta as metricas de um modelo em JSON."""

        relatorio = gerar_relatorio(
            self.programa("json"),
            [self.resultado()],
            self.projeto,
        )

        dados = json.loads(
            relatorio.arquivo.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(dados["quantidade_modelos"], 1)
        self.assertEqual(dados["epocas"], 3)
        self.assertEqual(
            dados["resultados"][0]["map50_95"],
            0.4087,
        )

        self.assertIsNone(relatorio.excel)
        self.assertEqual(relatorio.graficos, [])
        self.assertFalse(
            (self.projeto / "outputs/graficos").exists()
        )

    def test_json_comparacao(self):
        """Exporta varios modelos no mesmo JSON."""

        relatorio = gerar_relatorio(
            self.programa("json", comparar=True),
            [
                self.resultado("yolo8n", 8),
                self.resultado(),
            ],
            self.projeto,
        )

        dados = json.loads(
            relatorio.arquivo.read_text(
                encoding="utf-8"
            )
        )

        self.assertEqual(dados["quantidade_modelos"], 2)
        self.assertTrue(dados["comparacao"])
        self.assertEqual(
            [r["versao"] for r in dados["resultados"]],
            [8, 11],
        )

    def test_json_sem_avaliacao(self):
        """Registra metricas nulas quando nao houve avaliacao."""

        relatorio = gerar_relatorio(
            self.programa("json", avaliar=False),
            [self.resultado(avaliar=False)],
            self.projeto,
        )

        dados = json.loads(
            relatorio.arquivo.read_text(
                encoding="utf-8"
            )
        )

        self.assertIsNone(
            dados["resultados"][0]["map50"]
        )

    def test_report_opcional(self):
        """Nao gera arquivo quando REPORT nao foi declarado."""

        relatorio = gerar_relatorio(
            self.programa(report=False),
            [self.resultado()],
            self.projeto,
        )

        self.assertIsNone(relatorio)
        self.assertFalse(
            (self.projeto / "outputs").exists()
        )

    def test_sem_resultados_falha(self):
        """Rejeita relatorio sem resultados de treinamento."""

        with self.assertRaisesRegex(
            ErroRelatorio,
            "pelo menos um",
        ):
            gerar_relatorio(
                self.programa(),
                [],
                self.projeto,
            )

    def test_sem_metricas_falha(self):
        """Rejeita avaliacao sem metricas preenchidas."""

        with self.assertRaisesRegex(
            ErroRelatorio,
            "Metrica ausente",
        ):
            gerar_relatorio(
                self.programa(),
                [self.resultado(avaliar=False)],
                self.projeto,
            )

    def test_metrica_nan_falha(self):
        """Rejeita metricas numericas indefinidas."""

        invalido = replace(
            self.resultado(),
            map50=math.nan,
        )

        with self.assertRaisesRegex(
            ErroRelatorio,
            "Metrica ausente",
        ):
            gerar_relatorio(
                self.programa(),
                [invalido],
                self.projeto,
            )

    def test_metrica_maior_que_um_falha(self):
        """Rejeita porcentagens maiores que 100%."""

        invalido = replace(
            self.resultado(),
            recall=1.1,
        )

        with self.assertRaisesRegex(
            ErroRelatorio,
            "Metrica ausente",
        ):
            gerar_relatorio(
                self.programa(),
                [invalido],
                self.projeto,
            )

    def test_tempo_negativo_falha(self):
        """Rejeita tempos de treinamento negativos."""

        invalido = replace(
            self.resultado(),
            tempo_treino_seg=-1,
        )

        with self.assertRaisesRegex(
            ErroRelatorio,
            "Tempo invalido",
        ):
            gerar_relatorio(
                self.programa(),
                [invalido],
                self.projeto,
            )

    def test_nomes_repetidos_falha(self):
        """Impede modelos repetidos no mesmo relatorio."""

        with self.assertRaisesRegex(
            ErroRelatorio,
            "nomes de modelos distintos",
        ):
            gerar_relatorio(
                self.programa(),
                [
                    self.resultado(),
                    self.resultado(),
                ],
                self.projeto,
            )

    def test_caminho_fora_do_projeto_falha(self):
        """Impede que o REPORT escreva fora do projeto."""

        with self.assertRaisesRegex(
            ErroRelatorio,
            "dentro da pasta do projeto",
        ):
            gerar_relatorio(
                self.programa(
                    caminho="../../fora.xlsx"
                ),
                [self.resultado()],
                self.projeto,
            )

    def test_cria_subpastas_json(self):
        """Cria automaticamente as pastas do relatorio JSON."""

        relatorio = gerar_relatorio(
            self.programa(
                "json",
                caminho="outputs/relatorios/teste.json",
            ),
            [self.resultado()],
            self.projeto,
        )

        self.assertTrue(relatorio.arquivo.is_file())
        self.assertEqual(
            relatorio.arquivo.parent.name,
            "relatorios",
        )

    def test_formato_desconhecido_falha(self):
        """Rejeita formatos desconhecidos como PDF."""

        with self.assertRaisesRegex(
            ErroSemantico,
            "format=xlsx ou format=json",
        ):
            gerar_relatorio(
                self.programa("pdf"),
                [self.resultado()],
                self.projeto,
            )

    def test_csv_nao_e_mais_suportado(self):
        """Rejeita CSV: os formatos oficiais sao XLSX e JSON."""

        with self.assertRaisesRegex(
            ErroSemantico,
            "format=xlsx ou format=json",
        ):
            gerar_relatorio(
                self.programa("csv"),
                [self.resultado()],
                self.projeto,
            )

    def test_extensao_errada_falha(self):
        """Exige que a extensao corresponda ao formato."""

        with self.assertRaisesRegex(
            ErroSemantico,
            "terminado em .xlsx",
        ):
            gerar_relatorio(
                self.programa(
                    caminho="outputs/resultado.json"
                ),
                [self.resultado()],
                self.projeto,
            )

    def test_compare_exige_evaluate(self):
        """Impede comparacao sem avaliacao dos modelos."""

        with self.assertRaisesRegex(
            ErroSemantico,
            "COMPARE exige EVALUATE",
        ):
            gerar_relatorio(
                self.programa(
                    avaliar=False,
                    comparar=True,
                ),
                [self.resultado()],
                self.projeto,
            )

if __name__ == "__main__":
    unittest.main()