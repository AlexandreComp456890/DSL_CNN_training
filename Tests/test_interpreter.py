"""Testes do interpretador da DSL YOLO.

Verifica a ordem de execucao dos comandos sem treinar modelos reais.
As operacoes do Backend sao simuladas com unittest.mock.
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from Language.interpreter import interpretar
from Language.nodes import Comando, Modelo, Programa
from Language.semantic import ErroSemantico

class TestInterpreter(unittest.TestCase):
    """Testa a integracao entre AST, dataset, trainer e relatorio."""

    def setUp(self):
        """Cria uma pasta temporaria para cada teste."""

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.projeto = Path(self.temp.name)

    def criar_programa(self, report=True, compare=False):
        """Cria uma AST valida para executar os testes."""

        instrucoes = [
            Comando(
                "TASK",
                {"tipo": "detection"},
                1
            ),
            Comando(
                "DATASET",
                {
                    "path": "datasets/coco8",
                    "format": "yolo",
                    "yaml": "data.yaml"
                },
                2
            ),
            Modelo(
                "YOLO",
                {
                    "name": "yolo",
                    "version": 11,
                    "size": "n",
                    "pretrained": True
                },
                3
            ),
            Comando(
                "TRAIN",
                {
                    "epochs": 1,
                    "batch": 2,
                    "imgsz": 320,
                    "device": "cpu"
                },
                4
            ),
            Comando(
                "EVALUATE",
                {"conjunto": "validation"},
                5
            )
        ]

        if compare:
            instrucoes.append(
                Comando(
                    "COMPARE",
                    {"versions": "8,11"},
                    6
                )
            )

        if report:
            instrucoes.append(
                Comando(
                    "REPORT",
                    {
                        "format": "xlsx",
                        "path": "outputs/resultado.xlsx"
                    },
                    7
                )
            )

        return Programa(instrucoes)

    def criar_dataset_falso(self):
        """Simula um dataset que ja foi preparado."""

        return SimpleNamespace(
            quantidades={
                "train": 4,
                "validation": 4
            },
            classes=["pessoa", "carro"]
        )

    def criar_resultado_falso(self, modelo="yolo11n"):
        """Simula metricas de um treinamento concluido."""

        return SimpleNamespace(
            modelo=modelo,
            map50=0.75,
            map50_95=0.50,
            precisao=0.80,
            recall=0.65,
            tempo_treino_seg=12.5
        )

    def test_execucao_na_ordem_correta(self):
        """Executa dataset, treinamento e relatorio nessa ordem."""

        programa = self.criar_programa()
        dataset = self.criar_dataset_falso()
        resultados = [self.criar_resultado_falso()]

        relatorio = SimpleNamespace(
            arquivo=self.projeto / "outputs/resultado.xlsx",
            graficos=[
                self.projeto / "outputs/graficos/map.png"
            ]
        )

        ordem = []

        def preparar_falso(*args):
            ordem.append("dataset")
            return dataset

        def treinar_falso(*args):
            ordem.append("treinamento")
            return resultados

        def relatorio_falso(*args):
            ordem.append("relatorio")
            return relatorio

        with (
            patch(
                "Backend.datasets.preparar_dataset",
                side_effect=preparar_falso
            ) as preparar,

            patch(
                "Backend.trainer.executar_treinamentos",
                side_effect=treinar_falso
            ) as treinar,

            patch(
                "Backend.reports.gerar_relatorio",
                side_effect=relatorio_falso
            ) as gerar,

            redirect_stdout(io.StringIO())
        ):
            retorno = interpretar(
                programa,
                self.projeto
            )

        self.assertEqual(
            ordem,
            ["dataset", "treinamento", "relatorio"]
        )

        preparar.assert_called_once_with(
            programa,
            self.projeto
        )

        treinar.assert_called_once_with(
            programa,
            dataset,
            self.projeto
        )

        gerar.assert_called_once_with(
            programa,
            resultados,
            self.projeto
        )

        self.assertIs(retorno.dataset, dataset)
        self.assertIs(retorno.treinamentos, resultados)
        self.assertIs(retorno.relatorio, relatorio)

    def test_report_opcional(self):
        """Sem REPORT, nao tenta gerar um relatorio."""

        programa = self.criar_programa(report=False)

        dataset = self.criar_dataset_falso()

        resultados = [
            self.criar_resultado_falso()
        ]

        with (
            patch(
                "Backend.datasets.preparar_dataset",
                return_value=dataset
            ),
            patch(
                "Backend.trainer.executar_treinamentos",
                return_value=resultados
            ),
            patch(
                "Backend.reports.gerar_relatorio"
            ) as gerar,
            redirect_stdout(io.StringIO())
        ):
            retorno = interpretar(
                programa,
                self.projeto
            )

        gerar.assert_not_called()
        self.assertIsNone(retorno.relatorio)

    def test_compare_encaminhado_ao_treinador(self):
        """Encaminha o COMPARE para o treinador existente."""

        programa = self.criar_programa(
            compare=True,
            report=False
        )

        dataset = self.criar_dataset_falso()

        resultados = [
            self.criar_resultado_falso("yolo8n"),
            self.criar_resultado_falso("yolo11n")
        ]

        with (
            patch(
                "Backend.datasets.preparar_dataset",
                return_value=dataset
            ),
            patch(
                "Backend.trainer.executar_treinamentos",
                return_value=resultados
            ) as treinar,
            redirect_stdout(io.StringIO())
        ):
            retorno = interpretar(
                programa,
                self.projeto
            )

        # O interpretador delega COMPARE ao trainer.
        # O trainer e responsavel pelos modelos individuais.
        treinar.assert_called_once_with(
            programa,
            dataset,
            self.projeto
        )

        self.assertEqual(
            len(retorno.treinamentos),
            2
        )

        self.assertEqual(
            [
                resultado.modelo
                for resultado in retorno.treinamentos
            ],
            ["yolo8n", "yolo11n"]
        )

    def test_erro_semantico_impede_treinamento(self):
        """Rejeita uma versao invalida antes de preparar o dataset."""

        programa = self.criar_programa()

        # Provoca um erro de proposito
        programa.instrucoes[2].parametros["version"] = 99

        with patch(
            "Backend.datasets.preparar_dataset"
        ) as preparar:

            with self.assertRaises(ErroSemantico):
                interpretar(
                    programa,
                    self.projeto
                )

        preparar.assert_not_called()

    def test_erro_dataset_interrompe_execucao(self):
        """Se o dataset falhar, nao inicia treinamento nem relatorio."""

        programa = self.criar_programa()

        with (
            patch(
                "Backend.datasets.preparar_dataset",
                side_effect=ValueError("dataset invalido")
            ),
            patch(
                "Backend.trainer.executar_treinamentos"
            ) as treinar,
            patch(
                "Backend.reports.gerar_relatorio"
            ) as gerar,
            redirect_stdout(io.StringIO())
        ):
            with self.assertRaisesRegex(
                ValueError,
                "dataset invalido"
            ):
                interpretar(
                    programa,
                    self.projeto
                )

        treinar.assert_not_called()
        gerar.assert_not_called()

    def test_exibe_metricas_e_graficos(self):
        """Mostra as metricas e os caminhos dos PNGs no terminal."""

        programa = self.criar_programa()
        dataset = self.criar_dataset_falso()

        resultados = [
            self.criar_resultado_falso()
        ]

        relatorio = SimpleNamespace(
            arquivo=self.projeto / "outputs/resultado.xlsx",
            graficos=[
                self.projeto / "outputs/graficos/map.png",
                self.projeto / "outputs/graficos/tempo.png"
            ]
        )

        saida = io.StringIO()

        with (
            patch(
                "Backend.datasets.preparar_dataset",
                return_value=dataset
            ),
            patch(
                "Backend.trainer.executar_treinamentos",
                return_value=resultados
            ),
            patch(
                "Backend.reports.gerar_relatorio",
                return_value=relatorio
            ),
            redirect_stdout(saida)
        ):
            interpretar(
                programa,
                self.projeto
            )

        texto = saida.getvalue()

        self.assertIn("mAP50:", texto)
        self.assertIn("mAP50-95:", texto)
        self.assertIn("Precisao:", texto)
        self.assertIn("Recall:", texto)

        self.assertIn("map.png", texto)
        self.assertIn("tempo.png", texto)

        self.assertIn(
            "EXECUCAO DA DSL FINALIZADA",
            texto
        )

if __name__ == "__main__":
    unittest.main()