"""Testes do Excel colorido, graficos, PNGs e impressao."""

import tempfile
import unittest
from pathlib import Path
from openpyxl import load_workbook
from Backend.excel_relatorio import (gerar_excel_visual, corrigir_excel_existente)

class TestExcelRelatorio(unittest.TestCase):

    def setUp(self):
        # Cada teste cria seus arquivos em uma pasta temporaria
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.arquivo = (
            Path(self.temp.name) / "outputs" / "resultado.xlsx"
        )

        self.dados = [{
            "modelo": "yolo11n",
            "map50": 0.6755,
            "map50_95": 0.4087,
            "precisao": 0.5251,
            "recall": 0.5833,
            "tempo_treino_seg": 30.79,
            "conjunto_avaliacao": "validation",
        }]

    def test_cria_excel_com_cores_e_tres_graficos(self):
        """Verifica o Excel colorido e seus graficos."""

        gerar_excel_visual(self.arquivo, self.dados, 3)

        self.assertTrue(self.arquivo.exists())

        ws = load_workbook(self.arquivo).active

        self.assertEqual(
            ws["A1"].value,
            "RELATORIO DE EXPERIMENTOS YOLO",
        )
        self.assertEqual(len(ws._charts), 3)
        self.assertEqual(
            ws["A11"].fill.fgColor.rgb[-6:],
            "17324D",
        )

        pasta = self.arquivo.parent / "graficos"
        self.assertEqual(len(list(pasta.glob("*.png"))), 3)

    def test_como_ler_metricas_preservado(self):
        """Mantem a explicacao das metricas na mesma aba."""

        gerar_excel_visual(self.arquivo, self.dados, 3)

        wb = load_workbook(self.arquivo)
        self.assertEqual(wb.sheetnames, ["Resumo YOLO"])

        ws = wb.active

        textos = [
            ws.cell(linha, 1).value
            for linha in range(13, 25)
        ]

        self.assertIn("COMO LER AS METRICAS", textos)
        self.assertTrue(
            any(t and "mAP50-95" in t for t in textos)
        )
        self.assertTrue(
            any(t and "Recall" in t for t in textos)
        )

        wb.close()

    def test_graficos_empilhados(self):
        """Confere que os graficos nao ficam lado a lado."""

        gerar_excel_visual(self.arquivo, self.dados, 3)

        wb = load_workbook(self.arquivo)

        anchors = [
            grafico.anchor._from
            for grafico in wb.active._charts
        ]

        self.assertEqual(
            [a.col for a in anchors],
            [1, 1, 1],
        )
        self.assertEqual(
            [a.row for a in anchors],
            [31, 62, 93],
        )

        wb.close()

    def test_pngs_independentes(self):
        """Confere que os arquivos PNG sao imagens validas."""

        imagens = gerar_excel_visual(
            self.arquivo, self.dados, 3
        )

        self.assertEqual(len(imagens), 3)

        for imagem in imagens:
            with self.subTest(arquivo=imagem.name):
                self.assertTrue(imagem.is_file())
                self.assertEqual(
                    imagem.read_bytes()[:8],
                    b"\x89PNG\r\n\x1a\n",
                )

    def test_configuracao_de_impressao(self):
        """Confere a configuracao para imprimir em A4 horizontal."""

        gerar_excel_visual(self.arquivo, self.dados, 3)

        wb = load_workbook(self.arquivo)
        ws = wb.active

        self.assertEqual(
            ws.page_setup.orientation,
            "landscape",
        )
        self.assertEqual(ws.page_setup.fitToWidth, 1)
        self.assertEqual(ws.page_setup.fitToHeight, 0)
        self.assertEqual(
            [b.id for b in ws.row_breaks.brk],
            [28, 59, 90],
        )

        wb.close()

    def test_metricas_e_porcentagens(self):
        """Verifica os valores das metricas na planilha."""

        gerar_excel_visual(self.arquivo, self.dados, 3)

        ws = load_workbook(self.arquivo).active

        self.assertEqual(ws["A12"].value, "yolo11n")
        self.assertEqual(ws["B12"].value, 3)
        self.assertAlmostEqual(ws["D12"].value, 0.4087)
        self.assertEqual(
            ws["D12"].number_format,
            "0.00%",
        )
        self.assertAlmostEqual(ws["G12"].value, 30.79)

    def test_comparacao_de_dois_modelos(self):
        """Verifica se cada modelo ocupa uma linha separada."""

        outro = {
            **self.dados[0],
            "modelo": "yolo8n",
            "map50": 0.75,
        }

        gerar_excel_visual(
            self.arquivo,
            [outro, self.dados[0]],
            2,
        )

        ws = load_workbook(self.arquivo).active

        self.assertEqual(ws["A12"].value, "yolo8n")
        self.assertEqual(ws["A13"].value, "yolo11n")
        self.assertEqual(ws["A6"].value, "2 modelos")

    def test_sem_avaliacao_nao_inventa_metricas(self):
        """Sem EVALUATE, gera somente o grafico de tempo."""

        dados = {
            **self.dados[0],
            "map50": None,
            "map50_95": None,
            "precisao": None,
            "recall": None,
            "conjunto_avaliacao": None,
        }

        gerar_excel_visual(self.arquivo, [dados])

        ws = load_workbook(self.arquivo).active

        self.assertIsNone(ws["C12"].value)
        self.assertEqual(ws["H12"].value, "-")
        self.assertEqual(len(ws._charts), 1)

    def test_corrige_excel_existente_sem_treino(self):
        """Reaproveita os resultados do Excel sem treinar novamente."""

        gerar_excel_visual(self.arquivo, self.dados, 3)

        corrigido, imagens = corrigir_excel_existente(
            self.arquivo
        )

        self.assertTrue(corrigido.exists())
        self.assertNotEqual(corrigido, self.arquivo)
        self.assertEqual(len(imagens), 3)

        ws = load_workbook(corrigido).active

        self.assertEqual(ws["A12"].value, "yolo11n")
        self.assertEqual(len(ws._charts), 3)

    def test_limite_de_modelos(self):
        """Impede gerar relatorio com mais de cinco modelos."""

        with self.assertRaisesRegex(
            ValueError,
            "ate 5 modelos",
        ):
            gerar_excel_visual(
                self.arquivo,
                self.dados * 6,
            )

if __name__ == "__main__":
    unittest.main()