"""Testa a preparacao de datasets YOLO com arquivos temporarios."""

import tempfile
import unittest
from pathlib import Path
import yaml
from PIL import Image
from Backend.datasets import ErroDataset, preparar_dataset
from Language.nodes import Comando, Modelo, Programa

class TestDatasets(unittest.TestCase):
    """Verifica validacao, SPLIT e geracao do YAML."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.projeto = Path(self.tmp.name)

    def imagem(self, caminho):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color=(100, 150, 200)).save(caminho)

    def label(self, caminho, conteudo="0 0.5 0.5 0.4 0.4\n"):
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text(conteudo, encoding="utf-8")

    def programa(self, parametros_dataset, split=None, avaliar="validation"):
        instrucoes = [
            Comando("TASK", {"tipo": "detection"}, 1),
            Comando("DATASET", parametros_dataset, 2),
        ]
        if split is not None:
            instrucoes.append(Comando("SPLIT", split, 3))
        instrucoes += [
            Modelo("YOLO", {"name": "yolo", "version": 11, "size": "n"}, 4),
            Comando("TRAIN", {"epochs": 1}, 5),
            Comando("EVALUATE", {"conjunto": avaliar}, 6),
        ]
        return Programa(instrucoes)

    def dataset_yaml(self):
        raiz = self.projeto / "datasets" / "pronto"
        for conjunto in ("train", "val"):
            self.imagem(raiz / "images" / conjunto / "a.png")
            self.label(raiz / "labels" / conjunto / "a.txt")
        (raiz / "data.yaml").write_text(
            yaml.safe_dump({"train": "images/train", "val": "images/val", "names": ["pessoa"]}),
            encoding="utf-8"
        )
        return raiz, self.programa({"path": "datasets/pronto", "format": "yolo", "yaml": "data.yaml"})

    def dataset_bruto(self, quantidade=12):
        raiz = self.projeto / "datasets" / "bruto"
        raiz.mkdir(parents=True)
        (raiz / "classes.txt").write_text("capacete\ncolete\n", encoding="utf-8")
        for indice in range(quantidade):
            self.imagem(raiz / "images" / f"foto_{indice:03}.jpg")
            self.label(raiz / "labels" / f"foto_{indice:03}.txt")
        return raiz, self.programa(
            {"path": "datasets/bruto", "format": "yolo", "classes": "classes.txt"},
            {"train": 0.5, "validation": 0.25, "test": 0.25, "seed": 42},
            "test"
        )

    def test_dataset_yaml_existente(self):
        raiz, programa = self.dataset_yaml()
        preparado = preparar_dataset(programa, self.projeto)
        self.assertFalse(preparado.dividido)
        self.assertEqual(preparado.classes, ["pessoa"])
        self.assertEqual(preparado.quantidades, {"train": 1, "validation": 1})
        self.assertTrue(preparado.arquivo_yaml.exists())
        dados = yaml.safe_load(preparado.arquivo_yaml.read_text(encoding="utf-8"))
        self.assertEqual(dados["path"], str(raiz.resolve()))

    def test_split_copia_sem_modificar_origem(self):
        raiz, programa = self.dataset_bruto()
        preparado = preparar_dataset(programa, self.projeto)
        self.assertTrue(preparado.dividido)
        self.assertEqual(preparado.quantidades, {"train": 6, "validation": 3, "test": 3})
        self.assertEqual(len(list((raiz / "images").glob("*.jpg"))), 12)
        dados = yaml.safe_load(preparado.arquivo_yaml.read_text(encoding="utf-8"))
        self.assertEqual(dados["names"], ["capacete", "colete"])
        self.assertEqual(dados["val"], "images/val")
        self.assertEqual(len(list(preparado.arquivo_yaml.parent.glob("images/train/*.jpg"))), 6)
        self.assertEqual(len(list(preparado.arquivo_yaml.parent.glob("labels/train/*.txt"))), 6)

    def test_label_classe_invalida(self):
        _, programa = self.dataset_bruto()
        self.label(self.projeto / "datasets/bruto/labels/foto_000.txt", "7 0.5 0.5 0.2 0.2\n")
        with self.assertRaisesRegex(ErroDataset, "Classe 7 fora"):
            preparar_dataset(programa, self.projeto)

    def test_label_coordenadas_invalidas(self):
        _, programa = self.dataset_bruto()
        self.label(self.projeto / "datasets/bruto/labels/foto_000.txt", "0 0.95 0.5 0.3 0.2\n")
        with self.assertRaisesRegex(ErroDataset, "Caixa fora dos limites"):
            preparar_dataset(programa, self.projeto)

    def test_imagem_corrompida(self):
        _, programa = self.dataset_bruto()
        (self.projeto / "datasets/bruto/images/foto_000.jpg").write_text("nao e imagem")
        with self.assertRaisesRegex(ErroDataset, "Imagem invalida"):
            preparar_dataset(programa, self.projeto)

    def test_imagem_sem_label_e_fundo(self):
        _, programa = self.dataset_bruto()
        (self.projeto / "datasets/bruto/labels/foto_000.txt").unlink()
        preparado = preparar_dataset(programa, self.projeto)
        self.assertTrue(preparado.arquivo_yaml.exists())

    def test_label_sem_imagem(self):
        _, programa = self.dataset_bruto()
        self.label(self.projeto / "datasets/bruto/labels/orfao.txt")
        with self.assertRaisesRegex(ErroDataset, "Label sem imagem"):
            preparar_dataset(programa, self.projeto)

    def test_evaluate_test_exige_yaml_test(self):
        _, programa = self.dataset_yaml()
        programa.instrucoes[-1].parametros["conjunto"] = "test"
        with self.assertRaisesRegex(ErroDataset, "EVALUATE test exige"):
            preparar_dataset(programa, self.projeto)

    def test_nao_sobrescreve_split_existente(self):
        _, programa = self.dataset_bruto()
        preparar_dataset(programa, self.projeto)
        with self.assertRaisesRegex(ErroDataset, "ja existe"):
            preparar_dataset(programa, self.projeto)

if __name__ == "__main__":
    unittest.main()