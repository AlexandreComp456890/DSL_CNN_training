"""Testes do treinador YOLO, sem downloads e sem usar GPU."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from Backend.datasets import DatasetPreparado
from Backend.trainer import ErroTreinamento, executar_treinamentos
from Language.nodes import Comando, Modelo, Programa
from Language.semantic import ErroSemantico

class YOLOFalso:
    """Substitui a API do Ultralytics apenas durante os testes."""

    def __init__(self, arquivo, chamadas, criar_pesos=True, falhar_treino=False,
                 sem_metricas=False, falhar_avaliacao=False):
        self.arquivo = arquivo
        self.chamadas = chamadas
        self.criar_pesos = criar_pesos
        self.falhar_treino = falhar_treino
        self.sem_metricas = sem_metricas
        self.falhar_avaliacao = falhar_avaliacao
        self.trainer = None
        chamadas.append(("carregar", arquivo))

    def train(self, **kwargs):
        self.chamadas.append(("train", self.arquivo, kwargs))
        if self.falhar_treino:
            raise RuntimeError("falha simulada no treinamento")

        pasta = Path(kwargs["project"]) / kwargs["name"]
        if self.criar_pesos:
            peso = pasta / "weights" / "best.pt"
            peso.parent.mkdir(parents=True, exist_ok=True)
            peso.write_bytes(b"peso ficticio")
            self.trainer = SimpleNamespace(save_dir=pasta, best=peso)
        else:
            self.trainer = SimpleNamespace(save_dir=pasta, best=None)

    def val(self, **kwargs):
        self.chamadas.append(("val", self.arquivo, kwargs))
        if self.falhar_avaliacao:
            raise RuntimeError("falha simulada na avaliacao")
        if self.sem_metricas:
            return SimpleNamespace(box=None)
        return SimpleNamespace(box=SimpleNamespace(
            map50=0.62, map=0.41, mp=0.75, mr=0.68
        ))

class TestTrainer(unittest.TestCase):
    """Testa treino simples, COMPARE, parametros e coleta de metricas."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.projeto = Path(self.tmp.name)
        self.yaml = self.projeto / "data.yaml"
        self.yaml.write_text("train: images/train\nval: images/val\nnames: [objeto]\n")
        self.dados = DatasetPreparado(
            self.yaml, ["objeto"], {"train": 4, "validation": 4},
            self.projeto, False
        )
        self.chamadas = []

    def programa(self, *, comparar=None, avaliar="validation", pretrained=True,
                 versao=11, treino=None):
        instrucoes = [
            Comando("TASK", {"tipo": "detection"}, 1),
            Comando("DATASET", {"path": "datasets/coco8", "format": "yolo",
                                "yaml": "data.yaml"}, 2),
            Modelo("YOLO", {"name": "yolo", "version": versao,
                            "size": "n", "pretrained": pretrained}, 3),
            Comando("TRAIN", treino if treino is not None else {
                "epochs": 3, "batch": 2, "imgsz": 320, "optimizer": "auto"}, 4),
        ]
        if avaliar is not None:
            instrucoes.append(Comando("EVALUATE", {"conjunto": avaliar}, 5))
        if comparar is not None:
            instrucoes.append(Comando("COMPARE", {"versions": comparar}, 6))
        return Programa(instrucoes)

    def fabrica(self, **config):
        return lambda arquivo: YOLOFalso(arquivo, self.chamadas, **config)

    def executar(self, programa, **config):
        with contextlib.redirect_stdout(io.StringIO()):
            return executar_treinamentos(
                programa, self.dados, self.projeto, self.fabrica(**config)
            )

    def test_treina_um_modelo_com_avaliacao(self):
        resultados = self.executar(self.programa())
        self.assertEqual(len(resultados), 1)
        r = resultados[0]
        self.assertEqual(r.modelo, "yolo11n")
        self.assertEqual(r.arquivo_inicial, "yolo11n.pt")
        self.assertTrue(r.pesos_melhores.is_file())
        self.assertEqual((r.map50, r.map50_95, r.precisao, r.recall),
                         (0.62, 0.41, 0.75, 0.68))
        self.assertGreaterEqual(r.tempo_treino_seg, 0)
        self.assertEqual(r.conjunto_avaliacao, "validation")
        treinamento = next(item for item in self.chamadas if item[0] == "train")
        self.assertEqual(treinamento[2]["epochs"], 3)
        self.assertEqual(treinamento[2]["batch"], 2)
        self.assertEqual(treinamento[2]["imgsz"], 320)
        self.assertEqual(treinamento[2]["workers"], 0)
        self.assertFalse(treinamento[2]["exist_ok"])
        self.assertTrue(treinamento[2]["pretrained"])

    def test_compare_treina_todas_as_versoes_na_ordem(self):
        resultados = self.executar(self.programa(comparar="5,8,11,12,26"))
        self.assertEqual([r.versao for r in resultados], [5, 8, 11, 12, 26])
        self.assertEqual([r.arquivo_inicial for r in resultados], [
            "yolov5nu.pt", "yolov8n.pt", "yolo11n.pt", "yolo12n.pt", "yolo26n.pt"
        ])
        treinos = [c[2] for c in self.chamadas if c[0] == "train"]
        self.assertEqual([t["name"] for t in treinos],
                         ["yolo5n", "yolo8n", "yolo11n", "yolo12n", "yolo26n"])
        self.assertTrue(all(t["data"] == str(self.yaml) for t in treinos))
        self.assertEqual(len([c for c in self.chamadas if c[0] == "val"]), 5)

    def test_evaluate_opcional(self):
        resultados = self.executar(self.programa(avaliar=None))
        self.assertEqual(len(resultados), 1)
        self.assertIsNone(resultados[0].map50)
        self.assertIsNone(resultados[0].conjunto_avaliacao)
        self.assertFalse(any(c[0] == "val" for c in self.chamadas))

    def test_avaliacao_em_test(self):
        resultado = self.executar(self.programa(avaliar="test"))[0]
        self.assertEqual(resultado.conjunto_avaliacao, "test")
        validacao = next(item for item in self.chamadas if item[0] == "val")
        self.assertEqual(validacao[2]["split"], "test")

    def test_converte_parametros_de_treino(self):
        treino = {"epochs": 2, "batch": 4, "imgsz": 416, "lr": 0.001,
                  "optimizer": "AdamW", "device": "cpu", "seed": 42, "patience": 3}
        self.executar(self.programa(treino=treino))
        kwargs = next(item[2] for item in self.chamadas if item[0] == "train")
        self.assertEqual(kwargs["optimizer"], "AdamW")
        self.assertEqual(kwargs["lr0"], 0.001)
        self.assertEqual(kwargs["device"], "cpu")
        self.assertEqual(kwargs["seed"], 42)
        self.assertEqual(kwargs["patience"], 3)
        val_kwargs = next(item[2] for item in self.chamadas if item[0] == "val")
        self.assertEqual(val_kwargs["device"], "cpu")
        self.assertEqual(val_kwargs["imgsz"], 416)

    def test_treinamento_sem_pesos_pre_treinados(self):
        resultado = self.executar(self.programa(pretrained=False))[0]
        self.assertEqual(resultado.arquivo_inicial, "yolo11n.yaml")
        kwargs = next(item[2] for item in self.chamadas if item[0] == "train")
        self.assertFalse(kwargs["pretrained"])

    def test_sem_checkpoint_avalia_modelo_em_memoria(self):
        resultado = self.executar(self.programa(), criar_pesos=False)[0]
        self.assertIsNone(resultado.pesos_melhores)
        self.assertEqual(resultado.map50, 0.62)
        carregamentos = [c for c in self.chamadas if c[0] == "carregar"]
        self.assertEqual(len(carregamentos), 1)

    def test_erro_se_avaliacao_nao_retornar_metricas(self):
        with self.assertRaisesRegex(ErroTreinamento, "sem metricas"):
            self.executar(self.programa(), sem_metricas=True)

    def test_erro_de_treino_identifica_modelo(self):
        with self.assertRaisesRegex(ErroTreinamento, "yolo11n.*falha simulada"):
            self.executar(self.programa(), falhar_treino=True)

    def test_yaml_preparado_precisa_existir(self):
        self.yaml.unlink()
        with self.assertRaisesRegex(ErroTreinamento, "YAML preparado nao encontrado"):
            self.executar(self.programa())

    def test_entrada_de_dataset_precisa_ser_preparada(self):
        with self.assertRaisesRegex(ErroTreinamento, "DatasetPreparado"):
            executar_treinamentos(self.programa(), "arquivo.yaml", self.projeto,
                                  self.fabrica())

    def test_compare_sem_evaluate_rejeitado_pela_semantica(self):
        with self.assertRaisesRegex(ErroSemantico, "COMPARE exige EVALUATE"):
            self.executar(self.programa(comparar="8,11", avaliar=None))

    def test_serializacao_para_futuros_reports(self):
        resultado = self.executar(self.programa())[0]
        dados = resultado.para_dict()
        self.assertEqual(dados["modelo"], "yolo11n")
        self.assertEqual(dados["map50_95"], 0.41)
        self.assertEqual(dados["arquivo_dataset"], str(self.yaml))
        self.assertIsInstance(dados["pesos_melhores"], str)

if __name__ == "__main__":
    unittest.main()