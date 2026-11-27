# ==========================================================
# DSL CNN TRAINING
# Experimento completo de deteccao de objetos com YOLO
#
# Demonstra:
# - Configuracao da tarefa
# - Carregamento e validacao do dataset
# - Escolha da arquitetura YOLO
# - Configuracao do treinamento
# - Avaliacao das metricas
# - Comparacao entre cinco versoes
# - Relatorio Excel com graficos
# ==========================================================

# 1. Define o tipo de tarefa
TASK detection;

# 2. Seleciona o dataset COCO8
# O arquivo YAML ja possui train e validation
DATASET path="datasets/coco8"
        format=yolo
        yaml="data.yaml";

# 3. Define o modelo principal
# pretrained=true utiliza pesos pre-treinados
MODEL name=yolo
      version=11
      size=n
      pretrained=true
      backend=ultralytics;

# 4. Configuracao aplicada a todos os modelos
# Uma epoca permite demonstrar o funcionamento
TRAIN epochs=1
      batch=2
      imgsz=320
      optimizer=auto
      device=cpu
      seed=42;

# 5. Avalia os modelos no conjunto de validacao
EVALUATE validation;

# 6. Compara as cinco versoes suportadas pela DSL
# Utiliza o tamanho Nano definido em MODEL
COMPARE versions="5,8,11,12,26";

# 7. Gera Excel colorido com metricas e graficos
# Os graficos tambem serao salvos como PNG
REPORT format=xlsx path="outputs/trainYolo.xlsx";