import os
from pathlib import Path
import pickle

# Пути
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
CLASSICAL_MODELS_DIR = MODELS_DIR / "classical"
NEURAL_MODELS_DIR = MODELS_DIR / "neural"

# Создание директорий
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, 
                  CLASSICAL_MODELS_DIR, NEURAL_MODELS_DIR]:
    directory.mkdir(exist_ok=True)

# Настройки классификации
BINARY_CLASSES = ["negative", "positive"]
MULTICLASS_CLASSES = ["политика", "экономика", "спорт", "культура", "общество"]
MULTILABEL_CLASSES = ["политика", "экономика", "спорт", "культура", "криминал", "технологии"]

# Настройки моделей
RANDOM_STATE = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Пути к данным
BINARY_DATA_PATH = PROCESSED_DATA_DIR / "binary_classification.jsonl"
MULTICLASS_DATA_PATH = PROCESSED_DATA_DIR / "multiclass_classification.jsonl"
MULTILABEL_DATA_PATH = PROCESSED_DATA_DIR / "multilabel_classification.jsonl"

def save_model(model, filepath):
    """Сохранение модели в файл"""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def load_model(filepath):
    """Загрузка модели из файла"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)