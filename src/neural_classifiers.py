import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
import numpy as np
import json
import os
from transformers import AutoModel, AutoTokenizer, AutoConfig
import joblib
from src.text_preprocessing import TextPreprocessor
from config import *

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

class TransformerClassifier(nn.Module):
    def __init__(self, model_name, num_classes, dropout_rate=0.3):
        super(TransformerClassifier, self).__init__()
        # Используем AutoConfig для получения конфигурации
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_config(self.config)
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Linear(self.config.hidden_size, num_classes)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]  # Используем [CLS] token
        output = self.dropout(pooled_output)
        return self.classifier(output)

class NeuralClassifier:
    def __init__(self):
        self.models = {
            'binary': {},
            'multiclass': {},
            'multilabel': {}
        }
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.label_encoders = {}
        self._is_trained = False
        
    @property
    def is_trained(self):
        """Проверяем, есть ли хотя бы одна загруженная модель"""
        if self._is_trained:
            return True
            
        for task_models in self.models.values():
            if task_models:
                self._is_trained = True
                return True
        return False
    
    def load_data(self, task_type='binary'):
        """Загрузка данных для нейросетевых моделей"""
        if task_type == 'binary':
            path = PROCESSED_DATA_DIR / "binary_classification_train.jsonl"
            target_field = 'sentiment'
        elif task_type == 'multiclass':
            path = PROCESSED_DATA_DIR / "multiclass_classification_train.jsonl"
            target_field = 'category'
        else:  # multilabel
            path = PROCESSED_DATA_DIR / "multilabel_classification_train.jsonl"
            target_field = 'categories'
            
        texts = []
        labels = []
        
        try:
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    article = json.loads(line)
                    texts.append(article.get('text', '') + ' ' + article.get('title', ''))
                    labels.append(article[target_field])
        except FileNotFoundError:
            print(f"❌ Файл {path} не найден")
            return [], []
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return [], []
                
        return texts, labels
    
    def encode_labels(self, labels, task_type):
        """Кодирование текстовых меток в числовые"""
        if task_type not in self.label_encoders:
            self.label_encoders[task_type] = LabelEncoder()
        
        encoded_labels = self.label_encoders[task_type].fit_transform(labels)
        return encoded_labels
    
    def save_models(self):
        """Сохранение всех нейросетевых моделей"""
        print("💾 Сохраняем нейросетевые модели...")
        
        for task_type, models_dict in self.models.items():
            task_dir = NEURAL_MODELS_DIR / task_type
            task_dir.mkdir(parents=True, exist_ok=True)
            
            for model_name, model_info in models_dict.items():
                safe_model_name = model_name.replace('/', '_')
                model_dir = task_dir / safe_model_name
                model_dir.mkdir(parents=True, exist_ok=True)
                
                # Сохраняем модель
                model_path = model_dir / "model.pt"
                torch.save(model_info['model'].state_dict(), model_path)
                
                # Сохраняем конфигурацию
                config = {
                    'num_classes': model_info['num_classes'],
                    'model_name': model_name
                }
                config_path = model_dir / "config.pkl"
                joblib.dump(config, config_path)
                
                print(f"   ✅ Сохранена {model_name} для {task_type}")
            
            # Сохраняем label_encoder
            if task_type in self.label_encoders:
                encoder_path = task_dir / "label_encoder.pkl"
                joblib.dump(self.label_encoders[task_type], encoder_path)
        
        print("✅ Все нейросетевые модели сохранены")
    
    def _create_model_with_weights(self, model_name, num_classes, model_path):
        """Создание модели с загрузкой весов правильным способом"""
        try:
            # Создаем модель на CPU с пустыми весами
            model = TransformerClassifier(model_name, num_classes)
            
            # Загружаем веса
            state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
            
            # Загружаем state_dict
            model.load_state_dict(state_dict)
            
            # Перемещаем на нужное устройство
            model = model.to(self.device)
            model.eval()
            
            return model
            
        except Exception as e:
            print(f"❌ Ошибка создания модели: {e}")
            raise
    
    def _create_model_from_scratch(self, model_name, num_classes):
        """Создание новой модели с предобученными весами"""
        try:
            # Создаем модель с предобученными весами
            model = TransformerClassifier(model_name, num_classes)
            
            # Загружаем предобученные веса для трансформера
            pretrained_model = AutoModel.from_pretrained(model_name)
            model.transformer.load_state_dict(pretrained_model.state_dict())
            
            model.to(self.device)
            return model
            
        except Exception as e:
            print(f"❌ Ошибка создания модели с нуля: {e}")
            raise
    
    def load_models(self, required_models=None):
        """Загрузка только успешно обученных моделей"""
        print("📂 Загружаем нейросетевые модели...")
        
        task_types = ['binary', 'multiclass']
        loaded_any = False
        failed_models = []
        
        for task_type in task_types:
            task_dir = NEURAL_MODELS_DIR / task_type
            if not task_dir.exists():
                print(f"   ⚠️ Нет моделей для {task_type}")
                continue
            
            self.models[task_type] = {}
            
            # Загружаем модели из поддиректорий
            model_dirs = [d for d in task_dir.iterdir() if d.is_dir()]
            for model_dir in model_dirs:
                model_name = model_dir.name.replace('_', '/')
                
                # Пропускаем большие модели, которые могут не загрузиться
                if 'large' in model_name.lower():
                    print(f"   ⚠️ Пропускаем большую модель: {model_name}")
                    continue
                    
                try:
                    # Проверяем, что модель действительно существует и полная
                    config_path = model_dir / "config.pkl"
                    model_path = model_dir / "model.pt"
                    
                    if not config_path.exists():
                        print(f"   ⚠️ Конфиг не найден: {model_name}")
                        continue
                        
                    if not model_path.exists():
                        print(f"   ⚠️ Файл модели не найден: {model_name}")
                        continue
                    
                    # Проверяем размер файла модели (должен быть достаточно большим)
                    model_size = model_path.stat().st_size
                    if model_size < 1000000:  # Меньше 1MB - подозрительно
                        print(f"   ⚠️ Подозрительно маленькая модель: {model_name} ({model_size} bytes)")
                        continue
                    
                    print(f"   🔄 Загружаем {model_name} для {task_type}...")
                    
                    # Создаем модель с весами
                    config = joblib.load(config_path)
                    model = self._create_model_with_weights(
                        config['model_name'], 
                        config['num_classes'], 
                        model_path
                    )
                    
                    # Загружаем токенизатор
                    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
                    
                    self.models[task_type][model_name] = {
                        'model': model,
                        'tokenizer': tokenizer,
                        'num_classes': config['num_classes']
                    }
                    
                    print(f"   ✅ Загружена {model_name} для {task_type}")
                    loaded_any = True
                    
                except Exception as e:
                    print(f"   ❌ Ошибка загрузки {model_name}: {e}")
                    failed_models.append(model_name)
                    # Продолжаем загрузку других моделей!
            
            # Загружаем label_encoder
            encoder_path = task_dir / "label_encoder.pkl"
            if encoder_path.exists():
                try:
                    self.label_encoders[task_type] = joblib.load(encoder_path)
                    print(f"   ✅ Загружен label_encoder для {task_type}")
                except Exception as e:
                    print(f"   ❌ Ошибка загрузки label_encoder для {task_type}: {e}")
        
        if loaded_any:
            self._is_trained = True
            print("✅ Нейросетевые модели загружены")
            if failed_models:
                print(f"⚠️ Не удалось загрузить: {failed_models}")
        else:
            print("❌ Не удалось загрузить нейросетевые модели")
            self._is_trained = False
        
        return loaded_any
    
    def _create_model_alternative(self, model_name, num_classes, model_path):
        """Альтернативный способ создания модели"""
        try:
            # Создаем конфигурацию
            config = AutoConfig.from_pretrained(model_name)
            
            # Создаем модель с конфигурацией
            class SimpleTransformerClassifier(nn.Module):
                def __init__(self, config, num_classes):
                    super(SimpleTransformerClassifier, self).__init__()
                    self.transformer = AutoModel.from_config(config)
                    self.classifier = nn.Linear(config.hidden_size, num_classes)
                
                def forward(self, input_ids, attention_mask):
                    outputs = self.transformer(input_ids=input_ids, attention_mask=attention_mask)
                    return self.classifier(outputs.last_hidden_state[:, 0, :])
            
            model = SimpleTransformerClassifier(config, num_classes)
            
            # Загружаем веса
            state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
            model.load_state_dict(state_dict)
            
            model.to(self.device)
            model.eval()
            return model
            
        except Exception as e:
            print(f"❌ Ошибка в альтернативном способе: {e}")
            raise
    
    def models_exist(self):
        """Проверка существования сохраненных моделей"""
        task_types = ['binary', 'multiclass', 'multilabel']
        for task_type in task_types:
            task_dir = NEURAL_MODELS_DIR / task_type
            if task_dir.exists():
                model_dirs = [d for d in task_dir.iterdir() if d.is_dir()]
                for model_dir in model_dirs:
                    model_path = model_dir / "model.pt"
                    config_path = model_dir / "config.pkl"
                    if model_path.exists() and config_path.exists():
                        return True
        return False
    
    def train_transformer_model(self, task_type, model_name="cointegrated/rubert-tiny2"):
        """Обучение трансформерной модели с обработкой ошибок памяти"""
        print(f"Обучение {model_name} для {task_type} классификации...")
        
        try:
            # Загрузка данных
            texts, labels = self.load_data(task_type)
            if not texts:
                print(f"❌ Нет данных для {task_type}")
                return None
            
            # Кодирование меток
            y_encoded = self.encode_labels(labels, task_type)
            num_classes = len(self.label_encoders[task_type].classes_)
            
            print(f"Загружено {len(texts)} текстов, {num_classes} классов")
            
            # Динамический batch_size в зависимости от размера модели
            if 'large' in model_name.lower():
                batch_size = 2  # Очень маленький batch для больших моделей
                epochs = 1      # Меньше эпох
            else:
                batch_size = 8
                epochs = 2
            
            try:
                # Создаем модель с предобученными весами
                model = self._create_model_from_scratch(model_name, num_classes)
                tokenizer = AutoTokenizer.from_pretrained(model_name)
            except Exception as e:
                print(f"❌ Ошибка создания модели {model_name}: {e}")
                return None
            
            # Создание датасета
            dataset = TextDataset(texts, y_encoded, tokenizer)
            dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
            
            # Обучение
            optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
            criterion = nn.CrossEntropyLoss()
            
            model.train()
            for epoch in range(epochs):
                total_loss = 0
                batch_count = 0
                
                for batch_idx, batch in enumerate(dataloader):
                    try:
                        input_ids = batch['input_ids'].to(self.device)
                        attention_mask = batch['attention_mask'].to(self.device)
                        batch_labels = batch['labels'].to(self.device)
                        
                        optimizer.zero_grad()
                        outputs = model(input_ids, attention_mask)
                        loss = criterion(outputs, batch_labels)
                        loss.backward()
                        optimizer.step()
                        
                        total_loss += loss.item()
                        batch_count += 1
                        
                        if batch_idx % 5 == 0:  # Чаще выводим прогресс
                            print(f"Эпоха {epoch+1}, Батч {batch_idx}, Loss: {loss.item():.4f}")
                        
                        # Очистка памяти после каждого батча для больших моделей
                        if 'large' in model_name.lower():
                            torch.cuda.empty_cache()
                            
                    except RuntimeError as e:
                        if "out of memory" in str(e).lower():
                            print(f"❌ Out of memory на батче {batch_idx}, пропускаем батч...")
                            torch.cuda.empty_cache()
                            continue
                        else:
                            print(f"❌ Ошибка на батче {batch_idx}: {e}")
                            raise e
                
                if batch_count > 0:
                    avg_loss = total_loss / batch_count
                    print(f"Эпоха {epoch+1} завершена, Средний Loss: {avg_loss:.4f}")
                else:
                    print(f"❌ Эпоха {epoch+1}: не удалось обработать ни одного батча")
                    return None
            
            model.eval()
            
            # Сохранение модели СРАЗУ после обучения
            print(f"💾 Сохраняем {model_name} для {task_type}...")
            try:
                self._save_single_model(task_type, model_name, model, tokenizer, num_classes)
            except Exception as e:
                print(f"❌ Ошибка сохранения модели {model_name}: {e}")
                return None
            
            # Сохранение в память
            model_info = {
                'model': model,
                'tokenizer': tokenizer,
                'num_classes': num_classes
            }
            
            if task_type not in self.models:
                self.models[task_type] = {}
            self.models[task_type][model_name] = model_info
            
            print(f"✅ Успешно обучена и сохранена {model_name} для {task_type}")
            return model_info
            
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                print(f"❌ Недостаточно памяти для обучения {model_name}")
                print("💡 Попробуйте:")
                print("   - Увеличьте виртуальную память")
                print("   - Используйте меньшую модель")
                print("   - Уменьшите batch_size")
            else:
                print(f"❌ Ошибка при обучении {model_name} для {task_type}: {str(e)}")
            return None
        except Exception as e:
            print(f"❌ Ошибка при обучении {model_name} для {task_type}: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

    def _save_single_model(self, task_type, model_name, model, tokenizer, num_classes):
        """Сохранение одной модели сразу после обучения"""
        try:
            task_dir = NEURAL_MODELS_DIR / task_type
            task_dir.mkdir(parents=True, exist_ok=True)
            
            safe_model_name = model_name.replace('/', '_')
            model_dir = task_dir / safe_model_name
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Сохраняем модель
            model_path = model_dir / "model.pt"
            torch.save(model.state_dict(), model_path)
            
            # Сохраняем конфигурацию
            config = {
                'num_classes': num_classes,
                'model_name': model_name
            }
            config_path = model_dir / "config.pkl"
            joblib.dump(config, config_path)
            
            # Сохраняем label_encoder для этой задачи
            if task_type in self.label_encoders:
                encoder_path = task_dir / "label_encoder.pkl"
                joblib.dump(self.label_encoders[task_type], encoder_path)
            
            print(f"   💾 Модель {model_name} сохранена в {model_dir}")
            
        except Exception as e:
            print(f"❌ Ошибка сохранения модели {model_name}: {e}")
            raise

    def train_all_models(self):
        """Обучение всех нейросетевых моделей с пошаговым сохранением"""
        if self.models_exist():
            print("📂 Найдены сохраненные нейросетевые модели, загружаем...")
            if self.load_models():
                self._is_trained = True
                return
        
        print("🎯 Обучаем нейросетевые модели с нуля...")
        
        # Начнем с маленьких моделей
        transformer_models = [
            "cointegrated/rubert-tiny2",           # Маленькая - должна работать
            "distilbert-base-multilingual-cased",  # Средняя
            "sberbank-ai/ruRoberta-large",         # Большая - может не работать
        ]
        
        task_types = ['binary', 'multiclass']
        trained_count = 0
        failed_models = []
        
        for task_type in task_types:
            print(f"\n=== Обучение нейросетевых моделей для {task_type} классификации ===")
            
            texts, labels = self.load_data(task_type)
            if not texts:
                print(f"❌ Нет данных для {task_type}, пропускаем...")
                continue
                
            for model_name in transformer_models:
                if model_name in failed_models:
                    print(f"⚠️ Пропускаем проблемную модель: {model_name}")
                    continue
                    
                try:
                    print(f"\n--- Обучение {model_name} для {task_type} ---")
                    result = self.train_transformer_model(task_type, model_name)
                    if result:
                        print(f"✅ Успешно: {model_name} для {task_type}")
                        trained_count += 1
                    else:
                        print(f"❌ Не удалось обучить: {model_name} для {task_type}")
                        failed_models.append(model_name)
                except Exception as e:
                    print(f"❌ Критическая ошибка при обучении {model_name} для {task_type}: {str(e)}")
                    failed_models.append(model_name)
                    import traceback
                    traceback.print_exc()
        
        self._is_trained = trained_count > 0
        if trained_count > 0:
            print(f"✅ Обучено и сохранено {trained_count} нейросетевых моделей")
            if failed_models:
                print(f"⚠️ Не удалось обучить: {failed_models}")
        else:
            print("❌ Не удалось обучить ни одной нейросетевой модели")