import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, BaggingClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import MultinomialNB
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
import joblib
from src.text_preprocessing import TextPreprocessor, FeatureExtractor
from config import *

class ClassicalClassifier:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.feature_extractor = FeatureExtractor()
        self.models = {}
        self.label_encoders = {}
        self.scalers = {}
        self.is_trained = False  # Добавляем флаг обучения
        
    def load_data(self, task_type='binary'):
        """Загрузка данных для конкретной задачи"""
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
        
    def models_exist(self):
        """Проверка существования сохраненных моделей"""
        task_types = ['binary', 'multiclass']
        for task_type in task_types:
            task_dir = CLASSICAL_MODELS_DIR / task_type
            if task_dir.exists() and any(task_dir.glob("*.pkl")):
                return True
        return False
    
    def train_logistic_regression(self, X, y, task_type):
        """Обучение логистической регрессии с немедленным сохранением"""
        model = LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=2000,
            class_weight='balanced',
            n_jobs=-1
        )
        model.fit(X, y)
        
        # Сохраняем сразу после обучения
        self._save_single_classical_model(task_type, 'logistic_regression', model)
        
        return model

    def train_random_forest(self, X, y, task_type):
        """Обучение случайного леса с немедленным сохранением"""
        model = RandomForestClassifier(
            random_state=RANDOM_STATE,
            n_estimators=100,
            class_weight='balanced',
            n_jobs=-1
        )
        model.fit(X, y)
        
        # Сохраняем сразу после обучения
        self._save_single_classical_model(task_type, 'random_forest', model)
        
        return model

    def train_xgboost(self, X, y, task_type):
        """Обучение XGBoost с немедленным сохранением"""
        model = XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric='logloss',
            n_jobs=-1
        )
        model.fit(X, y)
        
        # Сохраняем сразу после обучения
        self._save_single_classical_model(task_type, 'xgboost', model)
        
        return model

    def train_naive_bayes(self, X, y, task_type):
        """Обучение наивного байеса с немедленным сохранением"""
        model = MultinomialNB()
        model.fit(X, y)
        
        # Сохраняем сразу после обучения
        self._save_single_classical_model(task_type, 'naive_bayes', model)
        
        return model

    def train_ensemble(self, X, y, task_type):
        """Создание ансамбля моделей с немедленным сохранением"""
        estimators = [
            ('lr', LogisticRegression(random_state=RANDOM_STATE, n_jobs=-1, max_iter=1000)),
            ('rf', RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)),
            ('xgb', XGBClassifier(random_state=RANDOM_STATE, n_jobs=-1))
        ]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )
        ensemble.fit(X, y)
        
        # Сохраняем сразу после обучения
        self._save_single_classical_model(task_type, 'ensemble', ensemble)
        
        return ensemble

    def _save_single_classical_model(self, task_type, model_name, model):
        """Сохранение одной классической модели сразу после обучения"""
        try:
            task_dir = CLASSICAL_MODELS_DIR / task_type
            task_dir.mkdir(parents=True, exist_ok=True)
            
            model_path = task_dir / f"{model_name}.pkl"
            joblib.dump(model, model_path)
            
            # Сохраняем label_encoders и feature_extractor при первом сохранении
            if task_type in self.label_encoders:
                encoder_path = task_dir / "label_encoder.pkl"
                joblib.dump(self.label_encoders[task_type], encoder_path)
            
            # Сохраняем feature_extractor при первом сохранении любой модели
            feature_extractor_path = CLASSICAL_MODELS_DIR / "feature_extractor.pkl"
            if not feature_extractor_path.exists():
                joblib.dump(self.feature_extractor, feature_extractor_path)
            
            print(f"   💾 Модель {model_name} сохранена для {task_type}")
            
        except Exception as e:
            print(f"❌ Ошибка сохранения модели {model_name}: {e}")
            raise

    def load_models(self):
        """Загрузка всех моделей"""
        print("📂 Загружаем классические модели...")
        
        task_types = ['binary', 'multiclass']
        loaded_any = False
        
        for task_type in task_types:
            task_dir = CLASSICAL_MODELS_DIR / task_type
            if not task_dir.exists():
                print(f"   ⚠️ Нет моделей для {task_type}")
                continue
            
            self.models[task_type] = {}
            
            # Загружаем модели
            model_files = list(task_dir.glob("*.pkl"))
            for model_file in model_files:
                if model_file.name in ['label_encoder.pkl', 'scaler.pkl']:
                    continue
                    
                try:
                    model_name = model_file.stem
                    model = joblib.load(model_file)
                    self.models[task_type][model_name] = model
                    print(f"   ✅ Загружена {model_name} для {task_type}")
                    loaded_any = True
                except Exception as e:
                    print(f"   ❌ Ошибка загрузки {model_file}: {e}")
            
            # Загружаем label_encoder
            encoder_path = task_dir / "label_encoder.pkl"
            if encoder_path.exists():
                self.label_encoders[task_type] = joblib.load(encoder_path)
        
        # Загружаем feature_extractor
        feature_extractor_path = CLASSICAL_MODELS_DIR / "feature_extractor.pkl"
        if feature_extractor_path.exists():
            self.feature_extractor = joblib.load(feature_extractor_path)
        
        if loaded_any:
            self.is_trained = True
            print("✅ Классические модели загружены")
        else:
            print("❌ Не удалось загрузить модели")
        
        return loaded_any

    def train_all_models(self):
        """Обучение всех моделей для всех типов задач с пошаговым сохранением"""
        if self.models_exist():
            print("📂 Найдены сохраненные модели, загружаем...")
            if self.load_models():
                return
        
        print("🎯 Обучаем классические модели с нуля...")
        task_types = ['binary', 'multiclass']
        trained_count = 0
        
        for task_type in task_types:
            print(f"Обучение моделей для {task_type} классификации...")
            
            try:
                # Загрузка и предобработка данных
                texts, labels = self.load_data(task_type)
                if not texts:
                    print(f"❌ Нет данных для {task_type}")
                    continue
                
                print(f"Загружено {len(texts)} текстов для {task_type}")
                
                # Кодируем метки
                y_encoded = self.encode_labels(labels, task_type)
                print(f"Метки закодированы. Классы: {self.label_encoders[task_type].classes_}")
                
                # Предобработка текстов
                processed_texts = self.preprocessor.preprocess_pipeline(texts)
                print("Тексты предобработаны")
                
                # Извлечение признаков
                tfidf_features = self.feature_extractor.extract_tfidf_features(processed_texts)
                meta_features = self.feature_extractor.extract_meta_features(processed_texts)
                print("Признаки извлечены")
                
                # Объединение признаков
                if hasattr(tfidf_features, 'toarray'):
                    X_tfidf = tfidf_features.toarray()
                else:
                    X_tfidf = tfidf_features
                    
                X = np.hstack([X_tfidf, meta_features])
                print(f"Размерность признаков: {X.shape}")
                
                # Обучение моделей с немедленным сохранением
                models = {}
                
                print("Обучаем Logistic Regression...")
                models['logistic_regression'] = self.train_logistic_regression(X, y_encoded, task_type)
                trained_count += 1
                
                print("Обучаем Random Forest...")
                models['random_forest'] = self.train_random_forest(X, y_encoded, task_type)
                trained_count += 1
                
                print("Обучаем XGBoost...")
                models['xgboost'] = self.train_xgboost(X, y_encoded, task_type)
                trained_count += 1
                
                print("Обучаем Naive Bayes...")
                models['naive_bayes'] = self.train_naive_bayes(X, y_encoded, task_type)
                trained_count += 1
                
                print("Обучаем Ensemble...")
                models['ensemble'] = self.train_ensemble(X, y_encoded, task_type)
                trained_count += 1
                
                self.models[task_type] = models
                print(f"✅ Завершено обучение {len(models)} моделей для {task_type} классификации")
                
            except Exception as e:
                print(f"❌ Ошибка при обучении моделей для {task_type}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        self.is_trained = trained_count > 0
        if trained_count > 0:
            print(f"✅ Обучено и сохранено {trained_count} классических моделей")
        else:
            print("❌ Не удалось обучить ни одной классической модели")