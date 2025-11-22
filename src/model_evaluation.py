import numpy as np
import pandas as pd
import json
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import cross_val_score, StratifiedKFold
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import lime
import lime.lime_text
import torch
import optuna
from config import *

class ModelEvaluator:
    def __init__(self, classical_classifier=None, neural_classifier=None):
        self.results = {}
        self.classical_classifier = classical_classifier
        self.neural_classifier = neural_classifier
        
    def load_test_data(self, task_type='binary'):
        """Загрузка тестовых данных"""
        if task_type == 'binary':
            path = PROCESSED_DATA_DIR / "binary_classification_test.jsonl"
            target_field = 'sentiment'
        elif task_type == 'multiclass':
            path = PROCESSED_DATA_DIR / "multiclass_classification_test.jsonl"
            target_field = 'category'
        else:  # multilabel
            path = PROCESSED_DATA_DIR / "multilabel_classification_test.jsonl"
            target_field = 'categories'
            
        texts = []
        true_labels = []
        metadata = []
        
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                article = json.loads(line)
                texts.append(article.get('text', '') + ' ' + article.get('title', ''))
                true_labels.append(article[target_field])
                metadata.append({
                    'title': article.get('title', ''),
                    'category': article.get('category', ''),
                    'date': article.get('date', '')
                })
                
        return texts, true_labels, metadata
    
    def calculate_metrics(self, y_true, y_pred, y_proba=None, task_type='binary'):
        """Расчет метрик качества"""
        if task_type == 'multilabel':
            # Для многометочной классификации
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, average='micro', zero_division=0)
            recall = recall_score(y_true, y_pred, average='micro', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
            
            # ROC-AUC для многометочной
            if y_proba is not None:
                try:
                    roc_auc = roc_auc_score(y_true, y_proba, average='micro')
                except:
                    roc_auc = 0.0
            else:
                roc_auc = 0.0
                
        else:
            # Для бинарной и многоклассовой
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred, average='weighted', zero_division=0)
            recall = recall_score(y_true, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            
            # ROC-AUC
            if y_proba is not None and task_type == 'binary':
                try:
                    roc_auc = roc_auc_score(y_true, y_proba)
                except:
                    roc_auc = 0.0
            elif y_proba is not None and task_type == 'multiclass':
                try:
                    roc_auc = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
                except:
                    roc_auc = 0.0
            else:
                roc_auc = 0.0
        
        metrics = {
            'accuracy': round(accuracy, 4),
            'precision': round(precision, 4),
            'recall': round(recall, 4),
            'f1_score': round(f1, 4),
            'roc_auc': round(roc_auc, 4)
        }
        
        return metrics
    
    def create_confusion_matrix_plot(self, y_true, y_pred, class_names):
        """Создание матрицы ошибок"""
        cm = confusion_matrix(y_true, y_pred)
        fig = px.imshow(
            cm,
            labels=dict(x="Предсказанный", y="Истинный", color="Количество"),
            x=class_names,
            y=class_names,
            color_continuous_scale='Blues'
        )
        fig.update_layout(title="Матрица ошибок")
        return fig
    
    def create_roc_curve_plot(self, y_true, y_proba, class_names):
        """Создание ROC-кривой"""
        if len(class_names) == 2:  # Бинарная классификация
            fpr, tpr, _ = roc_curve(y_true, y_proba[:, 1])
            roc_auc = roc_auc_score(y_true, y_proba[:, 1])
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                name=f'ROC curve (AUC = {roc_auc:.3f})',
                line=dict(width=2)
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                name='Random classifier',
                line=dict(dash='dash', color='gray')
            ))
            fig.update_layout(
                title='ROC Curve',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate'
            )
        else:
            # Многоклассовая ROC-кривая
            fig = go.Figure()
            for i, class_name in enumerate(class_names):
                fpr, tpr, _ = roc_curve(y_true == i, y_proba[:, i])
                roc_auc = roc_auc_score(y_true == i, y_proba[:, i])
                
                fig.add_trace(go.Scatter(
                    x=fpr, y=tpr,
                    name=f'{class_name} (AUC = {roc_auc:.3f})',
                    line=dict(width=2)
                ))
            
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                name='Random classifier',
                line=dict(dash='dash', color='gray')
            ))
            fig.update_layout(
                title='ROC Curves (One-vs-Rest)',
                xaxis_title='False Positive Rate',
                yaxis_title='True Positive Rate'
            )
        
        return fig
    
    def evaluate_classical_models(self, task_type='binary'):
        """Оценка классических моделей с использованием уже загруженных моделей"""
        from src.text_preprocessing import TextPreprocessor
        
        print(f"Оценка классических моделей для {task_type} классификации...")
        
        # Используем переданный классификатор
        if self.classical_classifier is None:
            print("❌ Классический классификатор не передан")
            return {}
        
        # Проверяем, обучены ли модели
        if not self.classical_classifier.is_trained:
            print("❌ Классические модели не обучены")
            return {}
        
        # Загрузка данных
        texts, true_labels, metadata = self.load_test_data(task_type)
        preprocessor = TextPreprocessor()
        
        # Предобработка
        processed_texts = preprocessor.preprocess_pipeline(texts)
        
        # Извлечение признаков (используем feature_extractor из классификатора)
        tfidf_features = self.classical_classifier.feature_extractor.extract_tfidf_features(processed_texts)
        meta_features = self.classical_classifier.feature_extractor.extract_meta_features(processed_texts)
        X_test = np.hstack([tfidf_features.toarray(), meta_features])
        
        results = {}
        
        # Проверяем, есть ли модели для этого типа задачи
        if task_type not in self.classical_classifier.models:
            print(f"❌ Нет обученных моделей для {task_type} классификации")
            return results
        
        for model_name, model in self.classical_classifier.models[task_type].items():
            try:
                # Декодируем true_labels для сравнения
                if task_type in self.classical_classifier.label_encoders:
                    label_encoder = self.classical_classifier.label_encoders[task_type]
                    y_true_encoded = label_encoder.transform(true_labels)
                else:
                    y_true_encoded = true_labels
                
                # Предсказания
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X_test)
                    y_pred = model.predict(X_test)
                else:
                    y_pred = model.predict(X_test)
                    y_proba = None
                
                # Декодируем предсказания если нужно
                if task_type in self.classical_classifier.label_encoders:
                    y_pred_decoded = label_encoder.inverse_transform(y_pred)
                else:
                    y_pred_decoded = y_pred
                
                # Расчет метрик
                metrics = self.calculate_metrics(true_labels, y_pred_decoded, y_proba, task_type)
                
                # Получение имен классов
                if hasattr(model, 'classes_'):
                    class_names = model.classes_.tolist()
                elif task_type in self.classical_classifier.label_encoders:
                    class_names = label_encoder.classes_.tolist()
                else:
                    class_names = list(set(true_labels))
                
                results[model_name] = {
                    'metrics': metrics,
                    'predictions': y_pred_decoded.tolist() if hasattr(y_pred_decoded, 'tolist') else y_pred_decoded,
                    'probabilities': y_proba.tolist() if y_proba is not None and hasattr(y_proba, 'tolist') else None,
                    'class_names': class_names
                }
                
                print(f"{model_name}: F1 = {metrics['f1_score']}, Accuracy = {metrics['accuracy']}")
                
            except Exception as e:
                print(f"Ошибка при оценке {model_name}: {e}")
                continue
        
        self.results[task_type] = {'classical': results}
        return results
    
    def evaluate_neural_models(self, task_type='binary'):
        """Оценка нейросетевых моделей с использованием уже загруженных моделей"""
        print(f"Оценка нейросетевых моделей для {task_type} классификации...")
        
        # Используем переданный классификатор
        if self.neural_classifier is None:
            print("❌ Нейросетевой классификатор не передан")
            return {}
        
        # Проверяем, обучены ли модели
        if not self.neural_classifier.is_trained:
            print("❌ Нейросетевые модели не обучены")
            return {}
        
        # Загрузка данных
        texts, true_labels, metadata = self.load_test_data(task_type)
        
        results = {}
        
        # Проверяем, есть ли модели для этого типа задачи
        if task_type not in self.neural_classifier.models:
            print(f"❌ Нет обученных нейросетевых моделей для {task_type} классификации")
            return results
        
        for model_name, model_info in self.neural_classifier.models[task_type].items():
            try:
                model = model_info['model']
                tokenizer = model_info['tokenizer']
                
                # Подготовка данных для нейросети
                from src.neural_classifiers import TextDataset
                dataset = TextDataset(texts, [0] * len(texts), tokenizer)  # Labels не важны для predict
                
                # Предсказания
                model.eval()
                predictions = []
                probabilities = []
                
                with torch.no_grad():
                    for i in range(len(texts)):
                        input_text = texts[i]
                        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
                        outputs = model(inputs['input_ids'].to(self.neural_classifier.device), 
                                      inputs['attention_mask'].to(self.neural_classifier.device))
                        probs = torch.softmax(outputs, dim=1)
                        pred = torch.argmax(probs, dim=1).item()
                        
                        predictions.append(pred)
                        probabilities.append(probs.cpu().numpy()[0])
                
                # Декодирование предсказаний
                if task_type in self.neural_classifier.label_encoders:
                    label_encoder = self.neural_classifier.label_encoders[task_type]
                    y_pred = label_encoder.inverse_transform(predictions)
                    y_proba = np.array(probabilities)
                    class_names = label_encoder.classes_.tolist()
                else:
                    y_pred = predictions
                    y_proba = np.array(probabilities)
                    class_names = list(set(true_labels))
                
                # Расчет метрик
                metrics = self.calculate_metrics(true_labels, y_pred, y_proba, task_type)
                
                results[model_name] = {
                    'metrics': metrics,
                    'predictions': y_pred.tolist(),
                    'probabilities': y_proba.tolist(),
                    'class_names': class_names
                }
                
                print(f"{model_name}: F1 = {metrics['f1_score']}, Accuracy = {metrics['accuracy']}")
                
            except Exception as e:
                print(f"Ошибка при оценке {model_name}: {e}")
                continue
        
        if task_type in self.results:
            self.results[task_type]['neural'] = results
        else:
            self.results[task_type] = {'neural': results}
        
        return results
    
    def generate_comprehensive_report(self, task_type='binary'):
        """Генерация комплексного отчета"""
        if task_type not in self.results:
            # Если результаты еще не вычислены, вычисляем их
            self.evaluate_classical_models(task_type)
            self.evaluate_neural_models(task_type)
        
        report = {
            'task_type': task_type,
            'evaluation_date': pd.Timestamp.now().isoformat(),
            'models_comparison': {}
        }
        
        # Сравнение всех моделей
        all_models = {}
        if task_type in self.results:
            if 'classical' in self.results[task_type]:
                all_models.update(self.results[task_type]['classical'])
            if 'neural' in self.results[task_type]:
                all_models.update(self.results[task_type]['neural'])
        
        # Создание таблицы сравнения
        comparison_data = []
        for model_name, model_results in all_models.items():
            metrics = model_results['metrics']
            comparison_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC-AUC': metrics['roc_auc']
            })
        
        report['models_comparison'] = pd.DataFrame(comparison_data)
        
        # Определение лучшей модели
        if comparison_data:
            best_model = max(comparison_data, key=lambda x: x['F1-Score'])
            report['best_model'] = best_model
        
        return report
    
    def save_evaluation_results(self, task_type='binary'):
        """Сохранение результатов оценки"""
        if task_type not in self.results:
            self.generate_comprehensive_report(task_type)
        
        # Сохранение результатов в JSON
        results_path = PROCESSED_DATA_DIR / f"evaluation_results_{task_type}.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(self.results[task_type], f, indent=2, ensure_ascii=False)
        
        # Сохранение отчета
        report = self.generate_comprehensive_report(task_type)
        report_path = PROCESSED_DATA_DIR / f"evaluation_report_{task_type}.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"Результаты оценки сохранены в {results_path}")
        print(f"Отчет сохранен в {report_path}")
        
        return results_path, report_path