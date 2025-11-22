import json
import random
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from config import *

class DataLabeler:
    def __init__(self):
        self.raw_data_path = RAW_DATA_DIR / "news_corpus.jsonl"
        
    def check_raw_data_exists(self):
        """Проверка существования сырых данных"""
        print("🔍 Поиск исходных данных...")
        
        if self.raw_data_path.exists():
            print(f"✅ Найден файл: {self.raw_data_path}")
            return True
        
        # Ищем другие возможные файлы
        jsonl_files = list(RAW_DATA_DIR.glob("*.jsonl"))
        if jsonl_files:
            self.raw_data_path = jsonl_files[0]
            print(f"✅ Найден файл: {self.raw_data_path}")
            return True
        
        print("❌ Файлы данных не найдены в data/raw/")
        print("📁 Содержимое data/raw/:")
        if RAW_DATA_DIR.exists():
            for file in RAW_DATA_DIR.iterdir():
                print(f"   - {file.name}")
        else:
            print("   Папка data/raw/ не существует")
        
        return False
    
    def load_raw_data(self):
        """Загрузка сырых данных"""
        if not self.check_raw_data_exists():
            raise FileNotFoundError(f"Не найден файл с данными: {self.raw_data_path}")
            
        articles = []
        try:
            with open(self.raw_data_path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    try:
                        article = json.loads(line.strip())
                        articles.append(article)
                    except json.JSONDecodeError as e:
                        print(f"⚠️ Ошибка в строке {i+1}: {e}")
                        continue
            
            print(f"✅ Загружено {len(articles)} статей из {self.raw_data_path}")
            
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            raise
            
        return articles
    
    def create_sentiment_labels(self, text, title):
        """Создание меток тональности"""
        negative_keywords = ['смерть', 'арест', 'взрыв', 'проблема', 'угроза', 'проигрыш', 'отставка', 'кризис', 'скандал', 'нарушен', 'авария', 'пострадал']
        positive_keywords = ['победа', 'успех', 'награда', 'достижение', 'рекорд', 'премия', 'рост', 'уверен', 'инновац', 'разработк', 'фестиваль', 'соглашен']
        
        text_lower = (text + ' ' + title).lower()
        negative_score = sum(1 for word in negative_keywords if word in text_lower)
        positive_score = sum(1 for word in positive_keywords if word in text_lower)
        
        if positive_score > negative_score:
            return "positive"
        elif negative_score > positive_score:
            return "negative"
        else:
            return random.choice(["positive", "negative"])
    
    def create_topic_labels(self, category):
        """Создание тематических меток"""
        topic_mapping = {
            'политика': ['политика', 'выборы', 'правительство', 'переговоры', 'соглашение', 'министр'],
            'экономика': ['экономика', 'финансы', 'бизнес', 'рынок', 'инвестиции', 'компания', 'экономический'],
            'спорт': ['спорт', 'футбол', 'олимпиада', 'сборная', 'игроки', 'тренер', 'медали'],
            'культура': ['культура', 'искусство', 'кино', 'фестиваль', 'театр', 'выставка'],
            'общество': ['общество', 'происшествие', 'здоровье', 'образование', 'инцидент', 'авария']
        }
        
        if not category:
            return random.choice(list(topic_mapping.keys()))
            
        category_lower = category.lower()
        for topic, keywords in topic_mapping.items():
            if any(keyword in category_lower for keyword in keywords):
                return topic
        
        return random.choice(list(topic_mapping.keys()))
    
    def create_multilabel_labels(self, text, title, category):
        """Создание многометочных категорий"""
        labels = set()
        text_combined = (text + ' ' + title).lower()
        
        # Определяем основные темы
        if any(word in text_combined for word in ['политика', 'выборы', 'правительство', 'переговоры', 'соглашение']):
            labels.add('политика')
        if any(word in text_combined for word in ['экономика', 'финансы', 'бизнес', 'рынок', 'инвестиции', 'компания']):
            labels.add('экономика')
        if any(word in text_combined for word in ['спорт', 'футбол', 'олимпиада', 'сборная', 'игроки', 'тренер']):
            labels.add('спорт')
        if any(word in text_combined for word in ['культура', 'искусство', 'кино', 'фестиваль', 'театр', 'выставка']):
            labels.add('культура')
        if any(word in text_combined for word in ['преступление', 'арест', 'суд', 'нарушен', 'скандал']):
            labels.add('криминал')
        if any(word in text_combined for word in ['технологии', 'инновации', 'digital', 'IT', 'разработка']):
            labels.add('технологии')
            
        # Если нет меток, добавляем случайную
        if not labels:
            labels.add(random.choice(MULTILABEL_CLASSES))
            
        return list(labels)
    
    def create_labeled_datasets(self):
        """Создание размеченных датасетов для всех типов задач"""
        print("🎯 Начинаем разметку данных...")
        
        try:
            articles = self.load_raw_data()
        except FileNotFoundError:
            print("❌ Не удалось загрузить данные. Убедитесь, что файл news_corpus.jsonl находится в data/raw/")
            return
        
        if len(articles) < 100:
            print(f"⚠️ Мало данных: {len(articles)} статей")
        
        binary_data = []
        multiclass_data = []
        multilabel_data = []
        
        print("📝 Создаем метки для бинарной классификации...")
        for article in articles:
            # Бинарная классификация
            binary_item = article.copy()
            binary_item['sentiment'] = self.create_sentiment_labels(
                article.get('text', ''), 
                article.get('title', '')
            )
            binary_data.append(binary_item)
            
            # Многоклассовая классификация
            multiclass_item = article.copy()
            multiclass_item['category'] = self.create_topic_labels(
                article.get('category', '')
            )
            multiclass_data.append(multiclass_item)
            
            # Многометочная классификация
            multilabel_item = article.copy()
            multilabel_item['categories'] = self.create_multilabel_labels(
                article.get('text', ''),
                article.get('title', ''),
                article.get('category', '')
            )
            multilabel_data.append(multilabel_item)
        
        # Сохранение данных
        print("💾 Сохраняем размеченные данные...")
        self.save_dataset(binary_data, BINARY_DATA_PATH)
        self.save_dataset(multiclass_data, MULTICLASS_DATA_PATH)
        self.save_dataset(multilabel_data, MULTILABEL_DATA_PATH)
        
        print(f"✅ Созданы датасеты:")
        print(f"   - Бинарная классификация: {len(binary_data)} статей")
        print(f"   - Многоклассовая классификация: {len(multiclass_data)} статей")
        print(f"   - Многометочная классификация: {len(multilabel_data)} статей")
    
    def save_dataset(self, data, path):
        """Сохранение датасета с разделением на train/val/test"""
        if not data:
            print(f"⚠️ Нет данных для сохранения в {path}")
            return
            
        # Сохранение полного датасета
        with open(path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        # Разделение на train/val/test
        train_data, temp_data = train_test_split(
            data, test_size=TEST_SIZE + VAL_SIZE, random_state=RANDOM_STATE
        )
        val_data, test_data = train_test_split(
            temp_data, test_size=TEST_SIZE/(TEST_SIZE + VAL_SIZE), random_state=RANDOM_STATE
        )
        
        # Сохранение разделенных данных
        split_name = path.stem
        splits = {
            'train': train_data,
            'val': val_data, 
            'test': test_data
        }
        
        for split_name, split_data in splits.items():
            split_path = PROCESSED_DATA_DIR / f"{path.stem}_{split_name}.jsonl"
            with open(split_path, 'w', encoding='utf-8') as f:
                for item in split_data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
            print(f"   📁 {split_path.name}: {len(split_data)} статей")