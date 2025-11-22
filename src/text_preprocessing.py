import re
import spacy
import pymorphy3
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from gensim.models import Word2Vec
import numpy as np
from transformers import AutoTokenizer, AutoModel
import torch

class TextPreprocessor:
    def __init__(self):
        self.nlp = spacy.load("ru_core_news_sm")
        self.morph = pymorphy3.MorphAnalyzer()
        self.russian_stopwords = set(stopwords.words('russian'))
        
    def clean_text(self, text):
        """Очистка текста"""
        # Удаление HTML-тегов
        text = re.sub(r'<[^>]+>', '', text)
        # Удаление URL
        text = re.sub(r'http\S+', '', text)
        # Удаление специальных символов
        text = re.sub(r'[^\w\s]', ' ', text)
        # Удаление лишних пробелов
        text = re.sub(r'\s+', ' ', text).strip()
        return text.lower()
    
    def lemmatize_text(self, text):
        """Лемматизация текста"""
        doc = self.nlp(text)
        lemmas = []
        for token in doc:
            if not token.is_stop and not token.is_punct and not token.is_space:
                lemma = token.lemma_
                lemmas.append(lemma)
        return ' '.join(lemmas)
    
    def preprocess_pipeline(self, texts, lemmatize=True, remove_stopwords=True):
        """Полный пайплайн предобработки"""
        processed_texts = []
        for text in texts:
            # Очистка
            cleaned = self.clean_text(text)
            
            # Токенизация и лемматизация
            if lemmatize:
                processed = self.lemmatize_text(cleaned)
            else:
                processed = cleaned
                
            # Удаление стоп-слов
            if remove_stopwords:
                tokens = processed.split()
                tokens = [token for token in tokens if token not in self.russian_stopwords]
                processed = ' '.join(tokens)
                
            processed_texts.append(processed)
            
        return processed_texts

class FeatureExtractor:
    def __init__(self):
        self.tfidf_vectorizer = None
        self.w2v_model = None
        
    def extract_tfidf_features(self, texts, max_features=10000):
        """Извлечение TF-IDF признаков"""
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=max_features,
                ngram_range=(1, 2),
                min_df=2
            )
            features = self.tfidf_vectorizer.fit_transform(texts)
        else:
            features = self.tfidf_vectorizer.transform(texts)
        return features
    
    def extract_bert_embeddings(self, texts, model_name="cointegrated/rubert-tiny2"):
        """Извлечение BERT эмбеддингов"""
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name)
        
        embeddings = []
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
            with torch.no_grad():
                outputs = model(**inputs)
            # Усреднение эмбеддингов токенов
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
            embeddings.append(embedding)
            
        return np.array(embeddings)
    
    def extract_meta_features(self, texts):
        """Извлечение мета-признаков"""
        meta_features = []
        for text in texts:
            words = text.split()
            chars = len(text)
            sentences = text.count('.') + text.count('!') + text.count('?')
            
            features = [
                len(words),  # количество слов
                chars,  # количество символов
                chars / max(len(words), 1),  # средняя длина слова
                len(set(words)) / max(len(words), 1),  # уникальность слов
                text.count('!') / max(sentences, 1),  # доля восклицательных предложений
                text.count('?') / max(sentences, 1),  # доля вопросительных предложений
                sum(1 for char in text if char.isupper()) / max(chars, 1),  # доля заглавных букв
                sum(1 for char in text if char.isdigit()) / max(chars, 1),  # доля цифр
            ]
            meta_features.append(features)
            
        return np.array(meta_features)