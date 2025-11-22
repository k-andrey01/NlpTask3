@echo off
chcp 65001 > nul
cls

echo ========================================
echo    ЗАПУСК ПРОЕКТА КЛАССИФИКАЦИИ ТЕКСТОВ
echo ========================================
echo.

echo [1/6] ПРОВЕРКА PYTHON...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python не найден!
    echo Убедитесь, что Python установлен и добавлен в PATH
    pause
    exit /b 1
)
python --version
echo ✅ Python обнаружен

echo.
echo [2/6] 📦 УСТАНОВКА ЗАВИСИМОСТЕЙ...
if not exist requirements.txt (
    echo ❌ requirements.txt не найден!
    pause
    exit /b 1
)

:install_dependencies
echo Устанавливаем зависимости...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo ❌ Ошибка установки зависимостей
    pause
    exit /b 1
)
echo ✅ Зависимости установлены

echo.
echo [3/6] УСТАНОВКА МОДЕЛЕЙ И ДАННЫХ...
echo Загружаем модель spaCy для русского языка...
python -c "import os; os.system('python -m spacy download ru_core_news_sm')"

echo Загружаем данные NLTK...
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet')"

echo.
echo [4/6] ПОДГОТОВКА ДАННЫХ...
echo Проверяем существующие данные...
if not exist "data" mkdir data
if not exist "data/raw" mkdir data/raw
if not exist "data/processed" mkdir data/processed

echo Проверяем наличие исходных данных в data/raw/...
dir data\raw\*.jsonl

echo Запускаем разметку данных...
python -c "from src.data_labeling import DataLabeler; labeler = DataLabeler(); labeler.create_labeled_datasets()"

echo.
echo [5/6] ОБУЧЕНИЕ МОДЕЛЕЙ...
echo Проверяем существующие модели...
if exist "models" (
    echo 📂 Найдены сохраненные модели, загружаем...
) else (
    echo 🎯 Моделей нет, обучаем с нуля...
)

echo Обучаем/загружаем классические модели...
python -c "from src.classical_classifiers import ClassicalClassifier; clf = ClassicalClassifier(); clf.train_all_models()"

echo Обучаем/загружаем нейросетевые модели...
python -c "from src.neural_classifiers import NeuralClassifier; nn_clf = NeuralClassifier(); nn_clf.train_all_models()"

echo.
echo [6/6] ЗАПУСК ВЕБ-ИНТЕРФЕЙСА...
echo ========================================
echo    🚀 ЗАПУСК STREAMLIT ПРИЛОЖЕНИЯ
echo ========================================
echo.
echo Откройте браузер по адресу: http://localhost:8501
echo Для остановки нажмите Ctrl+C в этом окне
echo.
python -m streamlit run app.py

pause