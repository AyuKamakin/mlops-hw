# Предсказание цены Airbnb London

Модель предсказывает цену за ночь (price, GBP) по признакам объявления. HistGradientBoostingRegressor в sklearn pipeline.
На тесте MAE ~90, R2 ~0.21, R2 сильно проседает из-за единичных объявлений резко отличающихся.

## Данные
Yandex S3, бакет mlops26-course-bucket, ключ prepared/listings.csv, считывание через boto3. Разделение train/test по listing_id

## Структура
- notebooks/01_training.ipynb - обучение модели, краткая обзорка данных
- notebooks/02_pipeline.ipynb -  pipeline,сохранение model.pkl и проверка восстановления модели из файла
- notebooks/03_mlflow.ipynb - эксперименты в mlflow
- src/train.py - то же обучение что в 02 с сохранением но для контейнера
- src/api.py - fastapi , POST /predict
- src/make_examples.py - сборка csv с предсказаниями для стримлит
- tests/ - тесты через pytest
- app.py - само приложение streamlit
- Dockerfile.train, Dockerfile.api,compose.yaml

## S3
В корне нужен .env:
```
AWS_ACCESS_KEY_ID=
AWS_SECRET_ACCESS_KEY=
S3_ENDPOINT_URL=https://storage.yandexcloud.net
S3_BUCKET=mlops26-course-bucket
S3_KEY=prepared/listings.csv
AWS_DEFAULT_REGION=ru-central1
```

## Запуск
```
docker compose up --build
```
Train обучает модель и сохраняет в model.pkl в volume, потом стартует api на порте 8000.

```
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"latitude": 51.51, "longitude": -0.13, "accommodates": 2, "bathrooms": 1, "bedrooms": 1, "beds": 1, "minimum_nights": 2, "neighbourhood_cleansed": "Westminster", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
```
Ответ вида {"price": 288.02}

Запуск streamlit: ``` pip install -r requirements-dev.txt ```, запуск ```streamlit run app.py```

## MLflow
notebooks/03_mlflow.ipynb - 3 запуска бустинга с разными параметрами и фиксацией параметров, метрик на тесте и pipeline как артефакта, сравнениваются через mlflow.search_runs(). Нужны зависимости .env. 
``` pip install -r requirements-dev.txt```, ```jupyter notebook notebooks/03_mlflow.ipynb ```
## Тесты
``` pip install -r requirements-dev.txt ```, запуск ```pytest```
Тесты на маленьких фейковых данных без s3 и докера: чтение, сплит, пайплайн, сохранение/загрузка, POST /predict через тестовый клиент

## CI
.github/workflows/tests.yml - на push и pull_request ставит зависимости и гоняет pytest

## Streamlit
``` pip install -r requirements-dev.txt ```, запуск ```streamlit run app.py```
Загружает 2 csv с колонками prediction, базовые и новые предсказания. Если не загружено, берет из examples тестовые объявления мартовских и сентябрьских снимков, из ```src/make_examples.py```. 

При сдаче дз1 допустил ошибку и обрезал тестовую выборку, исправленная версия, где тестовая выборка не обрезается: https://github.com/AyuKamakin/mlops-hw/tree/fix/full-test-metrics
