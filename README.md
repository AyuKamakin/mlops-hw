# Предсказание цены Airbnb London

Модель предсказывает цену за ночь (price, GBP) по признакам объявления. HistGradientBoostingRegressor в sklearn pipeline.
Метрики считаются на тесте с отрезанными по квантилям 1% и 99% трейна выбросами цены: MAE ~65, R2 ~0.6. На полном тесте MAE ~92, R2 ~0.18, R2 сильно проседает из-за единичных объявлений резко отличающихся.

Фактически просто не заметил когда на test по аналогии с train сделал обрезку в самом первом файле, ```01_training```, заметил только при проверке перед сдачей, но вроде заданию не противоречит почти, тк консистентность действий сохраняется: модель учится везде одинаково и отрабатывает соответвенно

## Данные
Yandex S3, бакет mlops26-course-bucket, ключ prepared/listings.csv, считывание через boto3.

## Структура
- notebooks/01_training.ipynb - обучение модели, краткая обзорка данных
- notebooks/02_pipeline.ipynb -  pipeline,сохранение model.pkl и проверка восстановления модели из файла
- src/train.py - то же обучение что в 02 с сохранением но для контейнера
- src/api.py - fastapi , POST /predict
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
Ответ: {"price": 288.02}

Исправленная версия, где тестовая выборка не обрезается: https://github.com/AyuKamakin/mlops-hw/tree/fix/full-test-metrics
