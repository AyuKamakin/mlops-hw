import os
import pickle
import pandas as pd
from fastapi import FastAPI

with open(os.environ.get('MODEL_PATH','models/model.pkl'),'rb') as f:
    model=pickle.load(f)

app=FastAPI()

num_cols=['latitude','longitude','accommodates','bathrooms','bedrooms','beds','minimum_nights']
cat_cols=['neighbourhood_cleansed','property_type','room_type']

@app.post('/predict')
def predict(item: dict):
    df=pd.DataFrame([item]).reindex(columns=num_cols+cat_cols)
    df[num_cols]=df[num_cols].astype(float)
    df[cat_cols]=df[cat_cols].astype(str)
    pred=model.predict(df)[0]
    return {'price':round(float(pred),2)}
