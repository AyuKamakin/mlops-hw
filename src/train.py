import os
import pickle

import boto3
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

num_cols=["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
cat_cols=["neighbourhood_cleansed", "property_type", "room_type"]


def load_data():
    s3=boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"], region_name=os.environ["AWS_DEFAULT_REGION"],
                    aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                    aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"])
    obj=s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])
    return pd.read_csv(obj["Body"], dtype={"listing_id": str})


def split_data(df):
    train_idx, test_idx=next(GroupShuffleSplit(test_size=0.2, random_state=42).split(df, groups=df["listing_id"]))
    return df.iloc[train_idx], df.iloc[test_idx]


def build_pipeline(**params):
    preprocess=ColumnTransformer([('num', SimpleImputer(strategy='median'), num_cols),
                                  ('cat',OrdinalEncoder(handle_unknown='use_encoded_value',unknown_value=-1), cat_cols)])
    hgb=HistGradientBoostingRegressor(random_state=42, **params)
    model=TransformedTargetRegressor(regressor=hgb, func=np.log1p, inverse_func=np.expm1)
    return Pipeline([('preprocess', preprocess), ('model', model)])


def evaluate(pipe, X, y):
    pred=pipe.predict(X)
    return {'mae': mean_absolute_error(y,pred),
            'rmse': mean_squared_error(y, pred)**0.5,
            'r2': r2_score(y, pred)}


def save_model(pipe, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    path=os.path.join(model_dir, "model.pkl")
    with open(path, "wb") as f:
        pickle.dump(pipe, f)
    return path


if __name__=="__main__":
    load_dotenv()
    df=load_data()
    train, test=split_data(df)
    print("data", df.shape, "train", train.shape, "test", test.shape)

    pipe=build_pipeline()
    pipe.fit(train[num_cols+cat_cols], train["price"])
    for k, v in evaluate(pipe, test[num_cols+cat_cols], test["price"]).items():
        print(k.upper(), v)

    path=save_model(pipe, os.environ.get("MODEL_DIR", "models"))
    print("saved to", path)
