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


load_dotenv()

s3 = boto3.client("s3", endpoint_url=os.environ["S3_ENDPOINT_URL"], region_name=os.environ["AWS_DEFAULT_REGION"],
                  aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
                  aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"])
df = pd.read_csv(s3.get_object(Bucket=os.environ["S3_BUCKET"], Key=os.environ["S3_KEY"])["Body"],
                 dtype={"listing_id": str})
train_idx, test_idx=next(GroupShuffleSplit(test_size=0.2, random_state=42).split(df, groups=df["listing_id"]))
train, test=df.iloc[train_idx],df.iloc[test_idx]

lo, hi=train["price"].quantile([0.01, 0.99])
train=train[train["price"].between(lo, hi)]
test=test[test["price"].between(lo, hi)]
print("data", df.shape, "train", train.shape, "test", test.shape)

num_cols=["latitude", "longitude", "accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights"]
cat_cols=["neighbourhood_cleansed", "property_type", "room_type"]

num_transform=SimpleImputer(strategy='median')
cat_transform=OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)

preprocess=ColumnTransformer([('num', num_transform, num_cols),
                                ('cat', cat_transform, cat_cols)])
hgb=HistGradientBoostingRegressor(random_state=42)
model=TransformedTargetRegressor(regressor=hgb, func=np.log1p, inverse_func=np.expm1)
pipe=Pipeline([('preprocess', preprocess), ('model', model)])

X_train=train[num_cols+cat_cols]
y_train=train['price']
X_test=test[num_cols+cat_cols]
y_test=test['price']

pipe.fit(X_train, y_train)

pred=pipe.predict(X_test)
print('MAE', mean_absolute_error(y_test, pred))
print('RMSE', mean_squared_error(y_test, pred)**0.5)
print('R2', r2_score(y_test, pred))

model_dir=os.environ.get("MODEL_DIR", "models")
os.makedirs(model_dir, exist_ok=True)
with open(os.path.join(model_dir, "model.pkl"), "wb") as f:
    pickle.dump(pipe, f)
print("saved to", os.path.join(model_dir, "model.pkl"))

