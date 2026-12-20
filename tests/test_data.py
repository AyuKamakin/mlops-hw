import io

import boto3
import pandas as pd

from train import load_data, split_data


class FakeS3:
    def __init__(self, csv):
        self.csv=csv

    def get_object(self, Bucket, Key):
        return {'Body': io.BytesIO(self.csv.encode())}


def test_load_data(small_df, monkeypatch):
    for k in ['S3_ENDPOINT_URL', 'AWS_DEFAULT_REGION', 'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'S3_BUCKET', 'S3_KEY']:
        monkeypatch.setenv(k, 'test')
    csv=small_df.to_csv(index=False)
    monkeypatch.setattr(boto3, 'client', lambda *a, **kw: FakeS3(csv))

    df=load_data()
    assert df.shape==small_df.shape
    assert list(df.columns)==list(small_df.columns)
    assert pd.api.types.is_string_dtype(df['listing_id'])


def test_split_data(small_df):
    train, test=split_data(small_df)
    assert len(train)+len(test)==len(small_df)
    assert len(test)>0
    assert set(train['listing_id']) & set(test['listing_id'])==set()
