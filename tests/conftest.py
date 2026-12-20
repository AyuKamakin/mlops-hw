import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


@pytest.fixture
def small_df():
    rng=np.random.default_rng(0)
    n=200
    df=pd.DataFrame({
        'listing_id': [str(i // 2) for i in range(n)],
        'snapshot_date': rng.choice(['2026-03-21', '2026-06-19', '2026-09-17'], n),
        'latitude': 51.5+rng.normal(0, 0.05, n),
        'longitude': -0.12+rng.normal(0, 0.08, n),
        'accommodates': rng.integers(1, 8, n),
        'bathrooms': rng.integers(1, 3, n).astype(float),
        'bedrooms': rng.integers(1, 4, n).astype(float),
        'beds': rng.integers(1, 5, n).astype(float),
        'minimum_nights': rng.integers(1, 10, n).astype(float),
        'neighbourhood_cleansed': rng.choice(['Westminster', 'Camden', 'Hackney'], n),
        'property_type': rng.choice(['Entire rental unit', 'Private room in rental unit'], n),
        'room_type': rng.choice(['Entire home/apt', 'Private room'], n),
        'price': rng.uniform(40, 400, n),
    })
    df.loc[::10, 'bedrooms']=np.nan
    return df


@pytest.fixture
def trained_pipe(small_df):
    from train import build_pipeline, num_cols, cat_cols
    pipe=build_pipeline(max_iter=20)
    pipe.fit(small_df[num_cols+cat_cols], small_df['price'])
    return pipe
