import pickle

import numpy as np

from train import num_cols, cat_cols, save_model


def test_save_load(trained_pipe, small_df, tmp_path):
    path=save_model(trained_pipe, tmp_path)
    with open(path, 'rb') as f:
        loaded=pickle.load(f)

    X=small_df[num_cols+cat_cols]
    assert np.allclose(trained_pipe.predict(X), loaded.predict(X))
