import numpy as np

from train import num_cols, cat_cols, evaluate


def test_transform_shape(trained_pipe, small_df):
    X=trained_pipe.named_steps['preprocess'].transform(small_df[num_cols+cat_cols])
    assert X.shape==(len(small_df), len(num_cols)+len(cat_cols))
    assert not np.isnan(X[:, :len(num_cols)]).any()


def test_predictions_count(trained_pipe, small_df):
    pred=trained_pipe.predict(small_df[num_cols+cat_cols].head(30))
    assert len(pred)==30
    assert (pred>0).all()


def test_evaluate(trained_pipe, small_df):
    metrics=evaluate(trained_pipe, small_df[num_cols+cat_cols], small_df['price'])
    assert set(metrics)=={'mae', 'rmse', 'r2'}
    assert metrics['mae']>=0
