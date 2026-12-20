import importlib
import sys

from fastapi.testclient import TestClient

from train import save_model


def test_predict(trained_pipe, tmp_path, monkeypatch):
    path=save_model(trained_pipe, tmp_path)
    monkeypatch.setenv('MODEL_PATH', path)
    sys.modules.pop('api', None)
    api=importlib.import_module('api')

    client=TestClient(api.app)
    data={'latitude': 51.51, 'longitude': -0.13, 'accommodates': 2, 'bathrooms': 1, 'bedrooms': 1, 'beds': 1,
          'minimum_nights': 2, 'neighbourhood_cleansed': 'Westminster', 'property_type': 'Entire rental unit',
          'room_type': 'Entire home/apt'}
    r=client.post('/predict', json=data)
    assert r.status_code==200
    assert r.json()['price']>0
