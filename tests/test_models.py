# tests/test_models.py

from src.models.svd_model import SVDRecommender


def test_svd_model_initialization():

    config = {
        "n_factors": 50,
        "lr_all": 0.005,
        "reg_all": 0.02
    }

    model = SVDRecommender(config)

    assert model is not None


def test_model_predict_method():

    config = {
        "n_factors": 10,
        "lr_all": 0.005,
        "reg_all": 0.02
    }

    model = SVDRecommender(config)

    # model not trained yet, but class should exist
    assert hasattr(model, "model")