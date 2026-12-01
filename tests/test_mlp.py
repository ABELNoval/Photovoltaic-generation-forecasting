import numpy as np
import pandas as pd
import pytest

from src.data.dataset import load_dataset
from src.data.paths import PROCESSED_DIR
from src.evaluation.periods import select_period
from src.models.mlp import MLPModel
from src.models.utils import postprocess_predictions, split_xy
from src.schema import DAY_FLAG, REQUIRED_FEATURES


def _data(n=80, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2014-05-01 01:00", periods=n, freq="h", tz="UTC")
    X = pd.DataFrame(
        rng.normal(size=(n, len(REQUIRED_FEATURES))),
        index=index,
        columns=REQUIRED_FEATURES,
    )
    y = pd.Series(rng.random(n), index=index)
    return X, y


def test_mlp_trains_and_predicts_with_x_index():
    X, y = _data()
    model = MLPModel(hidden_layer_sizes=(3,), max_iter=500)
    assert model.train(X, y) is model
    predictions = model.predict(X)
    assert predictions.index.equals(X.index)
    assert predictions.notna().all()


def test_mlp_requires_training_before_predict():
    X, _ = _data()
    with pytest.raises(RuntimeError, match="train"):
        MLPModel().predict(X)


@pytest.mark.parametrize("year", [2014, 2015])
def test_mlp_trains_predicts_and_postprocesses_real_data_subset(year):
    df = load_dataset(PROCESSED_DIR / "dataset_ID003.csv")
    train_df = select_period(df, f"{year}-05-01", f"{year}-05-05")
    test_df = select_period(df, f"{year}-05-06", f"{year}-05-07")
    X_train, y_train = split_xy(train_df)
    X_test, _ = split_xy(test_df, daytime_only=False)

    assert train_df.index.max() < test_df.index.min()

    model = MLPModel(hidden_layer_sizes=(3,), max_iter=500, random_state=42)
    assert model.train(X_train, y_train) is model
    predictions = model.predict(X_test)
    assert predictions.index.equals(X_test.index)
    assert np.isfinite(predictions).all()

    processed = postprocess_predictions(predictions, test_df[DAY_FLAG])
    night = test_df[DAY_FLAG] == 0
    assert night.any()
    assert processed.between(0, 1).all()
    assert (processed.loc[night] == 0).all()
