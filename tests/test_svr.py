from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from src.models.svr_model import SVRModel
from src.models.utils import load_model, postprocess_predictions, save_model, split_xy
from src.data.dataset import load_dataset
from src.data.paths import PROCESSED_DIR
from src.schema import DAY_FLAG, REQUIRED_FEATURES, SECONDARY_FEATURES


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2014-05-01 01:00", periods=n, freq="h", tz="UTC")
    columns = REQUIRED_FEATURES + SECONDARY_FEATURES
    X = pd.DataFrame(
        rng.normal(size=(n, len(columns))),
        index=index,
        columns=columns,
    )
    y = pd.Series(rng.uniform(size=n), index=index)
    return X, y


def test_svr_trains_and_predicts_with_x_index():
    X, y = _data()
    model = SVRModel(C=1.0, epsilon=0.01, kernel="rbf", gamma=0.003)

    assert model.train(X, y) is model
    predictions = model.predict(X)

    assert predictions.index.equals(X.index)
    assert predictions.notna().all()
    assert len(predictions) == len(X)


def test_svr_uses_required_and_selected_secondary_features():
    X, y = _data()
    model = SVRModel(secondary_features=["humidity", "pressure"]).train(X, y)

    assert model.columns_ == REQUIRED_FEATURES + ["humidity", "pressure"]
    assert model.predict(X).notna().all()


def test_svr_rejects_invalid_secondary_features():
    X, y = _data()

    with pytest.raises(ValueError, match="wind_speed"):
        SVRModel(secondary_features=["wind_speed"]).train(X, y)


def test_svr_scales_with_training_data_only():
    X, y = _data()
    model = SVRModel(C=1.0).train(X, y)
    shifted = X + 1000.0

    assert model.predict(shifted).notna().all()
    assert model.pipeline_ is not None
    scaler = model.pipeline_.named_steps["scaler"]
    np.testing.assert_allclose(
        scaler.mean_,
        X[REQUIRED_FEATURES].mean().to_numpy(),
    )


def test_svr_requires_training_before_predict():
    X, _ = _data()

    with pytest.raises(RuntimeError, match="train"):
        SVRModel().predict(X)


def test_svr_survives_save_and_load():
    X, y = _data()
    model = SVRModel(secondary_features=["humidity", "pressure"]).train(X, y)

    # Keep temporary artifacts inside the writable project workspace. pytest's
    # default tmp_path fixture scans the user-wide pytest temp directory, which
    # may be inaccessible on Windows due to its ACLs.
    with TemporaryDirectory(
        prefix="svr-test-", dir=Path(__file__).resolve().parents[1]
    ) as temporary_dir:
        path = Path(temporary_dir) / "svr.joblib"
        save_model(model, path)
        loaded_model = load_model(path)

        assert loaded_model.columns_ == model.columns_
        pd.testing.assert_series_equal(loaded_model.predict(X), model.predict(X))


def test_svr_real_dataset_2014_train_2015_predict_and_postprocess():
    df = load_dataset(PROCESSED_DIR / "dataset_ID003.csv")
    train_df = df.loc["2014"]
    predict_df = df.loc["2015"]
    X_train, y_train = split_xy(train_df)
    X_predict, _ = split_xy(predict_df, daytime_only=False)

    model = SVRModel().train(X_train, y_train)
    predictions = model.predict(X_predict)
    processed = postprocess_predictions(predictions, predict_df[DAY_FLAG])

    assert model.columns_ == REQUIRED_FEATURES
    assert len(X_train) > 0
    assert predictions.index.equals(predict_df.index)
    assert processed.index.equals(predict_df.index)
    assert processed.between(0.0, 1.0).all()
    assert processed[predict_df[DAY_FLAG] == 0].eq(0.0).all()


def test_svr_trains_on_complete_id003_dataset():
    df = load_dataset(PROCESSED_DIR / "dataset_ID003.csv")
    X_train, y_train = split_xy(df)
    model = SVRModel(secondary_features=SECONDARY_FEATURES).train(X_train, y_train)

    assert len(df) == 30072
    assert len(X_train) == 16203
    assert model.columns_ == REQUIRED_FEATURES + SECONDARY_FEATURES
    # Also exercise prediction on the complete hourly input without duplicating
    # the training work; this catches index/schema integration regressions.
    X_all, _ = split_xy(df, daytime_only=False)
    predictions = model.predict(X_all)
    assert len(predictions) == len(df)
    assert predictions.index.equals(df.index)
    assert predictions.notna().all()
