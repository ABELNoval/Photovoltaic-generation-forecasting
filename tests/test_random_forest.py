import numpy as np
import pandas as pd
import pytest

from src.data.dataset import load_dataset
from src.data.paths import PROCESSED_DIR
from src.evaluation.periods import select_period
from src.evaluation.run import run_models
from src.models.random_forest import RandomForestModel
from src.models.utils import load_model, save_model
from src.schema import DAY_FLAG, REQUIRED_FEATURES, SECONDARY_FEATURES, TIMESTAMP


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2014-05-01 01:00", periods=n, freq="h", tz="UTC")
    columns = REQUIRED_FEATURES + SECONDARY_FEATURES
    X = pd.DataFrame(rng.normal(size=(n, len(columns))), index=index, columns=columns)
    y = pd.Series(rng.uniform(size=n), index=index)
    return X, y


def test_random_forest_trains_and_predicts_with_x_index():
    X, y = _data()
    model = RandomForestModel(n_estimators=20)

    assert model.train(X, y) is model
    predictions = model.predict(X)

    assert predictions.index.equals(X.index)
    assert predictions.notna().all()
    # Promedio de hojas: nunca sale del rango de los objetivos de entrenamiento.
    assert predictions.between(y.min(), y.max()).all()


def test_random_forest_learns_a_simple_relation():
    X, _ = _data(n=300, seed=1)
    y = X["ghi"].clip(lower=0) / X["ghi"].max()
    train_X, train_y, test_X = X.iloc[:250], y.iloc[:250], X.iloc[250:]
    predictions = RandomForestModel(n_estimators=50, min_samples_leaf=1).train(train_X, train_y).predict(test_X)

    error = np.sqrt(((predictions - y.iloc[250:]) ** 2).mean())
    assert error < 0.1


def test_random_forest_uses_required_and_selected_secondary_features():
    X, y = _data()
    model = RandomForestModel(n_estimators=10, secondary_features=["humidity", "wind"]).train(X, y)

    assert model.columns_ == REQUIRED_FEATURES + ["humidity", "wind"]
    assert model.predict(X.drop(columns=["pressure", "precipitation"])).notna().all()


def test_random_forest_rejects_invalid_secondary_features():
    X, y = _data()
    with pytest.raises(ValueError, match="wind_speed"):
        RandomForestModel(secondary_features=["wind_speed"]).train(X, y)


def test_random_forest_is_reproducible_with_same_seed():
    X, y = _data()
    first = RandomForestModel(n_estimators=10, random_state=7).train(X, y).predict(X)
    second = RandomForestModel(n_estimators=10, random_state=7).train(X, y).predict(X)
    pd.testing.assert_series_equal(first, second)


def test_random_forest_feature_importances():
    X, y = _data()
    importances = RandomForestModel(n_estimators=10).train(X, y).feature_importances()

    assert set(importances.index) == set(REQUIRED_FEATURES)
    assert importances.sum() == pytest.approx(1.0)
    assert importances.is_monotonic_decreasing


def test_random_forest_survives_save_and_load(tmp_path):
    X, y = _data()
    model = RandomForestModel(n_estimators=10).train(X, y)
    path = tmp_path / "random_forest.joblib"
    save_model(model, path)
    pd.testing.assert_series_equal(load_model(path).predict(X), model.predict(X))


def test_random_forest_requires_training_before_predict():
    X, _ = _data()
    with pytest.raises(RuntimeError, match="train"):
        RandomForestModel().predict(X)
    with pytest.raises(RuntimeError, match="train"):
        RandomForestModel().feature_importances()


@pytest.mark.parametrize("year", [2014, 2015])
def test_random_forest_runs_shared_pipeline_on_complete_dataset_subset(year, tmp_path):
    df = load_dataset(PROCESSED_DIR / "dataset_ID003.csv")
    train_period = (f"{year}-05-01", f"{year}-05-05")
    test_period = (f"{year}-05-06", f"{year}-05-07")
    train_df = select_period(df, *train_period)
    test_df = select_period(df, *test_period)

    assert not train_df.empty
    assert not test_df.empty
    assert train_df.index.max() < test_df.index.min()

    paths = run_models(
        df,
        train_period,
        test_period,
        factories=[lambda _: RandomForestModel(n_estimators=20, random_state=42)],
        results_dir=tmp_path,
    )

    assert len(paths) == 1
    assert paths[0].name == "random_forest_predictions.csv"
    predictions = pd.read_csv(paths[0])
    assert predictions.columns.tolist() == [TIMESTAMP, "prediction"]
    predictions.index = pd.DatetimeIndex(
        pd.to_datetime(predictions[TIMESTAMP], utc=True),
        name=TIMESTAMP,
    )
    assert predictions.index.equals(test_df.index)
    assert np.isfinite(predictions["prediction"]).all()
    assert predictions["prediction"].between(0.0, 1.0).all()

    night = test_df[DAY_FLAG] == 0
    assert night.any()
    assert predictions.loc[night.index[night], "prediction"].eq(0.0).all()
