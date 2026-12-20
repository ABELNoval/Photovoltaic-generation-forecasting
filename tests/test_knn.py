import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from src.data.dataset import load_dataset
from src.data.paths import PROCESSED_DIR
from src.evaluation.periods import select_period
from src.evaluation.run import run_models
from src.models.knn import KNNModel
from src.models.utils import split_xy
from src.schema import DAY_FLAG, REQUIRED_FEATURES, SECONDARY_FEATURES, TIMESTAMP


def _data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2014-05-01 01:00", periods=n, freq="h", tz="UTC")
    columns = REQUIRED_FEATURES + SECONDARY_FEATURES
    X = pd.DataFrame(rng.normal(size=(n, len(columns))), index=index, columns=columns)
    y = pd.Series(rng.uniform(size=n), index=index)
    return X, y


def test_knn_with_k_one_reproduces_training_targets():
    X, y = _data()
    predictions = KNNModel(k=1).train(X, y).predict(X)
    assert predictions.index.equals(X.index)
    np.testing.assert_allclose(predictions.to_numpy(), y.to_numpy())


def test_knn_averages_the_k_nearest_hours():
    # Un solo atributo útil: las tres horas más cercanas a 0.4 son 0.0, 0.5 y 1.0.
    X, _ = _data(n=5)
    X[REQUIRED_FEATURES] = 0.0
    X["ghi"] = [0.0, 0.5, 1.0, 10.0, 20.0]
    y = pd.Series([0.1, 0.2, 0.3, 0.9, 0.9], index=X.index)
    query = X.iloc[[0]].copy()
    query["ghi"] = 0.4
    prediction = KNNModel(k=3).train(X, y).predict(query)
    assert prediction.iloc[0] == pytest.approx((0.1 + 0.2 + 0.3) / 3)


def test_knn_matches_scikit_learn_reference():
    X, y = _data(n=200, seed=1)
    train_X, train_y, test_X = X.iloc[:150], y.iloc[:150], X.iloc[150:]
    ours = KNNModel(k=5).train(train_X, train_y).predict(test_X)

    scaler = StandardScaler().fit(train_X[REQUIRED_FEATURES])
    reference = KNeighborsRegressor(n_neighbors=5).fit(scaler.transform(train_X[REQUIRED_FEATURES]), train_y)
    expected = reference.predict(scaler.transform(test_X[REQUIRED_FEATURES]))
    np.testing.assert_allclose(ours.to_numpy(), expected)


def test_knn_distance_decides_which_hours_are_nearest():
    # Desde (0, 0), B = (2, 2) está a 2,83 en euclidiana y a 4 en Manhattan;
    # A = (3, 0) y C = (0, 3) están a 3 en las dos. Las dos columnas toman los
    # mismos valores, así que la estandarización las escala por igual.
    X, _ = _data(n=4)
    X[REQUIRED_FEATURES] = 0.0
    X["ghi"] = [3.0, 2.0, 0.0, 10.0]
    X["temperature"] = [0.0, 2.0, 3.0, 10.0]
    y = pd.Series([0.2, 0.6, 0.2, 0.9], index=X.index)
    query = X.iloc[[0]].copy()
    query[["ghi", "temperature"]] = 0.0

    default = KNNModel(k=1)
    assert default.metric == "euclidean"
    assert default.train(X, y).predict(query).iloc[0] == pytest.approx(0.6)  # B
    manhattan = KNNModel(k=1, metric="manhattan").train(X, y).predict(query)
    assert manhattan.iloc[0] == pytest.approx(0.2)  # A o C, con la misma potencia


def test_knn_manhattan_matches_scikit_learn_reference():
    X, y = _data(n=200, seed=1)
    train_X, train_y, test_X = X.iloc[:150], y.iloc[:150], X.iloc[150:]
    ours = KNNModel(k=5, metric="manhattan").train(train_X, train_y).predict(test_X)

    scaler = StandardScaler().fit(train_X[REQUIRED_FEATURES])
    reference = KNeighborsRegressor(n_neighbors=5, metric="manhattan")
    reference.fit(scaler.transform(train_X[REQUIRED_FEATURES]), train_y)
    expected = reference.predict(scaler.transform(test_X[REQUIRED_FEATURES]))
    np.testing.assert_allclose(ours.to_numpy(), expected)


def test_knn_rejects_unknown_distance():
    with pytest.raises(ValueError, match="metric"):
        KNNModel(metric="cosine")


def test_knn_scales_with_training_statistics_only():
    X, y = _data()
    model = KNNModel().train(X, y)
    shifted = X + 1000.0  # otros datos no deben cambiar el escalado ya ajustado
    assert model.predict(shifted).notna().all()
    assert model.mean_ is not None
    np.testing.assert_allclose(model.mean_, X[REQUIRED_FEATURES].mean().to_numpy())


def test_knn_handles_constant_feature_and_ignores_unused_columns():
    X, y = _data()
    X["temperature"] = 5.0
    predictions = KNNModel().train(X, y).predict(X.drop(columns=SECONDARY_FEATURES))
    assert predictions.notna().all()


def test_knn_rejects_invalid_k():
    X, y = _data(n=3)
    with pytest.raises(ValueError, match="k"):
        KNNModel(k=0)
    with pytest.raises(ValueError, match="k"):
        KNNModel(k=4).train(X, y)


def test_knn_requires_training_before_predict():
    X, _ = _data()
    with pytest.raises(RuntimeError, match="train"):
        KNNModel().predict(X)


@pytest.mark.parametrize("year", [2014, 2015])
def test_knn_runs_reproducibly_in_shared_pipeline_on_complete_dataset(year, tmp_path):
    df = load_dataset(PROCESSED_DIR / "dataset_ID003.csv")
    train_period = (f"{year}-05-01", f"{year}-05-05")
    test_period = (f"{year}-05-06", f"{year}-05-07")
    train_df = select_period(df, *train_period)
    test_df = select_period(df, *test_period)

    assert not train_df.empty
    assert not test_df.empty
    assert train_df.index.max() < test_df.index.min()
    X_train, _ = split_xy(train_df)

    models = []

    def factory(_):
        model = KNNModel()
        models.append(model)
        return model

    first_dir = tmp_path / "first"
    first_paths = run_models(df, train_period, test_period, factories=[factory], results_dir=first_dir)
    first_predictions = pd.read_csv(first_paths[0])

    assert len(models) == 1
    assert models[0].mean_ is not None
    np.testing.assert_allclose(models[0].mean_, X_train[REQUIRED_FEATURES].mean().to_numpy())
    assert first_paths[0].name == "knn_predictions.csv"
    assert first_predictions.columns.tolist() == [TIMESTAMP, "prediction"]
    first_predictions.index = pd.DatetimeIndex(
        pd.to_datetime(first_predictions[TIMESTAMP], utc=True),
        name=TIMESTAMP,
    )
    assert first_predictions.index.equals(test_df.index)
    assert np.isfinite(first_predictions["prediction"]).all()
    assert first_predictions["prediction"].between(0.0, 1.0).all()

    second_paths = run_models(
        df,
        train_period,
        test_period,
        factories=[lambda _: KNNModel()],
        results_dir=tmp_path / "second",
    )
    second_predictions = pd.read_csv(second_paths[0])
    pd.testing.assert_frame_equal(
        first_predictions.reset_index(drop=True),
        second_predictions,
    )

    night = test_df[DAY_FLAG] == 0
    assert night.any()
    assert first_predictions.loc[night.index[night], "prediction"].eq(0.0).all()
