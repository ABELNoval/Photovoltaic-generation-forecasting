import numpy as np
import pandas as pd

from src.data.dataset import load_dataset
from src.data.paths import PROCESSED_DIR
from src.evaluation.periods import select_period
from src.evaluation.protocol import COMPARISON
from src.evaluation.score import read_predictions
from src.evaluation.tune_knn import (
    build_candidates,
    candidate_configs,
    predict_comparison,
)
from src.models.knn import KNNModel
from src.schema import DAY_FLAG, REQUIRED_FEATURES, SECONDARY_FEATURES


def test_knn_grid_covers_the_planned_values():
    models: list[KNNModel] = []
    for factory in build_candidates(candidate_configs()).values():
        model = factory(pd.DataFrame())
        assert isinstance(model, KNNModel)
        models.append(model)

    assert len(models) == 9 * 2 * 6
    assert {model.k for model in models} == set(range(3, 12))
    assert {model.metric for model in models} == {"euclidean", "manhattan"}
    # Siempre las obligatorias; las secundarias, ninguna, de una en una o todas.
    assert all(model.features[: len(REQUIRED_FEATURES)] == REQUIRED_FEATURES for model in models)
    extras = {tuple(model.features[len(REQUIRED_FEATURES) :]) for model in models}
    assert extras == {(), *((name,) for name in SECONDARY_FEATURES), tuple(SECONDARY_FEATURES)}


def test_knn_2016_predictions_are_valid_and_cover_every_daylight_hour(tmp_path):
    df = load_dataset(PROCESSED_DIR / "dataset_ID003.csv")
    path, coverage = predict_comparison(df, results_dir=tmp_path)

    predictions = read_predictions(path)  # columnas, UTC con offset, horas en punto, sin repetidas, [0, 1]
    observed = select_period(df, *COMPARISON)
    assert path.name == "knn_predictions.csv"
    assert predictions.index.equals(observed.index)
    assert np.isfinite(predictions.to_numpy()).all()
    assert predictions[observed[DAY_FLAG] == 0].eq(0.0).all()
    assert coverage == 1.0
