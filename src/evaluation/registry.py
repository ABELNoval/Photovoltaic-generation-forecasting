"""Modelos que ejecuta src/evaluation/run.py.

Cada entrada recibe el dataset observado y devuelve un modelo sin entrenar.
Las referencias de persistencia lo necesitan; el resto lo ignora. Para añadir
un modelo basta una línea, por ejemplo:

    lambda history: SVRModel(),
    lambda history: RandomForestModel(),
"""

from collections.abc import Callable

import pandas as pd

from src.evaluation.baselines.linear_regression import LinearRegressionBaseline
from src.evaluation.baselines.persistence import (
    DayAheadPersistence,
    RescaledPersistence,
)
from src.models.base import ModelInterface
from src.models.knn import KNNModel
from src.models.mlp import MLPModel
from src.models.random_forest import RandomForestModel
from src.models.svr_model import SVRModel
from src.schema import REQUIRED_FEATURES

ModelFactory = Callable[[pd.DataFrame], ModelInterface]

MODEL_FACTORIES: list[ModelFactory] = [
    DayAheadPersistence,
    RescaledPersistence,
    lambda history: LinearRegressionBaseline(),
    # Elegido con la validación de 2014–2015 (issue #57, docs/knn.md).
    lambda history: KNNModel(k=11, features=[*REQUIRED_FEATURES, "humidity"], metric="manhattan"),
    lambda history: MLPModel(),
    lambda history: SVRModel(),
    lambda history: RandomForestModel(),
]
