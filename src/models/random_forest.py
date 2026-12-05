"""Modelo Random Forest (docs/planning.md, sección 4, Miembro 5).

Un conjunto de árboles de decisión, cada uno entrenado con una muestra
bootstrap de las horas de luz; la predicción es el promedio de los árboles.
Los árboles no dependen de la escala de las variables, así que no hace falta
estandarizar.

Los hiperparámetros son una configuración inicial fija: su ajuste
(profundidad máxima, muestras por hoja y número de árboles) queda para la
fase 3 y se elige solo con la validación de 2014–2015.
"""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.models.base import ModelInterface
from src.schema import REQUIRED_FEATURES, SECONDARY_FEATURES


class RandomForestModel(ModelInterface):
    name = "random_forest"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = None,
        min_samples_leaf: int = 5,
        secondary_features=(),
        random_state: int = 42,
        n_jobs: int | None = -1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.secondary_features: list[str] = list(secondary_features)
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.columns_: list[str] | None = None
        self.forest_: RandomForestRegressor | None = None

    def _select_columns(self) -> list[str]:
        invalid = set(self.secondary_features) - set(SECONDARY_FEATURES)
        if invalid:
            raise ValueError(f"Columnas secundarias no válidas: {sorted(invalid)}")
        return list(REQUIRED_FEATURES) + self.secondary_features

    def train(self, X: pd.DataFrame, y: pd.Series) -> "RandomForestModel":
        self.columns_ = self._select_columns()
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.forest_.fit(X[self.columns_], y)
        return self

    def predict(self, X: pd.DataFrame) -> pd.Series:
        if self.forest_ is None or self.columns_ is None:
            raise RuntimeError("Hay que llamar a train antes de predict.")
        values = self.forest_.predict(X[self.columns_])
        return pd.Series(values, index=X.index, name="prediction")

    def feature_importances(self) -> pd.Series:
        """Importancia de cada variable (reducción media de impureza), de mayor a menor.

        Es uno de los entregables del modelo (planning.md): indica qué variables
        usa más el bosque, aunque favorece a las continuas frente a las que
        toman pocos valores.
        """
        if self.forest_ is None or self.columns_ is None:
            raise RuntimeError("Hay que llamar a train antes de feature_importances.")
        importances = pd.Series(self.forest_.feature_importances_, index=self.columns_, name="importance")
        return importances.sort_values(ascending=False)
