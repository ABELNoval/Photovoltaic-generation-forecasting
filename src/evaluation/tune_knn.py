"""Ajuste del kNN con validación cruzada secuencial en 2014–2015 (issue #57).

Compara, con los mismos pliegues y las mismas horas para todos:

- k de 3 a 11 (docs/planning.md, sección 4, Miembro 6);
- distancia euclidiana y Manhattan;
- variables: las obligatorias solas, con cada secundaria por separado y con
  todas las secundarias (docs/planning.md, sección 5).

Son 9 × 2 × 6 = 108 candidatos. Se elige el de menor RMSE medio en los
pliegues; 2016 y 2017 no intervienen, porque cross_validate solo ve el periodo
de ajuste. Los resultados por pliegue se guardan en results/knn_tuning.csv.

Con --predict, entrena la configuración elegida (la que fija el registro,
src/evaluation/registry.py) con todo 2014–2015, guarda las predicciones de 2016
en results/knn_predictions.csv y comprueba el archivo (formato, UTC, rango,
noche a cero y cobertura) sin calcular métricas de 2016: la comparación es del
Miembro 2 y no se reajusta con ella.

Uso, desde la raíz del repositorio:

    python -m src.evaluation.tune_knn
    python -m src.evaluation.tune_knn --predict

Con --k, --metrics y --features se valida solo una parte de la rejilla, por
ejemplo para explorar k fuera del rango acordado sin pisar knn_tuning.csv:

    python -m src.evaluation.tune_knn --k 11 13 15 19 25 31 41 61 \\
        --metrics manhattan --features base+humidity --output knn_tuning_extra_k.csv
"""

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.data.dataset import load_dataset
from src.data.paths import PROCESSED_DIR
from src.evaluation.periods import select_period
from src.evaluation.protocol import COMPARISON, TUNING, tuning_data
from src.evaluation.registry import MODEL_FACTORIES, ModelFactory
from src.evaluation.run import run_models
from src.evaluation.score import common_hours, read_predictions
from src.evaluation.validation import DEFAULT_SPLITS, cross_validate, summarize
from src.models.knn import DISTANCES, KNNModel
from src.models.utils import RESULTS_DIR
from src.schema import REQUIRED_FEATURES, SECONDARY_FEATURES

DEFAULT_DATA = PROCESSED_DIR / "dataset_ID003.csv"
TUNING_FILE = "knn_tuning.csv"

K_VALUES = range(3, 12)
FEATURE_SETS: dict[str, list[str]] = {
    "base": REQUIRED_FEATURES,
    **{f"base+{name}": REQUIRED_FEATURES + [name] for name in SECONDARY_FEATURES},
    "base+all": REQUIRED_FEATURES + SECONDARY_FEATURES,
}


def candidate_configs(
    k_values=K_VALUES, metrics=DISTANCES, feature_sets=tuple(FEATURE_SETS)
) -> dict[str, dict]:
    """Etiqueta -> configuración (variables, distancia y k) de cada candidato."""
    return {
        f"{features} {metric} k={k}": {"features": features, "metric": metric, "k": k}
        for features in feature_sets
        for metric in metrics
        for k in k_values
    }


def build_candidates(configs: dict[str, dict]) -> dict[str, ModelFactory]:
    """Etiqueta -> fábrica del modelo, en el formato de cross_validate."""
    return {
        label: lambda history, c=config: KNNModel(k=c["k"], features=FEATURE_SETS[c["features"]], metric=c["metric"])
        for label, config in configs.items()
    }


def summarize_candidates(folds: pd.DataFrame, configs: dict[str, dict]) -> pd.DataFrame:
    """Media de cada métrica por candidato, con su configuración, ordenada por RMSE.

    `rmse_std` es la desviación del RMSE entre pliegues: cuánto cambia el error
    de una época del año a otra. Para decidir entre dos candidatos sirve más
    ver si uno gana en cada pliegue (tabla `rmse_by_fold`).
    """
    table = pd.DataFrame.from_dict(configs, orient="index")
    rmse_std = folds.groupby("candidate")["rmse"].std().rename("rmse_std")
    return table.join(summarize(folds).join(rmse_std), how="inner").sort_values("rmse")


def rmse_by_fold(folds: pd.DataFrame, labels) -> pd.DataFrame:
    """RMSE de cada candidato de `labels` en cada pliegue."""
    return folds.pivot(index="candidate", columns="fold", values="rmse").loc[list(labels)]


def registered_knn(history: pd.DataFrame) -> Callable[[pd.DataFrame], KNNModel]:
    """La fábrica del kNN en el registro, donde queda fijada la configuración elegida."""
    matches = [factory for factory in MODEL_FACTORIES if isinstance(factory(history), KNNModel)]
    if len(matches) != 1:
        raise RuntimeError(f"El registro debe tener un solo kNN y tiene {len(matches)}.")
    factory = matches[0]

    def create_model(data: pd.DataFrame) -> KNNModel:
        model = factory(data)
        if not isinstance(model, KNNModel):
            raise TypeError("La fábrica registrada para kNN no devuelve un KNNModel.")
        return model

    return create_model


def predict_comparison(df: pd.DataFrame, results_dir: Path = RESULTS_DIR) -> tuple[Path, float]:
    """Entrena el kNN del registro con 2014–2015 y guarda sus predicciones de 2016.

    Devuelve el archivo y la fracción de horas de luz con potencia observada
    de 2016 que cubre. Falla si el archivo no pasa las comprobaciones de
    score.py (formato, UTC, rango [0, 1], noche a cero, cobertura mínima).
    """
    factory = registered_knn(tuning_data(df))
    [path] = run_models(df, TUNING, COMPARISON, factories=[factory], results_dir=results_dir)
    predictions = read_predictions(path)
    _, coverage = common_hours({KNNModel.name: predictions}, select_period(df, *COMPARISON))
    return path, coverage[KNNModel.name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="dataset (por defecto el completo de ID003)")
    parser.add_argument("--n-splits", type=int, default=DEFAULT_SPLITS, help="número de pliegues")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="carpeta de resultados")
    parser.add_argument("--output", default=TUNING_FILE, help=f"archivo de la validación (por defecto {TUNING_FILE})")
    parser.add_argument("--k", type=int, nargs="+", default=list(K_VALUES), help="valores de k (por defecto 3 a 11)")
    parser.add_argument("--metrics", nargs="+", choices=DISTANCES, default=list(DISTANCES), help="distancias")
    parser.add_argument(
        "--features", nargs="+", choices=list(FEATURE_SETS), default=list(FEATURE_SETS), help="conjuntos de variables"
    )
    parser.add_argument(
        "--predict", action="store_true", help="genera las predicciones de 2016 con la configuración del registro"
    )
    args = parser.parse_args()

    df = load_dataset(args.data)
    start = time.perf_counter()
    if args.predict:
        model = registered_knn(tuning_data(df))(df)
        path, coverage = predict_comparison(df, args.results_dir)
        print(f"Configuración: k={model.k}, distancia {model.metric}, variables {model.features}")
        print(f"Predicciones de 2016: {path} (cobertura de horas de luz: {coverage:.1%})")
    else:
        configs = candidate_configs(args.k, args.metrics, args.features)
        print(f"Validando {len(configs)} candidatos con {args.n_splits} pliegues en 2014–2015...")
        folds = cross_validate(build_candidates(configs), df, args.n_splits)
        args.results_dir.mkdir(parents=True, exist_ok=True)
        path = args.results_dir / args.output
        folds.to_csv(path, index=False, float_format="%.6f")
        summary = summarize_candidates(folds, configs)
        print(f"Resultados por pliegue: {path}")
        print("\nMejores 15 candidatos (media de los pliegues):")
        print(summary.head(15).to_string(float_format=_four_decimals))
        best = pd.concat(
            [summary.groupby(column, sort=False).head(1) for column in ("features", "metric")]
        ).drop_duplicates()
        print("\nMejor candidato de cada conjunto de variables y de cada distancia:")
        print(best.to_string(float_format=_four_decimals))
        print("\nRMSE por pliegue de esos candidatos:")
        print(rmse_by_fold(folds, best.index).to_string(float_format=_four_decimals))
    print(f"\nTiempo: {time.perf_counter() - start:.1f} s")


def _four_decimals(value: float) -> str:
    return f"{value:.4f}"


if __name__ == "__main__":
    main()
