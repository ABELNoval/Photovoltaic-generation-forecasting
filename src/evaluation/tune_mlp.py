"""Ajuste de hiperparámetros del MLP usando validación cruzada secuencial.

Construye configuraciones candidatas, las evalúa con cross_validate y guarda
los resultados detallados junto con un resumen ordenado por RMSE.

Configuraciones:
- Capa única: 3–11 neuronas × {tanh, relu} = 18
- Dos capas (opcional): 7 arquitecturas × {tanh, relu} = 14

Uso, desde la raíz del repositorio:

    python -m src.evaluation.tune_mlp
    python -m src.evaluation.tune_mlp --data data/processed/dataset_ID003.csv --n-splits 5 --two-layer
"""

import argparse
from pathlib import Path

import pandas as pd

from src.data.dataset import load_dataset
from src.evaluation.protocol import tuning_data
from src.evaluation.validation import cross_validate, summarize
from src.models.mlp import MLPModel

DEFAULT_DATA = Path("data/processed/dataset_ID003.csv")
DEFAULT_SPLITS = 5
DEFAULT_OUTPUT = Path("results/mlp_tuning.csv")

SINGLE_LAYER_NEURONS = range(3, 12)  # 3..11
ACTIVATIONS = ("tanh", "relu")
TWO_LAYER_ARCHS = (
    (4, 3),
    (5, 4),
    (6, 5),
    (8, 4),
    (7, 5),
    (9, 5),
    (10, 5),
)


def build_candidates(include_two_layer: bool = False) -> dict[str, callable]:
    """Construye el diccionario de candidatos: etiqueta -> fábrica de modelo."""
    candidates: dict[str, callable] = {}

    # Capa única
    for n in SINGLE_LAYER_NEURONS:
        for act in ACTIVATIONS:
            label = f"mlp_1x{n}_{act}"
            candidates[label] = lambda history, n=n, act=act: MLPModel(
                hidden_layer_sizes=(n,),
                activation=act,
            )

    # Dos capas (opcional)
    if include_two_layer:
        for arch in TWO_LAYER_ARCHS:
            for act in ACTIVATIONS:
                label = f"mlp_2x{arch[0]}_{arch[1]}_{act}"
                candidates[label] = lambda history, arch=arch, act=act: MLPModel(
                    hidden_layer_sizes=arch,
                    activation=act,
                )

    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA, help="dataset CSV (por defecto data/processed/dataset_ID003.csv)"
    )
    parser.add_argument(
        "--n-splits", type=int, default=DEFAULT_SPLITS, help="número de pliegues de validación cruzada (por defecto 5)"
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="archivo CSV de salida con resultados detallados"
    )
    parser.add_argument(
        "--two-layer", action="store_true", help="incluir configuraciones de dos capas ocultas"
    )
    args = parser.parse_args()

    df = load_dataset(args.data)
    history = tuning_data(df)

    candidates = build_candidates(args.two_layer)
    print(f"Evaluando {len(candidates)} configuraciones con {args.n_splits} pliegues...")

    folds = cross_validate(candidates, df, args.n_splits)

    # Guardar resultados detallados
    args.output.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(args.output, index=False, float_format="%.6f")
    print(f"\nResultados detallados: {args.output}")

    # Resumen ordenado por RMSE
    summary = summarize(folds)
    print("\nResumen (media por candidato, ordenado por RMSE):")
    print(summary.to_string(float_format="%.6f"))


if __name__ == "__main__":
    main()