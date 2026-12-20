# kNN: configuración elegida y predicciones de 2016

Ajuste del modelo kNN (`src/models/knn.py`) en la fase 3, issue #57. La
configuración se eligió solo con la validación secuencial de 2014–2015, antes
de generar las predicciones de 2016. 2017 no se ha tocado.

## Configuración elegida

| Parámetro | Valor |
|---|---|
| Vecinos (`k`) | 11 |
| Distancia (`metric`) | Manhattan |
| Variables | las obligatorias (`ghi`, `cloud_total`, `cloud_low`, `cloud_mid`, `cloud_high`, `temperature`, `hour_sin`, `hour_cos`, `doy_sin`, `doy_cos`) más `humidity` |
| Escalado | estandarización con la media y la desviación del entrenamiento |

La configuración queda fijada en `src/evaluation/registry.py`, que es lo que
usan `python -m src.evaluation.run` y `python -m src.evaluation.tune_knn --predict`.
`KNNModel` sigue usando la distancia euclidiana por defecto.

## Cómo se eligió

- **Validación:** `cross_validate` de `src/evaluation/validation.py`, con 5
  pliegues de ventana creciente por días dentro de 2014–2015. Cada pliegue
  entrena con todos los días anteriores y valida con el bloque siguiente. El
  escalado se ajusta de nuevo en cada pliegue, solo con su entrenamiento.
- **Candidatos (108):** `k` de 3 a 11 (el rango de `docs/planning.md`) ×
  distancia euclidiana o Manhattan × 6 conjuntos de variables: las
  obligatorias solas, con cada secundaria por separado (`humidity`, `wind`,
  `pressure`, `precipitation`) y con las cuatro.
- **Criterio, fijado antes de ver resultados:** el menor RMSE medio de los 5
  pliegues. Todos los candidatos se miden en las mismas horas de luz.

| Pliegue | Entrenamiento | Validación | Horas de luz validadas |
|---|---|---|---:|
| 1 | 2014-01-01 a 2014-04-21 | 2014-04-22 a 2014-08-10 | 1 820 |
| 2 | 2014-01-01 a 2014-08-10 | 2014-08-11 a 2014-11-30 | 1 312 |
| 3 | 2014-01-01 a 2014-11-30 | 2014-12-01 a 2015-03-22 | 1 079 |
| 4 | 2014-01-01 a 2015-03-22 | 2015-03-23 a 2015-07-11 | 1 752 |
| 5 | 2014-01-01 a 2015-07-11 | 2015-07-12 a 2015-12-16 | 1 435 |

Para reproducirlo: `python -m src.evaluation.tune_knn` (de 3 a 4 minutos). El
detalle por pliegue queda en `results/knn_tuning.csv`.

## Resultados de la validación

Mejor candidato de cada conjunto de variables y de cada distancia, con la
media de los 5 pliegues. `rmse_std` es la desviación del RMSE entre pliegues,
es decir, cuánto cambia el error de una época del año a otra.

| Variables | Distancia | k | MAE | RMSE | nRMSE (%) | R² | rmse_std |
|---|---|---:|---:|---:|---:|---:|---:|
| **obligatorias + humidity** | **Manhattan** | **11** | **0,0838** | **0,1251** | **12,51** | **0,755** | 0,0100 |
| obligatorias + las cuatro | Manhattan | 11 | 0,0864 | 0,1266 | 12,66 | 0,748 | 0,0111 |
| obligatorias + wind | Manhattan | 11 | 0,0877 | 0,1294 | 12,94 | 0,738 | 0,0118 |
| obligatorias + precipitation | Manhattan | 11 | 0,0872 | 0,1295 | 12,95 | 0,738 | 0,0111 |
| obligatorias + pressure | Manhattan | 11 | 0,0880 | 0,1297 | 12,97 | 0,737 | 0,0102 |
| obligatorias | Manhattan | 11 | 0,0873 | 0,1299 | 12,99 | 0,737 | 0,0104 |
| obligatorias + humidity | euclidiana | 11 | 0,0893 | 0,1308 | 13,08 | 0,730 | 0,0146 |

RMSE de esos mismos candidatos en cada pliegue (todos con `k = 11`):

| Variables | Distancia | P1 | P2 | P3 | P4 | P5 |
|---|---|---:|---:|---:|---:|---:|
| **obligatorias + humidity** | **Manhattan** | **0,1300** | **0,1360** | **0,1293** | **0,1195** | **0,1106** |
| obligatorias + las cuatro | Manhattan | 0,1329 | 0,1360 | 0,1345 | 0,1179 | 0,1115 |
| obligatorias + wind | Manhattan | 0,1386 | 0,1424 | 0,1296 | 0,1236 | 0,1129 |
| obligatorias + precipitation | Manhattan | 0,1365 | 0,1418 | 0,1310 | 0,1255 | 0,1128 |
| obligatorias + pressure | Manhattan | 0,1350 | 0,1394 | 0,1340 | 0,1266 | 0,1135 |
| obligatorias | Manhattan | 0,1359 | 0,1410 | 0,1317 | 0,1275 | 0,1136 |
| obligatorias + humidity | euclidiana | 0,1380 | 0,1498 | 0,1330 | 0,1202 | 0,1128 |

### Decisiones

1. **Distancia.** Manhattan gana a la euclidiana en los 5 pliegues: con las
   mismas variables y `k = 11`, el RMSE medio baja 0,0057. Una explicación
   posible, no comprobada: con la euclidiana, una sola variable muy distinta
   (por ejemplo, una capa de nubes) aleja mucho una hora que en lo demás es
   parecida, porque la diferencia se eleva al cuadrado.
2. **Variables.** Añadir `humidity` mejora en los 5 pliegues respecto a usar
   solo las obligatorias (−0,0048 de RMSE medio). Las otras secundarias apenas
   cambian el error. Añadir las cuatro no supera a añadir solo la humedad, que
   gana en 3 de 5 pliegues, pierde en uno y casi empata en otro (−0,0015 de
   media), así que se elige la opción con menos variables. En el kNN todas las variables estandarizadas pesan lo
   mismo en la distancia, de modo que una variable que no ayuda añade ruido.
3. **Vecinos.** Con las variables y la distancia elegidas, el error baja en
   todo el rango acordado. Con pocos vecinos la predicción hereda el ruido de
   unas pocas horas; promediar más la estabiliza.

   | k | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | RMSE | 0,1373 | 0,1330 | 0,1308 | 0,1292 | 0,1279 | 0,1270 | 0,1261 | 0,1254 | 0,1251 |

4. **k en el borde del rango.** Como `k = 11` es el máximo acordado, se
   exploró qué pasa por encima, también solo con 2014–2015:

   | k | 11 | 13 | 15 | 19 | 25 | 31 | 41 | 61 |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|
   | MAE | 0,0838 | 0,0839 | 0,0839 | 0,0841 | 0,0851 | 0,0860 | 0,0873 | 0,0897 |
   | RMSE | 0,1251 | 0,1243 | 0,1241 | 0,1233 | 0,1234 | 0,1240 | 0,1244 | 0,1257 |

   El RMSE mejora como mucho un 1,4 % (con `k = 19`) y el MAE empeora desde
   `k = 11`, así que se mantiene el rango acordado. Ampliarlo tendría que
   acordarse con el equipo. Para reproducirlo:

   ```bash
   python -m src.evaluation.tune_knn --k 11 13 15 19 25 31 41 61 \
       --metrics manhattan --features base+humidity --output knn_tuning_extra_k.csv
   ```

## Predicciones de 2016

Con la configuración ya fijada, el modelo se entrena con todas las horas de
luz de 2014–2015 (8 645) y predice las 5 808 horas de 2016 que tiene el
dataset (242 días). El archivo se genera con:

```bash
python -m src.evaluation.tune_knn --predict
```

Escribe `results/knn_predictions.csv` y lo comprueba con las mismas funciones
que usa `score.py`. `tests/test_tune_knn.py` repite esas comprobaciones:

| Comprobación | Resultado |
|---|---|
| Columnas `timestamp_utc,prediction`, horas en punto y sin repetir | sí |
| Fechas en UTC con offset (`+00:00`), las mismas 5 808 horas del dataset | sí |
| Valores finitos dentro de [0, 1] | sí (de 0 a 0,943) |
| Noche a cero (2 661 horas) | sí |
| Cobertura de las horas de luz con potencia observada (3 147) | 100 % |

No se calcularon métricas de 2016: la comparación corresponde al issue #61, y
la configuración no se reajusta con ella. `results/` no se versiona, así que
el archivo se regenera con el comando anterior. El kNN no tiene aleatoriedad:
dos ejecuciones dieron el mismo archivo, con SHA-256
`15041907d0a5aef05c2ea705d3d5407234f9c7ef31e607b28aa47165e8b3964e` (con las
versiones de `requirements.txt`).

## Coste

Medido en un PC con Windows 11 y Python 3.15. La memoria se midió con
`tracemalloc`.

| Paso | Tiempo | Memoria máxima |
|---|---|---:|
| Entrenar con 2014–2015 (solo estandariza y guarda los datos) | ~2 ms | 2,3 MB |
| Predecir 2016 con Manhattan | 1,3–1,4 s | ~108 MB |
| Predecir 2016 con la euclidiana, como referencia | 1,2 s | ~108 MB |
| Validación completa (108 candidatos × 5 pliegues) | 3–4 min | — |

Todo el coste está en la predicción: cada hora se compara con todas las de
entrenamiento. La memoria la marcan los bloques de diferencias de `predict`
(64 filas × 8 645 horas × 11 variables, unos 49 MB cada uno), y por eso se
predice por bloques (`CHUNK_SIZE`).

## Limitaciones

- **Promedia y no extrapola.** La predicción es la media de 11 potencias
  observadas, así que nunca sale del rango del entrenamiento y es de esperar
  que suavice los extremos (picos de cielo despejado y horas muy nubladas).
  Se comprobará en el análisis de errores de la fase 4.
- **Todas las variables pesan lo mismo.** Tras estandarizar, la distancia no
  sabe que `ghi` importa más que, por ejemplo, `cloud_high`. Elegir variables
  lo mitiga, pero no lo resuelve; ponderarlas sería una mejora posible.
- **El coste crece con el entrenamiento.** Predecir es proporcional al número
  de horas de entrenamiento. Si en la evaluación final se entrena también con
  2016 (3 147 horas de luz más), predecir costará alrededor de un 36 % más.
- **Huecos en los datos.** De 2016 quedan 242 días: de enero a marzo solo 17 y
  de agosto solo 5 (`docs/data_quality.md`). La comparación de 2016 pesa poco
  el final del invierno y el verano tardío. El entrenamiento también tiene
  huecos, con 62 días descartados en 2015.
- **Rango de `k` acotado.** El error seguía bajando en `k = 11`, el máximo
  acordado (decisión 4), aunque por encima la mejora es pequeña.
