# pc-lab2-pipeline

Pipeline del Laboratorio 2 de Programación Científica: análisis numérico y modelado de dinámica peatonal. Extiende el pipeline del Laboratorio 1 con NumPy, Pandas, Matplotlib y SciPy.

Integrantes: Sebastián Bonilla, Paulo Araya, Andrés Rojas.

## Requisitos

- Linux con Python 3.12 (`python3 --version`), que es la versión con la que se probó.
- Dependencias en `requirements.txt` (versiones fijas): NumPy, Pandas, SciPy y Matplotlib.

## Instalación

Desde la carpeta raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecución

```bash
python3 main.py --input ./data --output ./results
```

| Opción | Descripción | Valor por defecto |
| --- | --- | --- |
| `--input` | Carpeta con los archivos de trayectorias | `./data` |
| `--output` | Carpeta de salida | `./results` |
| `--fps` | Reemplaza la frecuencia de muestreo indicada en cada archivo | la del archivo |
| `--k` | Vecinos usados para el espaciamiento medio | `10` |
| `--repeticiones` | Repeticiones de la medición de tiempos | `5` |

Cada archivo de `data/` es un experimento. Su encabezado indica el nombre (`# description:`) y la frecuencia de muestreo (`# framerate:`), y luego viene una fila por observación con las columnas `PersID Frame X Y Z`. Los archivos entregados indican 25 fps, y ese valor es el que se usa salvo que se pase `--fps`.

La ejecución completa tarda alrededor de un minuto y no requiere pasos manuales. Los demás parámetros (línea de flujo, área de densidad, ventanas, tamaño de celda, límites del corredor) están en `pipeline/contexto.py` y se guardan en `results/configuracion.json` en cada ejecución.

## Etapas

| Etapa | Archivo | Qué hace |
| --- | --- | --- |
| Carga | `stages/carga.py` | Lee los archivos a un DataFrame de Pandas |
| Preparación | `stages/preparacion.py` | Valida (orden, duplicados, frames faltantes, límites, peatones con una sola observación) y calcula con NumPy distancia, Δt, rapidez, instante medio y variación de rapidez |
| Análisis individual | `stages/individual.py` | Indicadores por peatón y detenciones (del Laboratorio 1) con `groupby` |
| Comparación de implementaciones | `stages/implementaciones.py` | Compara la distancia total del Laboratorio 1 (bucle sobre `Trayectoria`) con la versión vectorizada |
| Estadística | `stages/estadistica.py` | Estadística descriptiva, atípicos por IQR y media móvil por trayectoria |
| Análisis espacial | `stages/espacial.py` | Flujo de cruce, densidad, flujo específico q = ρv, series temporales, zonas (del Laboratorio 1) y mapas de ocupación |
| Espaciamiento | `stages/vecinos.py` | Espaciamiento medio a los 10 vecinos más cercanos con `cKDTree` |
| Modelado | `stages/modelado.py` | Ajuste lineal y de Weidmann con `curve_fit`, errores estándar, IC 95 % y validación dejando fuera un experimento a la vez |
| Comparación | `stages/colectivo.py` | Resumen por experimento |
| Exportación y gráficos | `stages/exportacion.py`, `stages/visualizacion.py` | CSV, configuración y PNG |

`models/trayectoria.py` y `models/observacion.py` son las clases del Laboratorio 1; se mantienen para comparar ambas implementaciones.

## Resultados

| Archivo | Contenido |
| --- | --- |
| `validacion.csv` | Controles de calidad por experimento |
| `procesados/*.csv.gz` | Observaciones validadas con las columnas derivadas, una por experimento |
| `indicadores_peatones.csv` | Indicadores por peatón |
| `comparacion_implementaciones.csv` | Tiempos (mediana de varias repeticiones) y diferencias entre implementaciones |
| `estadisticas_velocidad.csv` | Media, mediana, extremos, varianza, desviación, cuartiles, IQR, P10 y P90 por experimento, por observación y por peatón |
| `atipicos.csv` | Límites IQR y caracterización de los atípicos |
| `suavizado.csv` | Efecto de cada ventana de media móvil |
| `series_tiempo.csv` | Densidad, rapidez, flujo de cruce y flujo específico en ventanas de 5 s |
| `flujo_densidad.csv` | Flujo y densidad de cada experimento |
| `resultados_zonas.csv` | Peatones, rapidez y tiempo medio en tramos de 1 m del corredor |
| `ocupacion_celdas.csv` | Observaciones y rapidez media por celda |
| `pares_modelo.csv` | Pares (s̄10, v), predicciones, residuos y predicciones con el experimento excluido |
| `parametros_modelos.csv` | Parámetros, errores estándar e IC 95 % |
| `metricas_modelos.csv` | MSE, RMSE y R² en el ajuste y con el experimento excluido |
| `resumen_experimentos.csv` | Comparación entre experimentos |
| `graficos/*.png` | Las ocho visualizaciones pedidas |
