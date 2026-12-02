from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ResultadoAnalisis:
    observaciones: pd.DataFrame
    fps: dict[str, float]
    lineas_descartadas: dict[str, int] = field(default_factory=dict)
    validacion: pd.DataFrame | None = None
    individuales: pd.DataFrame | None = None
    implementaciones: pd.DataFrame | None = None
    estadisticas: pd.DataFrame | None = None
    atipicos: pd.DataFrame | None = None
    suavizado: pd.DataFrame | None = None
    series: pd.DataFrame | None = None
    flujo: pd.DataFrame | None = None
    zonas: pd.DataFrame | None = None
    ocupacion: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    pares: pd.DataFrame | None = None
    parametros: pd.DataFrame | None = None
    metricas: pd.DataFrame | None = None
    resumen: pd.DataFrame | None = None
