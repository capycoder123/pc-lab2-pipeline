"""Configuración de una ejecución del pipeline."""

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ContextoPipeline:
    """Contiene las opciones de ejecución y los parámetros del análisis."""

    ruta_entrada: Path
    ruta_salida: Path
    fps: float | None = None
    limites_x: tuple[float, float] = (-5.6, 4.7)
    limites_y: tuple[float, float] = (0.0, 5.0)
    ancho_corredor: float = 5.0
    linea_x: float = 0.0
    area_x: tuple[float, float] = (-1.0, 1.0)
    area_y: tuple[float, float] = (0.0, 5.0)
    ventana_serie: float = 5.0
    ventana_velocidad: float = 1.0
    ventanas_suavizado: tuple[int, ...] = (5, 25, 75)
    tamano_celda: float = 0.25
    k_vecinos: int = 10
    intervalo_modelo: float = 1.0
    fraccion_prueba: float = 0.3
    repeticiones_tiempo: int = 5
    experimentos_destacados: tuple[str, ...] = (
        "UNI_CORR_500_01",
        "UNI_CORR_500_05",
        "UNI_CORR_500_09",
    )
