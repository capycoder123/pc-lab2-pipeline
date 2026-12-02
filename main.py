import argparse
from pathlib import Path
from typing import Sequence

from pipeline.contexto import ContextoPipeline
from pipeline.pipeline import Pipeline
from stages import (
    AnalisisEspacial,
    AnalisisIndividual,
    CargaExperimentos,
    ComparacionExperimentos,
    ComparacionImplementaciones,
    EspaciamientoVecinos,
    EstadisticaVelocidades,
    ExportacionResultados,
    ModeladoEspaciamiento,
    PreparacionTrayectorias,
    Visualizacion,
)


def crear_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Análisis numérico y modelado de dinámica peatonal."
    )
    parser.add_argument("--input", type=Path, default=Path("./data"),
                        help="Directorio con los archivos de trayectorias (por defecto: ./data).")
    parser.add_argument("--output", type=Path, default=Path("./results"),
                        help="Directorio de salida (por defecto: ./results).")
    parser.add_argument("--fps", type=float, default=None,
                        help="Reemplaza la frecuencia de muestreo indicada en los archivos.")
    parser.add_argument("--k", type=int, default=10,
                        help="Cantidad de vecinos para el espaciamiento medio (por defecto: 10).")
    parser.add_argument("--fraccion-prueba", type=float, default=0.3,
                        help="Fracción final de cada experimento reservada para evaluar los modelos.")
    parser.add_argument("--repeticiones", type=int, default=5,
                        help="Repeticiones para medir tiempos de ejecución (por defecto: 5).")
    return parser


def main(argumentos: Sequence[str] | None = None) -> int:
    configuracion = crear_parser().parse_args(argumentos)
    if not configuracion.input.is_dir():
        print(f"No existe el directorio de entrada: {configuracion.input}")
        return 1
    contexto = ContextoPipeline(
        ruta_entrada=configuracion.input,
        ruta_salida=configuracion.output,
        fps=configuracion.fps,
        k_vecinos=configuracion.k,
        fraccion_prueba=configuracion.fraccion_prueba,
        repeticiones_tiempo=configuracion.repeticiones,
    )
    etapas = [
        CargaExperimentos(),
        PreparacionTrayectorias(),
        AnalisisIndividual(),
        ComparacionImplementaciones(),
        EstadisticaVelocidades(),
        AnalisisEspacial(),
        EspaciamientoVecinos(),
        ModeladoEspaciamiento(),
        ComparacionExperimentos(),
        ExportacionResultados(),
        Visualizacion(),
    ]
    return 0 if Pipeline(etapas).ejecutar(contexto) else 1


if __name__ == "__main__":
    raise SystemExit(main())
