from pathlib import Path

import pandas as pd

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

COLUMNAS = ["ID", "FRAME", "X", "Y", "Z"]


class CargaExperimentos(EtapaPipeline[None, ResultadoAnalisis]):

    def ejecutar(self, entrada: None, contexto: ContextoPipeline) -> ResultadoAnalisis:
        archivos = sorted(
            a for a in contexto.ruta_entrada.iterdir()
            if a.is_file() and not a.name.startswith(".")
        )
        if not archivos:
            raise FileNotFoundError(f"No hay archivos en {contexto.ruta_entrada}")
        tablas = []
        fps: dict[str, float] = {}
        descartadas: dict[str, int] = {}
        for archivo in archivos:
            nombre, fps_archivo = self._leer_encabezado(archivo)
            fps[nombre] = contexto.fps if contexto.fps is not None else fps_archivo
            datos = pd.read_csv(
                archivo, sep=r"\s+", comment="#", header=None, names=COLUMNAS,
                on_bad_lines="warn",
            ).apply(pd.to_numeric, errors="coerce")
            descartadas[nombre] = self._contar_lineas(archivo) - len(datos)
            datos.insert(0, "experimento", nombre)
            tablas.append(datos)
            print(f"{nombre}: {len(datos)} filas, {fps[nombre]} fps")
        observaciones = pd.concat(tablas, ignore_index=True)
        return ResultadoAnalisis(
            observaciones=observaciones, fps=fps, lineas_descartadas=descartadas
        )

    def _contar_lineas(self, archivo: Path) -> int:
        with archivo.open() as arch:
            return sum(1 for linea in arch if linea.strip() and not linea.startswith("#"))

    def _leer_encabezado(self, archivo: Path) -> tuple[str, float]:
        nombre, fps = archivo.stem, None
        with archivo.open() as arch:
            for linea in arch:
                if not linea.startswith("#"):
                    break
                partes = linea[1:].split(":", 1)
                if len(partes) == 2 and partes[0].strip() == "description":
                    nombre = partes[1].strip()
                if len(partes) == 2 and partes[0].strip() == "framerate":
                    fps = float(partes[1])
        if fps is None or fps <= 0:
            raise ValueError(f"{archivo.name}: frecuencia de muestreo no válida")
        return nombre, fps
