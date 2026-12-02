import numpy as np
import pandas as pd

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class AnalisisIndividual(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def __init__(self, umbral_velocidad: float = 0.1, duracion_minima: float = 1.0) -> None:
        self.umbral_velocidad = umbral_velocidad
        self.duracion_minima = duracion_minima

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        individuales = resultado.observaciones.groupby(["experimento", "ID"]).agg(
            observaciones=("FRAME", "size"),
            t_inicial=("t", "first"),
            t_final=("t", "last"),
            x_inicial=("X", "first"),
            y_inicial=("Y", "first"),
            x_final=("X", "last"),
            y_final=("Y", "last"),
            distancia_total=("d", "sum"),
            velocidad_maxima=("v", "max"),
        )
        individuales["tiempo_total"] = individuales["t_final"] - individuales["t_inicial"]
        individuales["desplazamiento"] = np.hypot(
            individuales["x_final"] - individuales["x_inicial"],
            individuales["y_final"] - individuales["y_inicial"],
        )
        individuales["velocidad_media"] = (
            individuales["distancia_total"] / individuales["tiempo_total"]
        )
        individuales["eficiencia"] = (
            individuales["desplazamiento"] / individuales["distancia_total"]
        )
        individuales = individuales.join(self._detenciones(resultado))
        individuales["porcentaje_detenido"] = (
            100 * individuales["tiempo_detenido"] / individuales["tiempo_total"]
        )
        resultado.individuales = individuales.reset_index()
        return resultado

    def _detenciones(self, resultado: ResultadoAnalisis) -> pd.DataFrame:
        datos = resultado.observaciones
        clave = ["experimento", "ID"]
        detenido = datos["v_centrada"] < self.umbral_velocidad
        tramo = (detenido != detenido.groupby([datos[c] for c in clave]).shift()).cumsum()
        fps = datos["experimento"].map(resultado.fps)
        tramos = (
            pd.DataFrame({"experimento": datos["experimento"], "ID": datos["ID"],
                          "tramo": tramo, "frame": datos["FRAME"], "fps": fps})[detenido]
            .groupby(clave + ["tramo"])
            .agg(inicio=("frame", "min"), fin=("frame", "max"), fps=("fps", "first"))
        )
        tramos["duracion"] = (tramos["fin"] - tramos["inicio"]) / tramos["fps"]
        tramos = tramos[tramos["duracion"] >= self.duracion_minima]
        resumen = tramos.groupby(clave).agg(
            cantidad_detenciones=("duracion", "size"), tiempo_detenido=("duracion", "sum")
        )
        indice = datos.groupby(clave).size().index
        return resumen.reindex(indice, fill_value=0)
