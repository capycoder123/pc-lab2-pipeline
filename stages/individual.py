import numpy as np

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class AnalisisIndividual(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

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
        resultado.individuales = individuales.reset_index()
        return resultado
