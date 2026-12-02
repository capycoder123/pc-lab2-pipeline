from timeit import repeat

import numpy as np
import pandas as pd

from models.observacion import Observacion
from models.resultado_analisis import ResultadoAnalisis
from models.trayectoria import Trayectoria
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


def distancias_vectorizadas(
    trayectoria: np.ndarray, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    inicios = np.flatnonzero(np.r_[True, trayectoria[1:] != trayectoria[:-1]])
    pasos = np.hypot(np.diff(x), np.diff(y))
    pasos[trayectoria[1:] != trayectoria[:-1]] = 0.0
    return np.add.reduceat(np.r_[0.0, pasos], inicios)


class ComparacionImplementaciones(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        filas = []
        for nombre, datos in resultado.observaciones.groupby("experimento"):
            trayectorias = self._trayectorias_lab1(datos)
            ids = datos["ID"].to_numpy()
            x = datos["X"].to_numpy()
            y = datos["Y"].to_numpy()

            bucle = np.array([t.calcular_distancia_total() for t in trayectorias])
            vector = distancias_vectorizadas(ids, x, y)
            tiempos_bucle = repeat(
                lambda: [t.calcular_distancia_total() for t in trayectorias],
                number=1, repeat=contexto.repeticiones_tiempo,
            )
            tiempos_vector = repeat(
                lambda: distancias_vectorizadas(ids, x, y),
                number=1, repeat=contexto.repeticiones_tiempo,
            )
            individuales = resultado.individuales[resultado.individuales["experimento"] == nombre]
            filas.append({
                "experimento": nombre,
                "observaciones": len(datos),
                "peatones": len(trayectorias),
                "repeticiones": contexto.repeticiones_tiempo,
                "mediana_bucle_s": np.median(tiempos_bucle),
                "mediana_numpy_s": np.median(tiempos_vector),
                "aceleracion": np.median(tiempos_bucle) / np.median(tiempos_vector),
                "max_diferencia_m": np.max(np.abs(bucle - vector)),
                "max_diferencia_pandas_m": np.max(
                    np.abs(bucle - individuales["distancia_total"].to_numpy())
                ),
                "consistente": bool(
                    np.allclose(bucle, vector)
                    and np.allclose(bucle, individuales["distancia_total"])
                ),
            })
        resultado.implementaciones = pd.DataFrame(filas)
        print(resultado.implementaciones.to_string(index=False))
        return resultado

    def _trayectorias_lab1(self, datos: pd.DataFrame) -> list[Trayectoria]:
        return [
            Trayectoria(int(id_peaton), [
                Observacion(int(id_peaton), int(f), float(x), float(y), float(z))
                for f, x, y, z in zip(grupo["FRAME"], grupo["X"], grupo["Y"], grupo["Z"])
            ])
            for id_peaton, grupo in datos.groupby("ID")
        ]
