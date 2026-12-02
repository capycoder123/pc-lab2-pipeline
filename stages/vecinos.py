import numpy as np
from scipy.spatial import cKDTree

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class EspaciamientoVecinos(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        datos = resultado.observaciones
        k = contexto.k_vecinos
        orden = datos.sort_values(["experimento", "FRAME"]).index.to_numpy()
        clave = datos.loc[orden, ["experimento", "FRAME"]]
        cortes = np.flatnonzero(
            (clave["FRAME"].to_numpy()[1:] != clave["FRAME"].to_numpy()[:-1])
            | (clave["experimento"].to_numpy()[1:] != clave["experimento"].to_numpy()[:-1])
        ) + 1
        posiciones = datos.loc[orden, ["X", "Y"]].to_numpy()
        espaciamiento = np.full(len(datos), np.nan)
        radio = np.full(len(datos), np.nan)
        for filas in np.split(np.arange(len(orden)), cortes):
            if len(filas) <= k:
                continue
            puntos = posiciones[filas]
            distancias, _ = cKDTree(puntos).query(puntos, k=k + 1)
            espaciamiento[orden[filas]] = distancias[:, 1:].mean(axis=1)
            radio[orden[filas]] = distancias[:, k]

        x_min, x_max = contexto.limites_x
        x = datos["X"].to_numpy()
        datos["s10"] = espaciamiento
        datos["radio_k"] = radio
        datos["s10_valido"] = (x - radio >= x_min) & (x + radio <= x_max)
        return resultado
