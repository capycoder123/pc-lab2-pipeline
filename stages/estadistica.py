import numpy as np
import pandas as pd

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


def describir(valores: pd.Series, grupos: pd.Series) -> pd.DataFrame:
    agrupados = valores.groupby(grupos)
    tabla = agrupados.agg(
        n="count", media="mean", mediana="median", minimo="min", maximo="max",
        varianza="var", desviacion="std",
    )
    cuantiles = agrupados.quantile([0.10, 0.25, 0.75, 0.90]).unstack()
    tabla["q1"] = cuantiles[0.25]
    tabla["q3"] = cuantiles[0.75]
    tabla["iqr"] = tabla["q3"] - tabla["q1"]
    tabla["p10"] = cuantiles[0.10]
    tabla["p90"] = cuantiles[0.90]
    return tabla


class EstadisticaVelocidades(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        datos = resultado.observaciones
        individuales = resultado.individuales
        resultado.estadisticas = pd.concat([
            describir(datos["v"], datos["experimento"]).assign(unidad="observacion"),
            describir(individuales["velocidad_media"], individuales["experimento"])
            .assign(unidad="peaton"),
        ]).reset_index(names="experimento")
        resultado.atipicos = self._atipicos(datos)
        resultado.suavizado = self._suavizar(datos, contexto.ventanas_suavizado)
        return resultado

    def _atipicos(self, datos: pd.DataFrame) -> pd.DataFrame:
        cuartiles = datos.groupby("experimento")["v"].quantile([0.25, 0.75]).unstack()
        q1 = datos["experimento"].map(cuartiles[0.25])
        q3 = datos["experimento"].map(cuartiles[0.75])
        inferior = q1 - 1.5 * (q3 - q1)
        superior = q3 + 1.5 * (q3 - q1)
        datos["atipico"] = np.select(
            [datos["v"] < inferior, datos["v"] > superior], ["bajo", "alto"], "normal"
        )
        trayectoria = datos.groupby(["experimento", "ID"])["t"]
        borde = (
            (datos["t"] - trayectoria.transform("min") < 1.0)
            | (trayectoria.transform("max") - datos["t"] < 1.0)
        )
        alto = datos["atipico"] == "alto"
        bajo = datos["atipico"] == "bajo"
        con_v = datos["v"].notna()
        tabla = pd.DataFrame({
            "limite_inferior": inferior.groupby(datos["experimento"]).first(),
            "limite_superior": superior.groupby(datos["experimento"]).first(),
            "observaciones": con_v.groupby(datos["experimento"]).sum(),
            "atipicos_bajos": bajo.groupby(datos["experimento"]).sum(),
            "atipicos_altos": alto.groupby(datos["experimento"]).sum(),
            "peatones_con_atipicos": datos[alto | bajo].groupby("experimento")["ID"].nunique(),
            "altos_sobre_2.5_m_s": (datos["v"] > 2.5).groupby(datos["experimento"]).sum(),
            "altos_en_borde_1s": (alto & borde).groupby(datos["experimento"]).sum(),
        }).fillna(0)
        tabla["porcentaje_atipicos"] = 100 * (
            tabla["atipicos_bajos"] + tabla["atipicos_altos"]
        ) / tabla["observaciones"]
        tabla["v_maxima"] = datos.groupby("experimento")["v"].max()
        return tabla.reset_index(names="experimento")

    def _suavizar(self, datos: pd.DataFrame, ventanas: tuple[int, ...]) -> pd.DataFrame:
        grupos = datos.groupby(["experimento", "ID"], sort=False)["v"]
        filas = []
        for k in ventanas:
            columna = f"v_media_{k}"
            datos[columna] = grupos.rolling(k).mean().droplevel([0, 1])
            diferencia = datos["v"] - datos[columna]
            por_trayectoria = datos.groupby(["experimento", "ID"], sort=False)
            resumen = pd.DataFrame({
                "desviacion_original": por_trayectoria["v"].std().groupby("experimento").mean(),
                "desviacion_suavizada": por_trayectoria[columna].std().groupby("experimento").mean(),
                "rmse_respecto_original": np.sqrt(
                    (diferencia ** 2).groupby(datos["experimento"]).mean()
                ),
                "valores_perdidos": datos[columna].isna().groupby(datos["experimento"]).sum()
                - datos["v"].isna().groupby(datos["experimento"]).sum(),
            })
            filas.append(resumen.assign(ventana_frames=k))
        return pd.concat(filas).reset_index(names="experimento")
