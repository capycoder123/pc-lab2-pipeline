import numpy as np
import pandas as pd

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

CLAVE = ["experimento", "ID"]


class PreparacionTrayectorias(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        datos, validacion = self._validar(resultado.observaciones, contexto)
        fps = datos["experimento"].map(resultado.fps).to_numpy()
        datos["t"] = datos["FRAME"] / fps
        self._derivar(datos, fps)
        self._velocidad_centrada(datos, fps, contexto.ventana_velocidad)
        validacion.insert(1, "lineas_mal_formadas", pd.Series(resultado.lineas_descartadas))
        validacion["fps"] = pd.Series(resultado.fps)
        resultado.observaciones = datos
        resultado.validacion = validacion.reset_index(names="experimento")
        print(resultado.validacion.to_string(index=False))
        return resultado

    def _validar(
        self, datos: pd.DataFrame, contexto: ContextoPipeline
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        previo = datos.shift(1)
        mismo_exp = datos["experimento"] == previo["experimento"]
        marcas = pd.DataFrame({
            "experimento": datos["experimento"],
            "fuera_de_orden": mismo_exp & (
                (datos["ID"] < previo["ID"])
                | ((datos["ID"] == previo["ID"]) & (datos["FRAME"] < previo["FRAME"]))
            ),
            "no_numericas": ~np.isfinite(datos[["ID", "FRAME", "X", "Y", "Z"]]).all(axis=1),
            "duplicadas": datos.duplicated(["experimento", "ID", "FRAME"]),
            "fuera_de_limites": ~(
                datos["X"].between(*contexto.limites_x)
                & datos["Y"].between(*contexto.limites_y)
            ),
        })
        validacion = marcas.groupby("experimento").sum()
        validacion.insert(0, "filas", marcas.groupby("experimento").size())

        excluir = marcas[["no_numericas", "duplicadas", "fuera_de_limites"]].any(axis=1)
        limpios = datos[~excluir].astype({"ID": int, "FRAME": int})
        limpios = limpios.sort_values(["experimento", "ID", "FRAME"])
        largo = limpios.groupby(CLAVE)["FRAME"].transform("size")
        validacion["peatones"] = limpios.groupby("experimento")["ID"].nunique()
        validacion["peatones_cortos"] = (
            limpios[largo < 2].groupby("experimento")["ID"].nunique()
        )
        limpios = limpios[largo >= 2].reset_index(drop=True)

        salto = limpios.groupby(CLAVE)["FRAME"].diff()
        validacion["saltos_de_frame"] = (salto > 1).groupby(limpios["experimento"]).sum()
        validacion["frames_faltantes"] = (
            (salto - 1).clip(lower=0).groupby(limpios["experimento"]).sum()
        )
        validacion["intervalos_invalidos"] = (
            (salto <= 0).groupby(limpios["experimento"]).sum()
        )
        validacion["filas_validas"] = limpios.groupby("experimento").size()
        return limpios, validacion.fillna(0).astype(int)

    def _derivar(self, datos: pd.DataFrame, fps: np.ndarray) -> None:
        x = datos["X"].to_numpy()
        y = datos["Y"].to_numpy()
        frame = datos["FRAME"].to_numpy()
        trayectoria = datos.groupby(CLAVE, sort=False).ngroup().to_numpy()
        siguiente = trayectoria[1:] == trayectoria[:-1]

        d = np.full(len(datos), np.nan)
        avance = np.full(len(datos), np.nan)
        avance[:-1] = np.where(siguiente, np.abs(np.diff(x)), np.nan)
        dt = np.full(len(datos), np.nan)
        d[:-1] = np.where(siguiente, np.hypot(np.diff(x), np.diff(y)), np.nan)
        dt[:-1] = np.where(siguiente, np.diff(frame) / fps[:-1], np.nan)
        v = d / dt
        t_v = datos["t"].to_numpy() + dt / 2

        a = np.full(len(datos), np.nan)
        a[:-1] = np.diff(v) / np.diff(t_v)
        t_a = np.full(len(datos), np.nan)
        t_a[:-1] = (t_v[:-1] + t_v[1:]) / 2

        datos["d"] = d
        datos["dt"] = dt
        datos["v"] = v
        datos["v_x"] = avance / dt
        datos["t_v"] = t_v
        datos["a"] = a
        datos["t_a"] = np.where(np.isnan(a), np.nan, t_a)

    def _velocidad_centrada(
        self, datos: pd.DataFrame, fps: np.ndarray, ventana: float
    ) -> None:
        datos["v_centrada"] = np.nan
        for valor in np.unique(fps):
            filas = fps == valor
            m = max(1, round(valor * ventana / 2))
            grupos = datos[filas].groupby(CLAVE, sort=False)[["X", "Y", "FRAME"]]
            adelante, atras = grupos.shift(-m), grupos.shift(m)
            distancia = np.hypot(adelante["X"] - atras["X"], adelante["Y"] - atras["Y"])
            tiempo = (adelante["FRAME"] - atras["FRAME"]) / valor
            datos.loc[filas, "v_centrada"] = distancia / tiempo
