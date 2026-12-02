import numpy as np
import pandas as pd

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class AnalisisEspacial(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        datos = resultado.observaciones
        cruces = self._cruces(datos, contexto.linea_x)
        (x0, x1), (y0, y1) = contexto.area_x, contexto.area_y
        area = (x1 - x0) * (y1 - y0)
        en_area = datos["X"].between(x0, x1, inclusive="left") & datos["Y"].between(
            y0, y1, inclusive="left"
        )
        series, flujo = [], []
        for nombre, exp in datos.groupby("experimento"):
            fps = resultado.fps[nombre]
            serie = self._serie(exp, en_area[exp.index], cruces.get(nombre), fps, area, contexto)
            series.append(serie.assign(experimento=nombre))
            flujo.append(self._flujo(nombre, exp, en_area[exp.index], cruces.get(nombre), fps, area, contexto))
            resultado.ocupacion[nombre] = self._ocupacion(exp, contexto)
        resultado.series = pd.concat(series, ignore_index=True)
        resultado.zonas = self._zonas(datos, resultado.fps, contexto.ancho_zona)
        resultado.flujo = pd.DataFrame(flujo)
        return resultado

    def _zonas(self, datos: pd.DataFrame, fps: dict[str, float], ancho: float) -> pd.DataFrame:
        clave = ["experimento", "ID"]
        conteo = (
            datos.assign(zona=np.floor(datos["X"] / ancho).astype(int))
            .groupby(clave + ["zona"]).size().rename("frames").reset_index()
        )
        zonas = conteo.groupby(clave)["zona"]
        internas = conteo[
            (conteo["zona"] > zonas.transform("min")) & (conteo["zona"] < zonas.transform("max"))
        ]
        tiempo = internas["frames"] / internas["experimento"].map(fps)
        tabla = (
            internas.assign(tiempo=tiempo, velocidad=ancho / tiempo)
            .groupby(["experimento", "zona"])
            .agg(peatones=("ID", "size"), velocidad_media=("velocidad", "mean"),
                 tiempo_medio=("tiempo", "mean"))
            .reset_index()
        )
        tabla.insert(1, "x_desde", tabla["zona"] * ancho)
        tabla.insert(2, "x_hasta", (tabla["zona"] + 1) * ancho)
        return tabla.drop(columns="zona")

    def _cruces(self, datos: pd.DataFrame, linea_x: float) -> dict[str, np.ndarray]:
        lado = datos["X"] >= linea_x
        mismo = (datos["ID"] == datos["ID"].shift()) & (
            datos["experimento"] == datos["experimento"].shift()
        )
        cambios = datos[mismo & (lado != lado.shift())]
        primeros = cambios.groupby(["experimento", "ID"])["FRAME"].first()
        return {
            nombre: np.sort(frames.to_numpy())
            for nombre, frames in primeros.groupby("experimento")
        }

    def _serie(
        self,
        exp: pd.DataFrame,
        en_area: pd.Series,
        cruces: np.ndarray | None,
        fps: float,
        area: float,
        contexto: ContextoPipeline,
    ) -> pd.DataFrame:
        inicio, fin = exp["FRAME"].min(), exp["FRAME"].max()
        largo = max(1, round(contexto.ventana_serie * fps))
        frames = np.arange(inicio, fin + 1)
        ventana_frame = (frames - inicio) // largo
        personas = (
            exp.loc[en_area, "FRAME"].value_counts().reindex(frames, fill_value=0).to_numpy()
        )
        n_ventanas = ventana_frame[-1] + 1
        duracion = np.bincount(ventana_frame, minlength=n_ventanas) / fps
        densidad = np.bincount(ventana_frame, weights=personas / area) / np.bincount(ventana_frame)

        dentro = exp[en_area & exp["v"].notna()]
        ventana_obs = (dentro["FRAME"].to_numpy() - inicio) // largo
        suma_v = np.bincount(ventana_obs, weights=dentro["v"].to_numpy(), minlength=n_ventanas)
        cuenta_v = np.bincount(ventana_obs, minlength=n_ventanas)
        velocidad = np.divide(
            suma_v, cuenta_v, out=np.full(n_ventanas, np.nan), where=cuenta_v > 0
        )
        n_cruces = np.zeros(n_ventanas)
        if cruces is not None and len(cruces):
            n_cruces = np.bincount((cruces - inicio) // largo, minlength=n_ventanas)
        flujo = n_cruces / duracion
        return pd.DataFrame({
            "tiempo_inicio": (inicio + np.arange(n_ventanas) * largo) / fps,
            "duracion": duracion,
            "densidad": densidad,
            "velocidad_media": velocidad,
            "cruces": n_cruces,
            "flujo": flujo,
            "flujo_por_ancho": flujo / contexto.ancho_corredor,
            "flujo_especifico": densidad * velocidad,
        })

    def _flujo(
        self,
        nombre: str,
        exp: pd.DataFrame,
        en_area: pd.Series,
        cruces: np.ndarray | None,
        fps: float,
        area: float,
        contexto: ContextoPipeline,
    ) -> dict[str, float]:
        if cruces is None or len(cruces) < 2:
            return {"experimento": nombre, "cruces": 0 if cruces is None else len(cruces)}
        duracion = (cruces[-1] - cruces[0]) / fps
        frames = np.arange(cruces[0], cruces[-1] + 1)
        periodo = exp["FRAME"].between(cruces[0], cruces[-1])
        personas = (
            exp.loc[en_area & periodo, "FRAME"].value_counts().reindex(frames, fill_value=0)
        )
        densidad = personas.mean() / area
        velocidad = exp.loc[en_area & periodo, "v"].mean()
        velocidad_x = exp.loc[en_area & periodo, "v_x"].mean()
        flujo = len(cruces) / duracion
        return {
            "experimento": nombre,
            "cruces": len(cruces),
            "duracion_cruces": duracion,
            "flujo": flujo,
            "flujo_por_ancho": flujo / contexto.ancho_corredor,
            "densidad_media": densidad,
            "densidad_maxima": personas.max() / area,
            "velocidad_media_area": velocidad,
            "flujo_especifico": densidad * velocidad,
            "velocidad_x_area": velocidad_x,
            "flujo_especifico_x": densidad * velocidad_x,
        }

    def _ocupacion(self, exp: pd.DataFrame, contexto: ContextoPipeline) -> dict[str, np.ndarray]:
        bordes_x = np.arange(contexto.limites_x[0], contexto.limites_x[1] + 1e-9, contexto.tamano_celda)
        bordes_y = np.arange(contexto.limites_y[0], contexto.limites_y[1] + 1e-9, contexto.tamano_celda)
        conteo, _, _ = np.histogram2d(exp["X"], exp["Y"], bins=[bordes_x, bordes_y])
        con_v = exp[exp["v"].notna()]
        suma_v, _, _ = np.histogram2d(con_v["X"], con_v["Y"], bins=[bordes_x, bordes_y], weights=con_v["v"])
        cuenta_v, _, _ = np.histogram2d(con_v["X"], con_v["Y"], bins=[bordes_x, bordes_y])
        velocidad = np.divide(suma_v, cuenta_v, out=np.full_like(suma_v, np.nan), where=cuenta_v > 0)
        return {
            "conteo": conteo,
            "velocidad": velocidad,
            "bordes_x": bordes_x,
            "bordes_y": bordes_y,
            "frames": exp["FRAME"].nunique(),
        }
