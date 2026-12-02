from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline
from stages.modelado import ModeloLineal, ModeloWeidmann


def etiqueta(nombre: str) -> str:
    return "Exp. " + nombre.rsplit("_", 1)[-1]


def medias_por_tramo(x: pd.Series, y: pd.Series, bordes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tramos = pd.cut(x, bordes)
    medias = y.groupby(tramos, observed=True).mean()
    centros = np.array([t.mid for t in medias.index])
    return centros, medias.to_numpy()


class Visualizacion(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        carpeta = contexto.ruta_salida / "graficos"
        carpeta.mkdir(parents=True, exist_ok=True)
        destacados = [
            e for e in contexto.experimentos_destacados if e in resultado.fps
        ] or sorted(resultado.fps)[:3]
        graficos = [
            ("01_trayectorias.png", self._trayectorias),
            ("02_histograma_velocidades.png", self._histogramas),
            ("03_caja_velocidades.png", self._cajas),
            ("04_serie_velocidad.png", self._serie_velocidad),
            ("05_mapa_calor.png", self._mapas),
            ("06_espaciamiento_velocidad.png", self._espaciamiento),
            ("07_residuos.png", self._residuos),
            ("08_flujo_densidad.png", self._flujo),
        ]
        for nombre, funcion in graficos:
            figura = funcion(resultado, contexto, destacados)
            self._guardar(figura, carpeta / nombre)
        return resultado

    def _guardar(self, figura: plt.Figure, ruta: Path) -> None:
        figura.savefig(ruta, dpi=150, bbox_inches="tight")
        plt.close(figura)
        print(f"Gráfico guardado: {ruta}")

    def _trayectorias(self, resultado, contexto, destacados) -> plt.Figure:
        figura, ejes = plt.subplots(len(destacados), 1, figsize=(9, 3.2 * len(destacados)), layout="constrained")
        ejes = np.atleast_1d(ejes)
        generador = np.random.default_rng(0)
        (x0, x1), (y0, y1) = contexto.area_x, contexto.area_y
        for eje, nombre in zip(ejes, destacados):
            datos = resultado.observaciones[resultado.observaciones["experimento"] == nombre]
            ids = datos["ID"].unique()
            muestra = generador.choice(ids, size=min(60, len(ids)), replace=False)
            for _, tray in datos[datos["ID"].isin(muestra)].groupby("ID"):
                eje.plot(tray["X"], tray["Y"], lw=0.6, alpha=0.7)
            eje.axvline(contexto.linea_x, color="k", ls="--", lw=1, label="Línea de flujo")
            eje.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=1.2,
                                    label="Área de densidad"))
            avance = (datos.groupby("ID")["X"].last() > datos.groupby("ID")["X"].first()).mean() > 0.5
            sentido = "avance hacia +X →" if avance else "← avance hacia −X"
            eje.set_title(f"{etiqueta(nombre)}: {len(muestra)} de {len(ids)} peatones ({sentido})")
            eje.set_ylabel("Y (m)")
            eje.set_xlim(*contexto.limites_x)
            eje.set_ylim(*contexto.limites_y)
            eje.set_aspect("equal")
            eje.set_xlabel("X (m)")
            eje.legend(loc="upper right", fontsize=7)
        figura.suptitle("Trayectorias espaciales")
        return figura

    def _histogramas(self, resultado, contexto, destacados) -> plt.Figure:
        figura, (eje_obs, eje_peaton) = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
        bordes = np.linspace(0, 2.5, 51)
        for nombre in destacados:
            obs = resultado.observaciones.loc[resultado.observaciones["experimento"] == nombre, "v"]
            peaton = resultado.individuales.loc[
                resultado.individuales["experimento"] == nombre, "velocidad_media"
            ]
            eje_obs.hist(obs.dropna(), bins=bordes, density=True, histtype="step", lw=1.5, label=etiqueta(nombre))
            eje_peaton.hist(peaton, bins=bordes, density=True, histtype="step", lw=1.5, label=etiqueta(nombre))
        eje_obs.set_title("Rapidez instantánea (entre frames consecutivos)")
        eje_peaton.set_title("Velocidad media por peatón")
        for eje in (eje_obs, eje_peaton):
            eje.set_xlabel("Velocidad (m/s)")
            eje.set_ylabel("Densidad de probabilidad (s/m)")
            eje.legend()
        figura.suptitle("Distribución de velocidades (eje recortado en 2.5 m/s)")
        return figura

    def _cajas(self, resultado, contexto, destacados) -> plt.Figure:
        figura, eje = plt.subplots(figsize=(11, 4.5), layout="constrained")
        grupos = resultado.observaciones.dropna(subset=["v"]).groupby("experimento")["v"]
        nombres = list(grupos.groups)
        eje.boxplot([g.to_numpy() for _, g in grupos], tick_labels=[etiqueta(n) for n in nombres],
                    whis=1.5, flierprops={"marker": ".", "markersize": 1, "alpha": 0.2})
        eje.set_ylim(0, 3)
        eje.set_ylabel("Rapidez instantánea (m/s)")
        eje.set_xlabel("Experimento")
        eje.set_title("Rapidez por experimento (bigotes: 1.5·IQR, puntos: atípicos; eje recortado en 3 m/s)")
        return figura

    def _serie_velocidad(self, resultado, contexto, destacados) -> plt.Figure:
        elegidos = [destacados[len(destacados) // 2], destacados[-1]]
        figura, ejes = plt.subplots(len(elegidos), 1, figsize=(11, 3.6 * len(elegidos)), layout="constrained")
        for eje, nombre in zip(np.atleast_1d(ejes), elegidos):
            individuales = resultado.individuales[resultado.individuales["experimento"] == nombre]
            fila = individuales.iloc[(individuales["tiempo_total"] - individuales["tiempo_total"].median()).abs().argmin()]
            tray = resultado.observaciones[
                (resultado.observaciones["experimento"] == nombre)
                & (resultado.observaciones["ID"] == fila["ID"])
            ]
            eje.plot(tray["t_v"], tray["v"], color="0.6", lw=0.8, label="Original")
            fps = resultado.fps[nombre]
            for k in contexto.ventanas_suavizado:
                eje.plot(tray["t_v"], tray[f"v_media_{k}"], lw=1.4, label=f"Media móvil k={k} ({k / fps:.1f} s)")
            eje.set_title(f"{etiqueta(nombre)}, peatón {int(fila['ID'])}")
            eje.set_xlabel("Tiempo (s)")
            eje.set_ylabel("Rapidez (m/s)")
            eje.legend(fontsize=8)
        figura.suptitle("Serie temporal de rapidez: señal original y suavizada")
        return figura

    def _mapas(self, resultado, contexto, destacados) -> plt.Figure:
        figura, ejes = plt.subplots(2, len(destacados), figsize=(5 * len(destacados), 5.2), squeeze=False, layout="constrained")
        for columna, nombre in enumerate(destacados):
            mapa = resultado.ocupacion[nombre]
            extension = [mapa["bordes_x"][0], mapa["bordes_x"][-1], mapa["bordes_y"][0], mapa["bordes_y"][-1]]
            conteo = ejes[0, columna].imshow(mapa["conteo"].T, origin="lower", extent=extension, cmap="viridis", aspect="equal")
            figura.colorbar(conteo, ax=ejes[0, columna], label="Observaciones acumuladas", shrink=0.8)
            velocidad = ejes[1, columna].imshow(mapa["velocidad"].T, origin="lower", extent=extension,
                                                cmap="plasma", aspect="equal", vmin=0, vmax=1.8)
            figura.colorbar(velocidad, ax=ejes[1, columna], label="Rapidez media (m/s)", shrink=0.8)
            ejes[0, columna].set_title(f"{etiqueta(nombre)}: frecuencia acumulada")
            ejes[1, columna].set_title(f"{etiqueta(nombre)}: rapidez media por celda")
            for eje in ejes[:, columna]:
                eje.set_xlabel("X (m)")
                eje.set_ylabel("Y (m)")
        figura.suptitle(f"Ocupación espacial (celdas de {contexto.tamano_celda} m)")
        return figura

    def _parametros(self, resultado: ResultadoAnalisis, modelo: str) -> np.ndarray:
        tabla = resultado.parametros
        return tabla[(tabla["alcance"] == "todos") & (tabla["modelo"] == modelo)]["valor"].to_numpy()

    def _espaciamiento(self, resultado, contexto, destacados) -> plt.Figure:
        pares = resultado.pares
        figura, eje = plt.subplots(figsize=(9, 5.5), layout="constrained")
        hb = eje.hexbin(pares["s10"], pares["v"], gridsize=70, bins="log", cmap="Greys", extent=(0.4, 3.0, 0, 2.5))
        figura.colorbar(hb, ax=eje, label="Pares (escala log)")
        bordes = np.arange(0.4, 3.01, 0.1)
        centros, medias = medias_por_tramo(pares["s10"], pares["v"], bordes)
        eje.plot(centros, medias, "o", color="k", ms=4, label="Media por tramo de 0.1 m")
        s = np.linspace(0.4, 3.0, 300)
        lineal, weidmann = self._parametros(resultado, "lineal"), self._parametros(resultado, "weidmann")
        eje.plot(s, ModeloLineal.funcion(s, *lineal), color="tab:blue", lw=2,
                 label=f"Lineal: a={lineal[0]:.2f}, b={lineal[1]:.2f}")
        eje.plot(s, ModeloWeidmann.funcion(s, *weidmann), color="tab:red", lw=2,
                 label=f"Weidmann: v0={weidmann[0]:.2f}, T={weidmann[1]:.2f}, ℓ={weidmann[2]:.2f}")
        eje.set_xlim(0.4, 3.0)
        eje.set_ylim(-0.1, 2.5)
        eje.set_xlabel("Espaciamiento medio a los 10 vecinos más cercanos, s̄10 (m)")
        eje.set_ylabel("Rapidez (m/s)")
        eje.set_title("Espaciamiento frente a velocidad y modelos ajustados (todos los experimentos)")
        eje.legend(loc="upper left", fontsize=8)
        return figura

    def _residuos(self, resultado, contexto, destacados) -> plt.Figure:
        pares = resultado.pares
        figura, ejes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True, sharey=True, layout="constrained")
        bordes = np.arange(0.4, 3.01, 0.1)
        filas = [("Ajuste con todos los experimentos", "residuo_{}"),
                 ("Predicción con el experimento excluido", "v_{}_validacion")]
        for fila, (etiqueta_fila, columna) in enumerate(filas):
            for eje, modelo, titulo in zip(ejes[fila], ("lineal", "weidmann"), ("Modelo lineal", "Modelo de Weidmann")):
                valores = pares[columna.format(modelo)]
                residuo = valores if fila == 0 else pares["v"] - valores
                eje.hexbin(pares["s10"], residuo, gridsize=70, bins="log", cmap="Greys", extent=(0.4, 3.0, -1.5, 1.5))
                centros, medias = medias_por_tramo(pares["s10"], residuo, bordes)
                eje.plot(centros, medias, "o-", color="tab:red", ms=3, label="Residuo medio por tramo")
                eje.axhline(0, color="k", lw=1)
                eje.set_title(f"{titulo}: {etiqueta_fila.lower()}")
                eje.set_xlim(0.4, 3.0)
                eje.set_ylim(-1.5, 1.5)
                eje.legend(fontsize=8)
            ejes[fila, 0].set_ylabel("Residuo v − v̂ (m/s)")
        for eje in ejes[1]:
            eje.set_xlabel("s̄10 (m)")
        figura.suptitle("Residuos frente al espaciamiento medio")
        return figura

    def _flujo(self, resultado, contexto, destacados) -> plt.Figure:
        series = resultado.series
        figura, ejes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
        colores = plt.cm.tab10(np.arange(series["experimento"].nunique()))
        for color, (nombre, serie) in zip(colores, series.groupby("experimento")):
            serie = serie[serie["duracion"] >= contexto.ventana_serie * 0.99]
            t = serie["tiempo_inicio"] - serie["tiempo_inicio"].min()
            ejes[0, 0].plot(t, serie["densidad"], color=color, label=etiqueta(nombre))
            ejes[0, 1].plot(t, serie["velocidad_media"], color=color)
            ejes[1, 0].plot(t, serie["flujo"], color=color)
            ejes[1, 1].scatter(serie["densidad"], serie["flujo_especifico"], color=color, s=10, label=etiqueta(nombre))
            ejes[1, 1].scatter(serie["densidad"], serie["flujo_por_ancho"], color=color, s=10, marker="x")
        ejes[0, 0].set_ylabel("Densidad ρ (personas/m²)")
        ejes[0, 1].set_ylabel("Rapidez media en el área (m/s)")
        ejes[1, 0].set_ylabel("Flujo de cruce J (personas/s)")
        for eje in (ejes[0, 0], ejes[0, 1], ejes[1, 0]):
            eje.set_xlabel("Tiempo desde el inicio del experimento (s)")
        ejes[0, 0].legend(fontsize=7, ncol=3)
        ejes[0, 0].set_title(f"Densidad en el área de medición (ventanas de {contexto.ventana_serie:g} s)")
        ejes[0, 1].set_title("Rapidez media en el área de medición")
        ejes[1, 0].set_title(f"Flujo de cruce en x = {contexto.linea_x:g} m")
        ejes[1, 1].set_xlabel("Densidad ρ (personas/m²)")
        ejes[1, 1].set_ylabel("Flujo específico (personas/(m·s))")
        ejes[1, 1].set_title("Diagrama fundamental: ● q = ρ·v,  × J/b")
        ejes[1, 1].legend(fontsize=7, ncol=3)
        figura.suptitle("Flujo, densidad y velocidad en el tiempo")
        return figura
