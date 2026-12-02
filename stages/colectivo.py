import numpy as np
import pandas as pd

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class ComparacionExperimentos(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        est = resultado.estadisticas.set_index(["unidad", "experimento"])
        obs, peaton = est.loc["observacion"], est.loc["peaton"]
        validos = resultado.observaciones[resultado.observaciones["s10_valido"]]
        individuales = resultado.individuales.groupby("experimento")
        resumen = pd.DataFrame({
            "peatones": peaton["n"],
            "sentido": individuales.apply(
                lambda d: "+X" if (d["x_final"] > d["x_inicial"]).mean() > 0.5 else "-X",
                include_groups=False,
            ),
            "v_media_obs": obs["media"],
            "v_mediana_obs": obs["mediana"],
            "v_desviacion_obs": obs["desviacion"],
            "v_iqr_obs": obs["iqr"],
            "v_media_peaton": peaton["media"],
            "s10_medio": validos.groupby("experimento")["s10"].mean(),
            "s10_mediana": validos.groupby("experimento")["s10"].median(),
            "porcentaje_con_detencion": 100 * individuales["cantidad_detenciones"].apply(
                lambda c: (c > 0).mean()
            ),
        })
        resumen = resumen.join(resultado.flujo.set_index("experimento")[
            ["densidad_media", "flujo", "flujo_por_ancho", "flujo_especifico"]
        ])
        resumen = resumen.join(
            resultado.atipicos.set_index("experimento")["porcentaje_atipicos"]
        )
        resumen["corr_ocupacion_velocidad"] = pd.Series({
            nombre: self._correlacion(mapa)
            for nombre, mapa in resultado.ocupacion.items()
        })
        parametros = resultado.parametros[resultado.parametros["modelo"] == "weidmann"]
        resumen = resumen.join(
            parametros.pivot(index="alcance", columns="parametro", values="valor")
            .add_prefix("weidmann_")
        )
        excluido = resultado.metricas[resultado.metricas["conjunto"] == "experimento_excluido"]
        resumen = resumen.join(
            excluido.pivot(index="alcance", columns="modelo", values="rmse")
            .add_prefix("rmse_excluido_")
        )
        resultado.resumen = resumen.reset_index(names="experimento")
        print(resultado.resumen.round(3).to_string(index=False))
        return resultado

    def _correlacion(self, mapa: dict[str, np.ndarray]) -> float:
        conteo, velocidad = mapa["conteo"].ravel(), mapa["velocidad"].ravel()
        filas = (conteo > 0) & np.isfinite(velocidad)
        if filas.sum() < 3:
            return np.nan
        return float(np.corrcoef(conteo[filas], velocidad[filas])[0, 1])
