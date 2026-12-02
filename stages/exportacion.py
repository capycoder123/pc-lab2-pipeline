import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline

COLUMNAS_PROCESADAS = [
    "experimento", "ID", "FRAME", "t", "X", "Y", "d", "dt", "v", "v_x", "t_v", "a",
    "t_a", "v_centrada", "atipico", "s10", "s10_valido",
]


class ExportacionResultados(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        salida = contexto.ruta_salida
        (salida / "procesados").mkdir(parents=True, exist_ok=True)
        configuracion = {
            clave: str(valor) if isinstance(valor, Path) else valor
            for clave, valor in asdict(contexto).items()
        }
        configuracion["fps_utilizados"] = resultado.fps
        (salida / "configuracion.json").write_text(
            json.dumps(configuracion, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tablas = {
            "validacion.csv": resultado.validacion,
            "indicadores_peatones.csv": resultado.individuales,
            "comparacion_implementaciones.csv": resultado.implementaciones,
            "estadisticas_velocidad.csv": resultado.estadisticas,
            "atipicos.csv": resultado.atipicos,
            "suavizado.csv": resultado.suavizado,
            "series_tiempo.csv": resultado.series,
            "flujo_densidad.csv": resultado.flujo,
            "resultados_zonas.csv": resultado.zonas,
            "ocupacion_celdas.csv": self._ocupacion(resultado),
            "pares_modelo.csv": resultado.pares,
            "parametros_modelos.csv": resultado.parametros,
            "metricas_modelos.csv": resultado.metricas,
            "resumen_experimentos.csv": resultado.resumen,
        }
        for nombre, tabla in tablas.items():
            tabla.to_csv(salida / nombre, index=False, float_format="%.6g")
        for nombre, datos in resultado.observaciones.groupby("experimento"):
            datos[COLUMNAS_PROCESADAS].to_csv(
                salida / "procesados" / f"{nombre}.csv.gz", index=False, float_format="%.5g"
            )
        print(f"Resultados guardados en {salida}")
        return resultado

    def _ocupacion(self, resultado: ResultadoAnalisis) -> pd.DataFrame:
        tablas = []
        for nombre, mapa in resultado.ocupacion.items():
            cx = (mapa["bordes_x"][:-1] + mapa["bordes_x"][1:]) / 2
            cy = (mapa["bordes_y"][:-1] + mapa["bordes_y"][1:]) / 2
            malla_x, malla_y = [m.ravel() for m in np.meshgrid(cx, cy, indexing="ij")]
            tablas.append(pd.DataFrame({
                "experimento": nombre,
                "x_centro": malla_x,
                "y_centro": malla_y,
                "observaciones": mapa["conteo"].ravel(),
                "personas_medias": mapa["conteo"].ravel() / mapa["frames"],
                "velocidad_media": mapa["velocidad"].ravel(),
            }))
        return pd.concat(tablas, ignore_index=True)
