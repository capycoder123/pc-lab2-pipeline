from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from models.resultado_analisis import ResultadoAnalisis
from pipeline.contexto import ContextoPipeline
from pipeline.etapa import EtapaPipeline


class Modelo(ABC):
    nombre: str
    parametros: tuple[str, ...]

    @staticmethod
    @abstractmethod
    def funcion(s: np.ndarray, *theta: float) -> np.ndarray: ...

    @abstractmethod
    def inicial(self, s: np.ndarray, v: np.ndarray) -> tuple[list[float], tuple]: ...

    def ajustar(self, s: np.ndarray, v: np.ndarray) -> pd.DataFrame:
        if len(s) <= len(self.parametros):
            print(f"Ajuste {self.nombre} omitido: {len(s)} pares")
            return pd.DataFrame({"parametro": self.parametros, "valor": np.nan})
        p0, (inferior, superior) = self.inicial(s, v)
        inferior = np.broadcast_to(inferior, len(p0)).astype(float)
        superior = np.broadcast_to(superior, len(p0)).astype(float)
        try:
            theta, covarianza = curve_fit(
                self.funcion, s, v, p0=p0, bounds=(inferior, superior), maxfev=20000
            )
        except (RuntimeError, ValueError) as error:
            print(f"Ajuste {self.nombre} sin convergencia: {error}")
            return pd.DataFrame({"parametro": self.parametros, "valor": np.nan})
        error = np.sqrt(np.diag(covarianza))
        ic_inferior, ic_superior = theta - 1.96 * error, theta + 1.96 * error
        en_limite = np.isclose(theta, inferior, atol=1e-4) | np.isclose(theta, superior, atol=1e-4)
        ic_valido = (
            np.isfinite(error) & (ic_inferior >= inferior) & (ic_superior <= superior)
        ).all() & ~en_limite.any()
        return pd.DataFrame({
            "parametro": self.parametros,
            "valor": theta,
            "en_limite": en_limite,
            "error_estandar": error,
            "ic95_inferior": ic_inferior,
            "ic95_superior": ic_superior,
            "ic_valido": np.full(len(theta), ic_valido),
        })


class ModeloLineal(Modelo):
    nombre = "lineal"
    parametros = ("a", "b")

    @staticmethod
    def funcion(s: np.ndarray, a: float, b: float) -> np.ndarray:
        return a + b * s

    def inicial(self, s: np.ndarray, v: np.ndarray) -> tuple[list[float], tuple]:
        return [float(np.mean(v)), 0.0], (-np.inf, np.inf)


class ModeloWeidmann(Modelo):
    nombre = "weidmann"
    parametros = ("v0", "T", "l")

    @staticmethod
    def funcion(s: np.ndarray, v0: float, T: float, l: float) -> np.ndarray:
        return v0 * (1 - np.exp((l - s) / (v0 * T)))

    def inicial(self, s: np.ndarray, v: np.ndarray) -> tuple[list[float], tuple]:
        p0 = [float(np.clip(np.quantile(v, 0.95), 0.2, 2.9)), 1.0, 0.3]
        return p0, ([0.1, 0.01, 0.0], [3.0, 10.0, 1.5])


def metricas(v: np.ndarray, estimado: np.ndarray) -> dict[str, float]:
    error = v - estimado
    mse = float(np.mean(error ** 2))
    variabilidad = float(np.sum((v - v.mean()) ** 2))
    r2 = 1 - float(np.sum(error ** 2)) / variabilidad if variabilidad > 1e-12 else np.nan
    return {"n": len(v), "mse": mse, "rmse": np.sqrt(mse), "r2": r2}


class ModeladoEspaciamiento(EtapaPipeline[ResultadoAnalisis, ResultadoAnalisis]):

    def __init__(self) -> None:
        self.modelos: list[Modelo] = [ModeloLineal(), ModeloWeidmann()]

    def ejecutar(
        self, resultado: ResultadoAnalisis, contexto: ContextoPipeline
    ) -> ResultadoAnalisis:
        pares = self._pares(resultado, contexto)
        parametros, evaluacion = [], []
        alcances = [("todos", pares)] + list(pares.groupby("experimento"))
        for modelo in self.modelos:
            for alcance, datos in alcances:
                ajuste = modelo.ajustar(datos["s10"].to_numpy(), datos["v"].to_numpy())
                parametros.append(ajuste.assign(alcance=alcance, modelo=modelo.nombre))
                estimado = modelo.funcion(datos["s10"].to_numpy(), *ajuste["valor"])
                evaluacion.append({
                    "alcance": alcance, "modelo": modelo.nombre, "conjunto": "ajuste",
                    **metricas(datos["v"].to_numpy(), estimado),
                })
                if alcance == "todos":
                    pares[f"v_{modelo.nombre}"] = estimado
                    pares[f"residuo_{modelo.nombre}"] = pares["v"] - estimado
            pares[f"v_{modelo.nombre}_validacion"] = self._validacion_cruzada(pares, modelo)
            for alcance, datos in alcances:
                evaluacion.append({
                    "alcance": alcance, "modelo": modelo.nombre, "conjunto": "experimento_excluido",
                    **metricas(datos["v"].to_numpy(), pares.loc[datos.index, f"v_{modelo.nombre}_validacion"].to_numpy()),
                })
        resultado.pares = pares
        resultado.parametros = pd.concat(parametros, ignore_index=True)[
            ["alcance", "modelo", "parametro", "valor", "en_limite", "error_estandar",
             "ic95_inferior", "ic95_superior", "ic_valido"]
        ]
        resultado.metricas = pd.DataFrame(evaluacion)
        print(resultado.parametros[resultado.parametros["alcance"] == "todos"].to_string(index=False))
        print(resultado.metricas[resultado.metricas["alcance"] == "todos"].to_string(index=False))
        return resultado

    def _validacion_cruzada(self, pares: pd.DataFrame, modelo: Modelo) -> pd.Series:
        prediccion = pd.Series(np.nan, index=pares.index)
        if pares["experimento"].nunique() < 2:
            print("Validación cruzada omitida: se necesitan al menos dos experimentos")
            return prediccion
        for nombre in pares["experimento"].unique():
            prueba = pares["experimento"] == nombre
            ajuste = modelo.ajustar(pares.loc[~prueba, "s10"].to_numpy(), pares.loc[~prueba, "v"].to_numpy())
            prediccion[prueba] = modelo.funcion(pares.loc[prueba, "s10"].to_numpy(), *ajuste["valor"])
        return prediccion

    def _pares(self, resultado: ResultadoAnalisis, contexto: ContextoPipeline) -> pd.DataFrame:
        datos = resultado.observaciones
        paso = datos["experimento"].map(
            {n: max(1, round(f * contexto.intervalo_modelo)) for n, f in resultado.fps.items()}
        )
        seleccion = (
            datos["s10_valido"] & datos["s10"].notna() & datos["v_centrada"].notna()
            & (datos["FRAME"] % paso == 0)
        )
        pares = datos.loc[seleccion, ["experimento", "ID", "FRAME", "t", "X", "Y", "s10", "v_centrada"]]
        return pares.rename(columns={"v_centrada": "v"}).reset_index(drop=True)
