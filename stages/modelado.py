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

    def ajustar(self, s: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p0, limites = self.inicial(s, v)
        theta, covarianza = curve_fit(self.funcion, s, v, p0=p0, bounds=limites, maxfev=20000)
        inferior, superior = np.broadcast_to(limites[0], theta.shape), np.broadcast_to(limites[1], theta.shape)
        en_limite = np.isclose(theta, inferior, atol=1e-4) | np.isclose(theta, superior, atol=1e-4)
        return theta, covarianza, en_limite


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
        for alcance, datos in alcances:
            ajuste = datos[datos["conjunto"] == "ajuste"]
            for modelo in self.modelos:
                theta, covarianza, en_limite = modelo.ajustar(
                    ajuste["s10"].to_numpy(), ajuste["v"].to_numpy()
                )
                parametros += self._parametros(alcance, modelo, theta, covarianza, en_limite)
                estimado = modelo.funcion(datos["s10"].to_numpy(), *theta)
                if alcance == "todos":
                    pares[f"v_{modelo.nombre}"] = estimado
                    pares[f"residuo_{modelo.nombre}"] = pares["v"] - estimado
                for conjunto in ("ajuste", "prueba"):
                    filas = (datos["conjunto"] == conjunto).to_numpy()
                    if filas.sum() < 2:
                        continue
                    evaluacion.append({
                        "alcance": alcance, "modelo": modelo.nombre, "conjunto": conjunto,
                        **metricas(datos["v"].to_numpy()[filas], estimado[filas]),
                    })
        resultado.pares = pares
        resultado.parametros = pd.DataFrame(parametros)
        resultado.metricas = pd.DataFrame(evaluacion)
        todos = resultado.metricas[resultado.metricas["alcance"] == "todos"]
        print(resultado.parametros[resultado.parametros["alcance"] == "todos"].to_string(index=False))
        print(todos.to_string(index=False))
        return resultado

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
        pares = pares.rename(columns={"v_centrada": "v"}).reset_index(drop=True)

        entrada = resultado.individuales.set_index(["experimento", "ID"])["t_inicial"]
        t_entrada = entrada.reindex(pd.MultiIndex.from_frame(pares[["experimento", "ID"]])).to_numpy()
        corte = entrada.groupby("experimento").quantile(1 - contexto.fraccion_prueba)
        pares["conjunto"] = np.where(
            t_entrada >= pares["experimento"].map(corte).to_numpy(), "prueba", "ajuste"
        )
        return pares

    def _parametros(
        self,
        alcance: str,
        modelo: Modelo,
        theta: np.ndarray,
        covarianza: np.ndarray,
        en_limite: np.ndarray,
    ) -> list[dict[str, float | str]]:
        errores = np.sqrt(np.diag(covarianza))
        valido_ajuste = not en_limite.any()
        filas = []
        for nombre, valor, error, limite in zip(modelo.parametros, theta, errores, en_limite):
            valido = bool(np.isfinite(error)) and valido_ajuste
            filas.append({
                "alcance": alcance, "modelo": modelo.nombre, "parametro": nombre,
                "valor": valor, "en_limite": bool(limite),
                "error_estandar": error if valido else np.nan,
                "ic95_inferior": valor - 1.96 * error if valido else np.nan,
                "ic95_superior": valor + 1.96 * error if valido else np.nan,
            })
        return filas
