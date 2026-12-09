"""numpy: matrices de distancias y listas de candidatos (sección A.2).

Compara dos funciones de mh, que recorren los pares de ciudades con
ciclos de Python (``mh.distancias.matriz_distancias`` y
``mh.tsp.listas_candidatos``), con versiones vectorizadas en numpy.
Comprueba que dan lo mismo en eil51 y en 1000 puntos al azar
(semilla 1) y mide cuántas veces más rápida es cada versión con numpy:
el menor tiempo de cinco repeticiones de cada una. Los tiempos
dependen de la computadora; las razones cambian menos.

Uso, desde la carpeta codigo/:  python -m apA.numpy_distancias
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from apA import TABLAS
from mh.aleatorio import crear_generador_np
from mh.distancias import matriz_distancias
from mh.experimentos import cronometrar, escribir_cifras_latex
from mh.instancias import leer_tsplib
from mh.rutas import INSTANCIAS
from mh.tsp import listas_candidatos

SEMILLA = 1
N_PUNTOS = 1000
K = 10
REPETICIONES = 5


# [numpy_ini]
def matriz_euc_2d(puntos: np.ndarray) -> np.ndarray:
    """Distancias EUC_2D de TSPLIB entre todos los pares de puntos.

    ``puntos`` es un arreglo de n filas y 2 columnas. Al restar la
    columna x[:, None] (n x 1) y la fila x[None, :] (1 x n), numpy
    extiende las dos (difusión) y obtiene las n x n diferencias.
    """
    x, y = puntos[:, 0], puntos[:, 1]
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    reales = np.sqrt(dx ** 2 + dy ** 2)
    return np.floor(reales + 0.5).astype(int)  # nint de TSPLIB


def candidatos(d: np.ndarray, k: int) -> np.ndarray:
    """Los k vecinos más cercanos de cada ciudad, sin ella misma."""
    sin_diagonal = d.astype(float)
    np.fill_diagonal(sin_diagonal, np.inf)
    # argsort estable: en un empate queda primero el menor índice
    return np.argsort(sin_diagonal, axis=1, kind="stable")[:, :k]
# [numpy_fin]


def puntos_al_azar(n: int, semilla: int) -> np.ndarray:
    """n puntos uniformes en el cuadrado [0, 1000] x [0, 1000]."""
    return crear_generador_np(semilla).uniform(0, 1000, size=(n, 2))


def mejor_tiempo(funcion: Callable[[], object]) -> tuple[float, object]:
    """Menor tiempo de REPETICIONES ejecuciones y el resultado."""
    medidas = [cronometrar(funcion) for _ in range(REPETICIONES)]
    return min(t for t, _ in medidas), medidas[0][1]


def comparar(puntos: np.ndarray) -> dict[str, float]:
    """Tiempos de las dos versiones; falla si no dan lo mismo."""
    lista = [tuple(p) for p in puntos.tolist()]
    t_mh, d_mh = mejor_tiempo(lambda: matriz_distancias(lista))
    t_np, d_np = mejor_tiempo(lambda: matriz_euc_2d(puntos))
    if not np.array_equal(d_mh, d_np):
        raise AssertionError("las matrices no coinciden")
    t_cmh, c_mh = mejor_tiempo(lambda: listas_candidatos(d_mh, K))
    t_cnp, c_np = mejor_tiempo(lambda: candidatos(d_np, K))
    if c_np.tolist() != c_mh:
        raise AssertionError("las listas de candidatos no coinciden")
    return {"matriz": t_mh / t_np, "candidatos": t_cmh / t_cnp}


def main() -> None:
    eil51 = leer_tsplib(INSTANCIAS / "tsplib" / "eil51.tsp")
    chica = comparar(np.array(eil51.coordenadas, dtype=float))
    grande = comparar(puntos_al_azar(N_PUNTOS, SEMILLA))
    for nombre, razones in (("eil51", chica), ("azar", grande)):
        print(nombre, {c: round(r, 1) for c, r in razones.items()})
    escribir_cifras_latex(
        TABLAS / "numpy_cifras.tex",
        {
            "ApNumpyN": N_PUNTOS,
            "ApNumpyK": K,
            "ApRazonMatrizChica": round(chica["matriz"]),
            "ApRazonMatriz": round(grande["matriz"]),
            "ApRazonCandidatosChica": round(chica["candidatos"]),
            "ApRazonCandidatos": round(grande["candidatos"]),
        },
        fuente=f"apA/numpy_distancias.py (semilla {SEMILLA})",
    )


if __name__ == "__main__":
    main()
