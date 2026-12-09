"""Optimización por enjambre de partículas, PSO (capítulo 14).

Minimiza f en una caja [l_1, u_1] x ... x [l_d, u_d] de R^d. Cada
partícula i tiene una posición x_i, una velocidad v_i y la mejor
posición que ha visitado, b_i; g_i es la mejor de las b_k de su
vecindario. En cada iteración (Algoritmo 14.1):

    v_i <- omega v_i + phi1 U1 (b_i - x_i) + phi2 U2 (g_i - x_i)  (14.1)
    x_i <- x_i + v_i                                                (14.2)

U1 y U2 son vectores de números al azar en [0, 1), uno por
coordenada, y los productos son coordenada a coordenada. El
vecindario es el enjambre entero (global) o la partícula y sus dos
vecinas en un anillo. Las posiciones se guardan en un arreglo de
``tam`` filas, una por partícula.

También está la regla del menor valor de posición, que convierte un
vector de R^n en una permutación (sección 14.2).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from mh.trayectorias import Parada

Funcion = Callable[[np.ndarray], float]
Mejora = Callable[[np.ndarray], tuple[np.ndarray, float]]
Sorteo = Callable[[tuple[int, int]], np.ndarray]


def constriccion(phi: float = 4.1) -> float:
    """Factor de constricción de Clerc y Kennedy (2002):
    chi = 2 / |2 - phi - sqrt(phi^2 - 4 phi)|, con phi = phi1 + phi2
    > 4. Con phi = 4.1 vale 0.7298."""
    if phi <= 4:
        raise ValueError("phi debe ser mayor que 4")
    return 2 / abs(2 - phi - math.sqrt(phi * phi - 4 * phi))


OMEGA = constriccion()  # 0.7298
PHI = OMEGA * 2.05  # 1.4962: phi1 = phi2 = chi * 2.05


def mejores_del_vecindario(valores: np.ndarray,
                           vecindario: str) -> np.ndarray:
    """Para cada partícula, el índice de la mejor b_k de su vecindario
    (en un empate, la de menor índice). ``vecindario`` es "global" o
    "anillo" (la partícula i y las i - 1 e i + 1, en círculo)."""
    tam = len(valores)
    if vecindario == "global":
        return np.full(tam, int(np.argmin(valores)))
    if vecindario != "anillo":
        raise ValueError(f"vecindario desconocido: {vecindario}")
    mejores = np.empty(tam, dtype=int)
    for i in range(tam):
        vecinos = sorted({(i - 1) % tam, i, (i + 1) % tam})
        mejores[i] = min(vecinos, key=lambda k: (valores[k], k))
    return mejores


# [mover_ini]
def mover(x: np.ndarray, v: np.ndarray, b: np.ndarray, g: np.ndarray,
          u1: np.ndarray, u2: np.ndarray, omega: float, phi1: float,
          phi2: float, inferior: np.ndarray, superior: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray]:
    """Ecuaciones 14.1 y 14.2 para todas las partículas a la vez. Si
    una coordenada sale de la caja, queda en el borde y su velocidad
    pasa a 0 (líneas 7 a 9 del Algoritmo 14.1)."""
    v = omega * v + phi1 * u1 * (b - x) + phi2 * u2 * (g - x)
    x = x + v
    fuera = (x < inferior) | (x > superior)
    v = np.where(fuera, 0.0, v)
    return np.clip(x, inferior, superior), v
# [mover_fin]


# [pso_ini]
def pso(
    f: Funcion,
    inferior: Sequence[float],
    superior: Sequence[float],
    tam: int,
    parada: Parada,
    rng: np.random.Generator,
    omega: float = OMEGA,
    phi1: float = PHI,
    phi2: float = PHI,
    vecindario: str = "global",
    mejorar: Mejora | None = None,
    sortear: Sorteo | None = None,
    inicial: np.ndarray | None = None,
    traza: list | None = None,
) -> tuple[np.ndarray, float]:
    """PSO (Algoritmo 14.1). Devuelve la mejor posición y su valor.

    Las posiciones iniciales se sortean en la caja (o son ``inicial``)
    y las velocidades iniciales son 0. Si hay ``mejorar``, cada
    posición nueva se reemplaza por la que devuelve esa búsqueda
    local. ``sortear(forma)`` da U1 y U2 (por omisión,
    ``rng.random``). En cada iteración, ``traza`` recibe un
    diccionario con g, U1, U2, v, x, f(x), b y f(b)."""
    lo = np.asarray(inferior, dtype=float)
    hi = np.asarray(superior, dtype=float)
    sortear = sortear or rng.random

    def valorar(z: np.ndarray) -> tuple[np.ndarray, float]:
        return mejorar(z) if mejorar else (z, f(z))

    if inicial is None:  # líneas 1 y 2
        x = lo + rng.random((tam, len(lo))) * (hi - lo)
    else:
        x = np.array(inicial, dtype=float)
    v = np.zeros_like(x)  # línea 2
    fx = np.empty(tam)
    for i in range(tam):  # línea 3
        x[i], fx[i] = valorar(x[i])
    b, fb = x.copy(), fx.copy()  # línea 3
    k = 0
    while not parada(k):  # línea 4
        k += 1
        g = b[mejores_del_vecindario(fb, vecindario)]  # línea 5
        u1, u2 = sortear(x.shape), sortear(x.shape)
        x, v = mover(x, v, b, g, u1, u2, omega, phi1, phi2,
                     lo, hi)  # líneas 6 a 9
        for i in range(tam):
            x[i], fx[i] = valorar(x[i])  # línea 10
            if fx[i] < fb[i]:  # líneas 11 y 12
                b[i], fb[i] = x[i].copy(), fx[i]
        if traza is not None:
            traza.append({"g": g, "u1": u1, "u2": u2, "v": v.copy(),
                          "x": x.copy(), "fx": fx.copy(),
                          "b": b.copy(), "fb": fb.copy()})
    mejor = int(np.argmin(fb))
    return b[mejor].copy(), float(fb[mejor])  # línea 13
# [pso_fin]


# [spv_ini]
def menor_valor_de_posicion(x: Sequence[float]) -> list[int]:
    """Regla del menor valor de posición: la permutación que ordena
    las coordenadas de x de menor a mayor (en un empate, primero la
    de menor índice). Con x = (0.8, -0.3, 1.2, 0.1, -1.0) da
    [4, 1, 3, 0, 2], los trabajos 5, 2, 4, 1 y 3 del texto."""
    return sorted(range(len(x)), key=lambda j: (x[j], j))
# [spv_fin]
