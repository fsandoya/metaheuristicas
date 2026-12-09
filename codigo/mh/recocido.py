"""Recocido simulado.

Capítulo 10.

El recocido es una búsqueda local estocástica (Algoritmo 1.3) que a
veces acepta un vecino peor: si el vecino empeora en Δf > 0, lo acepta
con probabilidad e^(-Δf/T). La temperatura T empieza alta y baja a lo
largo de la búsqueda (Algoritmo 10.1).

Ninguna función depende del problema: cada problema aporta una función
``vecino(x, valor, rng)``, que devuelve un vecino al azar de x y su
valor (ver ``mh.tsp`` y ``mh.torneo``). Convención: f se minimiza,
como en ``mh.busqueda_local``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from typing import Any

from mh.busqueda_local import TOLERANCIA, Numero

Vecino = Callable[[Any, Numero, random.Random], tuple[Any, Numero]]


# [recocido_ini]
def probabilidad_de_aceptar(delta: Numero, temperatura: float) -> float:
    """Regla de Metropolis: 1 si Δf <= 0 y e^(-Δf/T) si Δf > 0."""
    if delta <= 0:
        return 1.0
    return math.exp(-delta / temperatura)


def recocido(
    x: Any, valor: Numero, vecino: Vecino,
    t0: float, beta: float, largo: int, niveles: int,
    rng: random.Random,
    factible: Callable[[Any], bool] | None = None,
    perfil: list | None = None, traza: list | None = None,
) -> tuple[Any, Numero]:
    """Recocido simulado (Algoritmo 10.1) desde x, con f(x) = valor.
    Hace ``largo`` propuestas en cada una de las ``niveles``
    temperaturas t0, beta t0, beta^2 t0, ... Si se da ``factible``,
    solo las soluciones que la cumplen pueden ser la mejor. ``perfil``
    guarda, por temperatura, (evaluaciones, T, f de x, mejor f, tasa
    de aceptación); ``traza``, por propuesta, (T, f del vecino, Δf,
    probabilidad p, número sorteado u): se acepta si u < p."""
    # línea 1
    sirve = factible is None or factible(x)
    mejor, valor_mejor = (x, valor) if sirve else (None, math.inf)
    temperatura = t0
    for nivel in range(1, niveles + 1):  # línea 2
        aceptadas = 0
        for _ in range(largo):  # línea 3
            y, valor_y = vecino(x, valor, rng)  # línea 4
            delta = valor_y - valor  # línea 5
            p = probabilidad_de_aceptar(delta, temperatura)
            u = rng.random()  # línea 6
            if traza is not None:
                traza.append((temperatura, valor_y, delta, p, u))
            if u >= p:  # línea 7: si u >= p, se rechaza
                continue
            x, valor = y, valor_y  # línea 8
            aceptadas += 1
            if valor < valor_mejor - TOLERANCIA and (
                    factible is None or factible(x)):  # línea 9
                mejor, valor_mejor = x, valor
        if perfil is not None:
            perfil.append((nivel * largo, temperatura, valor,
                           valor_mejor, aceptadas / largo))
        temperatura *= beta  # línea 10
    return mejor, valor_mejor  # línea 11
# [recocido_fin]


# [temperatura_ini]
def temperatura_inicial(
    x: Any, valor: Numero, vecino: Vecino, rng: random.Random,
    aceptacion: float = 0.5, muestras: int = 1000,
) -> float:
    """Temperatura con la que una subida de tamaño promedio se acepta
    con probabilidad ``aceptacion``: T0 = -media(Δf > 0) / ln(a). Las
    subidas se miden en un paseo al azar de ``muestras`` pasos desde
    x, que acepta todos los vecinos."""
    subidas = []
    for _ in range(muestras):
        x, valor_y = vecino(x, valor, rng)
        if valor_y > valor:
            subidas.append(valor_y - valor)
        valor = valor_y
    if not subidas:
        raise ValueError("el paseo no encontró ninguna subida")
    return -(sum(subidas) / len(subidas)) / math.log(aceptacion)


def factor_de_enfriamiento(
    t0: float, t_final: float, niveles: int
) -> float:
    """El beta con el que la temperatura baja de t0 a t_final en
    ``niveles`` temperaturas: la última es beta^(niveles - 1) t0."""
    if niveles < 2:
        raise ValueError("hacen falta al menos dos temperaturas")
    return (t_final / t0) ** (1 / (niveles - 1))
# [temperatura_fin]
