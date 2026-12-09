"""Optimización por colonias de hormigas para el agente viajero
(capítulo 14): el MAX-MIN Ant System de Stützle y Hoos (2000).

tau[i][j] es la feromona de la arista {i, j}, y eta[i][j] = 1/c_ij,
su visibilidad. Desde la ciudad i, una hormiga elige la ciudad libre
j con probabilidad

    p_ij = tau_ij^alfa eta_ij^beta / sum_l tau_il^alfa eta_il^beta  (14.3)

donde l recorre las ciudades libres. Al final de cada iteración toda
la feromona se evapora en una fracción rho, el mejor ciclo de la
iteración deposita 1/L en cada una de sus aristas, y la feromona se
recorta al intervalo [tau_min, tau_max] (ecuación 14.4 y Algoritmo
14.2). Las ciudades se numeran desde 0. Los números al azar salen de
un ``random.Random``, como en ``mh.tsp``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

from mh.trayectorias import Parada
from mh.tsp import longitud_ciclo, vecino_mas_cercano

Matriz = list[list[float]]
Mejora = Callable[[list[int]], tuple[list[int], float]]


def visibilidad(distancias: Sequence[Sequence[float]]) -> Matriz:
    """eta_ij = 1 / c_ij (0 en la diagonal)."""
    n = len(distancias)
    return [[0.0 if i == j else 1.0 / max(distancias[i][j], 1e-9)
             for j in range(n)] for i in range(n)]


def atractivos(i: int, libres: Sequence[int], tau: Matriz, eta: Matriz,
               alfa: float, beta: float) -> list[float]:
    """tau_ij^alfa eta_ij^beta para cada ciudad libre j."""
    return [tau[i][j] ** alfa * eta[i][j] ** beta for j in libres]


# [probabilidades_ini]
def probabilidades(i: int, libres: Sequence[int], tau: Matriz,
                   eta: Matriz, alfa: float, beta: float) -> list[float]:
    """Probabilidades de la ecuación 14.3, en el orden de ``libres``."""
    pesos = atractivos(i, libres, tau, eta, alfa, beta)
    total = sum(pesos)
    return [w / total for w in pesos]


def elegir_ruleta(probs: Sequence[float], u: float) -> int:
    """Índice elegido por la ruleta con el número u en [0, 1): el
    primero cuya probabilidad acumulada supera a u."""
    acumulada = 0.0
    for k, p in enumerate(probs):
        acumulada += p
        if u < acumulada:
            return k
    return len(probs) - 1  # u muy cerca de 1 y redondeo
# [probabilidades_fin]


def construir(
    n: int, tau: Matriz, eta: Matriz, alfa: float, beta: float,
    rng: random.Random, inicio: int | None = None,
    candidatos: Sequence[Sequence[int]] | None = None,
    traza: list | None = None,
) -> list[int]:
    """Un ciclo construido por una hormiga (líneas 5 a 7 del Algoritmo
    14.2). Con ``candidatos``, elige solo entre las ciudades libres de
    la lista de la ciudad actual; si todas están visitadas, va a la
    libre de mayor tau^alfa eta^beta, sin sortear. ``traza`` recibe
    (ciudad actual, libres, probabilidades, u, elegida) en cada paso
    sorteado."""
    i = rng.randrange(n) if inicio is None else inicio  # línea 5
    ciclo, libre = [i], [True] * n
    libre[i] = False
    for _ in range(n - 1):  # línea 6
        if candidatos is None:
            opciones = [j for j in range(n) if libre[j]]
        else:
            opciones = [j for j in candidatos[i] if libre[j]]
        if not opciones:  # lista agotada: la libre más atractiva
            todas = [j for j in range(n) if libre[j]]
            pesos = atractivos(i, todas, tau, eta, alfa, beta)
            j = todas[pesos.index(max(pesos))]
        elif len(opciones) == 1:  # una sola ciudad libre: no se sortea
            j = opciones[0]
        else:
            probs = probabilidades(i, opciones, tau, eta, alfa, beta)
            u = rng.random()  # línea 7
            j = opciones[elegir_ruleta(probs, u)]
            if traza is not None:
                traza.append((i, opciones, probs, u, j))
        ciclo.append(j)
        libre[j] = False
        i = j
    return ciclo


def limites(longitud: float, rho: float, n: int) -> tuple[float, float]:
    """tau_min y tau_max del MAX-MIN Ant System para la mejor longitud
    conocida: tau_max = 1/(rho L) y tau_min = tau_max / (2n) (línea
    10)."""
    tau_max = 1.0 / (rho * longitud)
    return tau_max / (2 * n), tau_max


# [feromona_ini]
def actualizar_feromona(tau: Matriz, ciclo: Sequence[int],
                        longitud: float, rho: float, tau_min: float,
                        tau_max: float) -> None:
    """Ecuación 14.4: evaporación en todas las aristas, depósito de
    1/L en las del ciclo y recorte a [tau_min, tau_max] (líneas 11 a
    13 del Algoritmo 14.2)."""
    n = len(tau)
    for i in range(n):  # línea 11
        for j in range(n):
            tau[i][j] *= 1.0 - rho
    deposito = 1.0 / longitud
    for k in range(len(ciclo)):  # línea 12
        a, b = ciclo[k], ciclo[(k + 1) % len(ciclo)]
        tau[a][b] += deposito
        tau[b][a] = tau[a][b]
    for i in range(n):  # línea 13
        for j in range(n):
            tau[i][j] = min(tau_max, max(tau_min, tau[i][j]))
# [feromona_fin]


# [mmas_ini]
def mmas(
    distancias: Sequence[Sequence[float]],
    hormigas: int,
    parada: Parada,
    rng: random.Random,
    alfa: float = 1.0,
    beta: float = 2.0,
    rho: float = 0.02,
    mejorar: Mejora | None = None,
    candidatos: Sequence[Sequence[int]] | None = None,
    inicio: int | None = None,
    traza: list | None = None,
) -> tuple[list[int], float]:
    """MAX-MIN Ant System (Algoritmo 14.2). Devuelve el mejor ciclo y
    su longitud. ``mejorar`` es una búsqueda local opcional que
    recibe un ciclo y devuelve (ciclo, longitud). Con ``inicio``,
    todas las hormigas salen de esa ciudad. En cada iteración,
    ``traza`` recibe un diccionario con los pasos sorteados de cada
    hormiga (como en ``construir``), los ciclos, el mejor de la
    iteración, los límites y la feromona después de actualizarla."""
    n = len(distancias)
    eta = visibilidad(distancias)
    vmc = vecino_mas_cercano(distancias)
    tau0 = 1.0 / (rho * longitud_ciclo(vmc, distancias))  # línea 1
    tau = [[tau0] * n for _ in range(n)]  # línea 2
    mejor, valor_mejor = None, math.inf
    k = 0
    while not parada(k):  # línea 3
        k += 1
        ciclos, pasos = [], []
        for _ in range(hormigas):  # línea 4
            propios: list | None = None if traza is None else []
            ciclo = construir(n, tau, eta, alfa, beta, rng, inicio,
                              candidatos, propios)  # líneas 5 a 7
            pasos.append(propios)
            if mejorar:  # línea 8
                ciclos.append(mejorar(ciclo))
            else:
                ciclos.append((ciclo, longitud_ciclo(ciclo, distancias)))
        ciclo_it, valor_it = min(ciclos, key=lambda c: c[1])  # línea 9
        if valor_it < valor_mejor:
            mejor, valor_mejor = list(ciclo_it), valor_it
        tau_min, tau_max = limites(valor_mejor, rho, n)  # línea 10
        actualizar_feromona(tau, ciclo_it, valor_it, rho, tau_min,
                            tau_max)  # líneas 11 a 13
        if traza is not None:
            traza.append({"pasos": pasos, "ciclos": ciclos,
                          "mejor": (ciclo_it, valor_it),
                          "limites": (tau_min, tau_max),
                          "tau": [fila[:] for fila in tau]})
    return mejor, valor_mejor  # línea 14
# [mmas_fin]
