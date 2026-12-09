"""Empaquetamiento en contenedores (BPP, bin packing problem).

Hay n objetos con pesos w_j y contenedores iguales de capacidad W. Una
solución es una lista ``asignacion`` en la que asignacion[j] es el
contenedor (0, 1, 2, ...) en que va el objeto j. Se minimiza el número
de contenedores usados.

El capítulo 15 agrega el empaquetamiento en línea: los objetos llegan
uno a uno y cada uno va al contenedor que elige una función de
prioridad, sin saber qué objetos vendrán después.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence

# prioridad(w, libre, W, k): cuánto conviene poner un objeto de peso w
# en el contenedor k, que tiene ``libre`` unidades de capacidad libre;
# k = número de contenedores abiertos es un contenedor nuevo.
Prioridad = Callable[[int, int, int, int], float]


def cargas(asignacion: Sequence[int], pesos: Sequence[int]) -> list[int]:
    """Carga de cada contenedor 0, 1, ..., max(asignacion)."""
    if not asignacion:
        return []
    total = [0] * (max(asignacion) + 1)
    for j, k in enumerate(asignacion):
        total[k] += pesos[j]
    return total


def num_contenedores(asignacion: Sequence[int]) -> int:
    """Número de contenedores distintos que se usan."""
    return len(set(asignacion))


def es_factible(
    asignacion: Sequence[int], pesos: Sequence[int], capacidad: int
) -> bool:
    """Cada objeto tiene contenedor y ninguno excede la capacidad."""
    if len(asignacion) != len(pesos) or min(asignacion) < 0:
        return False
    return all(carga <= capacidad
               for carga in cargas(asignacion, pesos))


def cota_l1(pesos: Sequence[int], capacidad: int) -> int:
    """Cota inferior L1: el techo de (suma de los pesos) / W."""
    return -(-sum(pesos) // capacidad)  # techo con enteros


# [primer_ajuste_ini]
def primer_ajuste(
    pesos: Sequence[int],
    capacidad: int,
    orden: Sequence[int] | None = None,
) -> list[int]:
    """Primer ajuste (Algoritmo 6.8): cada objeto, en el orden dado (por
    omisión, 0, 1, ..., n-1), va al primer contenedor en que cabe; si
    no cabe en ninguno, se abre uno nuevo."""
    if orden is None:
        orden = range(len(pesos))
    asignacion = [-1] * len(pesos)
    carga: list[int] = []  # carga de cada contenedor abierto
    for j in orden:  # línea 2
        k = 0  # línea 3: el primer contenedor en que cabe
        while k < len(carga) and carga[k] + pesos[j] > capacidad:
            k += 1
        if k == len(carga):  # línea 4: no cabe en ninguno
            carga.append(0)
        asignacion[j] = k  # línea 5
        carga[k] += pesos[j]
    return asignacion  # línea 6


def primer_ajuste_decreciente(
    pesos: Sequence[int], capacidad: int
) -> list[int]:
    """Primer ajuste con los objetos de mayor a menor peso (línea 1 del
    Algoritmo 6.8); los empates, por el menor índice."""
    orden = sorted(range(len(pesos)), key=lambda j: (-pesos[j], j))
    return primer_ajuste(pesos, capacidad, orden)
# [primer_ajuste_fin]


def contenedores_exacto(
    pesos: Sequence[int], capacidad: int
) -> tuple[list[int], int]:
    """BPP exacto por búsqueda con retroceso (solo para n pequeño).

    Coloca los objetos de mayor a menor peso, cada uno en un contenedor
    abierto o en uno nuevo, y abandona una rama en cuanto usa tantos
    contenedores como la mejor solución ya encontrada. Para no repetir
    soluciones simétricas, no prueba dos contenedores con la misma
    carga. Termina antes si alcanza la cota L1.
    """
    if any(w > capacidad for w in pesos):
        raise ValueError("hay un objeto más pesado que la capacidad")
    orden = sorted(range(len(pesos)), key=lambda j: -pesos[j])
    cota = cota_l1(pesos, capacidad)
    mejor = {"num": len(pesos) + 1, "asignacion": []}
    actual = [0] * len(pesos)
    carga: list[int] = []

    def colocar(k: int) -> None:
        if len(carga) >= mejor["num"] or mejor["num"] == cota:
            return
        if k == len(orden):
            mejor["num"], mejor["asignacion"] = len(carga), list(actual)
            return
        j, probadas = orden[k], set()
        for b in range(len(carga)):
            cabe = carga[b] + pesos[j] <= capacidad
            if cabe and carga[b] not in probadas:
                probadas.add(carga[b])
                carga[b] += pesos[j]
                actual[j] = b
                colocar(k + 1)
                carga[b] -= pesos[j]
        carga.append(pesos[j])  # un contenedor nuevo
        actual[j] = len(carga) - 1
        colocar(k + 1)
        carga.pop()

    colocar(0)
    return mejor["asignacion"], mejor["num"]


# ---------------------------------------------------------------------
# Empaquetamiento en línea con funciones de prioridad (capítulo 15)
# ---------------------------------------------------------------------

# [en_linea_ini]
def empacar_en_linea(
    pesos: Sequence[int], capacidad: int, prioridad: Prioridad
) -> list[int]:
    """Empaquetamiento en línea (Algoritmo 15.2): cada objeto, en el
    orden en que llega, va al contenedor de mayor prioridad entre los
    abiertos en que cabe y uno nuevo, vacío. En un empate gana el de
    menor índice (el nuevo tiene el mayor)."""
    asignacion: list[int] = []
    libre: list[int] = []  # línea 1: capacidad libre de los abiertos
    for w in pesos:  # línea 2
        elegido, valor = -1, 0.0
        for k, r in enumerate(libre):  # líneas 3 y 5
            if r >= w:
                p = prioridad(w, r, capacidad, k)
                if elegido < 0 or p > valor:
                    elegido, valor = k, p
        nuevo = len(libre)  # líneas 4 y 5: un contenedor vacío
        p = prioridad(w, capacidad, capacidad, nuevo)
        if elegido < 0 or p > valor:
            libre.append(capacidad)
            elegido = nuevo
        asignacion.append(elegido)  # línea 6
        libre[elegido] -= w
    return asignacion  # línea 7


def prioridad_primer_ajuste(w: int, libre: int, capacidad: int,
                            k: int) -> float:
    """El primer contenedor en que cabe: el de menor índice."""
    return -k


def prioridad_mejor_ajuste(w: int, libre: int, capacidad: int,
                           k: int) -> float:
    """El contenedor que queda más lleno: el de menor hueco."""
    return -(libre - w)
# [en_linea_fin]


def exceso_l1(asignacion: Sequence[int], pesos: Sequence[int],
              capacidad: int) -> float:
    """Contenedores de más sobre la cota L1, en % de la cota."""
    cota = cota_l1(pesos, capacidad)
    return 100 * (num_contenedores(asignacion) - cota) / cota


def pesos_weibull(n: int, rng: random.Random, escala: float = 45.0,
                  forma: float = 3.0, capacidad: int = 100) -> list[int]:
    """n pesos enteros de una distribución de Weibull, redondeados y
    llevados al intervalo [1, capacidad]."""
    return [min(capacidad, max(1, round(rng.weibullvariate(escala,
                                                          forma))))
            for _ in range(n)]


def pesos_uniformes(n: int, rng: random.Random, menor: int = 20,
                    mayor: int = 100) -> list[int]:
    """n pesos enteros uniformes en [menor, mayor]."""
    return [rng.randint(menor, mayor) for _ in range(n)]
