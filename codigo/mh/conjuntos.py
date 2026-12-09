"""Recubrimiento, partición y empaquetamiento de conjuntos.

Una instancia es una matriz ``a`` de m filas y n columnas: la fila i es
un elemento que hay que atender (una ciudad, un vuelo) y la columna j
es un subconjunto que se puede elegir (un centro, una tripulación), con
``a[i][j] == 1`` si el subconjunto j contiene al elemento i. Una
solución es un vector binario x de longitud n: x[j] = 1 si se elige j.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import product

Matriz = Sequence[Sequence[int]]


# [conjuntos_ini]
def veces_cubierto(x: Sequence[int], a: Matriz) -> list[int]:
    """Para cada elemento i, cuántos subconjuntos elegidos lo tienen."""
    return [sum(aij * xj for aij, xj in zip(fila, x)) for fila in a]


def es_recubrimiento(x: Sequence[int], a: Matriz) -> bool:
    """Cada elemento está en al menos un subconjunto elegido."""
    return all(v >= 1 for v in veces_cubierto(x, a))


def es_particion(x: Sequence[int], a: Matriz) -> bool:
    """Cada elemento está en exactamente un subconjunto elegido."""
    return all(v == 1 for v in veces_cubierto(x, a))


def es_empaquetamiento(x: Sequence[int], a: Matriz) -> bool:
    """Ningún elemento está en dos subconjuntos elegidos."""
    return all(v <= 1 for v in veces_cubierto(x, a))


def costo(x: Sequence[int], c: Sequence[float]) -> float:
    """Costo de la solución: suma de c[j] sobre los j elegidos."""
    return sum(cj * xj for cj, xj in zip(c, x))
# [conjuntos_fin]


def matriz_cobertura(
    distancias: Sequence[Sequence[float]], radio: float
) -> list[list[int]]:
    """a[i][j] = 1 si el lugar j está a lo sumo a ``radio`` de i."""
    return [[1 if dij <= radio else 0 for dij in fila]
            for fila in distancias]


def optimo_enumeracion(
    a: Matriz,
    c: Sequence[float],
    es_factible: Callable[[Sequence[int], Matriz], bool],
    sentido: str = "min",
) -> tuple[list[list[int]], float | None]:
    """Revisa los 2^n vectores x y devuelve todos los óptimos.

    ``es_factible`` es una de las funciones de este módulo, por
    ejemplo ``es_recubrimiento``. ``sentido`` es "min" (recubrimiento
    y partición) o "max" (empaquetamiento). Devuelve la lista de
    soluciones óptimas y su valor; si no hay soluciones factibles,
    ([], None). Solo sirve para n pequeño (unos 20 subconjuntos).
    """
    if sentido not in ("min", "max"):
        raise ValueError('sentido debe ser "min" o "max"')
    signo = 1 if sentido == "min" else -1
    optimos: list[list[int]] = []
    mejor = None
    for x in product((0, 1), repeat=len(c)):
        if not es_factible(x, a):
            continue
        valor = costo(x, c)
        if mejor is None or signo * valor < signo * mejor:
            mejor, optimos = valor, [list(x)]
        elif valor == mejor:
            optimos.append(list(x))
    return optimos, mejor
