"""Programación de una máquina.

Hay n trabajos 0, ..., n-1 con tiempo de proceso p[j], fecha de
entrega d[j] y ponderación w[j]. Una secuencia es una permutación de
los trabajos; la máquina los procesa uno tras otro, sin pausas,
empezando en el instante 0. Si se da la matriz de preparación s,
s[j][k] es el tiempo que se necesita entre el trabajo j y el k; no hay
preparación antes del primer trabajo.

El capítulo 11 usa la tardanza ponderada con tiempos de preparación y
la vecindad que intercambia dos trabajos.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from mh.busqueda_local import Numero, Vecindad
from mh.flowshop import intercambiar, movimientos_intercambio

Matriz = Sequence[Sequence[int]]


# [maquina_ini]
def terminaciones(
    secuencia: Sequence[int],
    p: Sequence[int],
    s: Matriz | None = None,
) -> dict[int, int]:
    """C[j]: instante en que termina el trabajo j."""
    reloj, anterior, C = 0, None, {}
    for j in secuencia:
        if s is not None and anterior is not None:
            reloj += s[anterior][j]  # preparación
        reloj += p[j]
        C[j], anterior = reloj, j
    return C


def tardanza_total(
    secuencia: Sequence[int],
    p: Sequence[int],
    d: Sequence[int],
    w: Sequence[int] | None = None,
) -> int:
    """Suma de w_j T_j, con T_j = máx(0, C_j - d_j); w_j = 1 si no
    se da w."""
    C = terminaciones(secuencia, p)
    return sum((1 if w is None else w[j]) * max(0, C[j] - d[j])
               for j in secuencia)
# [maquina_fin]


def suma_terminaciones(
    secuencia: Sequence[int],
    p: Sequence[int],
    w: Sequence[int] | None = None,
) -> int:
    """Suma de w_j C_j; w_j = 1 si no se da w."""
    C = terminaciones(secuencia, p)
    return sum((1 if w is None else w[j]) * C[j] for j in secuencia)


def retraso_maximo(
    secuencia: Sequence[int], p: Sequence[int], d: Sequence[int]
) -> int:
    """L_máx: el mayor C_j - d_j (negativo si todos llegan antes)."""
    C = terminaciones(secuencia, p)
    return max(C[j] - d[j] for j in secuencia)


def num_atrasados(
    secuencia: Sequence[int], p: Sequence[int], d: Sequence[int]
) -> int:
    """Número de trabajos que terminan después de su fecha."""
    C = terminaciones(secuencia, p)
    return sum(1 for j in secuencia if C[j] > d[j])


def regla_spt(p: Sequence[int]) -> list[int]:
    """SPT: de menor a mayor tiempo de proceso."""
    return sorted(range(len(p)), key=lambda j: p[j])


def regla_edd(d: Sequence[int]) -> list[int]:
    """EDD: de la fecha de entrega más temprana a la más tardía."""
    return sorted(range(len(d)), key=lambda j: d[j])


def regla_wspt(p: Sequence[int], w: Sequence[int]) -> list[int]:
    """WSPT (regla de Smith): de menor a mayor p_j / w_j."""
    return sorted(range(len(p)), key=lambda j: p[j] / w[j])


# ----------------------------------------------------------------------
# Tiempos de preparación y búsqueda local (capítulo 11)
# ----------------------------------------------------------------------

def tardanza_ponderada(
    secuencia: Sequence[int],
    p: Sequence[int],
    d: Sequence[int],
    w: Sequence[Numero],
    s: Matriz | None = None,
) -> Numero:
    """Suma de w_j T_j cuando entre dos trabajos hay que preparar la
    máquina (matriz s); sin s es la tardanza ponderada simple."""
    C = terminaciones(secuencia, p, s)
    return sum(w[j] * max(0, C[j] - d[j]) for j in secuencia)


def vecindad_intercambio(
    evaluar: Callable[[Sequence[int]], Numero],
) -> Vecindad:
    """Vecindad que intercambia los trabajos de dos posiciones i < j,
    para cualquier objetivo: ``evaluar(secuencia)`` da su valor. Cada
    Δf evalúa la secuencia vecina completa."""
    return Vecindad(
        "intercambio",
        lambda sec: movimientos_intercambio(len(sec)),
        lambda sec, m: evaluar(intercambiar(sec, *m)) - evaluar(sec),
        lambda sec, m: intercambiar(sec, *m),
    )
