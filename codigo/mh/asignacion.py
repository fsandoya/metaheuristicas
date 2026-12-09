"""Asignación cuadrática (QAP) y asignación generalizada (GAP).

QAP: n instalaciones y n lugares. ``flujos[i][k]`` es el flujo t_ik
entre las instalaciones i y k, y ``distancias[r][s]`` la distancia
c_rs entre los lugares r y s. Una solución es una permutación π en la
que π[i] es el lugar de la instalación i.

GAP: m agentes y n tareas. ``costos[i][j]`` es el costo c_ij de
asignar la tarea j al agente i, ``recursos[i][j]`` lo que consume
(a_ij) y ``capacidades[i]`` lo que el agente tiene (b_i). Una solución
es una lista ``asignacion`` en la que asignacion[j] es el agente de la
tarea j.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations, product

Matriz = Sequence[Sequence[float]]


# [qap_ini]
def costo_qap(
    pi: Sequence[int], flujos: Matriz, distancias: Matriz
) -> float:
    """f(π): suma de t_ik · c_{π(i) π(k)} sobre todos los pares i, k."""
    n = len(pi)
    return sum(flujos[i][k] * distancias[pi[i]][pi[k]]
               for i in range(n) for k in range(n))
# [qap_fin]


def qap_enumeracion(
    flujos: Matriz, distancias: Matriz
) -> tuple[list[int], float]:
    """QAP exacto revisando las n! permutaciones (n pequeño)."""
    n = len(flujos)
    mejor = min(permutations(range(n)),
                key=lambda p: costo_qap(p, flujos, distancias))
    return list(mejor), costo_qap(mejor, flujos, distancias)


def cargas_gap(
    asignacion: Sequence[int], recursos: Matriz
) -> list[float]:
    """Recurso que consume cada agente: suma de a_ij de sus tareas."""
    total: list[float] = [0] * len(recursos)
    for j, i in enumerate(asignacion):
        total[i] += recursos[i][j]
    return total


def es_factible_gap(
    asignacion: Sequence[int],
    recursos: Matriz,
    capacidades: Sequence[float],
) -> bool:
    """Cada tarea tiene un agente y ninguno excede su capacidad."""
    m, n = len(recursos), len(recursos[0])
    if len(asignacion) != n or not all(0 <= i < m for i in asignacion):
        return False
    return all(carga <= b for carga, b
               in zip(cargas_gap(asignacion, recursos), capacidades))


def costo_gap(asignacion: Sequence[int], costos: Matriz) -> float:
    """Costo total: suma de c_ij de cada tarea j con su agente i."""
    return sum(costos[i][j] for j, i in enumerate(asignacion))


def gap_enumeracion(
    costos: Matriz, recursos: Matriz, capacidades: Sequence[float]
) -> tuple[list[int] | None, float | None, int]:
    """GAP exacto revisando las m^n asignaciones (n pequeño).

    Devuelve la mejor asignación factible, su costo y el número de
    asignaciones factibles; (None, None, 0) si no hay ninguna.
    """
    m, n = len(costos), len(costos[0])
    mejor, valor, factibles = None, None, 0
    for asignacion in product(range(m), repeat=n):
        if not es_factible_gap(asignacion, recursos, capacidades):
            continue
        factibles += 1
        costo = costo_gap(asignacion, costos)
        if valor is None or costo < valor:
            mejor, valor = list(asignacion), costo
    return mejor, valor, factibles
