"""Elaboración de horarios de exámenes (exam timetabling).

Hay n exámenes y una matriz simétrica ``conflictos`` en la que
conflictos[i][k] es el número de estudiantes que rinden a la vez los
exámenes i y k. Un horario es una lista ``franja`` en la que franja[i]
es la franja horaria (0, 1, 2, ...) del examen i.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

Matriz = Sequence[Sequence[int]]
PESOS_CARTER = {1: 16, 2: 8, 3: 4, 4: 2, 5: 1}  # separación → peso


def es_horario_factible(
    franja: Sequence[int], conflictos: Matriz
) -> bool:
    """Restricción dura: dos exámenes con estudiantes en común nunca
    van en la misma franja."""
    return all(franja[i] != franja[k]
               for i, k in combinations(range(len(franja)), 2)
               if conflictos[i][k] > 0)


def num_franjas(franja: Sequence[int]) -> int:
    """Número de franjas distintas que usa el horario."""
    return len(set(franja))


# [proximidad_ini]
def costo_proximidad(
    franja: Sequence[int], conflictos: Matriz, num_estudiantes: int
) -> float:
    """Costo de Carter et al. (1996): cada estudiante con dos exámenes
    separados por s = 1, ..., 5 franjas suma 2^(5 - s); se divide por
    el número de estudiantes."""
    total = 0
    for i, k in combinations(range(len(franja)), 2):
        separacion = abs(franja[i] - franja[k])
        total += conflictos[i][k] * PESOS_CARTER.get(separacion, 0)
    return total / num_estudiantes
# [proximidad_fin]


def coloreo_exacto(conflictos: Matriz) -> list[int]:
    """Horario con el menor número de franjas (número cromático del
    grafo de conflictos), por búsqueda con retroceso. Solo sirve para
    pocos exámenes."""
    n = len(conflictos)
    for k in range(1, n + 1):  # prueba con 1, 2, ... franjas
        franja = [-1] * n
        if _colorear(0, k, franja, conflictos):
            return franja
    return []


def _colorear(
    i: int, k: int, franja: list[int], conflictos: Matriz
) -> bool:
    """Intenta dar franja a los exámenes i, i+1, ... con k franjas."""
    if i == len(franja):
        return True
    usadas = max(franja[:i], default=-1) + 1
    for f in range(min(k, usadas + 1)):  # una franja nueva a la vez
        if all(franja[j] != f or conflictos[i][j] == 0
               for j in range(i)):
            franja[i] = f
            if _colorear(i + 1, k, franja, conflictos):
                return True
    franja[i] = -1
    return False
