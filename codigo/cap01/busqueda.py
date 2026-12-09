"""Búsqueda local estocástica con reinicios para el TSP (Algoritmo 1.3).

Un solo parámetro, el límite L de evaluaciones seguidas sin mejora,
convierte el mismo programa en tres métodos distintos:

- L = 0: búsqueda aleatoria pura (cada candidata es un ciclo al azar);
- L = None (infinito): búsqueda local estocástica sin reinicios;
- 0 < L < infinito: búsqueda local estocástica con reinicios.

Es la versión clara: cada candidata se evalúa completa, en O(n). La
evaluación incremental, en O(1), se estudia en el capítulo 7.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from mh.tsp import (
    Numero,
    ciclo_aleatorio,
    invertir_tramo,
    longitud_ciclo,
    movimientos_inversion,
)


@dataclass
class Resultado:
    """Resultado de una corrida.

    ``historia[e - 1]`` es el mejor valor conocido después de la
    evaluación número e; su longitud es el número de evaluaciones.
    """

    mejor_ciclo: list[int]
    mejor_valor: Numero
    historia: list[Numero]


# [ble_ini]
def busqueda_local_estocastica(
    distancias: Sequence[Sequence[Numero]],
    ciclo_inicial: Sequence[int],
    presupuesto: int,
    limite: int | None,
    rng: random.Random,
    traza: list[tuple] | None = None,
) -> Resultado:
    """Algoritmo 1.3: presupuesto = B evaluaciones; limite = L.

    ``limite=None`` representa L infinito (nunca se reinicia). Si se
    pasa una lista en ``traza``, se le agrega una fila por evaluación.
    """
    n = len(distancias)
    movimientos = movimientos_inversion(n)
    x = list(ciclo_inicial)
    fx = longitud_ciclo(x, distancias)  # línea 1
    mejor, fmejor = x, fx  # línea 2
    sin_mejora = 0
    historia = [fmejor]
    while len(historia) < presupuesto:  # línea 3
        if limite is not None and sin_mejora >= limite:  # línea 4
            x = ciclo_aleatorio(n, rng)  # línea 5
            fx = longitud_ciclo(x, distancias)
            sin_mejora = 0
            candidata, fy, movimiento = x, fx, None
        else:
            movimiento = rng.choice(movimientos)  # línea 7
            candidata = invertir_tramo(x, *movimiento)  # línea 8
            fy = longitud_ciclo(candidata, distancias)
            sin_mejora = 0 if fy < fx else sin_mejora + 1  # línea 9
            if fy <= fx:  # línea 10
                x, fx = candidata, fy
        if fx < fmejor:  # línea 11
            mejor, fmejor = x, fx
        historia.append(fmejor)  # línea 12
        if traza is not None:
            traza.append((movimiento, candidata, fy, x is candidata,
                          fx, fmejor))
    return Resultado(mejor, fmejor, historia)  # línea 13
# [ble_fin]
