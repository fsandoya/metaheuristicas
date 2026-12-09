"""Problema de la mochila 0-1 (KP).

Una solución es un vector binario x: x[j] = 1 si el objeto j entra en
la mochila. La enumeración es la de la sección 3.1; la programación
dinámica (Algoritmo 3.2) y el voraz modificado (Algoritmo 3.3) llevan
comentarios "# línea k" que remiten a sus seudocódigos.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass
class InstanciaMochila:
    """Valores v_j, pesos w_j y capacidad W de una mochila 0-1."""

    valores: list[float]
    pesos: list[float]
    capacidad: float

    @property
    def n(self) -> int:
        """Número de objetos."""
        return len(self.valores)


def valor_total(x: Sequence[int], instancia: InstanciaMochila) -> float:
    """Suma de los valores de los objetos elegidos."""
    return sum(v for v, xj in zip(instancia.valores, x) if xj)


def peso_total(x: Sequence[int], instancia: InstanciaMochila) -> float:
    """Suma de los pesos de los objetos elegidos."""
    return sum(w for w, xj in zip(instancia.pesos, x) if xj)


def es_factible(x: Sequence[int], instancia: InstanciaMochila) -> bool:
    """El vector es binario, de longitud n, y respeta la capacidad."""
    return (
        len(x) == instancia.n
        and all(xj in (0, 1) for xj in x)
        and peso_total(x, instancia) <= instancia.capacidad
    )


def _exigir_enteros(instancia: InstanciaMochila) -> None:
    """Los pesos y la capacidad deben ser enteros no negativos."""
    numeros = [*instancia.pesos, instancia.capacidad]
    if any(int(p) != p or p < 0 for p in numeros):
        raise ValueError("pesos y capacidad deben ser enteros >= 0")


# [enumeracion_ini]
def mochila_enumeracion(
    instancia: InstanciaMochila,
) -> tuple[list[int], float]:
    """Resuelve la mochila revisando los 2^n vectores (sección 3.1).

    product((0, 1), repeat=n) genera los vectores binarios en orden
    lexicográfico. Cada uno cuesta O(n): el total es O(n 2^n).
    """
    mejor_x, mejor_valor = [0] * instancia.n, 0  # línea 1
    for x in product((0, 1), repeat=instancia.n):  # línea 2
        peso = peso_total(x, instancia)  # línea 3
        valor = valor_total(x, instancia)
        if peso <= instancia.capacidad and valor > mejor_valor:  # 4
            mejor_x, mejor_valor = list(x), valor
    return mejor_x, mejor_valor  # línea 5
# [enumeracion_fin]


# [dp_ini]
def mochila_dp(
    instancia: InstanciaMochila,
) -> tuple[list[int], float, list[list[float]]]:
    """Mochila 0-1 por programación dinámica (Algoritmo 3.2).

    F[j][c] es el mejor valor que se logra con los j primeros objetos
    y capacidad c. Devuelve una solución óptima, su valor y la tabla F,
    de (n + 1) x (W + 1) celdas. Pesos y capacidad deben ser enteros.
    """
    _exigir_enteros(instancia)
    n, capacidad = instancia.n, int(instancia.capacidad)
    valores = instancia.valores
    pesos = [int(p) for p in instancia.pesos]
    F = [[0] * (capacidad + 1)]  # línea 1: la fila j = 0
    for j in range(1, n + 1):  # línea 2
        vj, wj = valores[j - 1], pesos[j - 1]
        anterior, fila = F[j - 1], [0] * (capacidad + 1)
        for c in range(capacidad + 1):  # línea 3
            fila[c] = anterior[c]  # línea 4: sin el objeto j
            if wj <= c and anterior[c - wj] + vj > fila[c]:  # línea 5
                fila[c] = anterior[c - wj] + vj  # línea 6: con j
        F.append(fila)
    x, c = [0] * n, capacidad  # línea 7
    for j in range(n, 0, -1):  # línea 8
        if F[j][c] != F[j - 1][c]:  # línea 9: el objeto j se usó
            x[j - 1] = 1  # línea 10
            c -= pesos[j - 1]
    return x, F[n][capacidad], F  # línea 11
# [dp_fin]


def mochila_dp_valor(instancia: InstanciaMochila) -> float:
    """Valor óptimo por programación dinámica, con numpy.

    Es el Algoritmo 3.2 con una sola fila: al procesar el objeto j, la
    fila nueva es el máximo entre la anterior (sin j) y la anterior
    desplazada w_j posiciones más v_j (con j). numpy hace cada fila
    con una operación vectorial. Usa O(W) memoria y no reconstruye
    la solución.
    """
    _exigir_enteros(instancia)
    capacidad = int(instancia.capacidad)
    tipo = np.int64 if all(float(v).is_integer()
                           for v in instancia.valores) else np.float64
    fila = np.zeros(capacidad + 1, dtype=tipo)
    for vj, wj in zip(instancia.valores, instancia.pesos):
        wj = int(wj)
        if wj <= capacidad:
            con_j = fila[: capacidad + 1 - wj] + vj  # se calcula antes
            np.maximum(fila[wj:], con_j, out=fila[wj:])
    return fila[capacidad].item()


# [voraz_ini]
def voraz_razon(instancia: InstanciaMochila) -> list[int]:
    """Voraz por razón valor/peso (líneas 1 a 4 del Algoritmo 3.3).

    Recorre los objetos de mayor a menor v_j/w_j (los empates, por
    índice) y toma cada uno que todavía cabe.
    """
    orden = sorted(range(instancia.n),  # línea 1
                   key=lambda j: -instancia.valores[j]
                   / instancia.pesos[j])
    x, carga = [0] * instancia.n, 0  # línea 2
    for j in orden:  # línea 3
        if carga + instancia.pesos[j] <= instancia.capacidad:  # 4
            x[j], carga = 1, carga + instancia.pesos[j]
    return x


def voraz_modificado(instancia: InstanciaMochila) -> list[int]:
    """Mejor entre el voraz y el objeto más valioso (Algoritmo 3.3).

    Si todo objeto cabe solo en la mochila, el valor es al menos la
    mitad del óptimo. Los objetos que no caben solos se ignoran.
    """
    x = voraz_razon(instancia)  # líneas 1 a 4
    caben = [j for j in range(instancia.n)
             if instancia.pesos[j] <= instancia.capacidad]
    if caben:
        mejor = max(caben, key=lambda j: instancia.valores[j])  # 5
        if instancia.valores[mejor] > valor_total(x, instancia):  # 6
            x = [0] * instancia.n
            x[mejor] = 1
    return x  # línea 7
# [voraz_fin]

