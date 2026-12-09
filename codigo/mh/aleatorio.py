"""Generadores de números aleatorios con semilla explícita.

Todo algoritmo aleatorizado del libro recibe un generador creado aquí,
nunca usa el estado global de ``random`` ni de ``numpy.random``. Así,
cada corrida se repite exactamente a partir de su semilla.
"""

from __future__ import annotations

import random

import numpy as np


def crear_generador(semilla: int) -> random.Random:
    """Devuelve un generador de la biblioteca estándar con semilla fija.

    Un objeto propio, en lugar de las funciones globales de ``random``,
    evita que dos partes del programa compartan y alteren el mismo
    estado aleatorio.
    """
    return random.Random(semilla)


def crear_generador_np(semilla: int) -> np.random.Generator:
    """Devuelve un generador de numpy con semilla fija."""
    return np.random.default_rng(semilla)


def semillas_corridas(
    num_corridas: int, semilla_base: int = 1
) -> list[int]:
    """Semillas para ``num_corridas`` réplicas de un experimento.

    Son enteros consecutivos a partir de ``semilla_base``: fáciles de
    documentar en el texto y de repetir.
    """
    if num_corridas < 1:
        raise ValueError("num_corridas debe ser positivo")
    return list(range(semilla_base, semilla_base + num_corridas))
