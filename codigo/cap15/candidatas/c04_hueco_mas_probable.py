"""Candidata c04 (generación 1): el hueco más fácil de llenar.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 1 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md.

Idea: la prioridad es la densidad de Weibull (escala 45, forma 3) del
hueco que deja el objeto: se prefiere el hueco que con más
probabilidad tenga el tamaño exacto de un objeto futuro. El ajuste
exacto gana y el contenedor nuevo va al final.
"""

import math


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Densidad de Weibull del hueco que queda."""
    if libre == capacidad:
        return -1.0
    hueco = libre - w
    if hueco == 0:
        return 1.0
    z = hueco / 45.0
    return (3.0 / 45.0) * z * z * math.exp(-(z**3))
