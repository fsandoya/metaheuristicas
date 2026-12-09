"""Candidata c02 (generación 1): menor desperdicio esperado.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 1 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md.

Idea: el desperdicio esperado de un contenedor es el hueco que deja el
objeto por la probabilidad de que el próximo objeto (Weibull de escala
45 y forma 3) no quepa en él; se elige el menor. Abrir un contenedor
nuevo es lo último.
"""

import math


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Menos el hueco por la probabilidad de que no se llene."""
    if libre == capacidad:
        return -float(capacidad)
    hueco = libre - w
    return -hueco * math.exp(-((hueco / 45.0) ** 3))
