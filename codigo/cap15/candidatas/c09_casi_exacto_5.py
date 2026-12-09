"""Candidata c09 (generación 3): c06 con un margen de 5 unidades.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 3 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c06.

Idea: la de c06, pero un hueco de 5 unidades o menos cuenta como un
ajuste casi exacto.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Ajuste casi exacto (hasta 5); si no, como c03."""
    hueco = libre - w
    if hueco <= 5:
        return float(capacidad - hueco)
    if w < 30:
        return -abs(hueco - 40.0)
    return -float(hueco)
