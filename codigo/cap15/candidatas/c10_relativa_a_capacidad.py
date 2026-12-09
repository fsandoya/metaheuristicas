"""Candidata c10 (generación 3): c06 con umbrales relativos.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 3 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c06.

Idea: la de c06 con los umbrales como fracciones de la capacidad
(3 %, 30 % y 40 % de W), para que no dependan de que W valga 100.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """c06 con umbrales proporcionales a la capacidad."""
    hueco = libre - w
    if hueco <= 0.03 * capacidad:
        return float(capacidad - hueco)
    if w < 0.3 * capacidad:
        return -abs(hueco - 0.4 * capacidad)
    return -float(hueco)
