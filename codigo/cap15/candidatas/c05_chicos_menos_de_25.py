"""Candidata c05 (generación 2): variante de c03 con otros umbrales.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 2 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c03.

Idea: la de c03, pero un objeto es chico si pesa menos de 25 y el
hueco que se busca para él es 45, la escala de la distribución.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Ajuste exacto; si no, hueco cerca de 45 para los chicos."""
    hueco = libre - w
    if hueco == 0:
        return float(capacidad)
    if w < 25:
        return -abs(hueco - 45.0)
    return -float(hueco)
