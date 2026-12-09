"""Candidata c12 (generación 3): c06 con la franja de c08.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 3 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c06 y de c08.

Idea: un hueco de 3 o menos gana; después, un objeto chico prefiere
dejar un hueco entre 30 y 60 (y entre ellos, el menor); lo demás,
mejor ajuste.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Casi exacto; franja de 30 a 60 para los chicos; mejor ajuste."""
    hueco = libre - w
    if hueco <= 3:
        return 2.0 * capacidad - hueco
    if w < 30 and 30 <= hueco <= 60:
        return float(capacidad - hueco)
    return -float(hueco)
