"""Candidata c08 (generación 2): una franja de huecos para los chicos.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 2 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c03.

Idea: un objeto chico prefiere cualquier contenedor en que deje un
hueco entre 30 y 60, y entre ellos, el mejor ajuste; si no hay
ninguno, el mejor ajuste. Los demás objetos siguen el mejor ajuste.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Mejor ajuste, con premio a los huecos de 30 a 60 si w < 30."""
    hueco = libre - w
    if hueco == 0:
        return 2.0 * capacidad
    if w < 30 and 30 <= hueco <= 60:
        return float(capacidad - hueco)
    return -float(hueco)
