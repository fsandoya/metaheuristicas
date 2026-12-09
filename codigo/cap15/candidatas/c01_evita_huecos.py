"""Candidata c01 (generación 1): mejor ajuste que evita huecos chicos.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 1 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Una idea parecida se probó antes, en
el piloto de la propuesta del capítulo.

Idea: como el mejor ajuste, pero un hueco de 1 a 9 unidades cuenta
como si tuviera 20 más, porque casi ningún objeto futuro cabe en él.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Mejor ajuste con castigo a los huecos de 1 a 9 unidades."""
    hueco = libre - w
    if 0 < hueco < 10:
        return -(hueco + 20.0)
    return -float(hueco)
