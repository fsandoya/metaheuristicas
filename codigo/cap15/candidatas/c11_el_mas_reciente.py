"""Candidata c11 (generación 3): c06 con desempate por el más reciente.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 3 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c06.

Idea: la de c06, pero entre contenedores con la misma prioridad se
prefiere el más reciente (mayor k), que suele tener más mezcla de
tamaños por delante. Nunca se prefiere el contenedor nuevo por eso.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """c06 con un premio diminuto al índice del contenedor."""
    hueco = libre - w
    premio = 0.0 if libre == capacidad else k * 1e-6
    if hueco <= 3:
        return capacidad - hueco + premio
    if w < 30:
        return -abs(hueco - 40.0) + premio
    return -hueco + premio
