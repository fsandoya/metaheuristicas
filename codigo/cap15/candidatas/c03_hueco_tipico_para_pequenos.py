"""Candidata c03 (generación 1): hueco típico para los objetos chicos.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 1 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md.

Idea: un objeto chico (menos de 30) va donde deje un hueco cercano a
40, el tamaño de un objeto típico, para que otro pueda llenarlo; los
demás objetos siguen el mejor ajuste. Un ajuste exacto gana siempre.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Ajuste exacto; si no, hueco cerca de 40 para los chicos."""
    hueco = libre - w
    if hueco == 0:
        return float(capacidad)
    if w < 30:
        return -abs(hueco - 40.0)
    return -float(hueco)
