"""Candidata c06 (generación 2): c03 con ajustes casi exactos.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 2 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c03.

Idea: la de c03, pero un hueco de 3 unidades o menos también gana,
porque casi ningún objeto podrá llenarlo después; entre ellos, el
menor.
"""


# [c06_ini]
def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Ajuste casi exacto; si no, hueco cerca de 40 para los chicos."""
    hueco = libre - w
    if hueco <= 3:
        return float(capacidad - hueco)
    if w < 30:
        return -abs(hueco - 40.0)
    return -float(hueco)
# [c06_fin]
