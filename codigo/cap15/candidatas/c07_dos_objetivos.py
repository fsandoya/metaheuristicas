"""Candidata c07 (generación 2): dos huecos buenos para los chicos.

Procedencia: escrita por un modelo de lenguaje (Claude, de Anthropic)
el 2026-12-08, en la generación 2 de la sesión que registra
cap15/candidatas/sesion.md, con las instrucciones de
cap15/candidatas/instruccion.md. Parte de c03 y del mejor ajuste.

Idea: para un objeto chico hay dos huecos buenos: casi cero (cierra el
contenedor) o cerca de 40 (queda espacio para un objeto típico); se
mide la distancia al más cercano. Los demás siguen el mejor ajuste.
"""


def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:
    """Distancia del hueco a 0 o a 40 para los chicos."""
    hueco = libre - w
    if hueco == 0:
        return float(capacidad)
    if w < 30:
        return -min(float(hueco), abs(hueco - 40.0))
    return -float(hueco)
