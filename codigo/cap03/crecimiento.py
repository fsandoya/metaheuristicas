"""Crecimiento de las funciones de la sección 3.1.

- tablas/cap03/crecimiento.tex: tiempo que tardan f(n) operaciones en
  un computador que hace 10^9 operaciones por segundo;
- tablas/cap03/crecimiento_cifras.tex: los tres tiempos que cita el
  texto.

Reutiliza tiempo_legible del capítulo 1. No hay aleatoriedad. Uso,
desde la carpeta codigo/:  python -m cap03.crecimiento
"""

from __future__ import annotations

import math
from collections.abc import Callable

from cap01.explosion import tiempo_legible
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas

FUENTE = "cap03/crecimiento.py (sin aleatoriedad)"
OPERACIONES_POR_SEGUNDO = 10**9
TAMANOS = (10, 20, 30, 50, 100)

FUNCIONES: tuple[tuple[str, Callable[[int], float]], ...] = (
    (r"\(\log_2 n\)", lambda n: math.log2(n)),
    (r"\(n\)", lambda n: n),
    (r"\(n \log_2 n\)", lambda n: n * math.log2(n)),
    (r"\(n^2\)", lambda n: n**2),
    (r"\(n^3\)", lambda n: n**3),
    (r"\(2^n\)", lambda n: 2**n),
    (r"\(n!\)", math.factorial),
)


def tiempo_fino(segundos: float) -> str:
    """Como tiempo_legible, pero en nanosegundos, microsegundos o
    milisegundos bajo un segundo.

    Bajo 10 unidades se muestra un decimal; desde 10, ninguno.
    """
    unidades = (("ns", 1e-9), (r"\(\mu\)s", 1e-6), ("ms", 1e-3))
    for unidad, escala in unidades:
        valor = round(segundos / escala, 1)
        if valor < 1000:
            return (f"{valor:.1f} {unidad}" if valor < 10
                    else f"{valor:.0f} {unidad}")
    return tiempo_legible(segundos)


def filas_crecimiento() -> list[list[str]]:
    """Tiempo de f(n) operaciones para cada función y cada n."""
    return [[rotulo, *[tiempo_fino(f(n) / OPERACIONES_POR_SEGUNDO)
                       for n in TAMANOS]]
            for rotulo, f in FUNCIONES]


def main() -> None:
    escribir_tabla_latex(
        carpeta_tablas(3) / "crecimiento.tex",
        [r"\(f(n)\)", *[rf"\(n = {n}\)" for n in TAMANOS]],
        filas_crecimiento(), alineacion="@{}l" + "r" * len(TAMANOS)
        + "@{}", fuente=FUENTE)
    segundos = 1 / OPERACIONES_POR_SEGUNDO
    cifras = {
        "CrecCuboCien": tiempo_fino(100**3 * segundos),
        "CrecDosNCincuenta": tiempo_fino(2**50 * segundos),
        "CrecFactorialVeinte": tiempo_fino(math.factorial(20) * segundos),
    }
    escribir_cifras_latex(carpeta_tablas(3) / "crecimiento_cifras.tex",
                          cifras, fuente=FUENTE)
    for fila in filas_crecimiento():
        print(" | ".join(fila))


if __name__ == "__main__":
    main()
