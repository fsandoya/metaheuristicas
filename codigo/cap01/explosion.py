"""Número de soluciones de tres problemas según su tamaño (sec. 1.1).

Cuenta los ciclos del TSP simétrico, (n - 1)!/2, las secuencias del
flow shop de permutación, n!, y los subconjuntos de la mochila, 2^n.
La última columna supone, de forma optimista, que un computador evalúa
mil millones (10^9) de ciclos por segundo.

Uso, desde la carpeta codigo/:  python -m cap01.explosion
"""

from __future__ import annotations

from math import factorial

from mh.experimentos import entero_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas

TAMANOS = [5, 10, 15, 20, 25, 50, 100]
EVALUACIONES_POR_SEGUNDO = 10**9
SEGUNDOS_POR_ANO = 365.25 * 24 * 3600


def numero_latex(valor: int | float) -> str:
    """Entero exacto si es menor que un millón; si no, notación
    científica con tres cifras significativas."""
    if valor < 10**6 and float(valor).is_integer():
        return entero_latex(int(valor))
    mantisa, exponente = f"{float(valor):.2e}".split("e")
    return rf"\({mantisa}\times 10^{{{int(exponente)}}}\)"


def tiempo_legible(segundos: float) -> str:
    """Expresa un tiempo en la unidad más natural."""
    if segundos < 1:
        return "menos de 1 s"
    if segundos < 60:
        return f"{segundos:.1f} s"
    if segundos < 3600:
        return f"{segundos / 60:.1f} min"
    if segundos < 86400:
        return f"{segundos / 3600:.1f} h"
    if segundos < SEGUNDOS_POR_ANO:
        return f"{segundos / 86400:.1f} días"
    anos = segundos / SEGUNDOS_POR_ANO
    if anos < 1000:
        return f"{anos:.1f} años"
    return numero_latex(anos) + " años"


def filas_tabla() -> list[list[str]]:
    """Una fila por tamaño n."""
    filas = []
    for n in TAMANOS:
        ciclos = factorial(n - 1) // 2
        segundos = ciclos / EVALUACIONES_POR_SEGUNDO
        filas.append([
            str(n),
            numero_latex(ciclos),
            numero_latex(factorial(n)),
            numero_latex(2**n),
            tiempo_legible(segundos),
        ])
    return filas


def main() -> None:
    ruta = escribir_tabla_latex(
        carpeta_tablas(1) / "explosion.tex",
        [r"\(n\)", r"TSP: \((n-1)!/2\)", r"\textit{Flow shop}: \(n!\)",
         r"Mochila: \(2^n\)", "Tiempo (TSP)"],
        filas_tabla(),
        alineacion="rrrrr",
        fuente="cap01/explosion.py (sin aleatoriedad)",
    )
    print("Tabla escrita en", ruta)
    for fila in filas_tabla():
        print(" | ".join(fila))


if __name__ == "__main__":
    main()
