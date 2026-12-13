"""Generadores con semilla (sección A.2).

Muestra la convención del libro: cada corrida crea su propio generador
a partir de una semilla y se lo pasa a las funciones que sortean. La
salida se imprime y se guarda en tablas/apA/semillas.txt, que el libro
reproduce tal cual.

Uso, desde la carpeta codigo/:  python -m apA.semillas
"""

from __future__ import annotations

from apA import TABLAS
from mh.aleatorio import crear_generador, crear_generador_np
from mh.tsp import ciclo_aleatorio


# [semillas_ini]
def dos_ciclos(semilla: int) -> list[list[int]]:
    """Dos ciclos al azar de 8 ciudades con un mismo generador."""
    rng = crear_generador(semilla)  # un random.Random propio
    return [ciclo_aleatorio(8, rng), ciclo_aleatorio(8, rng)]


def permutacion(semilla: int) -> list[int]:
    """Una permutación de 0, ..., 7 con un generador de numpy."""
    rng = crear_generador_np(semilla)  # numpy.random.default_rng
    return rng.permutation(8).tolist()
# [semillas_fin]


def informe() -> list[str]:
    """Líneas de la salida: dos_ciclos con las semillas 1, 1 y 2, y
    permutacion con la 1."""
    return [
        f"dos_ciclos(1):  {dos_ciclos(1)}",
        f"dos_ciclos(1):  {dos_ciclos(1)}",
        f"dos_ciclos(2):  {dos_ciclos(2)}",
        f"permutacion(1): {permutacion(1)}",
    ]


def main() -> None:
    lineas = informe()
    print("\n".join(lineas))
    TABLAS.mkdir(parents=True, exist_ok=True)
    (TABLAS / "semillas.txt").write_text("\n".join(lineas) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
