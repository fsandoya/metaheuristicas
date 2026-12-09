"""Las n reinas, un primer ejemplo de búsqueda local (sección 7.1).

Una solución es una lista de n casillas distintas (fila, columna), con
filas y columnas numeradas de 1 a n; la fila 1 es la de abajo, como en
el ajedrez. La función f cuenta los pares de reinas que se atacan y se
minimiza: un tablero con f = 0 resuelve el problema.

Las tres vecindades mueven una reina a una casilla libre: de su columna
(vertical), de su fila (horizontal) o de sus diagonales (diagonal). No
importa si hay otras reinas en el camino.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence

from mh.busqueda_local import Vecindad

Casilla = tuple[int, int]  # (fila, columna)
Movimiento = tuple[int, Casilla]  # (reina, casilla de destino)
DIRECCIONES = ("vertical", "horizontal", "diagonal")


def se_atacan(a: Casilla, b: Casilla) -> bool:
    """Dos reinas se atacan si comparten fila, columna o diagonal."""
    return (a[0] == b[0] or a[1] == b[1]
            or abs(a[0] - b[0]) == abs(a[1] - b[1]))


def ataques(reinas: Sequence[Casilla]) -> int:
    """f: número de pares de reinas que se atacan."""
    return sum(se_atacan(a, b)
               for i, a in enumerate(reinas) for b in reinas[i + 1:])


def ataques_desde(
    reinas: Sequence[Casilla], i: int, casilla: Casilla
) -> int:
    """Reinas, sin contar la i, que atacan la casilla dada."""
    return sum(se_atacan(casilla, b)
               for k, b in enumerate(reinas) if k != i)


def destinos(casilla: Casilla, direccion: str, n: int) -> list[Casilla]:
    """Casillas a las que lleva un movimiento, en un orden fijo."""
    fila, columna = casilla
    if direccion == "vertical":
        return [(f, columna) for f in range(1, n + 1) if f != fila]
    if direccion == "horizontal":
        return [(fila, c) for c in range(1, n + 1) if c != columna]
    pasos = [(d * s, d * t) for d in range(1, n)
             for s in (1, -1) for t in (1, -1)]
    return [(fila + df, columna + dc) for df, dc in pasos
            if 1 <= fila + df <= n and 1 <= columna + dc <= n]


def vecindad_reinas(direccion: str, n: int = 8) -> Vecindad:
    """Mover una reina a una casilla libre en la dirección dada."""
    if direccion not in DIRECCIONES:
        raise ValueError(f"dirección desconocida: {direccion}")

    def movimientos(x: Sequence[Casilla]) -> Iterator[Movimiento]:
        ocupadas = set(x)
        for i, casilla in enumerate(x):
            for destino in destinos(casilla, direccion, n):
                if destino not in ocupadas:
                    yield i, destino

    def delta(x: Sequence[Casilla], m: Movimiento) -> int:
        i, destino = m  # solo cambian los ataques de la reina i
        return ataques_desde(x, i, destino) - ataques_desde(x, i, x[i])

    def aplicar(x: Sequence[Casilla], m: Movimiento) -> list[Casilla]:
        i, destino = m
        return [*x[:i], destino, *x[i + 1:]]

    return Vecindad(direccion, movimientos, delta, aplicar)


def tablero_por_columnas(rng: random.Random, n: int = 8) -> list[Casilla]:
    """Una reina en cada columna, en una fila al azar."""
    return [(rng.randint(1, n), c) for c in range(1, n + 1)]


def tablero_libre(rng: random.Random, n: int = 8) -> list[Casilla]:
    """n casillas distintas elegidas al azar en todo el tablero."""
    casillas = [(f, c) for f in range(1, n + 1) for c in range(1, n + 1)]
    return rng.sample(casillas, n)


def soluciones(n: int = 8) -> Iterator[list[Casilla]]:
    """Todos los tableros con f = 0, por vuelta atrás: se coloca una
    reina por columna y se descarta la fila que ya está atacada."""

    def extender(parcial: list[Casilla]) -> Iterator[list[Casilla]]:
        columna = len(parcial) + 1
        if columna > n:
            yield list(parcial)
            return
        for fila in range(1, n + 1):
            if not any(se_atacan((fila, columna), b) for b in parcial):
                yield from extender([*parcial, (fila, columna)])

    return extender([])
