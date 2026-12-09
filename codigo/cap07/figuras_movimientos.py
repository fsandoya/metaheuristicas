"""Esquemas de los movimientos 2-opt y 3-opt (secciones 7.2 y 7.3).

Las ciudades están en una circunferencia. Las aristas que el
movimiento quita van en trazo discontinuo; las que agrega, en negro y
gruesas; las que no cambian, en gris. Escribe:

- figuras/cap07/movimiento_2opt.pdf: un movimiento 2-opt que elimina
  un cruce;
- figuras/cap07/reconexiones_3opt.pdf: las siete formas de volver a
  unir los tres tramos que quedan al quitar tres aristas.

No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap07.figuras_movimientos
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import matplotlib.pyplot as plt

from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras

Arista = frozenset[int]

# 3-opt: doce ciudades; se quitan {a, b}, {c, d} y {e, f}, y quedan el
# tramo fijo (de f a a), S1 (de b a c) y S2 (de d a e).
N3 = 12
A, B, C, D, E, F = 2, 3, 6, 7, 10, 11
FIJO = [11, 0, 1, 2]
S1 = list(range(B, C + 1))
S2 = list(range(D, E + 1))
# Orden de los tramos después del fijo: (tramo, invertido)
RECONEXIONES = [
    ("(b) 2-opt", [(S1, True), (S2, False)]),
    ("(c) 2-opt", [(S1, False), (S2, True)]),
    ("(d) 2-opt", [(S2, True), (S1, True)]),
    ("(e) 3-opt", [(S1, True), (S2, True)]),
    ("(f) 3-opt", [(S2, False), (S1, False)]),
    ("(g) 3-opt", [(S2, False), (S1, True)]),
    ("(h) 3-opt", [(S2, True), (S1, False)]),
]


def posicion(k: int, n: int) -> tuple[float, float]:
    """Ciudad k de n en la circunferencia, en sentido horario."""
    angulo = math.pi / 2 - 2 * math.pi * (k + 0.5) / n
    return math.cos(angulo), math.sin(angulo)


def aristas(ciclo: Sequence[int]) -> set[Arista]:
    """Aristas del ciclo, sin orientación."""
    return {frozenset((ciclo[k - 1], ciclo[k]))
            for k in range(len(ciclo))}


def dibujar(ejes, n: int, antes: Sequence[int], despues: Sequence[int],
            rotulos: dict[int, str], titulo: str,
            mostrar_quitadas: bool) -> None:
    """Dibuja el ciclo ``despues`` y marca lo que cambió respecto de
    ``antes``; con ``mostrar_quitadas`` dibuja ``antes`` con las
    aristas que el movimiento quita."""
    viejas, nuevas = aristas(antes), aristas(despues)
    trazos = []
    if mostrar_quitadas:
        for arista in viejas:
            quitada = arista not in nuevas
            trazos.append((arista, {"color": "black", "linestyle": "--",
                                    "linewidth": 0.9} if quitada else
                           {"color": "0.6", "linewidth": 0.8}))
    else:
        for arista in nuevas:
            agregada = arista not in viejas
            trazos.append((arista, {"color": "black", "linewidth": 1.5}
                           if agregada else
                           {"color": "0.6", "linewidth": 0.8}))
    for arista, estilo in trazos:
        (x1, y1), (x2, y2) = (posicion(k, n) for k in sorted(arista))
        ejes.plot([x1, x2], [y1, y2], zorder=1, **estilo)
    xs, ys = zip(*(posicion(k, n) for k in range(n)))
    ejes.scatter(xs, ys, s=9, color="black", zorder=2)
    for k, rotulo in rotulos.items():
        x, y = posicion(k, n)
        ejes.annotate(rotulo, (x, y), xytext=(1.3 * x, 1.3 * y),
                      textcoords="data", ha="center", va="center",
                      fontsize=8, fontstyle="italic")
    ejes.set_title(titulo, fontsize=8)
    ejes.set_xlim(-1.45, 1.45)
    ejes.set_ylim(-1.45, 1.45)
    ejes.set_aspect("equal")
    ejes.set_axis_off()


def figura_2opt() -> None:
    """Antes, el ciclo tiene el cruce {a, b}, {d, e}; después de
    invertir el tramo de b a d, el cruce desaparece."""
    n = 10
    despues = list(range(n))
    antes = [0, 1, 6, 5, 4, 3, 2, 7, 8, 9]  # el tramo 2..6 al revés
    rotulos = {1: "a", 6: "b", 2: "d", 7: "e"}
    estilo_libro()
    ancho = 0.62 * ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 2, figsize=(ancho, 0.5 * ancho))
    dibujar(ejes[0], n, antes, despues, rotulos, "(a) Antes", True)
    dibujar(ejes[1], n, antes, despues, rotulos, "(b) Después", False)
    figura.subplots_adjust(wspace=0.1)
    guardar_figura(figura, carpeta_figuras(7) / "movimiento_2opt.pdf")


def ciclo_de(orden: list[tuple[list[int], bool]]) -> list[int]:
    """El ciclo que recorre el tramo fijo y después los otros dos."""
    ciclo = list(FIJO)
    for tramo, invertido in orden:
        ciclo += tramo[::-1] if invertido else tramo
    return ciclo


def figura_3opt() -> None:
    """El ciclo original y sus siete reconexiones."""
    original = list(range(N3))
    rotulos = {A: "a", B: "b", C: "c", D: "d", E: "e", F: "f"}
    quitadas = {frozenset((A, B)), frozenset((C, D)), frozenset((E, F))}
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, rejilla = plt.subplots(2, 4, figsize=(ancho, 0.55 * ancho))
    paneles = rejilla.ravel()
    # (e) no conserva ninguna de las tres: sirve para marcarlas
    dibujar(paneles[0], N3, original, ciclo_de(RECONEXIONES[3][1]),
            rotulos, "(a) Original", True)
    for panel, (titulo, orden) in zip(paneles[1:], RECONEXIONES):
        ciclo = ciclo_de(orden)
        assert sorted(ciclo) == original
        nuevas = aristas(ciclo) - aristas(original)
        conservadas = quitadas & aristas(ciclo)
        es_2opt = "2-opt" in titulo
        assert len(nuevas) == (2 if es_2opt else 3)
        assert len(conservadas) == (1 if es_2opt else 0)
        dibujar(panel, N3, original, ciclo, rotulos, titulo, False)
    figura.subplots_adjust(wspace=0.05, hspace=0.25)
    guardar_figura(figura, carpeta_figuras(7) / "reconexiones_3opt.pdf")


def main() -> None:
    figura_2opt()
    figura_3opt()
    print("figuras/cap07/movimiento_2opt.pdf y reconexiones_3opt.pdf")


if __name__ == "__main__":
    main()
