"""El cruce de un punto y la mutación con cadenas de bits (Figura
12.1).

Dibuja dos padres de ocho bits, el hijo que da el cruce de un punto
con el corte CORTE y ese hijo después de que la mutación le cambia el
bit de la posición MUTA. Cada bit va en una casilla, y las casillas
grises son las que vienen del primer padre.

Genera figuras/cap12/operadores.pdf. Las cadenas, el corte y la
posición que muta son fijos: el script no sortea nada.
Uso, desde la carpeta codigo/:  python -m cap12.figura_operadores
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from mh.genetico import hijo_un_punto
from mh.graficos import CM, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras

P1 = [1, 0, 1, 1, 0, 0, 1, 0]
P2 = [0, 1, 1, 0, 1, 1, 0, 1]
CORTE = 3  # el hijo recibe del primer padre los bits 1 a CORTE
MUTA = 6  # posición, contada desde 1, del bit que cambia
GRIS = "0.82"  # tono de las casillas que vienen del primer padre
LADO_CM = 0.5  # lado de una casilla


def cambiar_bit(x: Sequence[int], posicion: int) -> list[int]:
    """Copia de la cadena con el bit de esa posición (contada desde
    1) cambiado."""
    y = list(x)
    y[posicion - 1] = 1 - y[posicion - 1]
    return y


def fila_de_casillas(panel: plt.Axes, x: float, y: float,
                     bits: Sequence[int], tonos: Sequence[str],
                     rotulo: str, gruesa: int | None = None) -> None:
    """Una cadena con cada bit en su casilla y el rótulo a la
    izquierda. La casilla de la posición ``gruesa`` (desde 1) lleva
    el borde más grueso."""
    panel.text(x - 0.35, y + 0.5, rotulo, ha="right", va="center")
    for k, bit in enumerate(bits):
        marcada = k + 1 == gruesa
        panel.add_patch(Rectangle(
            (x + k, y), 1, 1, facecolor=tonos[k], edgecolor="black",
            linewidth=1.6 if marcada else 0.6,
            zorder=3 if marcada else 2))
        panel.text(x + k + 0.5, y + 0.5, str(bit), ha="center",
                   va="center", zorder=4)


def dibujar(ruta: Path) -> Path:
    """(a) El cruce de un punto de P1 y P2. (b) La mutación del hijo:
    la casilla de borde grueso es la del bit que cambia."""
    n = len(P1)
    hijo = hijo_un_punto(P1, P2, CORTE)
    tonos = [GRIS] * CORTE + ["white"] * (n - CORTE)
    xa, xb = 2.7, n + 7.6  # borde izquierdo de las casillas
    ancho, alto = xb + n + 0.1, 5.9
    estilo_libro()
    figura = plt.figure(figsize=(ancho * LADO_CM * CM,
                                 alto * LADO_CM * CM))
    panel = figura.add_axes((0, 0, 1, 1))
    fila_de_casillas(panel, xa, 2.6, P1, [GRIS] * n, "padre 1")
    fila_de_casillas(panel, xa, 1.4, P2, ["white"] * n, "padre 2")
    fila_de_casillas(panel, xa, -0.4, hijo, tonos, "hijo")
    panel.plot([xa + CORTE] * 2, [-0.7, 3.9], "--", color="black",
               linewidth=0.9, zorder=5)
    panel.text(xa + CORTE, 3.95, "corte", ha="center", va="bottom",
               fontsize=8)
    fila_de_casillas(panel, xb, 2.1, hijo, tonos, "hijo", MUTA)
    fila_de_casillas(panel, xb, 0.1, cambiar_bit(hijo, MUTA), tonos,
                     "hijo mutado", MUTA)
    centro = xb + MUTA - 0.5
    panel.annotate(
        "", xy=(centro, 1.17), xytext=(centro, 2.03),
        arrowprops={"arrowstyle": "-|>", "color": "black",
                    "linewidth": 0.8, "shrinkA": 0, "shrinkB": 0})
    for x, titulo in ((xa, "(a) Cruce de un punto"),
                      (xb, "(b) Mutación")):
        panel.text(x + n / 2, 4.9, titulo, ha="center", va="bottom")
    panel.set_xlim(0, ancho)
    panel.set_ylim(-0.8, alto - 0.8)
    panel.set_aspect("equal")
    panel.set_axis_off()
    return guardar_figura(figura, ruta)


def main() -> None:
    print(dibujar(carpeta_figuras(12) / "operadores.pdf"))


if __name__ == "__main__":
    main()
