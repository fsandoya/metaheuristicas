"""Esquemas de los movimientos entre dos rutas del ruteo de vehículos
(sección 7.5): reubicación, intercambio y 2-opt*.

Escribe figuras/cap07/movimientos_vrp.pdf. Cada columna es un
movimiento sobre dos rutas que salen del depósito 0 (el cuadrado) y
vuelven a él: arriba, antes, con los arcos que el movimiento quita en
trazo discontinuo; abajo, después, con los arcos que agrega en negro y
gruesos. Los arcos que no cambian van en gris. Las letras son las de
las fórmulas del texto; los clientes sin letra no intervienen.

No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap07.figura_movimientos_vrp
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt

from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras

Arco = tuple[str, str]
Ruta = Sequence[str]

DEPOSITO = "0"
# Cada movimiento: título, posición de cada cliente, hacia dónde va su
# rótulo (en puntos) y las dos rutas antes y después. Los clientes
# cuyo nombre empieza con un punto se dibujan sin letra.
MOVIMIENTOS: list[tuple[str, dict, dict, list[Ruta], list[Ruta]]] = [
    ("(a) Reubicación",
     {"a": (-1.6, 1.5), "b": (-0.45, 1.05), "v": (0.5, 2.6),
      "u": (0.7, 1.2), "w": (1.6, 1.6)},
     {"a": (-7, 0), "b": (-1, 8), "v": (0, 7), "u": (-7, 2),
      "w": (7, 0)},
     [["a", "v", "b"], ["u", "w"]],
     [["a", "b"], ["u", "v", "w"]]),
    ("(b) Intercambio",
     {"a": (-1.6, 1.1), "b": (-0.5, 1.5), "w": (-0.9, 2.8),
      "u": (0.5, 1.5), "z": (1.6, 1.1), "v": (0.9, 2.8)},
     {"a": (-7, 0), "b": (-6, -4), "w": (0, 7), "u": (6, -4),
      "z": (7, 0), "v": (0, 7)},
     [["a", "v", "b"], ["u", "w", "z"]],
     [["a", "w", "b"], ["u", "v", "z"]]),
    ("(c) 2-opt*",
     {".p": (-1.6, 0.9), "a": (-1.55, 2.0), "b": (0.75, 2.9),
      ".q": (0.5, 1.5), ".r": (1.6, 0.9), "u": (1.55, 2.0),
      "w": (-0.75, 2.9), ".s": (-0.5, 1.5)},
     {"a": (-7, 2), "b": (4, 6), "u": (7, 2), "w": (-4, 6)},
     [[".p", "a", "b", ".q"], [".r", "u", "w", ".s"]],
     [[".p", "a", "w", ".s"], [".r", "u", "b", ".q"]]),
]


def arcos(rutas: Sequence[Ruta]) -> set[Arco]:
    """Arcos de las rutas, con la salida y el regreso al depósito."""
    todos = set()
    for ruta in rutas:
        orden = [DEPOSITO, *ruta, DEPOSITO]
        todos |= set(zip(orden, orden[1:]))
    return todos


def dibujar(ejes, posiciones: dict, rotulos: dict,
            antes: Sequence[Ruta], despues: Sequence[Ruta],
            mostrar_quitados: bool) -> None:
    """Las rutas ``despues`` con los arcos nuevos en negro y gruesos
    o, con ``mostrar_quitados``, las rutas ``antes`` con los arcos que
    el movimiento quita en trazo discontinuo."""
    lugar = posiciones | {DEPOSITO: (0.0, 0.0)}
    viejos, nuevos = arcos(antes), arcos(despues)
    if mostrar_quitados:
        cambia = {"linestyle": "--", "linewidth": 0.9, "color": "black"}
        dibujados, cambiados = viejos, viejos - nuevos
    else:
        cambia = {"linewidth": 1.5, "color": "black"}
        dibujados, cambiados = nuevos, nuevos - viejos
    for arco in sorted(dibujados):
        estilo = (cambia if arco in cambiados
                  else {"linewidth": 0.8, "color": "0.6"})
        ejes.annotate(
            "", xy=lugar[arco[1]], xytext=lugar[arco[0]], zorder=1,
            arrowprops={"arrowstyle": "-|>", "shrinkA": 2.5,
                        "shrinkB": 2.5, "mutation_scale": 6} | estilo)
    xs, ys = zip(*posiciones.values())
    ejes.scatter(xs, ys, s=9, color="black", zorder=2)
    ejes.scatter([0], [0], marker="s", s=30, color="black", zorder=2)
    for nombre, desplazamiento in (rotulos | {DEPOSITO: (0, -8)}).items():
        ejes.annotate(nombre if nombre == DEPOSITO else f"${nombre}$",
                      lugar[nombre], xytext=desplazamiento,
                      textcoords="offset points", ha="center",
                      va="center", fontsize=8)
    ejes.set_xlim(-2.0, 2.0)
    ejes.set_ylim(-0.45, 3.25)
    ejes.set_aspect("equal")
    ejes.set_axis_off()


def main() -> None:
    estilo_libro()
    ancho = 0.8 * ANCHO_TEXTO_CM * CM
    figura, rejilla = plt.subplots(2, len(MOVIMIENTOS),
                                   figsize=(ancho, 0.62 * ancho))
    for k, (titulo, posiciones, rotulos, antes, despues) in enumerate(
            MOVIMIENTOS):
        clientes = sorted(c for ruta in antes for c in ruta)
        # el movimiento no quita ni agrega clientes
        assert clientes == sorted(c for ruta in despues for c in ruta)
        dibujar(rejilla[0][k], posiciones, rotulos, antes, despues,
                True)
        dibujar(rejilla[1][k], posiciones, rotulos, antes, despues,
                False)
        rejilla[0][k].set_title(titulo, fontsize=8)
    for fila, texto in zip(rejilla, ("Antes", "Después")):
        fila[0].text(-0.04, 0.5, texto, transform=fila[0].transAxes,
                     rotation=90, ha="right", va="center", fontsize=8)
    figura.subplots_adjust(left=0.05, right=1.0, wspace=0.04,
                           hspace=0.06)
    guardar_figura(figura,
                   carpeta_figuras(7) / "movimientos_vrp.pdf")
    print("figuras/cap07/movimientos_vrp.pdf")


if __name__ == "__main__":
    main()
