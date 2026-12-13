"""Figura del ejemplo de la sección 9.4: destruir y reparar en el CVRP
de diez clientes.

Escribe figuras/cap09/destruir_reparar.pdf, con cuatro mapas: el
óptimo local del VND; esa solución sin los clientes QUITADOS de
``cap09.ejemplo_lns``; la reparación voraz, y la reparación con
arrepentimiento. Los clientes quitados van en blanco, y cada ruta
tiene un tipo de trazo.

No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap09.figura_lns
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt

from cap09.ejemplo_lns import QUITADOS, instancia, optimo_local_vnd
from mh.distancias import Punto
from mh.graficos import (
    ANCHO_TEXTO_CM,
    CM,
    TRAZOS_RUTAS,
    estilo_libro,
    guardar_figura,
)
from mh.rutas import carpeta_figuras
from mh.vrp import (
    Rutas,
    costo_solucion,
    insercion_arrepentimiento,
    insercion_voraz,
    quitar_clientes,
)

# Los rótulos van arriba y a la derecha de cada punto, salvo estos
DESPLAZAR = {0: (-9, -4), 1: (-3, -9), 2: (4, -6), 4: (5, -2),
             9: (-8, -1)}


def dibujar_solucion(
    ejes: plt.Axes,
    puntos: Sequence[Punto],
    rutas: Rutas,
    titulo: str,
    trazos: Sequence[dict] | None = None,
    blancos: Sequence[int] = (),
) -> None:
    """Rutas de un CVRP con los clientes numerados y el depósito como
    un cuadrado. ``trazos[k]`` cambia las opciones de la línea de la
    ruta k; por omisión, cada ruta tiene un tipo de trazo, como en
    ``mh.graficos.dibujar_rutas``. Los clientes ``blancos`` se dibujan
    con el relleno blanco."""
    for k, ruta in enumerate(rutas):
        orden = [0, *ruta, 0]
        opciones = {"linestyle": TRAZOS_RUTAS[k % len(TRAZOS_RUTAS)],
                    "color": "0.2", "linewidth": 0.9}
        if trazos:
            opciones |= trazos[k]
        ejes.plot([puntos[c][0] for c in orden],
                  [puntos[c][1] for c in orden], zorder=1, **opciones)
    negros = [k for k in range(1, len(puntos)) if k not in blancos]
    ejes.scatter([puntos[k][0] for k in negros],
                 [puntos[k][1] for k in negros], s=12, color="black",
                 zorder=3)
    ejes.scatter([puntos[k][0] for k in blancos],
                 [puntos[k][1] for k in blancos], s=18,
                 facecolors="white", edgecolors="black",
                 linewidths=0.7, zorder=3)
    ejes.scatter([puntos[0][0]], [puntos[0][1]], marker="s", s=40,
                 color="black", zorder=3)
    for k, (x, y) in enumerate(puntos):
        ejes.annotate(str(k), (x, y), xytext=DESPLAZAR.get(k, (4, 3)),
                      textcoords="offset points", fontsize=7)
    ejes.margins(0.1)
    ejes.set_aspect("equal")
    ejes.set_axis_off()
    ejes.set_title(titulo, fontsize=8)


def crear_mapas(num_mapas: int) -> tuple[plt.Figure, list[plt.Axes]]:
    """Fila de mapas que ocupa todo el ancho de la caja de texto."""
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, num_mapas,
                                figsize=(ancho, 0.4 * ancho))
    figura.subplots_adjust(left=0.0, right=1.0, wspace=0.1)
    return figura, list(ejes)


def soluciones_del_ejemplo() -> list[tuple[str, Rutas]]:
    """Las cuatro soluciones de la figura, con su rótulo."""
    inst = instancia()
    rutas = optimo_local_vnd(inst)
    parcial, libres = quitar_clientes(rutas, QUITADOS)
    sin = ", ".join(map(str, QUITADOS[:-1])) + f" y {QUITADOS[-1]}"
    return [
        ("(a) Óptimo local", rutas),
        (f"(b) Sin {sin}", parcial),
        ("(c) Reparación voraz", insercion_voraz(parcial, libres, inst)),
        ("(d) Con arrepentimiento",
         insercion_arrepentimiento(parcial, libres, inst)),
    ]


def main() -> None:
    inst = instancia()
    dist = inst.distancias.tolist()
    estilo_libro()
    soluciones = soluciones_del_ejemplo()
    figura, ejes = crear_mapas(len(soluciones))
    for k, (panel, (rotulo, rutas)) in enumerate(zip(ejes, soluciones)):
        costo = costo_solucion(rutas, dist)
        dibujar_solucion(panel, inst.coordenadas, rutas,
                         f"{rotulo}\n{costo:.1f}",
                         blancos=QUITADOS if k else ())
    guardar_figura(figura,
                   carpeta_figuras(9) / "destruir_reparar.pdf")
    print("figuras/cap09/destruir_reparar.pdf")


if __name__ == "__main__":
    main()
