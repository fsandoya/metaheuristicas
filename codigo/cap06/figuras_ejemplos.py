"""Figuras de los ejemplos de inserción y de ahorros (secciones 6.3
y 6.5).

- figuras/cap06/insercion_pasos.pdf: la inserción más lejana desde
  Quito en las nueve ciudades, con dos pasos de la traza en cada
  panel. En gris, las ciudades que entran; en negro, las aristas que
  se agregan; en trazo discontinuo, las que se quitan; con el borde
  y el número en gris claro, las ciudades que siguen libres;
- figuras/cap06/ahorro.pdf: (a) y (b) el ahorro al unir la ruta que
  termina en i con la que empieza en j; (c) las rutas de la heurística
  de ahorros en los diez clientes cuando revisa el par PAR_RECHAZADO.

No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap06.figuras_ejemplos
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import matplotlib.pyplot as plt

from cap04.datos import ciudades_ecuador
from mh.graficos import (
    ANCHO_TEXTO_CM,
    CM,
    crear_paneles,
    dibujar_red,
    estilo_libro,
    guardar_figura,
)
from mh.instancias import InstanciaCVRP, leer_cvrplib
from mh.rutas import INSTANCIAS, carpeta_figuras
from mh.tsp import insercion
from mh.vrp import ahorros, unir_rutas

INICIO = 0  # Quito
PASOS_POR_PANEL = 2
PAR_RECHAZADO = (1, 5)  # el cliente 1 ya no es extremo de su ruta
RUTA = INSTANCIAS / "libro" / "vrp10_libro.vrp"

Arista = tuple[int, int]


def arista(a: int, b: int) -> Arista:
    """La arista {a, b}, con el extremo menor primero."""
    return (min(a, b), max(a, b))


def estados_insercion(
    traza: Sequence[tuple], inicio: int,
) -> list[set[Arista]]:
    """Aristas del ciclo parcial después de cada paso de la traza de
    ``mh.tsp.insercion``; el primer estado, sin aristas, es la ciudad
    inicial sola. Con dos ciudades, el ciclo recorre dos veces la
    misma arista, y el paso siguiente quita solo una de las dos."""
    veces: Counter = Counter({(inicio, inicio): 1})  # el lazo (s, s)
    estados: list[set[Arista]] = [set()]
    for v, a, b, _ in traza:
        veces[arista(a, b)] -= 1
        veces[arista(a, v)] += 1
        veces[arista(v, b)] += 1
        estados.append({e for e, k in veces.items() if k > 0})
    return estados


def dibujar_pasos(ejes, posiciones, antes: set[Arista],
                  despues: set[Arista], nuevas: Sequence[int],
                  titulo: str) -> None:
    """El ciclo ``despues``, con lo que cambió respecto de ``antes``."""
    n = len(posiciones)
    rellenos = ["0.75" if v in nuevas else "white" for v in range(n)]
    dibujar_red(ejes, posiciones, sorted(despues),
                resaltadas=sorted(despues - antes), rellenos=rellenos)
    # dibujar_red escribe al final los n vértices, en orden
    en_ciclo = {v for e in despues for v in e}
    for v, rotulo in enumerate(ejes.texts[-n:]):
        assert rotulo.get_text() == str(v + 1)
        if v not in en_ciclo:
            rotulo.set_color("0.6")
            rotulo.get_bbox_patch().set_edgecolor("0.7")
    for a, b in sorted(antes - despues):
        ejes.annotate(
            "", xy=posiciones[b], xytext=posiciones[a], zorder=1,
            arrowprops={"arrowstyle": "-", "linestyle": "--",
                        "color": "black", "linewidth": 0.9,
                        "shrinkA": 7, "shrinkB": 7})
    ejes.set_title(titulo, fontsize=8)


def figura_insercion() -> None:
    """Cuatro paneles con los ocho pasos de la inserción más lejana."""
    _, posiciones, c = ciudades_ecuador()
    traza: list = []
    insercion(c, "lejana", INICIO, traza=traza)
    estados = estados_insercion(traza, INICIO)
    largo = 0
    estilo_libro()
    figura, ejes = crear_paneles(len(traza) // PASOS_POR_PANEL,
                                 proporcion=0.56)
    for k, panel in enumerate(ejes):
        primero = k * PASOS_POR_PANEL
        pasos = traza[primero:primero + PASOS_POR_PANEL]
        largo += sum(aumento for *_, aumento in pasos)
        titulo = (f"({'abcd'[k]}) Pasos {primero + 1} y {primero + 2}"
                  f"\n{largo} km")
        dibujar_pasos(panel, posiciones, estados[primero],
                      estados[primero + PASOS_POR_PANEL],
                      [v for v, *_ in pasos], titulo)
    figura.subplots_adjust(wspace=0.05)
    guardar_figura(figura,
                   carpeta_figuras(6) / "insercion_pasos.pdf")


def rutas_al_revisar(inst: InstanciaCVRP,
                     par: tuple[int, int]) -> list[list[int]]:
    """Rutas de la heurística de ahorros en el momento en que revisa
    ``par``, que debe ser un par rechazado porque uno de los dos
    clientes no es extremo de su ruta."""
    traza: list = []
    ahorros(inst, traza=traza)
    rutas = [[i] for i in range(1, inst.num_clientes + 1)]
    for _, i, j, decision in traza:
        if (i, j) == par:
            assert decision == "no es extremo"
            return rutas
        if decision == "unir":
            ruta_i = next(r for r in rutas if i in r)
            ruta_j = next(r for r in rutas if j in r)
            rutas = [r for r in rutas if r not in (ruta_i, ruta_j)]
            rutas.append(unir_rutas(ruta_i, i, ruta_j, j))
    raise ValueError(f"el par {par} no tiene ahorro positivo")


def arco(ejes, origen, destino, curva: float, texto: str,
         estilo: str = "-", grosor: float = 0.9) -> None:
    """Arco con flecha de ``origen`` a ``destino`` y su costo escrito
    en la mitad. ``curva`` es la curvatura de matplotlib (arc3): el
    punto medio se aparta de la cuerda (curva / 2) veces su largo."""
    (x1, y1), (x2, y2) = origen, destino
    ejes.annotate(
        "", xy=destino, xytext=origen, zorder=1,
        arrowprops={"arrowstyle": "-|>", "linestyle": estilo,
                    "color": "black", "linewidth": grosor,
                    "shrinkA": 6, "shrinkB": 6, "mutation_scale": 8,
                    "connectionstyle": f"arc3,rad={curva}"})
    ejes.text((x1 + x2) / 2 + curva / 2 * (y2 - y1),
              (y1 + y2) / 2 - curva / 2 * (x2 - x1), texto,
              ha="center", va="center", fontsize=8, zorder=2,
              bbox={"boxstyle": "square,pad=0.12",
                    "facecolor": "white", "edgecolor": "none"})


def dibujar_union(ejes, unidas: bool, titulo: str) -> None:
    """Esquema con el depósito 0 y los clientes i y j: las rutas
    0-i-0 y 0-j-0 o, con ``unidas``, la ruta 0-i-j-0; los arcos que se
    dejan de recorrer van en trazo discontinuo y el nuevo, grueso."""
    deposito, cliente_i, cliente_j = (0, 0), (-1.1, 2.6), (1.1, 2.6)
    quitado = "--" if unidas else "-"
    arco(ejes, deposito, cliente_i, -0.35, "$c_{0i}$")
    arco(ejes, cliente_i, deposito, -0.1, "$c_{i0}$", quitado)
    arco(ejes, deposito, cliente_j, -0.1, "$c_{0j}$", quitado)
    arco(ejes, cliente_j, deposito, -0.35, "$c_{j0}$")
    if unidas:
        arco(ejes, cliente_i, cliente_j, 0.0, "$c_{ij}$", grosor=1.6)
    ejes.scatter([cliente_i[0], cliente_j[0]],
                 [cliente_i[1], cliente_j[1]], s=12, color="black",
                 zorder=3)
    ejes.scatter([0], [0], marker="s", s=40, color="black", zorder=3)
    for (x, y), texto in ((cliente_i, "$i$"), (cliente_j, "$j$"),
                          ((0, -0.72), "0")):
        ejes.text(x, y + 0.2, texto, ha="center", va="bottom",
                  fontsize=8)
    ejes.set_xlim(-1.75, 1.75)
    ejes.set_ylim(-0.75, 3.35)
    ejes.set_aspect("equal")
    ejes.set_anchor("N")
    ejes.set_axis_off()
    ejes.set_title(titulo, fontsize=8)


# Los rótulos van arriba y a la derecha de cada punto, salvo estos
DESPLAZAR = {0: (-10, -3), 1: (-7, -9), 2: (-7, 4), 9: (-8, 0)}


def dibujar_rechazo(ejes, inst: InstanciaCVRP,
                    rutas: Sequence[Sequence[int]],
                    par: tuple[int, int], titulo: str) -> None:
    """Las rutas en el mapa y, punteada, la arista del par rechazado;
    un círculo marca los dos clientes del par."""
    puntos = inst.coordenadas
    for ruta in rutas:
        orden = [0, *ruta, 0]
        ejes.plot([puntos[k][0] for k in orden],
                  [puntos[k][1] for k in orden], "-", color="0.2",
                  linewidth=0.9, zorder=1)
    ejes.plot([puntos[k][0] for k in par], [puntos[k][1] for k in par],
              ":", color="black", linewidth=1.3, zorder=1)
    ejes.scatter([p[0] for p in puntos[1:]], [p[1] for p in puntos[1:]],
                 s=12, color="black", zorder=3)
    ejes.scatter([puntos[0][0]], [puntos[0][1]], marker="s", s=40,
                 color="black", zorder=3)
    ejes.scatter([puntos[k][0] for k in par],
                 [puntos[k][1] for k in par], s=70, facecolors="none",
                 edgecolors="black", linewidths=0.6, zorder=2)
    for k, (x, y) in enumerate(puntos):
        ejes.annotate(str(k), (x, y), xytext=DESPLAZAR.get(k, (4, 3)),
                      textcoords="offset points", fontsize=7)
    ejes.margins(0.1)
    ejes.set_aspect("equal")
    ejes.set_anchor("N")
    ejes.set_axis_off()
    ejes.set_title(titulo, fontsize=8)


def figura_ahorro() -> None:
    """El ahorro de unir dos rutas y un par que no se puede unir."""
    inst = leer_cvrplib(RUTA, tipo_distancia="REAL")
    rutas = rutas_al_revisar(inst, PAR_RECHAZADO)
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 3, figsize=(ancho, 0.4 * ancho))
    dibujar_union(ejes[0], False, "(a) Dos rutas")
    dibujar_union(ejes[1], True, "(b) Unidas por $(i, j)$")
    i, j = PAR_RECHAZADO
    dibujar_rechazo(ejes[2], inst, rutas, PAR_RECHAZADO,
                    f"(c) El par $({i}, {j})$ no se une")
    figura.subplots_adjust(wspace=0.2)
    guardar_figura(figura, carpeta_figuras(6) / "ahorro.pdf")


def main() -> None:
    figura_insercion()
    figura_ahorro()
    print("figuras/cap06/insercion_pasos.pdf y ahorro.pdf")


if __name__ == "__main__":
    main()
