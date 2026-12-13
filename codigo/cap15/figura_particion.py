"""Figura del ejemplo de la sección 15.1: las soluciones A, B y C del
CVRP de diez clientes y la que arma con sus rutas la partición de
conjuntos.

Escribe figuras/cap15/particion.pdf, con cuatro mapas. Cada solución
tiene un tipo de trazo (TRAZOS); la ruta que elige la partición va en
negro y gruesa, y las demás, en gris. El cuarto mapa reúne las rutas
elegidas, cada una con el trazo de la solución de la que viene.

Las soluciones son las de ``cap15.ejemplo_particion`` (semilla 1).
Uso, desde la carpeta codigo/:  python -m cap15.figura_particion
"""

from __future__ import annotations

from cap09.ejemplo_lns import instancia
from cap09.figura_lns import crear_mapas, dibujar_solucion
from cap15.ejemplo_particion import tres_soluciones
from mh.graficos import estilo_libro, guardar_figura
from mh.instancias import InstanciaCVRP
from mh.matheuristica import (
    ConjuntoRutas,
    guardar_rutas,
    particion_conjuntos,
)
from mh.rutas import carpeta_figuras
from mh.vrp import Rutas, costo_solucion, cvrp_exacto

TRAZOS = {"A": "-", "B": "--", "C": ":"}
ELEGIDA = {"color": "black", "linewidth": 1.5}
NO_ELEGIDA = {"color": "0.5", "linewidth": 0.8}


def rutas_elegidas(
    inst: InstanciaCVRP, soluciones: dict[str, Rutas],
) -> tuple[Rutas, dict[frozenset, str]]:
    """Las rutas que elige la partición de conjuntos entre las de las
    soluciones, y de qué solución viene cada una (debe ser de una
    sola, para que la figura le pueda dar su trazo)."""
    d = inst.distancias.tolist()
    conjunto: ConjuntoRutas = {}
    for x in soluciones.values():
        guardar_rutas(conjunto, x, d)
    elegidas, _ = particion_conjuntos(conjunto, inst.num_clientes)
    origen = {}
    for ruta in elegidas:
        clave = frozenset(ruta)
        fuentes = [nombre for nombre, x in soluciones.items()
                   if clave in {frozenset(r) for r in x}]
        assert len(fuentes) == 1, fuentes
        origen[clave] = fuentes[0]
    return elegidas, origen


def main() -> None:
    inst = instancia()
    d = inst.distancias.tolist()
    _, optimo, _ = cvrp_exacto(inst)
    soluciones = tres_soluciones(inst, optimo)
    elegidas, origen = rutas_elegidas(inst, soluciones)
    estilo_libro()
    figura, ejes = crear_mapas(len(soluciones) + 1)
    for panel, letra, (nombre, x) in zip(ejes, "abc",
                                         soluciones.items()):
        trazos = [{"linestyle": TRAZOS[nombre]}
                  | (ELEGIDA if frozenset(r) in origen else NO_ELEGIDA)
                  for r in x]
        dibujar_solucion(
            panel, inst.coordenadas, x,
            f"({letra}) Solución {nombre}\n{costo_solucion(x, d):.1f}",
            trazos)
    trazos = [{"linestyle": TRAZOS[origen[frozenset(r)]]} | ELEGIDA
              for r in elegidas]
    dibujar_solucion(
        ejes[-1], inst.coordenadas, elegidas,
        f"(d) Partición\n{costo_solucion(elegidas, d):.1f}", trazos)
    guardar_figura(figura, carpeta_figuras(15) / "particion.pdf")
    print("figuras/cap15/particion.pdf")


if __name__ == "__main__":
    main()
