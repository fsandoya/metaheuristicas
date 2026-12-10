"""Ejemplos de las búsquedas y del circuito euleriano del capítulo 2.

Genera:

- figuras/cap02/arboles_busqueda.pdf: los dos árboles de búsqueda
  en el grafo de fronteras, desde Ecuador;
- figuras/cap02/barrio.pdf: las calles de barrio6.red, en las que
  se construye un circuito euleriano;
- tablas/cap02/recorridos_cifras.tex: cifras que cita el texto.

Los países se abrevian con su código ISO 3166-1 de tres letras. No hay
aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap02.ejemplo_recorridos
"""

from __future__ import annotations

from mh.experimentos import escribir_cifras_latex
from mh.grafos import Red, aristas, leer_red
from mh.graficos import (
    crear_paneles,
    dibujar_red,
    estilo_libro,
    guardar_figura,
)
from mh.recorridos import bfs, circuito_euleriano, dfs, profundidades
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas

LIBRO = INSTANCIAS / "libro"
FUENTE = "cap02/ejemplo_recorridos.py (sin aleatoriedad)"
ISO = {
    "Argentina": "ARG", "Bolivia": "BOL", "Brasil": "BRA",
    "Chile": "CHL", "Colombia": "COL", "Ecuador": "ECU",
    "Guyana": "GUY", "Paraguay": "PRY", "Perú": "PER",
    "Surinam": "SUR", "Uruguay": "URY", "Venezuela": "VEN",
}


def codigos(red: Red, vertices: list[int]) -> str:
    """Lista de vértices como códigos de país separados por comas."""
    return ", ".join(ISO[red.nombres[v]] for v in vertices) or "--"


def posiciones(red: Red) -> list[tuple[float, float]]:
    """(longitud, latitud) a partir de (latitud, longitud)."""
    return [(lon, lat) for lat, lon in red.coordenadas]


def dibujar_arboles(red: Red, padre_a, nivel_a, orden_p, padre_p):
    """(a) Árbol de la búsqueda en anchura, con el nivel de cada país;
    (b) árbol de la búsqueda en profundidad, con el orden de visita."""
    estilo_libro()
    figura, ejes = crear_paneles(2, proporcion=0.8)
    posicion = {v: k for k, v in enumerate(orden_p, start=1)}
    paneles = (
        (ejes[0], padre_a, [f"{red.nombres[v]} ({nivel_a[v]})"
                            for v in range(red.n)],
         "(a) Anchura: país (nivel)"),
        (ejes[1], padre_p, [f"{posicion[v]}. {red.nombres[v]}"
                            for v in range(red.n)],
         "(b) Profundidad: orden de visita"),
    )
    for panel, padre, rotulos, titulo in paneles:
        arbol = [(padre[v], v) for v in range(red.n)
                 if padre[v] is not None]
        dibujar_red(panel, posiciones(red), aristas(red),
                    rotulos=rotulos, resaltadas=arbol, forma="round")
        panel.set_title(titulo, fontsize=8)
    guardar_figura(figura, carpeta_figuras(2) / "arboles_busqueda.pdf")


def texto(vertices: list[int]) -> str:
    """Sucesión de vértices en la numeración del texto: "1, 2, 3"."""
    return ", ".join(str(v + 1) for v in vertices) or "--"


def dibujar_barrio(red: Red) -> None:
    """Las calles del barrio: todas las intersecciones de grado par."""
    estilo_libro()
    figura, (ejes,) = crear_paneles(1, ancho_relativo=0.4,
                                     proporcion=0.5)
    dibujar_red(ejes, red.coordenadas, aristas(red))
    guardar_figura(figura, carpeta_figuras(2) / "barrio.pdf")


def main() -> None:
    fronteras = leer_red(LIBRO / "fronteras12.red")
    ecuador = fronteras.nombres.index("Ecuador")
    _, padre_a, nivel_a = bfs(fronteras, ecuador)
    orden_p, padre_p = dfs(fronteras, ecuador)
    prof = profundidades(padre_p, ecuador)
    dibujar_arboles(fronteras, padre_a, nivel_a, orden_p, padre_p)
    barrio = leer_red(LIBRO / "barrio6.red")
    calles = [(i, j) for i, j, _ in aristas(barrio)]
    circuito = circuito_euleriano(barrio.n, calles, 0)
    dibujar_barrio(barrio)
    cifras = {
        "BfsAlturaMax": max(nivel_a),
        "DfsAlturaMax": max(prof),
        "DfsProfPeru": prof[fronteras.nombres.index("Perú")],
        "DfsOrden": codigos(fronteras, orden_p),
        "EulerCircuito": "-".join(str(v + 1) for v in circuito),
    }
    escribir_cifras_latex(carpeta_tablas(2) / "recorridos_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
