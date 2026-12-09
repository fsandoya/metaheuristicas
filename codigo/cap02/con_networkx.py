"""Sección 2.8: la red de fibra de Ecuador con networkx.

Repite con la biblioteca networkx los cálculos que el capítulo hizo con
el paquete mh: estructura de la red, caminos mínimos desde Riobamba,
árbol generador mínimo y la condición de Euler. Comprueba que ambos
dan lo mismo e imprime los resultados. No hay aleatoriedad. Uso,
desde la carpeta codigo/:
python -m cap02.con_networkx
"""

from __future__ import annotations

import networkx as nx

from mh.arboles import kruskal
from mh.caminos import dijkstra
from mh.grafos import aristas, costo_total, leer_red
from mh.rutas import INSTANCIAS

ORIGEN = "Riobamba"  # el mismo del ejemplo de la sección 2.5


# [nx_ini]
def grafo_ecuador() -> nx.Graph:
    """Grafo de networkx con los nombres de las ciudades como vértices
    y la distancia en kilómetros como atributo "weight" de cada arista."""
    red = leer_red(INSTANCIAS / "libro" / "ecuador9.red")
    grafo = nx.Graph()
    for i, j, c in aristas(red):
        grafo.add_edge(red.nombres[i], red.nombres[j], weight=c)
    return grafo


def estructura(grafo: nx.Graph) -> None:
    """Tamaño, densidad, conexidad y vértices de grado impar."""
    print("Vértices:", grafo.number_of_nodes())
    print("Aristas:", grafo.number_of_edges())
    print("Densidad:", round(nx.density(grafo), 4))
    print("¿Conexa?:", nx.is_connected(grafo))
    impares = [v for v, g in grafo.degree() if g % 2 == 1]
    print("Grado impar:", impares)
    print("¿Euleriana?:", nx.is_eulerian(grafo))


def caminos_minimos(grafo: nx.Graph, origen: str) -> None:
    """Distancia y camino mínimo desde el origen a cada ciudad, de la
    más cercana a la más lejana."""
    d, caminos = nx.single_source_dijkstra(grafo, origen)
    for ciudad in sorted(d, key=d.get):
        camino = "-".join(caminos[ciudad])
        print(f"  {ciudad:<10}{d[ciudad]:>4}  ", camino)


def arbol_minimo(grafo: nx.Graph) -> None:
    """Aristas y costo del árbol generador mínimo (Kruskal)."""
    arbol = nx.minimum_spanning_tree(grafo, algorithm="kruskal")
    for u, v, c in sorted(arbol.edges(data="weight"),
                          key=lambda a: a[2]):
        print(f"  {u} - {v} ({c})")
    print("Costo total:", arbol.size(weight="weight"))
# [nx_fin]


def comprobar(grafo: nx.Graph) -> None:
    """Verifica que networkx y mh den las mismas distancias y el mismo
    costo del árbol generador mínimo."""
    red = leer_red(INSTANCIAS / "libro" / "ecuador9.red")
    d_mh, _ = dijkstra(red, red.nombres.index(ORIGEN))
    d_nx = nx.single_source_dijkstra_path_length(grafo, ORIGEN)
    assert all(d_nx[red.nombres[i]] == d_mh[i] for i in range(red.n))
    arbol = nx.minimum_spanning_tree(grafo)
    assert arbol.size(weight="weight") == costo_total(kruskal(red))


def main() -> None:
    grafo = grafo_ecuador()
    comprobar(grafo)
    print(f"networkx {nx.__version__}")
    print("--- Estructura de la red")
    estructura(grafo)
    print(f"--- Caminos mínimos desde {ORIGEN} (km)")
    caminos_minimos(grafo, ORIGEN)
    print("--- Árbol generador mínimo (km)")
    arbol_minimo(grafo)


if __name__ == "__main__":
    main()
