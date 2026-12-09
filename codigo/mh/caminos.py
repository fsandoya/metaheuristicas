"""Caminos mínimos desde un origen: algoritmo de Dijkstra (capítulo 2).

Dos versiones con el mismo resultado: ``dijkstra`` elige el vértice de
menor etiqueta revisando un arreglo, en tiempo O(n^2), y
``dijkstra_monticulo`` lo saca de un montículo binario, en tiempo
O((n + m) log n). Los costos deben ser no negativos. Los comentarios
"# línea k" remiten al Algoritmo 2.3.
"""

from __future__ import annotations

import heapq
from collections.abc import Sequence

from mh.grafos import INFINITO, Numero, Red


# [menor_ini]
def menor_etiqueta(
    etiquetas: Sequence[Numero], fijo: Sequence[bool]
) -> int | None:
    """Vértice no fijado con la menor etiqueta finita.

    En caso de empate gana el de menor índice. Devuelve None si todos
    los vértices no fijados tienen etiqueta infinita.
    """
    elegido = None
    for i, valor in enumerate(etiquetas):
        if fijo[i] or valor == INFINITO:
            continue
        if elegido is None or valor < etiquetas[elegido]:
            elegido = i
    return elegido
# [menor_fin]


# [dijkstra_ini]
def dijkstra(
    red: Red, origen: int, traza: list | None = None
) -> tuple[list[Numero], list[int | None]]:
    """Caminos mínimos desde ``origen`` (Algoritmo 2.3), versión O(n^2).

    Devuelve las distancias d y los predecesores p: el camino mínimo
    hasta j termina con el arco (p[j], j). Si se da ``traza``, guarda
    en ella (vértice fijado, copia de d, copia de p) en cada iteración.
    """
    for vecinos in red.ady:
        if any(c < 0 for c in vecinos.values()):
            raise ValueError("Dijkstra requiere costos no negativos")
    d: list[Numero] = [INFINITO] * red.n  # línea 1
    p: list[int | None] = [None] * red.n
    d[origen] = 0  # línea 2
    fijo = [False] * red.n  # Q: los vértices con fijo[i] falso
    for _ in range(red.n):  # línea 3: |Q| iteraciones como máximo
        i = menor_etiqueta(d, fijo)  # línea 4
        if i is None:  # línea 5: los que quedan no son alcanzables
            break
        fijo[i] = True  # línea 6
        for j, c in red.ady[i].items():  # línea 7
            if not fijo[j] and d[i] + c < d[j]:  # línea 8
                d[j] = d[i] + c  # línea 9
                p[j] = i
        if traza is not None:
            traza.append((i, list(d), list(p)))
    return d, p  # línea 10
# [dijkstra_fin]


# [monticulo_ini]
def dijkstra_monticulo(
    red: Red, origen: int
) -> tuple[list[Numero], list[int | None]]:
    """Algoritmo 2.3 con un montículo binario: O((n + m) log n).

    El montículo guarda pares (d_j, j). En lugar de rebajar la etiqueta
    de j dentro del montículo, se inserta un par nuevo; los pares
    viejos se descartan al salir, porque j ya está fijado.
    """
    d: list[Numero] = [INFINITO] * red.n
    p: list[int | None] = [None] * red.n
    d[origen] = 0
    fijo = [False] * red.n
    monticulo = [(0, origen)]
    while monticulo:
        _, i = heapq.heappop(monticulo)  # menor d; empate: menor i
        if fijo[i]:
            continue  # par viejo
        fijo[i] = True
        for j, c in red.ady[i].items():
            if not fijo[j] and d[i] + c < d[j]:
                d[j] = d[i] + c
                p[j] = i
                heapq.heappush(monticulo, (d[j], j))
    return d, p
# [monticulo_fin]


# [camino_ini]
def camino(p: Sequence[int | None], origen: int, destino: int) -> list:
    """Reconstruye el camino de origen a destino con los predecesores.

    Devuelve la lista de vértices, o una lista vacía si el destino no
    es alcanzable.
    """
    if destino != origen and p[destino] is None:
        return []
    vertices = [destino]
    while vertices[-1] != origen:
        vertices.append(p[vertices[-1]])
    return vertices[::-1]
# [camino_fin]
