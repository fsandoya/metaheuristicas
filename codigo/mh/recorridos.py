"""Recorridos de grafos: anchura, profundidad, Euler y Hamilton (cap. 2).

Los vértices son 0, ..., n-1. Los comentarios "# línea k" remiten a la
línea k del seudocódigo del capítulo 2. ``None`` representa el valor
infinito de los niveles y el padre "nulo".
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator, Sequence

from mh.grafos import Red


# [bfs_ini]
def bfs(
    red: Red, origen: int, traza: list | None = None
) -> tuple[list[int], list[int | None], list[int | None]]:
    """Búsqueda en anchura desde ``origen`` (Algoritmo 2.1).

    Devuelve el orden de visita, el padre de cada vértice en el árbol
    de búsqueda y su nivel: el menor número de aristas de un camino
    desde el origen. Si se da ``traza``, guarda en ella, por cada
    vértice que sale de la cola, (vértice, nuevos marcados, cola).
    """
    padre: list[int | None] = [None] * red.n  # línea 1
    nivel: list[int | None] = [None] * red.n  # None: nivel infinito
    nivel[origen] = 0  # línea 2
    cola = deque([origen])
    orden = []
    while cola:  # línea 3
        i = cola.popleft()  # línea 4
        orden.append(i)
        nuevos = []
        for j in red.ady[i]:  # línea 5
            if nivel[j] is None:  # línea 6: j aún no está marcado
                padre[j] = i  # línea 7
                nivel[j] = nivel[i] + 1
                cola.append(j)
                nuevos.append(j)
        if traza is not None:
            traza.append((i, nuevos, list(cola)))
    return orden, padre, nivel  # línea 8
# [bfs_fin]


# [dfs_ini]
def dfs(red: Red, origen: int) -> tuple[list[int], list[int | None]]:
    """Búsqueda en profundidad desde ``origen`` (Algoritmo 2.2).

    Devuelve el orden en que se visitan los vértices y el padre de cada
    uno en el árbol de búsqueda. La versión recursiva es la más clara;
    Python limita la profundidad de la recursión a unas mil llamadas.
    """
    visitado = [False] * red.n  # línea 1
    padre: list[int | None] = [None] * red.n
    orden: list[int] = []

    def explorar(i: int) -> None:  # línea 4
        visitado[i] = True  # línea 5
        orden.append(i)
        for j in red.ady[i]:  # línea 6
            if not visitado[j]:  # línea 7
                padre[j] = i  # línea 8
                explorar(j)

    explorar(origen)  # línea 2
    return orden, padre  # línea 3
# [dfs_fin]


def profundidades(padre: Sequence[int | None], origen: int) -> list:
    """Profundidad de cada vértice en un árbol dado por sus padres.

    Es el número de aristas del camino del árbol hasta el origen;
    ``None`` para los vértices que no están en el árbol.
    """
    resultado: list[int | None] = []
    for v in range(len(padre)):
        u: int | None = v
        k = 0
        while u is not None and u != origen:
            u = padre[u]
            k += 1
        resultado.append(k if u == origen else None)
    return resultado


# [componentes_ini]
def componentes_conexas(red: Red) -> list[list[int]]:
    """Componentes conexas de una red no dirigida, con una búsqueda en
    anchura desde cada vértice que aún no se ha alcanzado."""
    if red.dirigida:
        raise ValueError("la red debe ser no dirigida")
    alcanzado = [False] * red.n
    componentes = []
    for s in range(red.n):
        if not alcanzado[s]:
            orden, _, _ = bfs(red, s)
            for v in orden:
                alcanzado[v] = True
            componentes.append(sorted(orden))
    return componentes


def es_conexa(red: Red) -> bool:
    """Indica si una red no dirigida es conexa."""
    return red.n == 0 or len(componentes_conexas(red)) == 1
# [componentes_fin]


# [euler_ini]
def circuito_euleriano(
    n: int,
    aristas: Sequence[tuple[int, int]],
    origen: int = 0,
    traza: list | None = None,
) -> list[int]:
    """Circuito euleriano por el algoritmo de Hierholzer (Algoritmo 2.5).

    ``aristas`` es una lista de pares {i, j} que puede repetir pares
    (multigrafo). Devuelve el circuito como lista de vértices, que
    empieza y termina en ``origen``. Si se da ``traza``, guarda en ella
    (pila, circuito) tras cada paso.
    """
    incidentes = _listas_incidencia(n, aristas, origen)
    usada = [False] * len(aristas)
    siguiente = [0] * n  # próxima arista por revisar de cada vértice
    pila = [origen]  # línea 1
    circuito: list[int] = []  # línea 2
    while pila:  # línea 3
        i = pila[-1]  # línea 4
        lista = incidentes[i]
        while siguiente[i] < len(lista) and usada[lista[siguiente[i]][1]]:
            siguiente[i] += 1  # salta las aristas ya usadas
        if siguiente[i] < len(lista):  # línea 5
            j, k = lista[siguiente[i]]  # línea 6
            usada[k] = True  # línea 7
            pila.append(j)
        else:
            circuito.append(pila.pop())  # línea 9
        if traza is not None:
            traza.append((list(pila), circuito[::-1]))
    return circuito[::-1]  # línea 10: se añadió al final; se invierte
# [euler_fin]


def _listas_incidencia(
    n: int, aristas: Sequence[tuple[int, int]], origen: int
) -> list[list[tuple[int, int]]]:
    """Por vértice, pares (vecino, número de arista), ordenados.

    Comprueba antes las condiciones del teorema de Euler: todos los
    grados son pares y las aristas forman un grafo conexo.
    """
    incidentes: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for k, (i, j) in enumerate(aristas):
        if i == j:
            raise ValueError("no se admiten lazos")
        incidentes[i].append((j, k))
        incidentes[j].append((i, k))
    for lista in incidentes:
        lista.sort()
    impares = [v for v in range(n) if len(incidentes[v]) % 2 == 1]
    if impares:
        raise ValueError(f"vértices de grado impar: {impares}")
    if not _aristas_conexas(incidentes, origen):
        raise ValueError("las aristas no forman un grafo conexo")
    return incidentes


def _aristas_conexas(
    incidentes: list[list[tuple[int, int]]], origen: int
) -> bool:
    """Todo vértice con aristas se alcanza desde el origen."""
    alcanzado = {origen}
    pendientes = [origen]
    while pendientes:
        i = pendientes.pop()
        for j, _ in incidentes[i]:
            if j not in alcanzado:
                alcanzado.add(j)
                pendientes.append(j)
    return all(v in alcanzado for v in range(len(incidentes))
               if incidentes[v])


# [hamilton_ini]
def ciclos_hamiltonianos(red: Red) -> Iterator[list[int]]:
    """Genera los ciclos hamiltonianos de una red no dirigida.

    Búsqueda con retroceso desde el vértice 0: extiende un camino con
    un vecino aún no visitado y retrocede cuando no puede seguir. Cada
    ciclo se genera una sola vez: se exige que el segundo vértice sea
    menor que el último. El tiempo crece de forma exponencial con n.
    """
    camino = [0]
    en_camino = [False] * red.n
    en_camino[0] = True

    def extender() -> Iterator[list[int]]:
        i = camino[-1]
        if len(camino) == red.n:
            if 0 in red.ady[i] and camino[1] < camino[-1]:
                yield list(camino)
            return
        for j in red.ady[i]:
            if not en_camino[j]:
                camino.append(j)
                en_camino[j] = True
                yield from extender()
                camino.pop()  # retroceso
                en_camino[j] = False

    if red.n >= 3:
        yield from extender()
# [hamilton_fin]
