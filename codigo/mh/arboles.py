"""Árbol generador mínimo: algoritmos de Kruskal y de Prim (capítulo 2).

Ambos devuelven la lista de aristas (i, j, c_ij) del árbol. Los
comentarios "# línea k" de prim remiten al Algoritmo 2.4; el libro
solo menciona el de Kruskal (sección 2.6), sin seudocódigo.
"""

from __future__ import annotations

from mh.caminos import menor_etiqueta
from mh.grafos import INFINITO, Arista, Numero, Red, aristas


# [conjuntos_ini]
class ConjuntosDisjuntos:
    """Partición de {0, ..., n-1} en componentes (union-find).

    Cada componente es un árbol de punteros ``padre`` cuya raíz lo
    representa. ``unir`` cuelga el componente menor del mayor, y
    ``buscar`` acorta los caminos que recorre (compresión de caminos).
    """

    def __init__(self, n: int) -> None:
        self.padre = list(range(n))
        self.cardinal = [1] * n

    def buscar(self, i: int) -> int:
        """Representante del componente de i."""
        raiz = i
        while self.padre[raiz] != raiz:
            raiz = self.padre[raiz]
        while self.padre[i] != raiz:  # compresión de caminos
            self.padre[i], i = raiz, self.padre[i]
        return raiz

    def unir(self, i: int, j: int) -> bool:
        """Une los componentes de i y j; False si ya eran el mismo."""
        ri, rj = self.buscar(i), self.buscar(j)
        if ri == rj:
            return False
        if self.cardinal[ri] < self.cardinal[rj]:
            ri, rj = rj, ri
        self.padre[rj] = ri
        self.cardinal[ri] += self.cardinal[rj]
        return True
# [conjuntos_fin]


# [kruskal_ini]
def kruskal(red: Red, traza: list | None = None) -> list[Arista]:
    """Árbol generador mínimo por el algoritmo de Kruskal.

    Si la red no es conexa, devuelve un bosque generador mínimo. Si se
    da ``traza``, guarda en ella (arista, ¿se agregó?) por cada arista
    examinada.
    """
    if red.dirigida:
        raise ValueError("la red debe ser no dirigida")
    ordenadas = sorted(aristas(red), key=lambda a: (a[2], a[0], a[1]))
    arbol: list[Arista] = []
    componentes = ConjuntosDisjuntos(red.n)
    for i, j, c in ordenadas:  # de la más barata a la más cara
        agregada = componentes.unir(i, j)  # ¿cierra un ciclo?
        if agregada:
            arbol.append((i, j, c))
        if traza is not None:
            traza.append(((i, j, c), agregada))
        if len(arbol) == red.n - 1:
            break
    return arbol
# [kruskal_fin]


# [prim_ini]
def prim(
    red: Red, raiz: int = 0, traza: list | None = None
) -> list[Arista]:
    """Árbol generador mínimo por el algoritmo de Prim (Alg. 2.4).

    Versión O(n^2): a[j] es el costo de la arista más barata que une j
    con el árbol, y p[j] su otro extremo. Si se da ``traza``, guarda
    (vértice agregado, copia de a, copia de p) en cada iteración.
    """
    if red.dirigida:
        raise ValueError("la red debe ser no dirigida")
    a: list[Numero] = [INFINITO] * red.n  # línea 1
    p: list[int | None] = [None] * red.n
    a[raiz] = 0  # línea 2
    en_arbol = [False] * red.n  # Q: los vértices con en_arbol falso
    arbol: list[Arista] = []
    for _ in range(red.n):  # línea 3
        i = menor_etiqueta(a, en_arbol)  # línea 4
        if i is None:
            raise ValueError("la red no es conexa")
        en_arbol[i] = True  # línea 5
        if p[i] is not None:  # línea 6
            arbol.append((p[i], i, a[i]))
        for j, c in red.ady[i].items():  # línea 7
            if not en_arbol[j] and c < a[j]:  # línea 8
                a[j] = c  # línea 9
                p[j] = i
        if traza is not None:
            traza.append((i, list(a), list(p)))
    return arbol  # línea 10
# [prim_fin]
