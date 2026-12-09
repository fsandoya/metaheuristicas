"""Grafos y redes: representación, lectura y generadores (capítulo 2).

Una red se guarda con listas de adyacencia: ``red.ady[i]`` es un
diccionario {j: c_ij} con los vecinos de ``i`` (sus sucesores, si la
red es dirigida) y el costo de cada arista o arco. Los vértices son
0, ..., n-1; el texto y los archivos de instancias los numeran desde 1.

Las listas de adyacencia se guardan ordenadas por índice. Así los
algoritmos examinan los vecinos de menor a mayor, como dice el
seudocódigo, y las trazas del texto son reproducibles.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np

from mh.distancias import Punto, euc_2d, nint, ortodromica

Numero = int | float
Arista = tuple[int, int, Numero]
INFINITO = math.inf
TIPOS_COSTO = ("UNITARIO", "EXPLICITO", "EUC_2D", "ORTODROMICA")


# [red_ini]
@dataclass
class Red:
    """Grafo o dígrafo con costos, guardado con listas de adyacencia."""

    n: int  # número de vértices: 0, ..., n-1
    dirigida: bool
    ady: list[dict[int, Numero]]  # ady[i] = {j: c_ij}
    nombres: list[str] = field(default_factory=list)
    coordenadas: list[Punto] = field(default_factory=list)
    nombre: str = ""


def crear_red(
    n: int,
    aristas: Iterable[Sequence[Numero]],
    dirigida: bool = False,
    **datos,
) -> Red:
    """Crea una red con n vértices a partir de sus aristas o arcos.

    Cada elemento de ``aristas`` es (i, j) o (i, j, c_ij); sin costo,
    c_ij = 1. En una red no dirigida, {i, j} se guarda en ady[i] y en
    ady[j]. ``datos`` admite nombres, coordenadas y nombre.
    """
    ady: list[dict[int, Numero]] = [{} for _ in range(n)]
    for arista in aristas:
        i, j = int(arista[0]), int(arista[1])
        costo = arista[2] if len(arista) == 3 else 1
        _validar_arista(i, j, n, ady)
        ady[i][j] = costo
        if not dirigida:
            ady[j][i] = costo
    ady = [dict(sorted(vecinos.items())) for vecinos in ady]
    return Red(n, dirigida, ady, **datos)
# [red_fin]


def _validar_arista(
    i: int, j: int, n: int, ady: list[dict[int, Numero]]
) -> None:
    """Rechaza lazos, vértices fuera de rango y aristas repetidas."""
    if not (0 <= i < n and 0 <= j < n):
        raise ValueError(f"vértice fuera de rango en ({i}, {j})")
    if i == j:
        raise ValueError(f"lazo en el vértice {i}: no se admiten")
    if j in ady[i]:
        raise ValueError(f"arista repetida ({i}, {j})")


def aristas(red: Red) -> list[Arista]:
    """Aristas (i, j, c_ij), cada una una vez: i < j si no es dirigida."""
    return [
        (i, j, c)
        for i in range(red.n)
        for j, c in red.ady[i].items()
        if red.dirigida or i < j
    ]


def num_aristas(red: Red) -> int:
    """Número m de aristas (o de arcos, si la red es dirigida)."""
    total = sum(len(vecinos) for vecinos in red.ady)
    return total if red.dirigida else total // 2


def grado(red: Red, i: int) -> int:
    """Grado de i; en una red dirigida, su grado de salida."""
    return len(red.ady[i])


def grado_entrada(red: Red, i: int) -> int:
    """Número de arcos que entran en i (en una no dirigida, el grado)."""
    return sum(i in vecinos for vecinos in red.ady)


def costo_total(lista: Iterable[Sequence[Numero]]) -> Numero:
    """Suma de los costos de una lista de aristas (i, j, c_ij)."""
    return sum(arista[2] for arista in lista)


# [matrices_ini]
def matriz_adyacencia(red: Red) -> np.ndarray:
    """Matriz R de n x n con r_ij = 1 si (i, j) es arista o arco."""
    r = np.zeros((red.n, red.n), dtype=int)
    for i in range(red.n):
        for j in red.ady[i]:
            r[i, j] = 1
    return r


def matriz_costos(red: Red) -> np.ndarray:
    """Matriz C con c_ij si (i, j) existe, 0 en la diagonal e infinito
    en los demás casos."""
    c = np.full((red.n, red.n), INFINITO)
    np.fill_diagonal(c, 0.0)
    for i in range(red.n):
        for j, costo in red.ady[i].items():
            c[i, j] = costo
    return c


def matriz_incidencia(red: Red) -> np.ndarray:
    """Matriz de n x m con una columna por arista, en el orden de
    ``aristas(red)``. En una red dirigida, el arco (i, j) tiene +1 en
    la fila de su cola i y -1 en la de su cabeza j; en una no dirigida,
    1 en ambas filas."""
    lista = aristas(red)
    b = np.zeros((red.n, len(lista)), dtype=int)
    for k, (i, j, _) in enumerate(lista):
        b[i, k] = 1
        b[j, k] = -1 if red.dirigida else 1
    return b
# [matrices_fin]


def leer_red(ruta: str | Path) -> Red:
    """Lee una red en el formato del libro (instancias/libro/LEEME.md).

    El encabezado tiene las claves NOMBRE, TIPO (DIRIGIDA o
    NO_DIRIGIDA), COSTO (UNITARIO, EXPLICITO, EUC_2D u ORTODROMICA) y
    NODOS. Siguen una línea por vértice, "k nombre x y", la clave
    ARISTAS, una línea por arista, "i j" o "i j costo", y FIN. Con
    ORTODROMICA, x e y son latitud y longitud, y el costo es la
    distancia en km redondeada al entero. Los vértices se numeran desde
    1 en el archivo y desde 0 en Python.
    """
    claves, nodos, lineas_aristas = _secciones(Path(ruta))
    tipo_costo = claves.get("COSTO", "UNITARIO")
    if tipo_costo not in TIPOS_COSTO:
        raise ValueError(f"tipo de costo no admitido: {tipo_costo}")
    nombres = [campos[1] for campos in nodos]
    coordenadas = [(float(c[2]), float(c[3])) for c in nodos]
    lista = []
    for campos in lineas_aristas:
        i, j = int(campos[0]) - 1, int(campos[1]) - 1
        if tipo_costo == "EXPLICITO":
            costo: Numero = float(campos[2])
            costo = int(costo) if costo.is_integer() else costo
        elif tipo_costo == "EUC_2D":
            costo = euc_2d(coordenadas[i], coordenadas[j])
        elif tipo_costo == "ORTODROMICA":
            costo = nint(ortodromica(coordenadas[i], coordenadas[j]))
        else:
            costo = 1
        lista.append((i, j, costo))
    return crear_red(
        int(claves["NODOS"]), lista,
        dirigida=claves.get("TIPO") == "DIRIGIDA",
        nombres=nombres, coordenadas=coordenadas,
        nombre=claves.get("NOMBRE", ""),
    )


def _secciones(
    ruta: Path,
) -> tuple[dict[str, str], list[list[str]], list[list[str]]]:
    """Separa el archivo en claves, líneas de nodos y de aristas."""
    claves: dict[str, str] = {}
    nodos: list[list[str]] = []
    lineas_aristas: list[list[str]] = []
    seccion = "encabezado"
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.split("#")[0].strip()
        if not linea or linea == "FIN":
            continue
        if ":" in linea:
            clave, valor = (t.strip() for t in linea.split(":", 1))
            claves[clave] = valor
            seccion = {"NODOS": "nodos", "ARISTAS": "aristas"}.get(
                clave, seccion)
        elif seccion == "nodos":
            nodos.append(linea.split())
        elif seccion == "aristas":
            lineas_aristas.append(linea.split())
    if len(nodos) != int(claves["NODOS"]):
        raise ValueError("el número de nodos no coincide con NODOS")
    if len(lineas_aristas) != int(claves["ARISTAS"]):
        raise ValueError("el número de aristas no coincide con ARISTAS")
    return claves, nodos, lineas_aristas


def a_networkx(red: Red) -> nx.Graph:
    """Copia la red en un grafo de networkx (Graph o DiGraph).

    El costo de cada arista queda en el atributo "weight", el que usan
    por omisión los algoritmos de networkx, y el nombre de cada vértice
    en el atributo "nombre".
    """
    grafo = nx.DiGraph() if red.dirigida else nx.Graph()
    for i in range(red.n):
        nombre = red.nombres[i] if red.nombres else str(i)
        grafo.add_node(i, nombre=nombre)
    for i, j, c in aristas(red):
        grafo.add_edge(i, j, weight=c)
    return grafo


def red_completa(distancias: Sequence[Sequence[Numero]]) -> Red:
    """Red no dirigida con una arista entre cada par de vértices, con
    el costo de la matriz (para el árbol generador mínimo del TSP).
    Los escalares de numpy se convierten en int o float de Python."""
    n = len(distancias)
    lista = []
    for i in range(n):
        for j in range(i + 1, n):
            c = distancias[i][j]
            lista.append((i, j, c.item() if hasattr(c, "item") else c))
    return crear_red(n, lista)


def red_aleatoria(n: int, p: float, rng: np.random.Generator) -> Red:
    """Grafo aleatorio G(n, p): cada una de las n(n-1)/2 aristas posibles
    se incluye, con probabilidad p, independientemente de las demás.
    Todos los costos valen 1."""
    filas, columnas = np.triu_indices(n, k=1)
    elegidas = rng.random(filas.size) < p
    return crear_red(
        n, zip(filas[elegidas].tolist(), columnas[elegidas].tolist())
    )


def red_cuadricula(
    filas: int, columnas: int, rng: random.Random, costo_max: int = 100
) -> Red:
    """Red de calles en cuadrícula con costos enteros al azar.

    El vértice de la fila f y la columna k es f * columnas + k; cada uno
    se une con el de su derecha y con el de abajo. Los costos son
    enteros uniformes entre 1 y ``costo_max``.
    """
    lista = []
    for f in range(filas):
        for k in range(columnas):
            v = f * columnas + k
            if k + 1 < columnas:
                lista.append((v, v + 1, rng.randint(1, costo_max)))
            if f + 1 < filas:
                lista.append((v, v + columnas, rng.randint(1, costo_max)))
    coordenadas = [(float(k), float(-f)) for f in range(filas)
                   for k in range(columnas)]
    return crear_red(filas * columnas, lista, coordenadas=coordenadas)
