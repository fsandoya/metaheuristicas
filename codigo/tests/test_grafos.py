"""Pruebas de mh.grafos, mh.recorridos, mh.caminos y mh.arboles.

Los algoritmos propios se comparan con los de networkx en redes
pequeñas del libro y en redes aleatorias con varias semillas.
"""

import math
import random

import networkx as nx
import numpy as np
import pytest

from mh.aleatorio import crear_generador, crear_generador_np
from mh.arboles import ConjuntosDisjuntos, kruskal, prim
from mh.caminos import camino, dijkstra, dijkstra_monticulo
from mh.distancias import ortodromica
from mh.grafos import (
    INFINITO,
    a_networkx,
    aristas,
    costo_total,
    crear_red,
    grado,
    grado_entrada,
    leer_red,
    matriz_adyacencia,
    matriz_costos,
    matriz_incidencia,
    num_aristas,
    red_aleatoria,
    red_cuadricula,
)
from mh.instancias import leer_distancias_csv, leer_optimos_tsplib
from mh.recorridos import (
    bfs,
    ciclos_hamiltonianos,
    circuito_euleriano,
    componentes_conexas,
    dfs,
    es_conexa,
    profundidades,
)
from mh.rutas import INSTANCIAS

LIBRO = INSTANCIAS / "libro"
SEMILLAS = range(1, 11)


def red_libro(nombre: str):
    return leer_red(LIBRO / f"{nombre}.red")


def red_costos_azar(n: int, p: float, semilla: int):
    """Red G(n, p) con costos enteros al azar entre 1 y 50."""
    base = red_aleatoria(n, p, crear_generador_np(semilla))
    rng = crear_generador(semilla)
    return crear_red(
        n, [(i, j, rng.randint(1, 50)) for i, j, _ in aristas(base)]
    )


# ---------------------------------------------------------------------
# Representación y lectura
# ---------------------------------------------------------------------

def test_crear_red_rechaza_lazos_repetidas_y_rango():
    with pytest.raises(ValueError):
        crear_red(3, [(0, 0)])
    with pytest.raises(ValueError):
        crear_red(3, [(0, 1), (1, 0)])
    with pytest.raises(ValueError):
        crear_red(3, [(0, 3)])
    crear_red(3, [(0, 1), (1, 0)], dirigida=True)  # dos arcos: válido


def test_listas_ordenadas_y_costo_por_omision():
    red = crear_red(4, [(3, 0), (0, 2), (1, 0)])
    assert list(red.ady[0]) == [1, 2, 3]
    assert red.ady[0][3] == 1


def test_lectura_de_las_redes_del_libro():
    tamanos = {"ecuador9": (9, 15), "fronteras12": (12, 23),
               "reparto13": (14, 17), "red4_cap02": (4, 5),
               "barrio6": (6, 7)}
    for nombre, (n, m) in tamanos.items():
        red = red_libro(nombre)
        assert (red.n, num_aristas(red)) == (n, m)
        assert len(red.nombres) == len(red.coordenadas) == n


def test_lema_de_los_grados():
    for nombre in ("ecuador9", "fronteras12", "barrio6"):
        red = red_libro(nombre)
        assert sum(grado(red, i) for i in range(red.n)) == \
            2 * num_aristas(red)


def test_digrafo_de_reparto():
    red = red_libro("reparto13")
    assert grado(red, 0) == grado_entrada(red, 0) == 4  # almacén
    for i in range(1, red.n):
        assert grado(red, i) == grado_entrada(red, i) == 1
    assert nx.is_strongly_connected(a_networkx(red))


def test_ortodromica():
    # Un grado de longitud sobre el ecuador mide 2 pi R / 360 km.
    assert ortodromica((0, 0), (0, 1)) == pytest.approx(
        2 * math.pi * 6371.0 / 360)
    assert ortodromica((0, 0), (90, 0)) == pytest.approx(
        math.pi * 6371.0 / 2)
    a, b = (-0.23, -78.5), (-2.2, -79.9)
    assert ortodromica(a, b) == pytest.approx(ortodromica(b, a))


def test_costos_de_ecuador9():
    """Distancias por carretera del MTOP: nunca menores que la
    distancia en línea recta entre las coordenadas, e iguales a las del
    cuadro completo de 33 ciudades."""
    red = red_libro("ecuador9")
    for i, j, c in aristas(red):
        recta = ortodromica(red.coordenadas[i], red.coordenadas[j])
        assert recta < c < 3 * recta
    assert costo_total(aristas(red)) == 3326
    nombres, distancias = leer_distancias_csv(
        INSTANCIAS / "libro" / "ecuador33_mtop.csv")
    for i, j, c in aristas(red):
        a = nombres.index(red.nombres[i])
        b = nombres.index(red.nombres[j])
        assert distancias[a][b] == distancias[b][a] == c


def test_cuadro_del_mtop():
    nombres, distancias = leer_distancias_csv(
        INSTANCIAS / "libro" / "ecuador33_mtop.csv")
    assert len(nombres) == len(distancias) == 33
    assert all(len(fila) == 33 for fila in distancias)
    assert all(distancias[i][i] == 0 for i in range(33))
    q, g = nombres.index("Quito"), nombres.index("Guayaquil")
    assert distancias[q][g] == distancias[g][q] == 390


def test_correcciones_del_cuadro_del_mtop():
    """Baeza simétrica y Quevedo-Riobamba de OSRM (pedido del autor);
    solo quedan dos pares asimétricos, ambos con Babahoyo."""
    nombres, d = leer_distancias_csv(
        INSTANCIAS / "libro" / "ecuador33_mtop.csv")
    b = nombres.index("Baeza")
    assert all(d[i][b] == d[b][i] for i in range(33))
    q, r = nombres.index("Quevedo"), nombres.index("Riobamba")
    assert d[q][r] == d[r][q] == 198
    asimetricos = {(nombres[i], nombres[j]) for i in range(33)
                   for j in range(i + 1, 33) if d[i][j] != d[j][i]}
    assert asimetricos == {("Babahoyo", "Baños"),
                           ("Babahoyo", "Pedernales")}


def test_matrices():
    red = red_libro("red4_cap02")
    r = matriz_adyacencia(red)
    assert r.sum() == 5 and r[0, 1] == 1 and r[1, 0] == 0
    c = matriz_costos(red)
    assert c[0, 2] == 2 and c[2, 0] == INFINITO and c[1, 1] == 0
    b = matriz_incidencia(red)
    assert b.shape == (4, 5)
    assert (b.sum(axis=0) == 0).all()  # +1 en la cola, -1 en la cabeza
    no_dirigida = red_libro("ecuador9")
    assert (matriz_adyacencia(no_dirigida)
            == matriz_adyacencia(no_dirigida).T).all()
    assert (matriz_incidencia(no_dirigida).sum(axis=0) == 2).all()


def test_matriz_de_ecuador_igual_a_la_segunda_edicion():
    """La matriz de la figura 11 del cap. 1 de la 2.a edición."""
    filas = ["011100000", "101011100", "110101000", "101000001",
             "010000100", "011000110", "010011010", "000001101",
             "000100010"]
    esperada = np.array([[int(x) for x in f] for f in filas])
    assert (matriz_adyacencia(red_libro("ecuador9")) == esperada).all()


def test_a_networkx():
    red = red_libro("ecuador9")
    g = a_networkx(red)
    assert g.number_of_nodes() == 9 and g.number_of_edges() == 15
    assert g[0][1]["weight"] == red.ady[0][1]
    assert g.nodes[0]["nombre"] == "Quito"


def test_generadores_reproducibles():
    a = red_aleatoria(30, 0.2, crear_generador_np(5))
    b = red_aleatoria(30, 0.2, crear_generador_np(5))
    assert aristas(a) == aristas(b)
    vacia = red_aleatoria(10, 0.0, crear_generador_np(1))
    completa = red_aleatoria(10, 1.0, crear_generador_np(1))
    assert num_aristas(vacia) == 0 and num_aristas(completa) == 45
    cuad = red_cuadricula(3, 4, random.Random(1))
    assert cuad.n == 12 and num_aristas(cuad) == 3 * 3 + 4 * 2
    assert all(1 <= c <= 100 for _, _, c in aristas(cuad))


# ---------------------------------------------------------------------
# Búsquedas en anchura y en profundidad
# ---------------------------------------------------------------------

@pytest.mark.parametrize("semilla", SEMILLAS)
def test_bfs_da_el_menor_numero_de_aristas(semilla):
    red = red_aleatoria(60, 0.05, crear_generador_np(semilla))
    orden, padre, nivel = bfs(red, 0)
    esperado = nx.single_source_shortest_path_length(a_networkx(red), 0)
    assert set(orden) == set(esperado)
    for v in range(red.n):
        assert nivel[v] == esperado.get(v)
        if padre[v] is not None:
            assert padre[v] in red.ady[v]
            assert nivel[v] == nivel[padre[v]] + 1


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_dfs_coincide_con_networkx(semilla):
    red = red_aleatoria(40, 0.08, crear_generador_np(semilla))
    orden, padre = dfs(red, 0)
    assert orden == list(nx.dfs_preorder_nodes(a_networkx(red), 0))
    for v in orden[1:]:
        assert padre[v] in red.ady[v]


def test_bfs_y_dfs_en_las_fronteras():
    red = red_libro("fronteras12")
    ecuador = red.nombres.index("Ecuador")
    _, _, nivel = bfs(red, ecuador)
    assert nivel[red.nombres.index("Uruguay")] == 3
    assert max(nivel) == 3
    orden, padre = dfs(red, ecuador)
    prof = profundidades(padre, ecuador)
    assert len(orden) == 12 and max(prof) > max(nivel)


def test_profundidades():
    assert profundidades([None, 0, 1, None], 0) == [0, 1, 2, None]


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_componentes(semilla):
    red = red_aleatoria(50, 0.03, crear_generador_np(semilla))
    propias = sorted(componentes_conexas(red))
    esperadas = sorted(sorted(c) for c in
                       nx.connected_components(a_networkx(red)))
    assert propias == esperadas
    assert es_conexa(red) == (len(esperadas) == 1)


# ---------------------------------------------------------------------
# Caminos mínimos
# ---------------------------------------------------------------------

@pytest.mark.parametrize("semilla", SEMILLAS)
def test_dijkstra_coincide_con_networkx(semilla):
    red = red_costos_azar(50, 0.08, semilla)
    d, p = dijkstra(red, 0)
    esperado = nx.single_source_dijkstra_path_length(a_networkx(red), 0)
    for v in range(red.n):
        assert d[v] == esperado.get(v, INFINITO)
        if v in esperado:
            ruta = camino(p, 0, v)
            costo = sum(red.ady[a][b] for a, b in zip(ruta, ruta[1:]))
            assert ruta[0] == 0 and ruta[-1] == v and costo == d[v]
        else:
            assert camino(p, 0, v) == []


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_dijkstra_con_monticulo_da_lo_mismo(semilla):
    red = red_cuadricula(8, 9, crear_generador(semilla))
    assert dijkstra(red, 0) == dijkstra_monticulo(red, 0)


def test_dijkstra_en_red_dirigida():
    red = red_libro("red4_cap02")
    d, p = dijkstra(red, 0)
    assert d == [0, 3, 2, 8]
    assert camino(p, 0, 3) == [0, 2, 1, 3]
    d_cliente, _ = dijkstra(red, 3)
    assert d_cliente[:3] == [INFINITO] * 3  # del cliente no sale nada


def test_dijkstra_rechaza_costos_negativos():
    red = crear_red(3, [(0, 1, 2), (1, 2, -1)], dirigida=True)
    with pytest.raises(ValueError):
        dijkstra(red, 0)


def test_dijkstra_en_ecuador():
    red = red_libro("ecuador9")
    d, p = dijkstra(red, 0)
    assert d == [0, 224, 165, 213, 390, 433, 529, 640, 666]
    assert camino(p, 0, 8) == [0, 3, 8]  # Quito -> Puyo -> Zamora
    d, p = dijkstra(red, 2)
    assert d == [165, 198, 0, 113, 364, 268, 428, 475, 532]
    assert camino(p, 2, 8) == [2, 5, 7, 8]  # Riobamba -> Zamora


# ---------------------------------------------------------------------
# Árbol generador mínimo
# ---------------------------------------------------------------------

def test_conjuntos_disjuntos():
    c = ConjuntosDisjuntos(5)
    assert c.unir(0, 1) and c.unir(3, 4) and c.unir(1, 4)
    assert not c.unir(0, 3)
    assert c.buscar(0) == c.buscar(4) != c.buscar(2)
    assert max(c.cardinal) == 4


def es_arbol_generador(n: int, lista) -> bool:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from((i, j) for i, j, _ in lista)
    return len(lista) == n - 1 and nx.is_tree(g)


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_kruskal_y_prim_coinciden_con_networkx(semilla):
    red = red_costos_azar(40, 0.2, semilla)
    if not es_conexa(red):
        pytest.skip("red no conexa")
    optimo = nx.minimum_spanning_tree(a_networkx(red)).size(
        weight="weight")
    for arbol in (kruskal(red), prim(red, 0), prim(red, 7)):
        assert es_arbol_generador(red.n, arbol)
        assert costo_total(arbol) == optimo


def test_arbol_minimo_de_ecuador():
    red = red_libro("ecuador9")
    assert costo_total(kruskal(red)) == costo_total(prim(red)) == 1242
    traza: list = []
    kruskal(red, traza)
    # Las 8 aristas más baratas forman el árbol: no se rechaza ninguna
    # y las otras 7 no se examinan.
    assert len(traza) == 8
    assert all(agregada for _, agregada in traza)


def test_bosque_si_no_es_conexa():
    red = crear_red(5, [(0, 1, 3), (1, 2, 1), (3, 4, 2)])
    assert len(kruskal(red)) == 3
    with pytest.raises(ValueError):
        prim(red)


# ---------------------------------------------------------------------
# Euler y Hamilton
# ---------------------------------------------------------------------

def es_circuito_euleriano(circuito, lista) -> bool:
    usados = sorted(tuple(sorted(par)) for par in zip(circuito,
                                                        circuito[1:]))
    return (circuito[0] == circuito[-1]
            and usados == sorted(tuple(sorted(a)) for a in lista))


def test_hierholzer_en_el_barrio():
    red = red_libro("barrio6")
    lista = [(i, j) for i, j, _ in aristas(red)]
    circuito = circuito_euleriano(red.n, lista, 0)
    assert es_circuito_euleriano(circuito, lista)
    assert circuito == [0, 1, 2, 3, 4, 5, 2, 0]


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_hierholzer_en_multigrafos(semilla):
    # Duplicar cada arista de un grafo conexo da grados pares.
    rng = crear_generador(semilla)
    g = nx.gnm_random_graph(12, 20, seed=semilla)
    while not nx.is_connected(g):
        g = nx.gnm_random_graph(12, 20, seed=rng.randint(1, 10**6))
    lista = [e for e in g.edges() for _ in range(2)]
    circuito = circuito_euleriano(12, lista, 0)
    assert es_circuito_euleriano(circuito, lista)


def test_hierholzer_rechaza_konigsberg_y_no_conexos():
    konigsberg = [(0, 2), (0, 2), (1, 2), (1, 2), (0, 3), (1, 3), (2, 3)]
    with pytest.raises(ValueError):
        circuito_euleriano(4, konigsberg)
    with pytest.raises(ValueError):
        circuito_euleriano(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5),
                               (5, 3)])


@pytest.mark.parametrize("n", [3, 4, 5, 6, 7])
def test_ciclos_hamiltonianos_del_grafo_completo(n):
    red = crear_red(n, [(i, j) for i in range(n)
                        for j in range(i + 1, n)])
    assert len(list(ciclos_hamiltonianos(red))) == \
        math.factorial(n - 1) // 2


def test_ciclos_hamiltonianos_de_ecuador_y_petersen():
    red = red_libro("ecuador9")
    ciclos = list(ciclos_hamiltonianos(red))
    assert len(ciclos) == 3
    for ciclo in ciclos:
        assert sorted(ciclo) == list(range(9))
        for a, b in zip(ciclo, ciclo[1:] + ciclo[:1]):
            assert b in red.ady[a]
    petersen = crear_red(10, nx.petersen_graph().edges())
    assert list(ciclos_hamiltonianos(petersen)) == []


def test_optimos_tsplib():
    optimos = leer_optimos_tsplib(INSTANCIAS / "tsplib" /
                                  "bestSolutions.txt")
    assert optimos["eil51"] == 426 and optimos["kroA100"] == 21282
