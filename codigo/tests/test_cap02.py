"""Pruebas del capítulo 2: ejemplos a mano, experimentos y cifras que
cita el texto.

Las pruebas de los módulos mh.grafos, mh.recorridos, mh.caminos y
mh.arboles están en test_grafos.py; aquí se prueban los scripts del
capítulo y que las tablas y cifras del libro coincidan con el código.
"""

import re

import networkx as nx
import numpy as np
import pytest

from cap02 import (
    con_networkx,
    ejemplo_ecuador,
    ejemplo_recorridos,
    experimento_arbol_tsp,
    figuras_conceptos,
)
from conftest import CODIGO
from mh.arboles import kruskal, prim
from mh.caminos import dijkstra
from mh.experimentos import escribir_tabla_latex
from mh.grafos import (
    INFINITO,
    aristas,
    costo_total,
    grado,
    leer_red,
)
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.recorridos import (
    bfs,
    ciclos_hamiltonianos,
    circuito_euleriano,
    dfs,
    profundidades,
)

TABLAS = CODIGO.parent / "tablas" / "cap02"
LIBRO = CODIGO / "instancias" / "libro"
TSPLIB = CODIGO / "instancias" / "tsplib"


def leer_cifras(nombre: str) -> dict[str, str]:
    """Macros \\cifra... de un archivo de tablas/cap02."""
    texto = (TABLAS / nombre).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\cifra(\w+)\{(.*)\}", texto))


@pytest.fixture(scope="module")
def ecuador():
    return leer_red(LIBRO / "ecuador9.red")


@pytest.fixture(scope="module")
def fronteras():
    return leer_red(LIBRO / "fronteras12.red")


# ------------------------------------------------ red de fibra de Ecuador

ORIGEN = ejemplo_ecuador.ORIGEN  # Riobamba


def test_dijkstra_fija_en_orden_de_distancia(ecuador):
    traza = []
    d, p = dijkstra(ecuador, ORIGEN, traza)
    orden = [i for i, _, _ in traza]
    # Riobamba, Puyo, Quito, Quevedo, Cuenca, Guayaquil, Machala, Loja,
    # Zamora: el orden que da el texto después del ejemplo.
    assert orden == [2, 3, 0, 1, 5, 4, 6, 7, 8]
    assert [d[i] for i in orden] == sorted(d)
    assert d == [165, 198, 0, 113, 364, 268, 428, 475, 532]
    assert p == [2, 2, None, 2, 1, 2, 5, 5, 7]


def test_etiquetas_intermedias_del_ejemplo_de_dijkstra(ecuador):
    """Lo que narra el ejemplo de Dijkstra, iteración por iteración."""
    traza = []
    dijkstra(ecuador, ORIGEN, traza)
    e = {k: etiquetas for k, (_, etiquetas, _) in enumerate(traza, 1)}
    # Iteración 1: Quito, Quevedo, Puyo y Cuenca reciben etiquetas.
    finitas = {j for j in range(9) if e[1][j] != INFINITO}
    assert finitas == {ORIGEN, 0, 1, 3, 5}
    # Iteraciones 2 a 4: Zamora recibe 566 (por Puyo) y Machala, 503
    # (por Quevedo).
    assert e[2][8] == 566 and e[4][6] == 503
    # Solo mejoran dos etiquetas ya finitas: Machala al fijar Cuenca
    # (iteración 5) y Zamora al fijar Loja (iteración 8).
    assert ejemplo_ecuador.mejoras(traza, 9, ORIGEN) == [
        (5, 5, 6, 503, 428), (8, 7, 8, 566, 532)]
    # Iteración 5: Loja recibe su primera etiqueta, 475.
    assert e[4][7] == INFINITO and e[5][7] == 475
    # Iteraciones 6 y 7: se fijan Guayaquil y Machala.
    assert [traza[5][0], traza[6][0]] == [4, 6]


def test_prim_desde_riobamba(ecuador):
    """Lo que narra el ejemplo de Prim."""
    traza = []
    arbol = prim(ecuador, ORIGEN, traza)
    entran = [i for i, _, _ in traza]
    assert costo_total(arbol) == 1242
    assert entran == [2, 3, 0, 1, 4, 6, 5, 7, 8]
    # Al entrar Puyo, Zamora recibe el costo del enlace Puyo-Zamora; al
    # entrar Guayaquil, Machala baja de 305 a 176; al entrar Machala,
    # Cuenca baja de 268 a 160; al entrar Loja, Zamora baja a 57.
    assert traza[1][1][8] == ecuador.ady[3][8] == 453
    mejoras = ejemplo_ecuador.mejoras(traza, 9, ORIGEN)
    assert (5, 4, 6, 305, 176) in mejoras
    assert (6, 6, 5, 268, 160) in mejoras
    assert (8, 7, 8, 453, 57) in mejoras
    # Quevedo queda unida a Riobamba: su etiqueta no baja.
    assert all(j != 1 for _, _, j, _, _ in mejoras)
    # La clave a(i) con que entra cada vértice es el costo de su arista.
    claves = {i: a[i] for i, a, _ in traza}
    assert sum(claves.values()) == 1242


def test_arbol_de_caminos_y_agm_difieren_en_una_arista(ecuador):
    _, p = dijkstra(ecuador, ORIGEN)
    caminos = {frozenset((p[j], j)) for j in range(9)
               if p[j] is not None}
    agm = {frozenset((i, j)) for i, j, _ in kruskal(ecuador)}
    # Riobamba-Cuenca frente a Guayaquil-Machala.
    assert caminos - agm == {frozenset((2, 5))}
    assert agm - caminos == {frozenset((4, 6))}


def test_kruskal_no_descarta_ninguna(ecuador):
    """Kruskal en la red de Ecuador (el libro solo lo menciona)."""
    traza = []
    arbol = kruskal(ecuador, traza)
    ordenadas = sorted(aristas(ecuador),
                       key=lambda a: (a[2], a[0], a[1]))
    # Las ocho primeras se agregan y completan el árbol.
    assert [a for a, _ in traza] == ordenadas[:8]
    assert all(agregada for _, agregada in traza)
    # La novena, Quito-Puyo, cerraría el ciclo Quito-Riobamba-Puyo.
    i, j, _ = ordenadas[8]
    assert (i, j) == (0, 3)
    bosque = [(a, b) for a, b, _ in arbol]
    assert ejemplo_ecuador.ciclo_cerrado(bosque, 9, i, j) == "1-3-4"


def test_celdas_de_las_trazas():
    assert ejemplo_ecuador.etiqueta(INFINITO, None, False) == (
        r"\(\infty\)")
    assert (ejemplo_ecuador.etiqueta(137, 0, True)
            == r"\(\mathbf{137}\sb{1}\)")
    assert ejemplo_ecuador.etiqueta(0, None, False) == r"\(0\)"


def test_ciclos_hamiltonianos_de_ecuador(ecuador):
    largos = sorted(ejemplo_ecuador.longitud_ciclo(ecuador, c)
                    for c in ciclos_hamiltonianos(ecuador))
    assert largos == [1721, 1795, 2119]
    mejor = min(ciclos_hamiltonianos(ecuador),
                key=lambda c: ejemplo_ecuador.longitud_ciclo(ecuador, c))
    assert ejemplo_ecuador.texto_ciclo(mejor) == "1-2-5-7-6-8-9-4-3-1"


def test_los_subciclos_forman_un_2_factor(ecuador):
    vistos = [v for ciclo in ejemplo_ecuador.SUBCICLOS for v in ciclo]
    assert sorted(vistos) == list(range(ecuador.n))
    for ciclo in ejemplo_ecuador.SUBCICLOS:
        assert len(ciclo) >= 3
        for a, b in zip(ciclo, [*ciclo[1:], ciclo[0]]):
            assert b in ecuador.ady[a]


@pytest.mark.parametrize("k, esperado",
                         [(0, 1), (2, 1), (4, 3), (6, 15)])
def test_pareos(k, esperado):
    opciones = ejemplo_ecuador.pareos(list(range(k)))
    assert len(opciones) == esperado
    for pareo in opciones:
        assert sorted(v for par in pareo for v in par) == list(range(k))


def test_cartero_chino_coincide_con_networkx(ecuador):
    impares, opciones = ejemplo_ecuador.cartero(ecuador)
    assert impares == [0, 1, 3, 7]
    assert [c for c, _ in opciones] == [734, 764, 951]
    # Emparejamiento perfecto de costo mínimo con networkx
    grafo = nx.Graph()
    for a in impares:
        d = dijkstra(ecuador, a)[0]
        for b in impares:
            if a < b:
                grafo.add_edge(a, b, weight=d[b])
    pareo = nx.min_weight_matching(grafo)
    minimo = sum(grafo.edges[a, b]["weight"] for a, b in pareo)
    assert minimo == opciones[0][0]
    assert costo_total(aristas(ecuador)) + minimo == 4060


def test_cifras_de_ecuador(ecuador):
    cifras = leer_cifras("ecuador_cifras.tex")
    assert cifras["EcuSuma"] == str(costo_total(aristas(ecuador)))
    assert cifras["EcuAGM"] == str(costo_total(kruskal(ecuador)))
    assert cifras["EcuOrigenZamora"] == str(
        dijkstra(ecuador, ORIGEN)[0][8]) == "532"
    assert cifras["EcuPorPuyo"] == "566"
    assert cifras["EcuMejoraUno"] == "268 + 160 = 428 < 503"
    assert cifras["EcuMejoraDos"] == "475 + 57 = 532 < 566"
    assert cifras["EcuArbolCaminos"] == "1334"
    assert cifras["EcuQuevedoMachala"] == "305"
    assert cifras["EcuGuayaquilMachala"] == "176"
    assert cifras["EcuCartero"] == "4060"
    assert cifras["EcuNumHamilton"] == "3"
    _, opciones = ejemplo_ecuador.cartero(ecuador)
    assert cifras["EcuPareoMin"] == ejemplo_ecuador.texto_pareo(
        opciones[0][1]) == r"\{1, 2\} y \{4, 8\}"


# ------------------------------------------- definiciones y recorridos


def test_rutas_de_reparto():
    reparto = leer_red(LIBRO / "reparto13.red")
    rutas = figuras_conceptos.rutas_de_reparto(reparto)
    assert len(rutas) == 4
    arcos = [(i, j) for ruta in rutas for i, j in zip(ruta, ruta[1:])]
    assert sorted(arcos) == sorted(
        (i, j) for i, j, _ in aristas(reparto))
    clientes = [v for ruta in rutas for v in ruta[1:-1]]
    assert sorted(clientes) == list(range(1, reparto.n))


def test_arborescencia():
    arcos, posiciones = figuras_conceptos.arborescencia(
        figuras_conceptos.ARBOL, 8, figuras_conceptos.RAIZ)
    assert len(arcos) == 7
    entrantes = [j for _, j in arcos]
    assert sorted(entrantes) == [v for v in range(8)
                                 if v != figuras_conceptos.RAIZ]
    alturas = [y for _, y in posiciones]
    assert alturas[figuras_conceptos.RAIZ] == max(alturas)


def test_konigsberg_no_tiene_paseo_euleriano():
    puentes = figuras_conceptos.PUENTES
    grados = [sum(v in par for par in puentes) for v in range(4)]
    assert grados == [3, 3, 5, 3]
    with pytest.raises(ValueError):
        circuito_euleriano(4, puentes)


def test_cifras_de_conceptos(fronteras):
    cifras = leer_cifras("conceptos_cifras.tex")
    grados = [grado(fronteras, i) for i in range(fronteras.n)]
    assert cifras["FronAristas"] == "23"
    assert cifras["FronSumaGrados"] == str(sum(grados)) == "46"
    assert cifras["FronImpares"] == str(sum(g % 2 for g in grados))
    assert cifras["PuentesGradoC"] == "5"
    assert "CayleyNueve" not in cifras


def test_busquedas_en_las_fronteras(fronteras):
    ecuador = fronteras.nombres.index("Ecuador")
    _, _, nivel = bfs(fronteras, ecuador)
    orden, padre = dfs(fronteras, ecuador)
    cifras = leer_cifras("recorridos_cifras.tex")
    assert cifras["BfsAlturaMax"] == str(max(nivel)) == "3"
    assert cifras["DfsAlturaMax"] == str(
        max(profundidades(padre, ecuador))) == "6"
    assert cifras["DfsOrden"] == ejemplo_recorridos.codigos(
        fronteras, orden)
    peru = fronteras.nombres.index("Perú")
    assert cifras["DfsProfPeru"] == str(
        profundidades(padre, ecuador)[peru]) == "6"
    assert nivel[peru] == 1  # vecino de Ecuador


def test_traza_de_hierholzer_en_el_barrio():
    barrio = leer_red(LIBRO / "barrio6.red")
    lista = [(i, j) for i, j, _ in aristas(barrio)]
    traza = []
    circuito = circuito_euleriano(barrio.n, lista, 0, traza)
    # Cada arista se apila una vez y cada vértice del circuito se
    # desapila una vez: 7 + 8 pasos.
    assert len(traza) == 2 * len(lista) + 1
    texto = "-".join(str(v + 1) for v in circuito)
    assert texto == "1-2-3-4-5-6-3-1"
    cifras = leer_cifras("recorridos_cifras.tex")
    assert cifras["EulerCircuito"] == texto


# ----------------------------------------------- experimento de Dijkstra


def test_tabla_con_encabezado_superior(tmp_path):
    ruta = escribir_tabla_latex(
        tmp_path / "t.tex", ["a", "b"], [[1, 2]],
        encabezado_superior=r"\multicolumn{2}{c}{Grupo} \\")
    lineas = ruta.read_text(encoding="utf-8").splitlines()
    k = lineas.index(r"\toprule")
    assert lineas[k + 1:k + 4] == [r"\multicolumn{2}{c}{Grupo} \\",
                                   r"a & b \\", r"\midrule"]
    sin_grupo = escribir_tabla_latex(tmp_path / "s.tex", ["a"], [[1]])
    assert r"\toprule" + "\n" + r"a \\" in sin_grupo.read_text(
        encoding="utf-8")


# ------------------------------------------ árbol generador mínimo y TSP


def test_red_completa():
    red = experimento_arbol_tsp.red_completa(
        np.array([[0, 2, 9], [2, 0, 4], [9, 4, 0]]))
    assert sorted(aristas(red)) == [(0, 1, 2), (0, 2, 9), (1, 2, 4)]


@pytest.mark.parametrize("nombre", experimento_arbol_tsp.NOMBRES)
def test_agm_menor_que_optimo_menor_que_ciclo(nombre):
    optimos = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")
    r = experimento_arbol_tsp.analizar(nombre, optimos)
    n = r["instancia"].n
    assert sorted(r["ciclo"]) == list(range(n))
    assert r["agm"] <= r["optimo"] <= r["largo_ciclo"] <= 2 * r["agm"]


def test_agm_de_eil51_coincide_con_networkx_y_kruskal():
    instancia = leer_tsplib(TSPLIB / "eil51.tsp")
    red = experimento_arbol_tsp.red_completa(instancia.distancias)
    grafo = nx.Graph()
    for i, j, c in aristas(red):
        grafo.add_edge(i, j, weight=c)
    esperado = nx.minimum_spanning_tree(grafo).size(weight="weight")
    assert costo_total(prim(red)) == costo_total(kruskal(red))
    assert costo_total(prim(red)) == esperado
    cifras = leer_cifras("arbol_tsp_cifras.tex")
    assert cifras["AgmEil"] == str(costo_total(prim(red))) == "375"


def test_ciclo_del_arbol_es_el_preorden():
    # Estrella con centro 0: el preorden visita 0 y luego las hojas.
    ciclo_del_arbol = experimento_arbol_tsp.ciclo_del_arbol
    arbol = [(0, 1, 1), (0, 2, 1), (0, 3, 1)]
    assert ciclo_del_arbol(4, arbol) == [0, 1, 2, 3]
    camino = [(0, 1, 1), (1, 2, 1), (2, 3, 1)]
    assert ciclo_del_arbol(4, camino) == [0, 1, 2, 3]


# ------------------------------------------------------------ networkx


def test_networkx_coincide_con_mh():
    grafo = con_networkx.grafo_ecuador()
    tamano = (grafo.number_of_nodes(), grafo.number_of_edges())
    assert tamano == (9, 15)
    con_networkx.comprobar(grafo)


def test_salida_de_networkx(capsys):
    grafo = con_networkx.grafo_ecuador()
    con_networkx.estructura(grafo)
    con_networkx.caminos_minimos(grafo, con_networkx.ORIGEN)
    con_networkx.arbol_minimo(grafo)
    salida = capsys.readouterr().out
    impares = "Grado impar: ['Quito', 'Quevedo', 'Puyo', 'Loja']"
    assert impares in salida
    assert "Zamora     532   Riobamba-Cuenca-Loja-Zamora" in salida
