"""Pruebas del capítulo 8: aleatorización, multiarranque y GRASP.

Se comprueba la LRC por valor y por cardinalidad, la elección con
sesgo (contra las probabilidades exactas), que las construcciones den
soluciones factibles y que con α = 0 repitan la voraz, que la
distribución exacta de la construcción coincida con lo que produce la
construcción con muchas semillas, y que GRASP, el multiarranque y
GRASP reactivo devuelvan el mejor valor que encontraron. En el flow
shop 5 × 5 y en el MDP de las nueve ciudades se compara con la
enumeración completa.
"""

import math
import random
from collections import Counter
from itertools import permutations

import pytest

from cap04.datos import ciudades_ecuador
from mh.aleatorio import crear_generador
from mh.busqueda_local import descenso
from mh.flowshop import (
    construir_al_final,
    cota_inferior_taillard,
    construir_insertando,
    es_permutacion,
    makespan,
    mejor_insercion,
    neh,
    piezas_al_final,
    piezas_insercion,
    vecindad_insercion,
)
from mh.grasp import (
    construccion_aleatorizada,
    distribucion_construccion,
    elegir_con_sesgo,
    elegir_indice,
    grasp,
    grasp_reactivo,
    lrc_cardinalidad,
    lrc_valor,
    multiarranque,
    probabilidades,
    sesgo_exponencial,
    sesgo_lineal,
    sesgo_logaritmico,
    sesgo_polinomial,
    sesgo_uniforme,
    umbral_lrc,
)
from mh.instancias import (
    instancia_taillard,
    leer_flowshop_simple,
    leer_optimos_taillard,
)
from mh.mdp import (
    diversidad,
    mdp_aleatorizada,
    mdp_enumeracion,
    mdp_voraz,
    piezas_mdp,
    vecindad_intercambio,
)
from mh.rutas import INSTANCIAS

TAILLARD = INSTANCIAS / "taillard"


@pytest.fixture(scope="module")
def p5():
    """El flow shop 5 × 5 de la 2.ª edición."""
    ruta = INSTANCIAS / "libro" / "fssp5x5_libro.txt"
    return leer_flowshop_simple(ruta).tiempos


def tiempos_al_azar(m: int, n: int, semilla: int) -> list[list[int]]:
    """Tiempos enteros entre 1 y 20."""
    rng = random.Random(semilla)
    return [[rng.randint(1, 20) for _ in range(n)] for _ in range(m)]


# ---------------------------------------------------------------------
# LRC y elección con sesgo
# ---------------------------------------------------------------------

G = {"a": 10, "b": 14, "c": 12, "d": 20, "e": 10}


def test_umbral_minimizar_y_maximizar():
    assert umbral_lrc(G, 0) == 10
    assert umbral_lrc(G, 1) == 20
    assert umbral_lrc(G, 0.5) == 15
    assert umbral_lrc(G, 0, maximizar=True) == 20
    assert umbral_lrc(G, 0.25, maximizar=True) == 17.5


@pytest.mark.parametrize("alfa", [-0.1, 1.5])
def test_alfa_fuera_de_rango(alfa):
    with pytest.raises(ValueError):
        umbral_lrc(G, alfa)


def test_lrc_valor_ordenada_y_con_empates():
    assert lrc_valor(G, 0) == ["a", "e"]  # empate: orden de G
    assert lrc_valor(G, 0.5) == ["a", "e", "c", "b"]
    assert lrc_valor(G, 1) == ["a", "e", "c", "b", "d"]
    assert lrc_valor(G, 0, maximizar=True) == ["d"]
    assert lrc_valor(G, 0.6, maximizar=True) == ["d", "b"]
    assert lrc_valor(G, 0.8, maximizar=True) == ["d", "b", "c"]


def test_lrc_valor_tolerancia_de_redondeo():
    g = {0: 0.1 + 0.2, 1: 0.3, 2: 1.0}
    assert lrc_valor(g, 0) == [1, 0]


def test_lrc_valor_todos_iguales():
    assert lrc_valor({1: 5, 2: 5, 3: 5}, 0) == [1, 2, 3]


def test_lrc_cardinalidad():
    assert lrc_cardinalidad(G, 2) == ["a", "e"]
    assert lrc_cardinalidad(G, 3, maximizar=True) == ["d", "b", "c"]
    assert lrc_cardinalidad(G, 10) == ["a", "e", "c", "b", "d"]
    with pytest.raises(ValueError):
        lrc_cardinalidad(G, 0)


@pytest.mark.parametrize("sesgo", [
    sesgo_uniforme, sesgo_lineal, sesgo_logaritmico, sesgo_exponencial,
    sesgo_polinomial(2)])
def test_probabilidades_suman_uno_y_no_crecen(sesgo):
    pi = probabilidades(6, sesgo)
    assert math.isclose(sum(pi), 1)
    assert all(a >= b for a, b in zip(pi, pi[1:]))


def test_probabilidades_lineal():
    assert probabilidades(3, sesgo_lineal) == pytest.approx(
        [6 / 11, 3 / 11, 2 / 11])
    assert sesgo_polinomial(2)(3) == pytest.approx(1 / 9)


def test_ruleta_en_los_bordes():
    assert elegir_indice([1, 1, 1], 0.0) == 0
    assert elegir_indice([1, 1, 1], 0.3333) == 0
    assert elegir_indice([1, 1, 1], 0.34) == 1
    assert elegir_indice([1, 1, 1], 0.9999) == 2
    assert elegir_indice([1, 3], 0.24) == 0
    assert elegir_indice([1, 3], 0.26) == 1


def test_sesgo_uniforme_es_la_posicion_int_u_por_tamano():
    rng = random.Random(3)
    lista = list("abcdefg")
    for _ in range(2000):
        u = rng.random()
        assert elegir_con_sesgo(lista, u) == lista[int(u * len(lista))]


@pytest.mark.parametrize("sesgo", [sesgo_lineal, sesgo_exponencial])
def test_frecuencias_del_sesgo(sesgo):
    """Con 20000 sorteos, cada frecuencia está a menos de 0.02 de su
    probabilidad (unas cinco desviaciones estándar)."""
    rng = random.Random(7)
    lista = [0, 1, 2, 3]
    cuenta = Counter(elegir_con_sesgo(lista, rng.random(), sesgo)
                     for _ in range(20000))
    for r, pi in enumerate(probabilidades(4, sesgo)):
        assert abs(cuenta[r] / 20000 - pi) < 0.02


# ---------------------------------------------------------------------
# Construcciones del flow shop
# ---------------------------------------------------------------------

def test_voraz_de_la_segunda_edicion(p5):
    """Con α = 0 la construcción de la 2.ª edición da 3-2-4-5-1, de
    makespan 51 (sección 8.1)."""
    s = construir_al_final(p5, 0, crear_generador(0))
    assert [j + 1 for j in s] == [3, 2, 4, 5, 1]
    assert makespan(s, p5) == 51


def test_traza_coincide_con_lo_construido(p5):
    traza = []
    s = construir_al_final(p5, 0.5, crear_generador(1), traza)
    parcial = []
    for g, lista, u, elegido in traza:
        for j, valor in g.items():
            assert valor == makespan(parcial + [j], p5)
        assert lista == lrc_valor(g, 0.5)
        assert elegido == elegir_con_sesgo(lista, u)
        parcial.append(elegido)
    assert parcial == s


def test_mejor_insercion_contra_todas_las_posiciones():
    p = tiempos_al_azar(4, 7, 11)
    secuencia = [3, 0, 5, 1]
    for j in (2, 4, 6):
        k, valor = mejor_insercion(secuencia, j, p)
        todas = [makespan(secuencia[:i] + [j] + secuencia[i:], p)
                 for i in range(len(secuencia) + 1)]
        assert valor == min(todas) and k == todas.index(min(todas))


@pytest.mark.parametrize("semilla", range(5))
@pytest.mark.parametrize("alfa", [0, 0.3, 1])
def test_construcciones_dan_permutaciones(semilla, alfa):
    p = tiempos_al_azar(5, 9, semilla)
    for construir in (construir_al_final, construir_insertando):
        s = construir(p, alfa, crear_generador(semilla))
        assert es_permutacion(s, 9)


def test_insercion_con_alfa_cero_no_depende_de_la_semilla():
    p = tiempos_al_azar(5, 10, 4)
    resultados = {tuple(construir_insertando(p, 0, crear_generador(s)))
                  for s in range(5)}
    assert len(resultados) == 1


def test_insercion_con_alfa_cero_es_la_insercion_mas_barata():
    """Con α = 0 se agrega el trabajo de menor makespan en su mejor
    posición (sin empates en esta instancia)."""
    p = tiempos_al_azar(4, 8, 9)
    traza = []
    s = construir_insertando(p, 0, crear_generador(0), traza)
    parcial = []
    for g, lista, _, elegido in traza:
        assert g[elegido] == min(g.values())
        k, _ = mejor_insercion(parcial, elegido, p)
        parcial.insert(k, elegido)
    assert parcial == s


def test_distribucion_exacta_frente_a_las_semillas(p5):
    """Las secuencias que la construcción produce con 3000 semillas
    son las de la distribución exacta, con frecuencias cercanas."""
    dist = distribucion_construccion(
        [], piezas_al_final(p5), lambda g: lrc_valor(g, 0.5))
    assert len(dist) == 18 and math.isclose(sum(dist.values()), 1)
    cuenta = Counter(tuple(construir_al_final(p5, 0.5,
                                              crear_generador(s)))
                     for s in range(3000))
    assert set(cuenta) == set(dist)
    for s, q in dist.items():
        assert abs(cuenta[s] / 3000 - q) < 0.03


def test_con_alfa_uno_cualquier_secuencia(p5):
    dist = distribucion_construccion(
        [], piezas_insercion(p5), lambda g: lrc_valor(g, 1))
    assert math.isclose(sum(dist.values()), 1)
    dist_final = distribucion_construccion(
        [], piezas_al_final(p5), lambda g: lrc_valor(g, 1))
    assert len(dist_final) == 120
    assert all(math.isclose(q, 1 / 120) for q in dist_final.values())


def test_descenso_lleva_todo_al_optimo_en_el_5x5(p5):
    """La sección 8.3 dice que el descenso por inserción llega al
    óptimo, 45, desde cualquiera de las 120 secuencias."""
    todas = list(permutations(range(5)))
    optimo = min(makespan(s, p5) for s in todas)
    assert optimo == 45 == makespan(neh(p5), p5)
    vecindad = vecindad_insercion(p5)
    assert all(descenso(list(s), makespan(s, p5), vecindad)[1] == optimo
               for s in todas)


# ---------------------------------------------------------------------
# Construcción del MDP
# ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def ciudades():
    nombres, _, c = ciudades_ecuador()
    return nombres, c


def test_mdp_con_alfa_cero_es_la_voraz(ciudades):
    _, c = ciudades
    for m in range(2, 8):
        assert mdp_aleatorizada(c, m, 0, crear_generador(1)) == \
            mdp_voraz(c, m)


@pytest.mark.parametrize("semilla", range(10))
def test_mdp_aleatorizada_factible(ciudades, semilla):
    _, c = ciudades
    s = mdp_aleatorizada(c, 4, 0.5, crear_generador(semilla))
    assert len(s) == len(set(s)) == 4 and s == sorted(s)


def test_mdp_lrc_de_maximizacion(ciudades):
    _, c = ciudades
    traza = []
    mdp_aleatorizada(c, 4, 0.5, crear_generador(2), traza)
    for g, lista, _, _ in traza:
        umbral = umbral_lrc(g, 0.5, maximizar=True)
        assert all(g[v] >= umbral - 1e-9 for v in lista)
        assert all(g[v] < umbral for v in g if v not in lista)


def test_mdp_distribucion_y_optimos_locales(ciudades):
    """La sección 8.5: con α = 0.5 hay 50 conjuntos; tras el descenso
    solo aparecen el óptimo y otro óptimo local."""
    _, c = ciudades
    _, optimo = mdp_enumeracion(c, 4)
    dist = distribucion_construccion(
        [], piezas_mdp(c, 4), lambda g: lrc_valor(g, 0.5, True),
        clave=frozenset)
    assert len(dist) == 50 and math.isclose(sum(dist.values()), 1)
    vecindad = vecindad_intercambio(c)
    finales = {-descenso(sorted(s), -diversidad(s, c), vecindad)[1]
               for s in dist}
    assert optimo in finales and len(finales) == 2


# ---------------------------------------------------------------------
# Multiarranque, GRASP y GRASP reactivo
# ---------------------------------------------------------------------

def test_multiarranque_devuelve_el_mejor():
    historia = []
    mejor, valor = multiarranque(
        lambda rng: rng.randint(0, 1000), lambda x: abs(x - 500),
        lambda x, v: (x, v), 50, crear_generador(5), historia)
    assert len(historia) == 50
    assert valor == min(m for _, m in historia) == abs(mejor - 500)


def test_multiarranque_aplica_la_mejora():
    _, valor = multiarranque(
        lambda rng: rng.randint(10, 20), lambda x: x,
        lambda x, v: (x - 10, v - 10), 5, crear_generador(1))
    assert 0 <= valor <= 10


def test_grasp_alfa_cero_repite_la_misma_solucion(p5):
    historia = []
    vecindad = vecindad_insercion(p5)
    mejor, valor = grasp(
        lambda a, r: construir_al_final(p5, a, r),
        lambda s: makespan(s, p5),
        lambda s, v: descenso(s, v, vecindad), 0, 6,
        crear_generador(1), historia)
    assert len(set(historia)) == 1 and historia[0] == (51, 45)
    assert valor == 45 == makespan(mejor, p5)


def test_grasp_encuentra_el_optimo_por_fuerza_bruta():
    p = tiempos_al_azar(3, 6, 21)
    optimo = min(makespan(s, p) for s in permutations(range(6)))
    vecindad = vecindad_insercion(p)
    mejor, valor = grasp(
        lambda a, r: construir_insertando(p, a, r),
        lambda s: makespan(s, p),
        lambda s, v: descenso(s, v, vecindad), 0.5, 30,
        crear_generador(2))
    assert valor == optimo == makespan(mejor, p)


def test_grasp_reactivo_sin_actualizar_es_uniforme(p5):
    historia = []
    vecindad = vecindad_insercion(p5)
    _, valor, p = grasp_reactivo(
        lambda a, r: construir_al_final(p5, a, r),
        lambda s: makespan(s, p5),
        lambda s, v: descenso(s, v, vecindad), (0, 0.5, 1), 10, 100,
        crear_generador(1), historia=historia)
    assert p == [1 / 3] * 3 and valor == 45
    assert len(historia) == 10 and {a for a, _, _ in historia} <= {
        0, 0.5, 1}


def test_grasp_reactivo_premia_al_mejor_alfa():
    """Problema de juguete: con α = 0 se obtiene siempre 10 y con
    α = 1 siempre 20. Las probabilidades siguen la regla
    q_i = (f_mejor / A_i) elevado al exponente."""
    for exponente, esperado in ((1, 0.5), (3, 0.125)):
        _, valor, p = grasp_reactivo(
            lambda a, r: 10 + 10 * a, lambda x: x, lambda x, v: (x, v),
            (0, 1), 60, 5, crear_generador(4),
            exponente=exponente)
        assert valor == 10
        assert p[1] / p[0] == pytest.approx(esperado)


def test_grasp_reactivo_alfa_sin_usar_recibe_q_uno():
    _, _, p = grasp_reactivo(
        lambda a, r: 10, lambda x: x, lambda x, v: (x, v),
        (0, 1), 1, 1, crear_generador(0))
    assert sorted(p) == [0.5, 0.5]


def test_grasp_reactivo_exige_f_positiva():
    with pytest.raises(ValueError):
        grasp_reactivo(lambda a, r: 0, lambda x: x, lambda x, v: (x, v),
                       (0, 1), 3, 1, crear_generador(0))


def test_construccion_generica_con_lrc_por_cardinalidad():
    """Con k = 1 la construcción es la voraz pura."""
    p = tiempos_al_azar(4, 7, 2)
    con_k = construccion_aleatorizada(
        [], piezas_insercion(p), lambda g: lrc_cardinalidad(g, 1),
        crear_generador(9))
    assert con_k == construir_insertando(p, 0, crear_generador(0))


# ---------------------------------------------------------------------
# Óptimos de Taillard
# ---------------------------------------------------------------------

def test_optimos_de_taillard_entre_las_cotas():
    optimos = leer_optimos_taillard(TAILLARD / "optimos.txt")
    assert len(optimos) == 20
    for nombre, valor in optimos.items():
        inst = instancia_taillard(nombre, TAILLARD / "taillard1993.txt")
        assert inst.cota_inferior <= valor <= inst.cota_superior
        assert cota_inferior_taillard(inst.tiempos) <= valor
    distintos = {n for n, v in optimos.items()
                 if v != instancia_taillard(
                     n, TAILLARD / "taillard1993.txt").cota_superior}
    assert distintos == {"ta005", "ta007", "ta014"}
