"""Pruebas del capítulo 12: algoritmos genéticos y meméticos.

Se comprueban las piezas de ``mh.genetico``: la selección por torneo y
por ruleta (con sus probabilidades), los cruces y las mutaciones de
cadenas binarias y de permutaciones (el cruce de orden siempre da una
permutación y conserva el tramo del primer padre), las claves
aleatorias y los dos algoritmos: el generacional con élite no pierde
al mejor, y el de estado estable no admite copias ni empeora.

Después, lo que el texto dice de sus ejemplos. En la diversidad máxima
de las nueve ciudades: la reparación deja siempre cuatro ciudades, la
penalización RHO basta para que la mejor cadena sea factible, las
fracciones de hijos factibles coinciden con una enumeración aparte, y
la primera generación del Ejemplo 12.1 es la de la tabla. En el cruce
de orden: el hijo del Ejemplo 12.2 y las cuentas de los 66 hijos. Al
final, una corrida del experimento coincide con su archivo.
"""

from collections import Counter
from itertools import product

import pytest

from cap04.datos import ciudades_ecuador
from cap09.ejemplo_ils import ciclo_inicial
from cap09.experimento import leer
from cap12 import (
    ejemplo_mdp,
    ejemplo_orden,
    ejercicios,
    experimento,
    figura_operadores,
)
from mh import genetico as ag
from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso
from mh.mdp import aporte, diversidad, mdp_enumeracion
from mh.trayectorias import por_iteraciones
from mh.tsp import (
    held_karp,
    longitud_ciclo,
    vecindad_2opt,
    vecino_mas_cercano,
)

M = ejemplo_mdp.M


@pytest.fixture(scope="module")
def nueve():
    """Distancias y nombres de las nueve ciudades."""
    nombres, _, c = ciudades_ecuador()
    return c, nombres


# --- selección -------------------------------------------------------

def test_torneo_prefiere_al_mejor():
    rng = crear_generador(1)
    aptitudes = [1, 2, 3, 4]
    veces = Counter(ag.torneo(2)(aptitudes, rng) for _ in range(16000))
    # el de rango r (1 = peor) gana con probabilidad (2r - 1)/16
    for i in range(4):
        assert veces[i] / 16000 == pytest.approx((2 * i + 1) / 16,
                                                 abs=0.015)


def test_torneo_de_uno_es_al_azar_y_empate_gana_el_primero():
    rng = crear_generador(2)
    veces = Counter(ag.torneo(1)([5, 1, 9], rng) for _ in range(9000))
    assert all(abs(veces[i] / 9000 - 1 / 3) < 0.02 for i in range(3))
    rng = crear_generador(3)
    copia = crear_generador(3)
    for _ in range(50):
        a = copia.randrange(4)
        copia.randrange(4)
        assert ag.torneo(2)([7, 7, 7, 7], rng) == a


def test_torneo_mas_grande_presiona_mas():
    """Con torneos de k, el mejor de mu gana con probabilidad
    1 - (1 - 1/mu)^k."""
    aptitudes = list(range(10))
    for k in (2, 4):
        rng = crear_generador(k)
        gana = sum(ag.torneo(k)(aptitudes, rng) == 9
                   for _ in range(20000)) / 20000
        assert gana == pytest.approx(1 - 0.9 ** k, abs=0.012)


def test_ruleta_es_proporcional():
    rng = crear_generador(4)
    aptitudes = [0, 10, 30, 60]
    veces = Counter(ag.ruleta(aptitudes, rng) for _ in range(20000))
    assert veces[0] == 0
    for i in (1, 2, 3):
        assert veces[i] / 20000 == pytest.approx(aptitudes[i] / 100,
                                                 abs=0.015)


def test_ruleta_rechaza_aptitudes_negativas_o_nulas():
    rng = crear_generador(5)
    with pytest.raises(ValueError):
        ag.ruleta([3, -1, 2], rng)
    with pytest.raises(ValueError):
        ag.ruleta([0, 0], rng)


# --- cadenas binarias -------------------------------------------------

def test_hijo_un_punto():
    p1, p2 = [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]
    assert ag.hijo_un_punto(p1, p2, 2) == [1, 1, 0, 0, 0]
    assert ag.hijo_un_punto(p2, p1, 4) == [0, 0, 0, 0, 1]


def test_cruce_un_punto_usa_cortes_de_1_a_n_menos_1():
    rng = crear_generador(6)
    p1, p2 = [1] * 6, [0] * 6
    unos = Counter(sum(ag.cruce_un_punto(p1, p2, rng))
                   for _ in range(3000))
    assert set(unos) == {1, 2, 3, 4, 5}


def test_cruce_uniforme_respeta_los_genes_comunes():
    rng = crear_generador(7)
    p1, p2 = [1, 0, 1, 1, 0, 0], [1, 1, 0, 1, 0, 1]
    for _ in range(200):
        h = ag.cruce_uniforme(p1, p2, rng)
        assert all(h[j] in (p1[j], p2[j]) for j in range(6))
        assert h[0] == 1 and h[3] == 1 and h[4] == 0


def test_mutacion_de_bits():
    rng = crear_generador(8)
    x = [0, 1] * 50
    assert ag.mutacion_de_bits(0.0)(x, rng) == x
    assert ag.mutacion_de_bits(1.0)(x, rng) == [1, 0] * 50
    cambios = sum(
        sum(a != b for a, b in zip(x, ag.mutacion_de_bits(0.1)(x, rng)))
        for _ in range(200))
    assert cambios / 20000 == pytest.approx(0.1, abs=0.01)
    assert x == [0, 1] * 50  # no cambia el original


# --- permutaciones ----------------------------------------------------

def test_hijo_orden_ejemplo_clasico():
    # Ejemplo usual del OX: el tramo de p1 se conserva y el resto
    # entra en el orden de p2 a partir del segundo corte.
    p1 = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    p2 = [9, 3, 7, 8, 2, 6, 5, 1, 4]
    assert ag.hijo_orden(p1, p2, 3, 7) == [3, 8, 2, 4, 5, 6, 7, 1, 9]


def test_hijo_orden_siempre_es_permutacion():
    rng = crear_generador(9)
    n = 7
    for _ in range(300):
        p1 = rng.sample(range(n), n)
        p2 = rng.sample(range(n), n)
        for i in range(n):
            for j in range(i + 1, n + 1):
                h = ag.hijo_orden(p1, p2, i, j)
                assert sorted(h) == list(range(n))
                assert h[i:j] == p1[i:j]


def test_hijo_orden_casos_extremos():
    p1, p2 = [0, 1, 2, 3, 4], [4, 2, 0, 3, 1]
    assert ag.hijo_orden(p1, p2, 0, 5) == p1  # todo viene de p1
    assert ag.hijo_orden(p1, p1, 1, 3) == p1  # padres iguales
    # el resto conserva el orden relativo que tiene en p2
    h = ag.hijo_orden(p1, p2, 1, 3)
    resto = [v for v in h if v not in (1, 2)]
    giro = [v for v in p2[3:] + p2[:3] if v not in (1, 2)]
    k = resto.index(giro[0])
    assert resto[k:] + resto[:k] == giro


def test_cruce_orden_sortea_dos_cortes_distintos():
    rng = crear_generador(13)
    p1, p2 = list(range(6)), list(range(5, -1, -1))
    hijos = {tuple(ag.cruce_orden(p1, p2, rng)) for _ in range(2000)}
    todos = {tuple(ag.hijo_orden(p1, p2, i, j))
             for i in range(6) for j in range(i + 1, 7)}
    assert hijos == todos


def test_mutaciones_de_permutaciones():
    rng = crear_generador(10)
    x = list(range(8))
    for crear in (ag.mutacion_por_inversion, ag.mutacion_por_intercambio,
                  ag.mutacion_por_insercion):
        assert crear(0.0)(x, rng) == x
        distintos = 0
        for _ in range(100):
            y = crear(1.0)(x, rng)
            assert sorted(y) == x
            distintos += y != x
        assert distintos == 100
        assert x == list(range(8))
    y = ag.mutacion_por_intercambio(1.0)(x, rng)
    assert sum(a != b for a, b in zip(x, y)) == 2


def test_claves_aleatorias():
    assert ag.decodificar_claves([0.7, 0.1, 0.4]) == [1, 2, 0]
    assert ag.decodificar_claves([0.5, 0.5, 0.2]) == [2, 0, 1]
    rng = crear_generador(11)
    claves = ag.claves_al_azar(20, rng)
    assert all(0 <= c < 1 for c in claves)
    assert sorted(ag.decodificar_claves(claves)) == list(range(20))
    # cualquier cruce de dos vectores de claves da una permutación
    otra = ag.claves_al_azar(20, rng)
    h = ag.cruce_uniforme(claves, otra, rng)
    assert sorted(ag.decodificar_claves(h)) == list(range(20))


# --- los algoritmos ---------------------------------------------------

def correr_mdp(c, semilla, generaciones=30, **opciones):
    """Algoritmo 12.1 en las nueve ciudades, con la aptitud que
    rechaza."""
    n = len(c)
    rng = crear_generador(semilla)
    pob = ejemplo_mdp.poblacion_al_azar(6, n, M, rng)
    aptitud = ejemplo_mdp.aptitud_que_rechaza(c, M)
    historia: list = []
    x, a = ag.genetico(pob, aptitud, ag.torneo(2), ag.cruce_un_punto,
                       ag.mutacion_de_bits(1 / n), generaciones, rng,
                       historia=historia, **opciones)
    return x, a, historia, pob


def test_genetico_es_reproducible_y_devuelve_su_mejor(nueve):
    c, _ = nueve
    aptitud = ejemplo_mdp.aptitud_que_rechaza(c, M)
    x, a, historia, _ = correr_mdp(c, 12)
    assert (x, a) == correr_mdp(c, 12)[:2]
    assert aptitud(x) == a == max(h[0] for h in historia)
    assert len(historia) == 30 and sum(x) == M


def test_genetico_con_elite_no_pierde_al_mejor(nueve):
    c, _ = nueve
    aptitud = ejemplo_mdp.aptitud_que_rechaza(c, M)
    for semilla in range(1, 30):
        _, _, historia, pob = correr_mdp(c, semilla)
        mejores = [max(map(aptitud, pob))] + [h[0] for h in historia]
        assert mejores == sorted(mejores)


def test_genetico_sin_elite_puede_perder_al_mejor(nueve):
    c, _ = nueve
    perdidas = 0
    for semilla in range(1, 30):
        _, a, historia, _ = correr_mdp(c, semilla, elite=0)
        mejores = [h[0] for h in historia]
        perdidas += mejores != sorted(mejores)
        assert a >= max(mejores)  # igual devuelve el mejor encontrado
    assert perdidas > 0


def test_genetico_cero_generaciones_y_sin_cruce(nueve):
    c, _ = nueve
    aptitud = ejemplo_mdp.aptitud_que_rechaza(c, M)
    _, a, historia, pob = correr_mdp(c, 5, generaciones=0)
    assert historia == [] and a == max(map(aptitud, pob))
    # sin cruce ni mutación, la población termina con puras copias
    rng = crear_generador(5)
    pob = ejemplo_mdp.poblacion_al_azar(6, len(c), M, rng)
    historia = []
    ag.genetico(pob, aptitud, ag.torneo(2), ag.cruce_un_punto,
                ag.mutacion_de_bits(0.0), 40, rng, pc=0.0,
                historia=historia)
    assert historia[-1][2] == 1


def test_ajustar_se_aplica_a_cada_hijo(nueve):
    c, _ = nueve
    n = len(c)
    vistos = []

    def ajustar(h):
        y = ejemplo_mdp.reparar(h, c, M)
        vistos.append(y)
        return y

    rng = crear_generador(3)
    pob = ejemplo_mdp.poblacion_al_azar(6, n, M, rng)
    x, a = ag.genetico(
        pob, lambda y: diversidad(ejemplo_mdp.elegidos(y), c),
        ag.torneo(2), ag.cruce_un_punto, ag.mutacion_de_bits(1 / n),
        20, rng, ajustar=ajustar)
    assert len(vistos) == 20 * 5
    assert all(sum(y) == M for y in vistos)
    assert sum(x) == M and a == diversidad(ejemplo_mdp.elegidos(x), c)


def test_estable_sin_copias_y_no_empeora():
    rng = crear_generador(7)
    n = 12
    c = [[abs(i - j) * ((i * 7 + j * 3) % 5 + 1) for j in range(n)]
         for i in range(n)]

    def aptitud(t):
        return -sum(c[t[k - 1]][t[k]] for k in range(n))

    pob = []
    while len(pob) < 8:
        t = rng.sample(range(n), n)
        if aptitud(t) not in map(aptitud, pob):
            pob.append(t)
    peor_inicial = min(map(aptitud, pob))
    historia: list = []
    x, a = ag.genetico_estable(
        pob, aptitud, ag.torneo(2), ag.cruce_orden,
        ag.mutacion_por_inversion(0.5), por_iteraciones(400), rng,
        historia=historia)
    assert sorted(x) == list(range(n)) and aptitud(x) == a
    assert a >= max(map(aptitud, pob))
    mejores = [h[1] for h in historia]
    medias = [h[2] for h in historia]
    assert mejores == sorted(mejores) and medias == sorted(medias)
    assert all(1 <= h[0] <= 400 for h in historia)
    assert medias[0] > sum(map(aptitud, pob)) / 8 >= peor_inicial


def test_estable_con_busqueda_local_es_memetico():
    rng = crear_generador(8)
    llamadas = []

    def ajustar(h):  # "búsqueda local": ordena los dos primeros
        llamadas.append(1)
        return sorted(h[:2]) + h[2:]

    pob = [ajustar(rng.sample(range(6), 6)) for _ in range(4)]
    llamadas.clear()
    ag.genetico_estable(pob, lambda t: -t[0], ag.torneo(2),
                        ag.cruce_orden, ag.mutacion_por_intercambio(1.0),
                        por_iteraciones(25), rng, ajustar=ajustar)
    assert len(llamadas) == 25


def test_num_distintos():
    assert ag.num_distintos([[1, 0], [1, 0], [0, 1]]) == 2


# --- la diversidad máxima (secciones 12.1 y 12.4) ---------------------

def test_cadena_y_elegidos_son_inversas():
    assert ejemplo_mdp.cadena([0, 3, 4], 6) == [1, 0, 0, 1, 1, 0]
    for bits in product((0, 1), repeat=6):
        x = list(bits)
        assert ejemplo_mdp.cadena(ejemplo_mdp.elegidos(x), 6) == x


def test_aptitudes_de_la_diversidad_maxima(nueve):
    c, _ = nueve
    rechaza = ejemplo_mdp.aptitud_que_rechaza(c, M)
    penaliza = ejemplo_mdp.aptitud_penalizada(c, M, 100)
    x = ejemplo_mdp.cadena([0, 1, 7, 8], 9)  # el óptimo
    assert rechaza(x) == penaliza(x) == 2842
    y = ejemplo_mdp.cadena([0, 1, 3, 7, 8], 9)  # con Puyo: cinco
    assert rechaza(y) == 0 and penaliza(y) == 4331 - 100
    z = ejemplo_mdp.cadena([0, 8], 9)  # faltan dos
    assert rechaza(z) == 0 and penaliza(z) == 698 - 200


def test_reparar_deja_m_ciudades_y_toca_lo_minimo(nueve):
    c, _ = nueve
    for bits in product((0, 1), repeat=9):
        x = list(bits)
        y = ejemplo_mdp.reparar(x, c, M)
        assert sum(y) == M
        if sum(x) == M:
            assert y == x
        elif sum(x) > M:  # solo quita
            assert all(b <= a for a, b in zip(x, y))
        else:  # solo añade
            assert all(b >= a for a, b in zip(x, y))


def test_reparar_usa_el_aporte(nueve):
    c, _ = nueve
    # con cinco ciudades sale la de menor aporte al conjunto
    cinco = [0, 1, 3, 7, 8]
    sale = min(cinco, key=lambda v: aporte(v, cinco, c))
    y = ejemplo_mdp.reparar(ejemplo_mdp.cadena(cinco, 9), c, M)
    assert ejemplo_mdp.elegidos(y) == [v for v in cinco if v != sale]
    # con tres entra la de mayor aporte
    tres = [0, 1, 8]
    fuera = [v for v in range(9) if v not in tres]
    entra = max(fuera, key=lambda v: aporte(v, tres, c))
    y = ejemplo_mdp.reparar(ejemplo_mdp.cadena(tres, 9), c, M)
    assert ejemplo_mdp.elegidos(y) == sorted(tres + [entra])
    assert diversidad(ejemplo_mdp.elegidos(y), c) == 2842


def test_la_penalizacion_del_texto_basta_y_la_baja_no(nueve):
    c, _ = nueve
    todas = [list(bits) for bits in product((0, 1), repeat=9)]
    for rho, factible in ((ejemplo_mdp.RHO, True),
                          (ejemplo_mdp.RHO_BAJA, False)):
        aptitud = ejemplo_mdp.aptitud_penalizada(c, M, rho)
        mejor = max(todas, key=aptitud)
        assert (sum(mejor) == M) is factible
    assert diversidad(range(9), c) == 12638
    # la menor penalización entera que basta (sección 12.4)
    minima = ejemplo_mdp.penalizacion_minima(c, M)
    assert 1959 < minima < 1960
    for rho, factible in ((1959, False), (1960, True)):
        aptitud = ejemplo_mdp.aptitud_penalizada(c, M, rho)
        assert (sum(max(todas, key=aptitud)) == M) is factible


def test_fracciones_de_hijos_factibles():
    assert ejemplo_mdp.hijos_factibles(9, 4) == (51220, 126000)
    # la mutación, contra la suma sobre los 2^n patrones de cambios
    n, m, pm = 9, 4, 1 / 9
    x = [1] * m + [0] * (n - m)
    total = 0.0
    for cambios in product((0, 1), repeat=n):
        y = [b ^ d for b, d in zip(x, cambios)]
        if sum(y) == m:
            k = sum(cambios)
            total += pm ** k * (1 - pm) ** (n - k)
    assert ejemplo_mdp.mutacion_factible(n, m, pm) == pytest.approx(total)


def test_primera_generacion_del_ejemplo(nueve):
    """La Tabla 12.3: padres, corte, bits que mutan y aptitud de los
    cinco hijos de la primera generación."""
    c, _ = nueve
    eventos: list = []
    historia: list = []
    ejemplo_mdp.correr(ejemplo_mdp.SEMILLA, "rechazar", c,
                       generaciones=1, eventos=eventos, historia=historia)
    hijos = ejemplo_mdp.hijos_de(eventos)
    aptitud = ejemplo_mdp.aptitud_que_rechaza(c, M)
    filas = ejemplo_mdp.tabla_hijos(hijos, aptitud)
    assert [(f[0], f[1], f[3], f[5], f[6]) for f in filas] == [
        ("5 y 3", 1, "--", 4, 1920),
        ("2 y 5", 4, "--", 3, 0),
        ("6 y 2", 5, "--", 4, 2736),
        ("2 y 5", 3, "2 y 6", 4, 1960),
        ("5 y 2", 3, "1", 5, 0),
    ]
    assert filas[2][2] == r"\texttt{10010|0101}"
    # la población nueva: el mejor de antes y los cinco hijos
    mejor, media, distintos = historia[0]
    assert mejor == 2736 and distintos == 6
    assert media == pytest.approx((2442 + 1920 + 2736 + 1960) / 6)


def test_poblacion_inicial_del_ejemplo(nueve):
    c, nombres = nueve
    pob = ejemplo_mdp.poblacion_al_azar(
        6, 9, M, crear_generador(ejemplo_mdp.SEMILLA))
    aptitud = ejemplo_mdp.aptitud_que_rechaza(c, M)
    filas = ejemplo_mdp.tabla_poblacion(pob, nombres, aptitud)
    assert [f[3] for f in filas] == [1872, 2415, 1920, 2104, 2199, 2442]
    assert filas[5][1:3] == [r"\texttt{100101001}",
                             "Quito, Puyo, Cuenca, Zamora"]


def test_corridas_del_ejemplo_de_la_diversidad(nueve):
    c, _ = nueve
    _, optimo = mdp_enumeracion(c, M)
    semilla = ejemplo_mdp.SEMILLA
    valor, campeon = ejemplo_mdp.correr(semilla, "rechazar", c)
    assert valor == 2736 and campeon == [1, 0, 0, 1, 0, 0, 1, 0, 1]
    assert ejemplo_mdp.correr(semilla, "reparar", c)[0] == optimo
    llegan = {manera: sum(ejemplo_mdp.correr(s, manera, c)[0] == optimo
                          for s in range(1, 41))
              for manera in ejemplo_mdp.MANERAS}
    assert llegan["reparar"] > 30 > 12 > llegan["rechazar"]
    # la penalizada devuelve un individuo factible con RHO
    for s in range(1, 21):
        valor, mejor = ejemplo_mdp.correr(s, "penalizar", c)
        assert sum(mejor) == M
        assert valor == diversidad(ejemplo_mdp.elegidos(mejor), c)


# --- el cruce de orden en las nueve ciudades (sección 12.3) -----------

def test_hijo_del_ejemplo_del_cruce_de_orden(nueve):
    c, nombres = nueve
    p1, p2 = ciclo_inicial(c), vecino_mas_cercano(c, 0)
    assert (longitud_ciclo(p1, c), longitud_ciclo(p2, c)) == (1854, 2056)
    hijo = ag.hijo_orden(p1, p2, *ejemplo_orden.CORTES)
    assert [nombres[v] for v in hijo] == [
        "Quevedo", "Guayaquil", "Machala", "Loja", "Zamora", "Cuenca",
        "Quito", "Riobamba", "Puyo"]
    assert longitud_ciclo(hijo, c) == 1934
    assert ejemplo_orden.herencia(hijo, p1, p2) == (4, 4, 1)


def test_el_otro_hijo_llega_al_optimo_con_un_movimiento(nueve):
    c, _ = nueve
    _, optimo = held_karp(c)
    p1, p2 = ciclo_inicial(c), vecino_mas_cercano(c, 0)
    otro = ag.hijo_orden(p1, p2, *ejemplo_orden.OTROS_CORTES)
    assert longitud_ciclo(otro, c) == 1856
    registro = Registro()
    _, valor = descenso(otro, 1856, vecindad_2opt(c), "mejor", registro)
    assert valor == optimo == 1721 and len(registro.pasos) == 1


def test_el_cruce_de_un_punto_no_da_un_ciclo(nueve):
    c, nombres = nueve
    p1, p2 = ciclo_inicial(c), vecino_mas_cercano(c, 0)
    roto = ag.hijo_un_punto(p1, p2, ejemplo_orden.CORTE_UN_PUNTO)
    veces = Counter(nombres[v] for v in roto)
    assert sorted(v for v in veces if veces[v] == 2) == ["Loja",
                                                         "Machala"]
    assert sorted(set(nombres) - set(veces)) == ["Puyo", "Riobamba"]


def test_pares_de_cortes():
    pares = ejemplo_orden.pares_de_cortes(9)
    assert len(pares) == 33
    assert all(2 <= j - i <= 7 for i, j in pares)


# --- el experimento (sección 12.6) ------------------------------------

@pytest.mark.parametrize("clave", ["memetico", "multiarranque"])
def test_una_corrida_del_experimento_coincide_con_el_csv(clave):
    """La corrida con la semilla 2 da la fila guardada en
    cap12/resultados/experimento.csv."""
    optimo = 21282
    fila, curva = experimento.correr((clave, 2, optimo))
    guardada = next(f for f in leer(experimento.CSV_CORRIDAS)
                    if (f["configuracion"], f["semilla"]) == (clave, "2"))
    assert [str(v) for v in fila] == list(guardada.values())
    assert len(curva) <= experimento.PUNTOS + 2
    evaluaciones = [p[2] for p in curva]
    mejores = [p[3] for p in curva]
    assert evaluaciones == sorted(evaluaciones)
    assert mejores == sorted(mejores, reverse=True)


def test_el_generacional_gasta_el_presupuesto_que_dice():
    """Con un presupuesto pequeño: las evaluaciones son mu más mu - 1
    por generación, y la curva no empeora."""
    c = experimento.distancias()
    assert experimento.presupuesto(len(c)) == 970_000
    assert experimento.presupuesto(len(c), 2000) == 2000
    fila, curva = experimento.correr_generacional(1, 20, 2, 0.2, c,
                                                  tope=2000)
    estable, _ = experimento.correr_estable(1, 20, 2, 0.2, c, tope=2000)
    generaciones = (2000 - 20) // 19
    assert fila[1] == 20 + 19 * generaciones == curva[-1][0]
    assert fila[0] == curva[-1][1] == min(p[1] for p in curva)
    assert estable[1] == 2000 and estable[2] == 1980


# --- los datos de los ejercicios (sección 12.8) -----------------------

def test_los_casos_del_ejercicio_de_traza(nueve):
    """Lo que promete el enunciado: un hijo mejora a sus padres, otro
    tiene dos ciudades y la reparación lo lleva al óptimo, y otro tiene
    seis. Las reparaciones no tienen empates."""
    c, _ = nueve
    assert ejercicios.cifras_generacion()["CasoDosCorte"] == 4
    hijos = [ejercicios.hijo_del_caso(caso) for caso in ejercicios.CASOS]
    assert [sum(h) for h in hijos] == [4, 2, 6]
    aptitud = ejemplo_mdp.aptitud_que_rechaza(c, M)
    assert aptitud(hijos[0]) == 2500
    for hijo, entran in ((hijos[1], True), (hijos[2], False)):
        pasos = ejercicios.pasos_de_reparar(hijo, c, M)
        assert len(pasos) == 2
        for ciudad, aportes in pasos:
            extremo = max if entran else min
            assert aportes[ciudad] == extremo(aportes.values())
    reparados = [ejemplo_mdp.reparar(h, c, M) for h in hijos]
    assert [diversidad(ejemplo_mdp.elegidos(r), c)
            for r in reparados] == [2500, 2842, 2557]


def test_los_datos_de_los_otros_ejercicios():
    assert ejercicios.cifras_orden()["OxTrabajos"] == 8
    assert len(ejercicios.cifras_claves()) == 2
    assert ejercicios.elegir_por_claves([0.3, 0.9, 0.1, 0.5], 2) == [1, 3]
    assert ejercicios.elegir_por_claves(ejercicios.CLAVES_X, 4) == [
        0, 2, 5, 8]
    assert ejercicios.elegir_por_claves(ejercicios.CLAVES_Y, 4) == [
        3, 4, 6, 8]
    assert ejercicios.hijo_de_claves([1, 2, 3, 4, 5],
                                     [6, 7, 8, 9, 0]) == [1, 7, 3, 9, 5]
    hijo = ejercicios.hijo_de_claves(ejercicios.CLAVES_X,
                                     ejercicios.CLAVES_Y)
    # Quevedo (1) no estaba en el conjunto de ningún padre
    assert ejercicios.elegir_por_claves(hijo, 4) == [1, 2, 3, 8]


def test_la_figura_de_los_operadores(tmp_path):
    """Figura 12.1: el hijo del cruce difiere de sus dos padres, y la
    mutación le cambia un solo bit."""
    fo = figura_operadores
    hijo = ag.hijo_un_punto(fo.P1, fo.P2, fo.CORTE)
    assert hijo == fo.P1[:fo.CORTE] + fo.P2[fo.CORTE:]
    assert hijo == [1, 0, 1, 0, 1, 1, 0, 1]
    assert hijo not in (fo.P1, fo.P2)
    mutado = fo.cambiar_bit(hijo, fo.MUTA)
    assert mutado == [1, 0, 1, 0, 1, 0, 0, 1]
    assert [k + 1 for k in range(len(hijo))
            if hijo[k] != mutado[k]] == [fo.MUTA]
    assert hijo == [1, 0, 1, 0, 1, 1, 0, 1]  # cambiar_bit no lo toca
    assert fo.dibujar(tmp_path / "operadores.pdf").exists()


def test_los_hijos_del_ejercicio_del_cruce_de_orden():
    p1, p2 = ejercicios.OX_P1, ejercicios.OX_P2
    i, j = ejercicios.OX_TRAMO
    assert ag.hijo_orden(p1, p2, i - 1, j) == [6, 3, 1, 8, 2, 4, 7, 5]
    assert ag.hijo_orden(p2, p1, i - 1, j) == [1, 2, 6, 3, 8, 5, 4, 7]
    # el hijo es una copia de p1 si el tramo deja fuera un elemento
    n = len(p1)
    for desde, hasta in ((1, n), (1, n - 1), (2, n)):
        assert ag.hijo_orden(p1, p2, desde - 1, hasta) == p1
