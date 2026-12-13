"""Pruebas del capítulo 9: ILS, voraz iterado, VNS y ALNS.

Se comprueban los criterios de aceptación (la temperatura, contra su
probabilidad exacta), que ILS, VNS y ALNS devuelvan la mejor solución
que vieron y su valor correcto, que la VNS cambie de vecindad como dice
el Algoritmo 9.3 y que los pesos de ALNS sigan la fórmula del texto.
En el TSP se comprueba que el doble puente cambie cuatro aristas y
cuántos hay; en el flow shop, que destruir y reconstruir den
permutaciones con su makespan y que reconstruir desde cero sea NEH.
También, que las sacudidas sean uniformes en N_k, que las destrucciones
y reparaciones del CVRP den soluciones factibles con su costo (y las del
Ejemplo 9.4) y que el experimento cuente bien las evaluaciones.
"""

import itertools
import math
import random
from collections import Counter

import pytest

from cap04.datos import ciudades_ecuador
from cap09 import experimento, figura_lns
from cap09.ejemplo_lns import QUITADOS
from cap09.ejemplo_vns import inicio, sacudidas
from mh.busqueda_local import descenso
from mh.flowshop import (
    destruir,
    es_permutacion,
    inserciones_al_azar,
    makespan,
    neh,
    perturbacion_voraz,
    reconstruir,
    temperatura_ruiz,
    vecindad_insercion,
)
from mh.instancias import (
    instancia_taillard,
    leer_cvrplib,
    leer_flowshop_simple,
    leer_optimos_taillard,
)
from mh.mdp import diversidad, intercambios_al_azar, vecindad_intercambio
from mh.rutas import INSTANCIAS
from mh.trayectorias import (
    aceptar_con_temperatura,
    aceptar_mejor,
    aceptar_siempre,
    actualizar_pesos,
    alns,
    ils,
    por_iteraciones,
    sin_mejora,
    vns,
)
from mh.tsp import (
    ciclo_aleatorio,
    doble_puente,
    doble_puente_aleatorio,
    es_ciclo_valido,
    longitud_ciclo,
    vecindad_2opt,
)
from mh.vrp import (
    ahorro_quitar,
    costo_insertar,
    costo_ruta,
    costo_solucion,
    es_factible,
    insercion_arrepentimiento,
    insercion_voraz,
    quitar_al_azar,
    quitar_clientes,
    quitar_peores,
    quitar_relacionados,
)

TAILLARD = INSTANCIAS / "taillard"


@pytest.fixture(scope="module")
def p5():
    """El flow shop 5 × 5 de la 2.ª edición."""
    ruta = INSTANCIAS / "libro" / "fssp5x5_libro.txt"
    return leer_flowshop_simple(ruta).tiempos


@pytest.fixture(scope="module")
def ciudades():
    """Distancias de las nueve ciudades."""
    return ciudades_ecuador()[2]


def aristas(ciclo) -> set[frozenset]:
    """Aristas de un ciclo, sin sentido."""
    return {frozenset((ciclo[k - 1], ciclo[k]))
            for k in range(len(ciclo))}


# ---------------------------------------------------------------------
# Criterios de aceptación
# ---------------------------------------------------------------------

def test_aceptar_mejor_y_siempre():
    rng = random.Random(1)
    assert aceptar_mejor(10, 9, rng)
    assert aceptar_mejor(10, 10, rng)  # empates: se acepta
    assert not aceptar_mejor(10, 10.5, rng)
    assert aceptar_siempre(10, 1000, rng)


def test_temperatura_acepta_mejoras_sin_azar():
    aceptar = aceptar_con_temperatura(1e-6)
    rng = random.Random(1)
    assert all(aceptar(10, 10 - k, rng) for k in range(5))
    assert not any(aceptar(10, 11, rng) for _ in range(100))


def test_temperatura_frecuencia_de_aceptacion():
    temperatura, delta, veces = 2.0, 1.5, 20_000
    aceptar = aceptar_con_temperatura(temperatura)
    rng = random.Random(7)
    aceptadas = sum(aceptar(10, 10 + delta, rng) for _ in range(veces))
    p = math.exp(-delta / temperatura)
    error = math.sqrt(p * (1 - p) / veces)
    assert abs(aceptadas / veces - p) < 4 * error


# ---------------------------------------------------------------------
# Búsqueda local iterada en el TSP
# ---------------------------------------------------------------------

def test_doble_puente_ejemplo():
    t = list(range(8))
    y = doble_puente(t, (0, 2, 4, 6))
    assert y == [0, 1, 6, 7, 4, 5, 2, 3]  # A D C B
    assert aristas(t) - aristas(y) == {
        frozenset(a) for a in [(1, 2), (3, 4), (5, 6), (7, 0)]
    }


def test_doble_puente_cambia_cuatro_aristas():
    """Con tramos de al menos dos ciudades, siempre cuatro aristas."""
    n = 12
    t = list(range(n))
    for cortes in itertools.combinations(range(n), 4):
        tramos = [b - a for a, b in zip(cortes, cortes[1:])]
        tramos.append(n - cortes[3] + cortes[0])
        y = doble_puente(t, cortes)
        assert es_ciclo_valido(y, n)
        if min(tramos) >= 2:
            assert len(aristas(t) - aristas(y)) == 4


def test_doble_puente_nueve_ciudades():
    """C(9, 4) = 126 dobles puentes; si dos tramos seguidos tienen una
    sola ciudad, cambian menos de cuatro aristas."""
    t = list(range(9))
    cambios = Counter(
        len(aristas(t) - aristas(doble_puente(t, c)))
        for c in itertools.combinations(range(9), 4)
    )
    assert cambios == {4: 81, 3: 36, 2: 9}


def test_forma_acbd_cambia_solo_tres_aristas():
    """A C B D conserva la arista de D a A: es un movimiento 3-opt."""
    t = list(range(8))
    y = t[:2] + t[4:6] + t[2:4] + t[6:]
    assert len(aristas(t) - aristas(y)) == 3


def test_doble_puente_aleatorio_uniforme():
    rng = random.Random(3)
    t = list(range(6))  # C(6, 4) = 15 dobles puentes
    vistos = Counter(tuple(doble_puente_aleatorio(t, rng))
                     for _ in range(15_000))
    esperados = {tuple(doble_puente(t, c))
                 for c in itertools.combinations(range(6), 4)}
    assert set(vistos) == esperados
    assert all(abs(v - 1000) < 150 for v in vistos.values())


def ils_tsp(d, iteraciones, semilla, aceptar=aceptar_mejor,
            historia=None):
    """ILS con 2-opt y doble puente desde un ciclo al azar."""
    rng = random.Random(semilla)
    vecindad = vecindad_2opt(d)
    return ils(ciclo_aleatorio(len(d), rng),
               lambda x: longitud_ciclo(x, d),
               lambda x, f: descenso(x, f, vecindad),
               doble_puente_aleatorio, aceptar,
               por_iteraciones(iteraciones), rng, historia)


@pytest.mark.parametrize("semilla", range(5))
def test_ils_devuelve_la_mejor_solucion(ciudades, semilla):
    historia = []
    x, f = ils_tsp(ciudades, 30, semilla, historia=historia)
    assert es_ciclo_valido(x, 9)
    assert f == longitud_ciclo(x, ciudades)
    assert len(historia) == 30
    assert f <= min(nuevo for nuevo, _ in historia)
    # con aceptar_mejor, f de la solución actual nunca sube
    actuales = [actual for _, actual in historia]
    assert all(b <= a for a, b in zip(actuales, actuales[1:]))


def test_ils_llega_al_optimo_de_las_nueve_ciudades(ciudades):
    assert all(ils_tsp(ciudades, 30, s)[1] == 1721 for s in range(5))


def test_ils_aceptar_siempre_sigue_al_nuevo(ciudades):
    historia = []
    ils_tsp(ciudades, 20, 1, aceptar_siempre, historia)
    assert all(nuevo == actual for nuevo, actual in historia)


def test_ils_reproducible(ciudades):
    assert ils_tsp(ciudades, 10, 4) == ils_tsp(ciudades, 10, 4)


# ---------------------------------------------------------------------
# Voraz iterado en el flow shop
# ---------------------------------------------------------------------

def test_destruir(p5):
    rng = random.Random(2)
    for d in range(6):
        parcial, quitados = destruir([2, 1, 3, 4, 0], d, rng)
        assert len(quitados) == d
        assert es_permutacion(parcial + quitados, 5)


def test_reconstruir_desde_cero_es_neh(p5):
    total = [sum(fila[j] for fila in p5) for j in range(5)]
    orden = sorted(range(5), key=lambda j: (-total[j], j))
    secuencia, valor = reconstruir([], orden, p5)
    assert secuencia == neh(p5)
    assert valor == makespan(secuencia, p5)


def test_reconstruccion_de_los_cinco_trabajos(p5):
    """Las 20 destrucciones ordenadas de d = 2 desde 3-2-4-5-1."""
    inicial = [2, 1, 3, 4, 0]
    assert makespan(inicial, p5) == 51
    optimo = min(makespan(list(s), p5)
                 for s in itertools.permutations(range(5)))
    assert optimo == 45
    resultados = Counter()
    for quitados in itertools.permutations(inicial, 2):
        parcial = [j for j in inicial if j not in quitados]
        s, valor = reconstruir(parcial, quitados, p5)
        assert es_permutacion(s, 5) and valor == makespan(s, p5)
        resultados[valor] += 1
    assert resultados == {45: 10, 47: 4, 50: 3, 51: 3}


def test_perturbacion_voraz(p5):
    perturbar = perturbacion_voraz(p5, 2)
    rng = random.Random(5)
    for _ in range(50):
        assert es_permutacion(perturbar([2, 1, 3, 4, 0], rng), 5)


def test_temperatura_ruiz(p5):
    total = sum(map(sum, p5))
    assert temperatura_ruiz(p5) == pytest.approx(0.4 * total / 250)


def test_voraz_iterado_en_taillard():
    """Voraz iterado (ILS con destruir y reconstruir) en ta001."""
    p = instancia_taillard("ta001", TAILLARD / "taillard1993.txt").tiempos
    optimo = leer_optimos_taillard(TAILLARD / "optimos.txt")["ta001"]
    vecindad = vecindad_insercion(p)
    rng = random.Random(1)
    x, f = ils(neh(p), lambda s: makespan(s, p),
               lambda s, v: descenso(s, v, vecindad),
               perturbacion_voraz(p, 4),
               aceptar_con_temperatura(temperatura_ruiz(p)),
               por_iteraciones(15), rng)
    assert es_permutacion(x, 20) and f == makespan(x, p)
    assert optimo <= f <= makespan(neh(p), p)


# ---------------------------------------------------------------------
# VNS en un problema de juguete: minimizar (x - 37)^2 en los enteros
# ---------------------------------------------------------------------

def cuadrado(x: int) -> int:
    return (x - 37) ** 2


def sacudir_entero(x: int, k: int, rng: random.Random) -> int:
    """Punto al azar a distancia exactamente k."""
    return x + rng.choice((-k, k))


def test_vns_reducida_llega_al_optimo():
    rng = random.Random(1)
    x, f = vns(0, cuadrado, sin_mejora, sacudir_entero, 8,
               por_iteraciones(200), rng)
    assert (x, f) == (37, 0)


def test_vns_cambio_de_vecindad():
    """Tras una mejora k vuelve a 1; si no, avanza en ciclo hasta
    k_max (líneas 5 a 8 del Algoritmo 9.3)."""
    historia = []
    vns(0, cuadrado, sin_mejora, sacudir_entero, 3,
        por_iteraciones(300), random.Random(2), historia)
    for (k, nuevo, actual), (k2, _, _) in zip(historia, historia[1:]):
        if nuevo < actual:
            assert k2 == 1
        else:
            assert k2 == (k % 3) + 1


def test_vns_con_descenso_entero():
    def mejorar(x: int, f: int) -> tuple[int, int]:
        while min(cuadrado(x - 1), cuadrado(x + 1)) < f:
            x = x - 1 if cuadrado(x - 1) < cuadrado(x + 1) else x + 1
            f = cuadrado(x)
        return x, f

    x, f = vns(1000, cuadrado, mejorar, sacudir_entero, 2,
               por_iteraciones(5), random.Random(3))
    assert (x, f) == (37, 0)


# ---------------------------------------------------------------------
# ALNS: pesos y resultado en un problema de juguete
# ---------------------------------------------------------------------

def test_actualizar_pesos():
    pesos = [[1.0, 2.0], [1.0]]
    ganados = [[33.0, 0.0], [9.0]]
    usos = [[3, 0], [2]]
    actualizar_pesos(pesos, ganados, usos, 0.1)
    assert pesos[0] == pytest.approx([0.9 + 0.1 * 11, 2.0])
    assert pesos[1] == pytest.approx([0.9 + 0.1 * 4.5])
    assert ganados == [[0.0, 0.0], [0.0]] and usos == [[0, 0], [0]]


def subconjunto_objetivo():
    """Elegir 5 de 0..19 con suma mínima: el óptimo es 0+1+2+3+4."""
    def evaluar(x):
        return sum(x)

    def quitar_al_azar(x, rng):
        return sorted(rng.sample(x, len(x) - 2))

    def quitar_mayores(x, rng):
        return sorted(x)[:-2]

    def reparar_al_azar(x, rng):
        libres = [v for v in range(20) if v not in x]
        return sorted(x + rng.sample(libres, 5 - len(x)))

    def reparar_voraz(x, rng):
        libres = [v for v in range(20) if v not in x]
        return sorted(x + libres[:5 - len(x)])

    return (evaluar, [quitar_al_azar, quitar_mayores],
            [reparar_al_azar, reparar_voraz])


def test_alns_devuelve_la_mejor_y_premia_lo_util():
    evaluar, destruir_ops, reparar_ops = subconjunto_objetivo()
    historia = []
    x, f, pesos = alns([15, 16, 17, 18, 19], evaluar, destruir_ops,
                       reparar_ops, aceptar_mejor, por_iteraciones(300),
                       random.Random(4), segmento=50, historia=historia)
    assert (x, f) == ([0, 1, 2, 3, 4], 10)
    assert len(historia) == 300
    assert f <= min(nuevo for _, _, nuevo, _ in historia)
    assert pesos[1][1] > pesos[1][0]  # la reparación voraz gana


def test_lns_un_par_de_operadores():
    evaluar, destruir_ops, reparar_ops = subconjunto_objetivo()
    x, f, pesos = alns([15, 16, 17, 18, 19], evaluar, destruir_ops[:1],
                       reparar_ops[1:], aceptar_mejor,
                       por_iteraciones(100), random.Random(5))
    assert f == 10 and len(pesos[0]) == len(pesos[1]) == 1


# ---------------------------------------------------------------------
# Sacudidas de la VNS (mh.mdp y mh.flowshop)
# ---------------------------------------------------------------------

def test_intercambios_al_azar_uniforme_en_n2():
    """La sacudida de N_2 da conjuntos de 4 que comparten 2 con M, y
    los C(4, 2) C(5, 2) = 60 posibles salen con la misma frecuencia."""
    rng = random.Random(6)
    m_actual = [0, 3, 5, 8]
    cuenta = Counter(tuple(intercambios_al_azar(m_actual, 2, 9, rng))
                     for _ in range(60_000))
    assert len(cuenta) == math.comb(4, 2) * math.comb(5, 2)
    for conjunto, veces in cuenta.items():
        assert len(set(conjunto)) == 4
        assert len(set(conjunto) & set(m_actual)) == 2
        assert 850 < veces < 1150  # esperado 1000, desviación ~31


def test_sacudidas_del_ejemplo_vns():
    """|N_k(M)| = C(m, k) C(n - m, k) en las nueve ciudades."""
    x = [0, 1, 2, 3]
    for k in range(1, 5):
        assert len(list(sacudidas(x, k, 9))) == (
            math.comb(4, k) * math.comb(5, k))


def test_inserciones_al_azar():
    rng = random.Random(7)
    s = list(range(10))
    assert inserciones_al_azar(s, 0, rng) == s
    for _ in range(200):
        nueva = inserciones_al_azar(s, 1, rng)
        assert sorted(nueva) == s
        # es un vecino de la inserción: sacar un elemento y ponerlo en
        # otra posición
        assert any(nueva[:j] + nueva[j + 1:] == [v for v in s
                                                  if v != nueva[j]]
                   for j in range(10))
    assert sorted(inserciones_al_azar(s, 5, rng)) == s


def test_vns_en_las_nueve_ciudades(ciudades):
    """Desde el óptimo local de 2736, la VNS básica llega a 2842."""
    x0 = inicio(ciudades)
    assert diversidad(x0, ciudades) == 2736
    vecindad = vecindad_intercambio(ciudades)
    x, f = vns(x0, lambda s: -diversidad(s, ciudades),
               lambda s, v: descenso(s, v, vecindad),
               lambda s, k, rng: intercambios_al_azar(s, k, 9, rng),
               2, por_iteraciones(30), random.Random(8))
    assert -f == diversidad(x, ciudades) == 2842


# ---------------------------------------------------------------------
# Destrucción y reparación en el CVRP (mh.vrp)
# ---------------------------------------------------------------------

@pytest.fixture(scope="module")
def vrp10():
    return leer_cvrplib(INSTANCIAS / "libro" / "vrp10_libro.vrp",
                        tipo_distancia="REAL")


RUTAS_VND = [[2, 1, 9], [8, 6, 5, 4], [3, 7, 10]]


def test_ahorro_y_costo_de_insertar(vrp10):
    d = vrp10.distancias.tolist()
    for a, ruta in enumerate(RUTAS_VND):
        for k, v in enumerate(ruta):
            resto = ruta[:k] + ruta[k + 1:]
            assert ahorro_quitar(ruta, k, d) == pytest.approx(
                costo_ruta(ruta, d) - costo_ruta(resto, d))
            assert costo_insertar(resto, k, v, d) == pytest.approx(
                costo_ruta(ruta, d) - costo_ruta(resto, d))


@pytest.mark.parametrize("semilla", range(5))
def test_destrucciones_quitan_d_clientes(vrp10, semilla):
    d = vrp10.distancias.tolist()
    rng = random.Random(semilla)
    for quitar in (lambda r: quitar_al_azar(r, 3, rng),
                   lambda r: quitar_peores(r, 3, d, rng),
                   lambda r: quitar_relacionados(r, 3, d, rng)):
        parcial, quitados = quitar(RUTAS_VND)
        quedan = [v for r in parcial for v in r]
        assert len(quitados) == len(set(quitados)) == 3
        assert sorted(quedan + quitados) == list(range(1, 11))
        assert all(parcial)  # sin rutas vacías


def test_peores_con_p_grande_quita_el_mayor_ahorro(vrp10):
    """Con p muy grande, u^p es casi 0: siempre sale el primero."""
    d = vrp10.distancias.tolist()
    _, quitados = quitar_peores(RUTAS_VND, 1, d, random.Random(1), 1e9)
    mayor = max((ahorro_quitar(r, k, d), r[k]) for r in RUTAS_VND
                for k in range(len(r)))
    assert quitados == [mayor[1]]


@pytest.mark.parametrize("semilla", range(5))
def test_reparaciones_dan_soluciones_factibles(vrp10, semilla):
    d = vrp10.distancias.tolist()
    rng = random.Random(semilla)
    for _ in range(20):
        parcial, libres = quitar_al_azar(RUTAS_VND, 4, rng)
        for reparar in (insercion_voraz, insercion_arrepentimiento):
            traza = []
            rutas = reparar(parcial, libres, vrp10, traza)
            assert es_factible(rutas, vrp10)
            assert sorted(v for r in rutas for v in r) == list(
                range(1, 11))
            # los aumentos de la traza suman la diferencia de costos
            assert sum(c for *_, c in traza) == pytest.approx(
                costo_solucion(rutas, d) - costo_solucion(parcial, d))


def test_reparaciones_del_ejemplo_lns(vrp10):
    """Ejemplo 9.4: sin 3, 7 y 10, la voraz da 225.8 y la reparación
    con arrepentimiento, 209.1, con el 7 antes que el 10."""
    d = vrp10.distancias.tolist()
    parcial, libres = quitar_clientes(RUTAS_VND, (3, 7, 10))
    traza_v, traza_a = [], []
    voraz = insercion_voraz(parcial, libres, vrp10, traza_v)
    arrep = insercion_arrepentimiento(parcial, libres, vrp10, traza_a)
    assert round(costo_solucion(voraz, d), 1) == 225.8
    assert round(costo_solucion(arrep, d), 1) == 209.1
    assert [v for v, *_ in traza_v] == [3, 10, 7]
    assert [v for v, *_ in traza_a] == [3, 7, 10]


def test_voraz_coincide_con_la_fuerza_bruta_de_un_cliente(vrp10):
    """Con un solo cliente libre, la voraz lo pone en la posición de
    menor costo entre todas las factibles."""
    d = vrp10.distancias.tolist()
    for v in range(1, 11):
        parcial, libres = quitar_clientes(RUTAS_VND, (v,))
        mejor = math.inf
        for a in range(len(parcial) + 1):
            if a == len(parcial):
                candidatas = [parcial + [[v]]]
            else:
                candidatas = [parcial[:a] + [parcial[a][:k] + [v]
                                             + parcial[a][k:]]
                              + parcial[a + 1:]
                              for k in range(len(parcial[a]) + 1)]
            for rutas in candidatas:
                if es_factible(rutas, vrp10):
                    mejor = min(mejor, costo_solucion(rutas, d))
        rutas = insercion_voraz(parcial, libres, vrp10)
        assert costo_solucion(rutas, d) == pytest.approx(mejor)


# ---------------------------------------------------------------------
# Cuentas del experimento de la sección 9.5
# ---------------------------------------------------------------------

def test_corrida_cuenta_las_evaluaciones(monkeypatch):
    p = instancia_taillard("ta011", TAILLARD / "taillard1993.txt").tiempos
    c = experimento.Corrida(p)
    s = c.inicio()
    assert c.registro.evaluaciones == 20 * 21 // 2 - 1
    assert c.evaluar(s) == makespan(s, p)
    assert c.registro.evaluaciones == 20 * 21 // 2
    monkeypatch.setattr(experimento, "PRESUPUESTO", 3000)
    for metodo, correr in experimento.CORRER.items():
        c = experimento.Corrida(p)
        valor = correr(c, random.Random(1))
        assert c.registro.evaluaciones >= 3000, metodo
        assert valor == c.mejoras[-1][1], metodo
        assert all(a[0] < b[0] and a[1] > b[1]
                   for a, b in zip(c.mejoras, c.mejoras[1:])), metodo


def test_soluciones_de_la_figura_de_destruir_y_reparar(vrp10):
    """Figura 9.2: los cuatro mapas son las soluciones del
    Ejemplo 9.4, con los costos que da el texto."""
    d = vrp10.distancias.tolist()
    rotulos, soluciones = zip(*figura_lns.soluciones_del_ejemplo())
    local, parcial, voraz, arrep = soluciones
    assert sorted(map(list, local)) == sorted(RUTAS_VND)
    assert sorted(v for r in parcial for v in r) == [
        v for v in range(1, 11) if v not in QUITADOS]
    assert es_factible(voraz, vrp10) and es_factible(arrep, vrp10)
    assert [round(costo_solucion(x, d), 1) for x in soluciones] == [
        216.4, 155.6, 225.8, 209.1]
    assert rotulos[1] == "(b) Sin 3, 7 y 10"
