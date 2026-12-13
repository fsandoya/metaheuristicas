"""Pruebas del capítulo 7: búsqueda local.

Cada evaluación incremental (Δf) se compara con la diferencia de las
funciones objetivo calculadas desde cero, en todos los movimientos de
instancias pequeñas al azar. Se comprueba que las vecindades den
soluciones factibles y distintas, que los descensos terminen en óptimos
locales y que las versiones rápidas encuentren los mismos movimientos
que las completas cuando las listas de candidatos lo permiten.
"""

import random
from itertools import permutations

import pytest

from cap04.datos import ciudades_ecuador
from cap07.ejemplo_reinas import INICIAL, cifras_ejemplo, descender
from cap07.ejemplo_tsplib import (
    INSTANCIA,
    comprobar,
    cruces,
    etapas,
    se_cruzan,
)
from cap07.figura_movimientos_vrp import MOVIMIENTOS, arcos
from mh.busqueda_local import (
    Registro,
    Vecindad,
    descenso,
    es_optimo_local,
    vnd,
)
from mh.flowshop import (
    es_permutacion,
    intercambiar,
    makespan,
    movimientos_insercion,
    movimientos_intercambio,
    reinsertar,
    vecindad_insercion,
    vecindad_intercambio,
)
from mh.instancias import (
    InstanciaCVRP,
    leer_cvrplib,
    leer_flowshop_simple,
    leer_optimos_tsplib,
    leer_tsplib,
)
from mh.mdp import (
    delta_intercambio as delta_mdp,
    diversidad,
    mdp_enumeracion,
    vecindad_intercambio as vecindad_mdp,
)
from mh.reinas import (
    DIRECCIONES,
    ataques,
    ataques_desde,
    destinos,
    se_atacan,
    soluciones,
    tablero_libre,
    tablero_por_columnas,
    vecindad_reinas,
)
from mh.rutas import INSTANCIAS
from mh.tsp import (
    ciclo_aleatorio,
    ciclo_optimo_enumeracion,
    delta_2opt,
    delta_or_opt,
    descenso_2opt_rapido,
    es_ciclo_valido,
    held_karp,
    insercion,
    inversiones,
    inversiones_candidatas,
    invertir_tramo,
    listas_candidatos,
    longitud_ciclo,
    mover_tramo,
    movimientos_inversion,
    movimientos_or_opt,
    or_opt_candidatos,
    vecindad_2opt,
    vecindad_2opt_candidatos,
    vecindad_or_opt,
    vecino_mas_cercano,
)
from mh.vrp import (
    barrido,
    costo_solucion,
    cruzar_colas,
    es_factible,
    intercambiar_clientes,
    movimientos_2opt_estrella,
    movimientos_2opt_ruta,
    movimientos_intercambio as movimientos_intercambio_vrp,
    movimientos_reubicacion,
    reubicar,
    vecindades_cvrp,
)


def distancias_euclidianas(n: int, semilla: int) -> list[list[float]]:
    """Matriz simétrica de distancias entre n puntos al azar."""
    rng = random.Random(semilla)
    puntos = [(rng.random(), rng.random()) for _ in range(n)]
    return [[((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5
             for q in puntos] for p in puntos]


def distancias_enteras(n: int, semilla: int) -> list[list[int]]:
    """Matriz simétrica de enteros al azar, sin desigualdad triangular."""
    rng = random.Random(semilla)
    c = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            c[i][j] = c[j][i] = rng.randint(1, 50)
    return c


# ---------------------------------------------------------------------
# Descenso genérico y VND
# ---------------------------------------------------------------------

def vecindad_recta() -> Vecindad:
    """Enteros 0..10 con f(x) = (x - 7)^2 y movimientos de 1 y 3 pasos."""
    def f(x: int) -> int:
        return (x - 7) ** 2
    return Vecindad(
        "recta",
        lambda x: (s for s in (-3, -1, 1, 3) if 0 <= x + s <= 10),
        lambda x, s: f(x + s) - f(x),
        lambda x, s: x + s,
    )


@pytest.mark.parametrize("regla", ["primera", "mejor"])
def test_descenso_llega_al_minimo_de_una_funcion_convexa(regla):
    registro = Registro()
    x, valor = descenso(0, 49, vecindad_recta(), regla, registro)
    assert (x, valor) == (7, 0)
    assert registro.pasos[-1][3] == 0
    assert all(paso[2] < 0 for paso in registro.pasos)


def test_reglas_distintas_siguen_caminos_distintos():
    primera, mejor = Registro(), Registro()
    descenso(0, 49, vecindad_recta(), "primera", primera)
    descenso(0, 49, vecindad_recta(), "mejor", mejor)
    assert [p[1] for p in primera.pasos] == [1] * 7
    assert [p[1] for p in mejor.pasos] == [3, 3, 1]


def test_regla_desconocida():
    with pytest.raises(ValueError):
        descenso(0, 49, vecindad_recta(), "aleatoria")


def test_vnd_termina_en_optimo_local_de_todas_las_vecindades():
    c = distancias_euclidianas(12, 3)
    ciclo = ciclo_aleatorio(12, random.Random(5))
    vecindades = [vecindad_2opt(c), vecindad_or_opt(c)]
    x, valor = vnd(ciclo, longitud_ciclo(ciclo, c), vecindades)
    assert es_ciclo_valido(x, 12)
    assert valor == pytest.approx(longitud_ciclo(x, c))
    assert all(es_optimo_local(x, v) for v in vecindades)


# ---------------------------------------------------------------------
# TSP: 2-opt y Or-opt
# ---------------------------------------------------------------------

@pytest.mark.parametrize("n", [5, 6, 9])
def test_inversiones_son_los_movimientos_del_capitulo_1(n):
    assert list(inversiones(n)) == movimientos_inversion(n)


@pytest.mark.parametrize("semilla", range(5))
def test_delta_2opt_coincide_con_la_diferencia_de_longitudes(semilla):
    c = distancias_enteras(9, semilla)
    ciclo = ciclo_aleatorio(9, random.Random(semilla))
    base = longitud_ciclo(ciclo, c)
    for i, j in inversiones(9):
        vecino = invertir_tramo(ciclo, i, j)
        assert (delta_2opt(ciclo, i, j, c)
                == longitud_ciclo(vecino, c) - base)


@pytest.mark.parametrize("n", [6, 8, 10])
def test_movimientos_or_opt_dan_ciclos_distintos_del_actual(n):
    ciclo = ciclo_aleatorio(n, random.Random(n))
    movimientos = list(movimientos_or_opt(n))
    esperado = sum((n - k) * (n - k - 1) * (2 if k > 1 else 1)
                   for k in (1, 2, 3))
    assert len(movimientos) == esperado
    for m in movimientos:
        vecino = mover_tramo(ciclo, m)
        assert es_ciclo_valido(vecino, n)
        assert vecino[0] == ciclo[0]
        assert vecino != ciclo


@pytest.mark.parametrize("semilla", range(5))
def test_delta_or_opt_coincide_con_la_diferencia_de_longitudes(semilla):
    c = distancias_enteras(10, semilla)
    ciclo = ciclo_aleatorio(10, random.Random(semilla))
    base = longitud_ciclo(ciclo, c)
    for m in movimientos_or_opt(10):
        vecino = mover_tramo(ciclo, m)
        assert (delta_or_opt(ciclo, m, c)
                == longitud_ciclo(vecino, c) - base)


def test_listas_de_candidatos_ordenadas_y_sin_la_propia_ciudad():
    c = distancias_enteras(12, 1)
    listas = listas_candidatos(c, 4)
    for i, lista in enumerate(listas):
        assert len(lista) == 4 and i not in lista
        assert [c[i][j] for j in lista] == sorted(c[i][j] for j in lista)
        assert max(c[i][j] for j in lista) <= min(
            c[i][j] for j in range(12) if j not in lista and j != i)


@pytest.mark.parametrize("semilla", range(6))
def test_candidatas_completas_contienen_todas_las_mejoras(semilla):
    """Con listas completas, el criterio de ganancia no pierde ningún
    movimiento 2-opt que mejore."""
    n = 11
    c = distancias_euclidianas(n, semilla)
    ciclo = ciclo_aleatorio(n, random.Random(semilla))
    listas = listas_candidatos(c, n - 1)
    candidatas = list(inversiones_candidatas(ciclo, c, listas))
    assert len(candidatas) == len(set(candidatas))
    assert set(candidatas) <= set(inversiones(n))
    mejoran = {m for m in inversiones(n)
               if delta_2opt(ciclo, *m, c) < -1e-12}
    assert mejoran <= set(candidatas)


def test_or_opt_con_listas_completas_es_la_vecindad_completa():
    n = 9
    c = distancias_enteras(n, 2)
    ciclo = ciclo_aleatorio(n, random.Random(2))
    listas = listas_candidatos(c, n - 1)
    assert set(or_opt_candidatos(ciclo, listas)) == set(
        movimientos_or_opt(n))


@pytest.mark.parametrize("semilla", range(6))
def test_2opt_rapido_con_listas_completas_da_optimo_local(semilla):
    n = 25
    c = distancias_euclidianas(n, semilla)
    ciclo = ciclo_aleatorio(n, random.Random(semilla))
    registro = Registro()
    x, valor = descenso_2opt_rapido(ciclo, c, listas_candidatos(c, n - 1),
                                    registro)
    assert es_ciclo_valido(x, n) and x[0] == ciclo[0]
    assert valor == pytest.approx(longitud_ciclo(x, c))
    assert es_optimo_local(x, vecindad_2opt(c))
    assert registro.evaluaciones > 0


@pytest.mark.parametrize("semilla", range(4))
def test_2opt_rapido_respeta_su_vecindad_restringida(semilla):
    n = 40
    c = distancias_euclidianas(n, semilla)
    listas = listas_candidatos(c, 5)
    ciclo = ciclo_aleatorio(n, random.Random(semilla))
    x, valor = descenso_2opt_rapido(ciclo, c, listas)
    assert valor == pytest.approx(longitud_ciclo(x, c))
    assert es_optimo_local(x, vecindad_2opt_candidatos(c, listas))


@pytest.mark.parametrize("regla", ["primera", "mejor"])
def test_descenso_2opt_nunca_empeora_y_el_optimo_es_optimo_local(regla):
    for semilla in range(4):
        c = distancias_enteras(8, semilla)
        optimo, valor_opt = ciclo_optimo_enumeracion(c)
        assert es_optimo_local(optimo, vecindad_2opt(c))
        ciclo = ciclo_aleatorio(8, random.Random(semilla))
        x, valor = descenso(ciclo, longitud_ciclo(ciclo, c),
                            vecindad_2opt(c), regla)
        assert valor == longitud_ciclo(x, c)
        assert valor_opt <= valor <= longitud_ciclo(ciclo, c)


def test_ejemplo_nueve_ciudades():
    """El VMC desde Quito llega al óptimo con las dos reglas; la
    inserción más cercana es óptimo local de 2-opt pero no de Or-opt."""
    _, _, c = ciudades_ecuador()
    _, optimo = held_karp(c)
    vmc = vecino_mas_cercano(c, 0)
    for regla, movimientos in (("primera", 3), ("mejor", 1)):
        registro = Registro()
        _, valor = descenso(vmc, longitud_ciclo(vmc, c),
                            vecindad_2opt(c), regla, registro)
        assert valor == optimo
        assert len(registro.pasos) == movimientos
    cercana = insercion(c, "cercana", 0)
    assert es_optimo_local(cercana, vecindad_2opt(c))
    assert not es_optimo_local(cercana, vecindad_or_opt(c))


# ---------------------------------------------------------------------
# Flow shop: inserción e intercambio
# ---------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 5, 7])
def test_insercion_tiene_n_menos_uno_al_cuadrado_vecinos_distintos(n):
    s = list(range(n))
    vecinos = [tuple(reinsertar(s, i, k))
               for i, k in movimientos_insercion(n)]
    assert len(vecinos) == (n - 1) ** 2
    assert len(set(vecinos)) == len(vecinos)
    assert tuple(s) not in vecinos
    assert all(es_permutacion(v, n) for v in vecinos)


@pytest.mark.parametrize("n", [3, 5, 7])
def test_intercambio_tiene_n_n_menos_uno_medios_vecinos(n):
    s = list(range(n))
    vecinos = {tuple(intercambiar(s, i, j))
               for i, j in movimientos_intercambio(n)}
    assert len(vecinos) == n * (n - 1) // 2


def test_flow_shop_cinco_por_cinco_llega_al_optimo():
    tiempos = leer_flowshop_simple(
        INSTANCIAS / "libro" / "fssp5x5_libro.txt").tiempos
    optimo = min(makespan(s, tiempos) for s in permutations(range(5)))
    inicio = list(range(5))
    for vecindad in (vecindad_insercion(tiempos),
                     vecindad_intercambio(tiempos)):
        x, valor = descenso(inicio, makespan(inicio, tiempos), vecindad)
        assert valor == makespan(x, tiempos) == optimo


def test_delta_flow_shop_coincide_con_el_makespan():
    rng = random.Random(4)
    tiempos = [[rng.randint(1, 20) for _ in range(6)] for _ in range(3)]
    s = [3, 1, 5, 0, 2, 4]
    for vecindad in (vecindad_insercion(tiempos),
                     vecindad_intercambio(tiempos)):
        for m in vecindad.movimientos(s):
            nuevo = vecindad.aplicar(s, m)
            assert vecindad.delta(s, m) == (makespan(nuevo, tiempos)
                                            - makespan(s, tiempos))


# ---------------------------------------------------------------------
# MDP: intercambio de un elemento
# ---------------------------------------------------------------------

@pytest.mark.parametrize("semilla", range(4))
def test_delta_mdp_es_menos_el_cambio_de_diversidad(semilla):
    c = distancias_enteras(10, semilla)
    s = sorted(random.Random(semilla).sample(range(10), 4))
    vecindad = vecindad_mdp(c)
    movimientos = list(vecindad.movimientos(s))
    assert len(movimientos) == 4 * 6
    for u, v in movimientos:
        nuevo = vecindad.aplicar(s, (u, v))
        assert len(nuevo) == 4 and v in nuevo and u not in nuevo
        assert delta_mdp(s, u, v, c) == -(diversidad(nuevo, c)
                                          - diversidad(s, c))


def test_mdp_nueve_ciudades_llega_al_optimo():
    _, _, c = ciudades_ecuador()
    _, optimo = mdp_enumeracion(c, 4)
    inicio = [0, 1, 2, 3]
    x, valor = descenso(inicio, -diversidad(inicio, c), vecindad_mdp(c),
                        "mejor")
    assert -valor == diversidad(x, c) == optimo


# ---------------------------------------------------------------------
# CVRP: reubicación, intercambio, 2-opt en la ruta y 2-opt*
# ---------------------------------------------------------------------

def cvrp_al_azar(n: int, semilla: int) -> InstanciaCVRP:
    """Instancia pequeña con capacidad ajustada para que haya varias
    rutas."""
    rng = random.Random(semilla)
    puntos = [(50.0, 50.0)] + [(rng.uniform(0, 100), rng.uniform(0, 100))
                               for _ in range(n)]
    import numpy as np
    d = np.array([[((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5
                   for q in puntos] for p in puntos])
    demandas = [0] + [rng.randint(5, 30) for _ in range(n)]
    return InstanciaCVRP("azar", puntos, demandas, 60, d)


def rutas_al_azar(inst: InstanciaCVRP, semilla: int) -> list[list[int]]:
    """Rutas factibles: clientes en orden aleatorio, cortados por
    capacidad."""
    clientes = list(range(1, inst.num_clientes + 1))
    random.Random(semilla).shuffle(clientes)
    rutas, actual, carga = [], [], 0
    for v in clientes:
        if carga + inst.demandas[v] > inst.capacidad:
            rutas.append(actual)
            actual, carga = [], 0
        actual.append(v)
        carga += inst.demandas[v]
    return rutas + [actual]


@pytest.mark.parametrize("semilla", range(4))
def test_deltas_cvrp_coinciden_y_las_rutas_siguen_factibles(semilla):
    inst = cvrp_al_azar(9, semilla)
    d = inst.distancias.tolist()
    rutas = rutas_al_azar(inst, semilla)
    assert es_factible(rutas, inst)
    base = costo_solucion(rutas, d)
    for vecindad in vecindades_cvrp(inst):
        for m in vecindad.movimientos(rutas):
            nuevas = vecindad.aplicar(rutas, m)
            assert es_factible(nuevas, inst)
            assert vecindad.delta(rutas, m) == pytest.approx(
                costo_solucion(nuevas, d) - base)


def test_cantidad_de_movimientos_cvrp_sin_capacidad_activa():
    inst = cvrp_al_azar(6, 0)
    inst = InstanciaCVRP("holgada", inst.coordenadas, inst.demandas,
                         10_000, inst.distancias)
    rutas = [[1, 2, 3], [4, 5], [6]]
    q, cap = inst.demandas, inst.capacidad
    assert len(list(movimientos_reubicacion(rutas, q, cap))) == (
        3 * (3 + 2) + 2 * (4 + 2) + 1 * (4 + 3))
    assert len(list(movimientos_intercambio_vrp(rutas, q, cap))) == (
        3 * 2 + 3 * 1 + 2 * 1)
    assert len(list(movimientos_2opt_ruta(rutas))) == 2 + 0 + 0
    assert len(list(movimientos_2opt_estrella(rutas, q, cap))) == (
        4 * 3 - 2 + 4 * 2 - 2 + 3 * 2 - 2)


def test_vnd_cvrp_desde_el_barrido_es_optimo_local():
    inst = leer_cvrplib(INSTANCIAS / "libro" / "vrp10_libro.vrp",
                        tipo_distancia="REAL")
    d = inst.distancias.tolist()
    inicial = barrido(inst)
    vecindades = vecindades_cvrp(inst)
    rutas, valor = vnd(inicial, costo_solucion(inicial, d), vecindades)
    assert es_factible(rutas, inst)
    assert valor == pytest.approx(costo_solucion(rutas, d))
    assert valor <= costo_solucion(inicial, d)
    assert all(es_optimo_local(rutas, v) for v in vecindades)


# ---------------------------------------------------------------------
# Ejemplo de la sección 7.7: VMC, 2-opt y VND en eil76
# ---------------------------------------------------------------------

def test_se_cruzan_distingue_un_cruce_de_un_extremo_comun():
    assert se_cruzan((0, 0), (2, 2), (0, 2), (2, 0))
    assert not se_cruzan((0, 0), (1, 1), (1, 1), (2, 0))
    assert not se_cruzan((0, 0), (1, 0), (2, 0), (3, 0))


def test_ejemplo_eil76():
    """Coincide con el experimento; el 2-opt deja el ciclo sin cruces y
    el VND llega al óptimo de TSPLIB."""
    tsplib = INSTANCIAS / "tsplib"
    inst = leer_tsplib(tsplib / f"{INSTANCIA}.tsp")
    c = inst.distancias.tolist()
    resultado = etapas(c)
    comprobar(c, resultado)
    for ciclo, valor, _ in resultado.values():
        assert es_ciclo_valido(ciclo, len(c))
        assert longitud_ciclo(ciclo, c) == valor
    assert cruces(inst.coordenadas, resultado["vmc"][0]) > 0
    assert cruces(inst.coordenadas, resultado["2opt"][0]) == 0
    optimo = leer_optimos_tsplib(tsplib / "bestSolutions.txt")[INSTANCIA]
    assert resultado["vnd"][1] == optimo


# ---------------------------------------------------------------------
# Las ocho reinas (sección 7.1)
# ---------------------------------------------------------------------

def tableros_de_prueba(n: int = 8, cuantos: int = 20) -> list[list]:
    """Tableros al azar de los dos tipos, con semilla fija."""
    rng = random.Random(7)
    return ([tablero_por_columnas(rng, n) for _ in range(cuantos)]
            + [tablero_libre(rng, n) for _ in range(cuantos)])


def test_se_atacan_por_fila_columna_y_diagonal():
    assert se_atacan((1, 1), (1, 8))
    assert se_atacan((1, 1), (8, 1))
    assert se_atacan((1, 1), (8, 8)) and se_atacan((1, 8), (8, 1))
    assert not se_atacan((1, 1), (2, 3))


def test_ataques_del_tablero_inicial_y_por_reina():
    assert ataques(INICIAL) == 7
    por_reina = [ataques_desde(INICIAL, i, q)
                 for i, q in enumerate(INICIAL)]
    assert por_reina == [1, 2, 2, 3, 2, 2, 2, 0]
    assert sum(por_reina) == 2 * ataques(INICIAL)


@pytest.mark.parametrize("n, cuantas", [(4, 2), (5, 10), (6, 4), (8, 92)])
def test_soluciones_por_vuelta_atras(n, cuantas):
    todas = list(soluciones(n))
    assert len(todas) == cuantas
    assert len({tuple(s) for s in todas}) == cuantas
    assert all(ataques(s) == 0 for s in todas)


def test_soluciones_coinciden_con_la_fuerza_bruta():
    """Con n = 5, una reina por fila y por columna: 120 permutaciones."""
    n = 5
    brutas = [p for p in permutations(range(1, n + 1))
              if ataques([(f, c + 1) for c, f in enumerate(p)]) == 0]
    assert sorted(brutas) == sorted(
        tuple(f for f, _ in s) for s in soluciones(n))


def test_las_soluciones_tienen_cuatro_reinas_de_cada_color():
    assert {sum((f + c) % 2 for f, c in s) for s in soluciones(8)} == {4}


def test_destinos_de_cada_direccion():
    assert len(destinos((4, 4), "vertical", 8)) == 7
    assert len(destinos((4, 4), "horizontal", 8)) == 7
    assert len(destinos((4, 4), "diagonal", 8)) == 13
    assert len(destinos((1, 1), "diagonal", 8)) == 7
    for direccion in DIRECCIONES:
        casillas = destinos((3, 6), direccion, 8)
        assert len(set(casillas)) == len(casillas)
        assert all(1 <= f <= 8 and 1 <= c <= 8 for f, c in casillas)
        assert (3, 6) not in casillas
        assert all(se_atacan((3, 6), q) for q in casillas)


@pytest.mark.parametrize("direccion", DIRECCIONES)
def test_delta_de_las_reinas_coincide_con_recalcular(direccion):
    vecindad = vecindad_reinas(direccion)
    for x in tableros_de_prueba():
        for m in vecindad.movimientos(x):
            y = vecindad.aplicar(x, m)
            assert len(set(y)) == 8 and len(y) == 8
            assert vecindad.delta(x, m) == ataques(y) - ataques(x)


def test_vecinos_del_tablero_inicial():
    """Vertical: 8 reinas por 7 filas; en las otras dos hay casillas de
    destino ocupadas o fuera del tablero."""
    cuenta = {d: sum(1 for _ in vecindad_reinas(d).movimientos(INICIAL))
              for d in DIRECCIONES}
    assert cuenta == {"vertical": 56, "horizontal": 52, "diagonal": 60}


@pytest.mark.parametrize("direccion", DIRECCIONES)
def test_descenso_de_las_reinas_termina_en_un_optimo_local(direccion):
    vecindad = vecindad_reinas(direccion)
    for x in tableros_de_prueba(cuantos=10):
        for regla in ("primera", "mejor"):
            y, valor = descenso(x, ataques(x), vecindad, regla)
            assert valor == ataques(y) <= ataques(x)
            # fuerza bruta: ningún vecino tiene menos ataques
            assert all(ataques(vecindad.aplicar(y, m)) >= valor
                       for m in vecindad.movimientos(y))


def test_invariantes_de_las_tres_vecindades():
    """La vertical no cambia las columnas; la horizontal, las filas; la
    diagonal, el color de la casilla de cada reina."""
    for x in tableros_de_prueba(cuantos=10):
        vertical = descender(x, "vertical")[0]
        horizontal = descender(x, "horizontal")[0]
        diagonal = descender(x, "diagonal")[0]
        assert [c for _, c in vertical] == [c for _, c in x]
        assert [f for f, _ in horizontal] == [f for f, _ in x]
        assert ([(f + c) % 2 for f, c in diagonal]
                == [(f + c) % 2 for f, c in x])


def test_traza_del_ejemplo_de_las_reinas():
    """Las cifras del Ejemplo de la sección 7.1."""
    cifras, finales = cifras_ejemplo()
    assert cifras["LocReinasVerValores"] == "7, 5, 3 y 2"
    assert cifras["LocReinasHorValores"] == "7, 6 y 4"
    assert cifras["LocReinasDiaValores"] == "7, 6, 4 y 3"
    assert cifras["LocReinasVerMovimientos"] == (
        "de c5 a c2, de g8 a g5 y de a1 a a6")
    assert [ataques(finales[d]) for d in DIRECCIONES] == [2, 4, 3]
    # con la horizontal, las parejas b4-d4 y e8-g8 nunca se separan
    filas = [f for f, _ in finales["horizontal"]]
    assert filas.count(4) == 2 and filas.count(8) == 2


def test_vecindad_reinas_rechaza_una_direccion_desconocida():
    with pytest.raises(ValueError):
        vecindad_reinas("caballo")


def test_tableros_al_azar_son_validos_y_reproducibles():
    for generar in (tablero_por_columnas, tablero_libre):
        a = generar(random.Random(3), 8)
        assert a == generar(random.Random(3), 8)
        assert len(set(a)) == 8
        assert all(1 <= f <= 8 and 1 <= c <= 8 for f, c in a)
    columnas = [c for _, c in tablero_por_columnas(random.Random(3), 8)]
    assert columnas == list(range(1, 9))


def test_los_esquemas_son_los_movimientos_de_mh_vrp():
    """Figura 7.4: cada esquema es el movimiento de ``mh.vrp`` con
    las letras de su fórmula, y quita y agrega los arcos que dice el
    texto de la sección 7.5."""
    aplicar = [(reubicar, (0, 1, 1, 1)),
               (intercambiar_clientes, (0, 1, 1, 1)),
               (cruzar_colas, (0, 2, 1, 2))]
    cambios = [
        ({("a", "v"), ("v", "b"), ("u", "w")},
         {("a", "b"), ("u", "v"), ("v", "w")}),
        ({("a", "v"), ("v", "b"), ("u", "w"), ("w", "z")},
         {("a", "w"), ("w", "b"), ("u", "v"), ("v", "z")}),
        ({("a", "b"), ("u", "w")}, {("a", "w"), ("u", "b")}),
    ]
    assert len(MOVIMIENTOS) == len(aplicar)
    for esquema, (mover, movimiento), (quita, agrega) in zip(
            MOVIMIENTOS, aplicar, cambios):
        _, posiciones, rotulos, antes, despues = esquema
        assert mover(antes, movimiento) == despues
        viejos, nuevos = arcos(antes), arcos(despues)
        assert viejos - nuevos == quita and nuevos - viejos == agrega
        clientes = {c for ruta in antes for c in ruta}
        assert set(posiciones) == clientes
        # solo llevan letra los clientes de la fórmula
        assert set(rotulos) == {c for c in clientes
                                if not c.startswith(".")}
