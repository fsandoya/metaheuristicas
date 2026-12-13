"""Pruebas del capítulo 1: enumeración, vecindad por inversión,
Algoritmo 1.3, ejemplo de cinco ciudades y tablas del capítulo."""

import random
from itertools import permutations
from math import factorial

import pytest

from cap01 import ejemplo_tsp5, explosion, figura_linea_tiempo
from cap01.busqueda import busqueda_local_estocastica
from cap01.experimento import leer_mejores_conocidos
from conftest import CODIGO, SOLO_CON_LIBRO
from mh.aleatorio import crear_generador
from mh.instancias import leer_tsplib
from mh.tsp import (
    ciclo_aleatorio,
    ciclo_canonico,
    ciclo_optimo_enumeracion,
    enumerar_ciclos,
    es_ciclo_valido,
    invertir_tramo,
    longitud_ciclo,
    movimientos_inversion,
)


def _matriz_al_azar(n: int, semilla: int) -> list[list[int]]:
    rng = random.Random(semilla)
    d = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d[i][j] = d[j][i] = rng.randint(1, 50)
    return d


def _aristas(ciclo):
    return {frozenset((ciclo[k - 1], ciclo[k]))
            for k in range(len(ciclo))}


@pytest.fixture
def tsp5(carpeta_libro):
    instancia = leer_tsplib(carpeta_libro / "tsp5_cap01.tsp")
    return instancia.distancias.tolist()


# ---------------------------------------------------------------- mh.tsp


@pytest.mark.parametrize("n", range(3, 9))
def test_enumeracion_genera_cada_ciclo_una_vez(n):
    ciclos = list(enumerar_ciclos(n))
    assert len(ciclos) == factorial(n - 1) // 2
    assert all(es_ciclo_valido(c, n) for c in ciclos)
    assert len({tuple(ciclo_canonico(c)) for c in ciclos}) == len(ciclos)


@pytest.mark.parametrize("semilla", range(5))
def test_enumeracion_coincide_con_todas_las_permutaciones(semilla):
    d = _matriz_al_azar(7, semilla)
    _, valor = ciclo_optimo_enumeracion(d)
    todas = [longitud_ciclo(p, d) for p in permutations(range(7))]
    assert valor == min(todas)


@pytest.mark.parametrize("n", range(4, 13))
def test_vecindad_por_inversion_es_la_de_2_opt(n):
    rng = random.Random(n)
    x = ciclo_aleatorio(n, rng)
    movimientos = movimientos_inversion(n)
    assert len(movimientos) == n * (n - 3) // 2
    vecinos = [invertir_tramo(x, i, j) for i, j in movimientos]
    canonicos = {tuple(ciclo_canonico(v)) for v in vecinos}
    assert len(canonicos) == len(vecinos)  # todos distintos
    assert tuple(ciclo_canonico(x)) not in canonicos
    for v in vecinos:  # cada vecino cambia exactamente dos aristas
        assert es_ciclo_valido(v, n)
        assert len(_aristas(x) - _aristas(v)) == 2


def test_invertir_tramo():
    assert invertir_tramo([0, 1, 2, 3, 4], 1, 3) == [0, 3, 2, 1, 4]


# ---------------------------------------------------------- Algoritmo 1.3


@pytest.mark.parametrize("limite", [0, 5, None])
def test_ble_cumple_su_contrato(limite):
    d = _matriz_al_azar(9, 3)
    rng = crear_generador(7)
    x0 = ciclo_aleatorio(9, rng)
    r = busqueda_local_estocastica(d, x0, 500, limite, rng)
    assert len(r.historia) == 500
    assert all(a >= b for a, b in zip(r.historia, r.historia[1:]))
    assert es_ciclo_valido(r.mejor_ciclo, 9)
    assert longitud_ciclo(r.mejor_ciclo, d) == r.mejor_valor
    assert r.historia[-1] == r.mejor_valor


def test_ble_es_reproducible():
    d = _matriz_al_azar(9, 3)
    a = busqueda_local_estocastica(d, list(range(9)), 300, 20,
                                   crear_generador(5))
    b = busqueda_local_estocastica(d, list(range(9)), 300, 20,
                                   crear_generador(5))
    assert a.historia == b.historia and a.mejor_ciclo == b.mejor_ciclo


def test_ble_sin_reinicios_nunca_empeora_x():
    d = _matriz_al_azar(9, 4)
    traza = []
    busqueda_local_estocastica(d, list(range(9)), 400, None,
                               crear_generador(1), traza)
    actuales = [fila[4] for fila in traza]
    assert all(a >= b for a, b in zip(actuales, actuales[1:]))
    assert all(fila[0] is not None for fila in traza)  # sin reinicios


def test_limite_cero_es_busqueda_aleatoria():
    d = _matriz_al_azar(9, 4)
    traza = []
    busqueda_local_estocastica(d, list(range(9)), 50, 0,
                               crear_generador(1), traza)
    assert all(fila[0] is None and fila[3] for fila in traza)


def test_ble_llega_al_optimo_de_un_caso_chico():
    d = _matriz_al_azar(8, 11)
    _, optimo = ciclo_optimo_enumeracion(d)
    r = busqueda_local_estocastica(d, list(range(8)), 5_000, 40,
                                   crear_generador(1))
    assert r.mejor_valor == optimo


# ------------------------------------------- Ejemplos 1.1 a 1.3 (texto)


def test_tsp5_optimo_y_optimos_locales(tsp5):
    datos = ejemplo_tsp5.paisaje(tsp5)
    assert len(datos) == 12
    assert datos[0]["valor"] == 77
    assert ejemplo_tsp5.letras(datos[0]["ciclo"]) == "A-C-E-B-D-A"
    locales = [d["valor"] for d in datos if d["mejores"] == 0]
    assert locales == [77, 82]
    assert longitud_ciclo([0, 1, 2, 3, 4], tsp5) == 113


def test_tsp5_longitud_calculada_a_mano(tsp5):
    # A-B-C-D-E-A: 24 + 24 + 21 + 21 + 23 = 113 (Ejemplo 1.1)
    assert 24 + 24 + 21 + 21 + 23 == longitud_ciclo([0, 1, 2, 3, 4], tsp5)


def test_traza_del_ejemplo(tsp5):
    traza = []
    r = busqueda_local_estocastica(
        tsp5, ejemplo_tsp5.CICLO_INICIAL, ejemplo_tsp5.PRESUPUESTO_TRAZA,
        None, crear_generador(ejemplo_tsp5.SEMILLA_TRAZA), traza)
    valores = [fila[2] for fila in traza]
    aceptadas = [fila[3] for fila in traza]
    assert valores == [97, 113, 113, 89, 82, 113, 113, 83]
    assert aceptadas == [True, False, False, True, True, False, False,
                         False]
    assert r.mejor_valor == 82  # óptimo local, no global (77)


# ------------------------------------------------------ tablas y figuras


def test_formatos_de_la_tabla_de_explosion():
    assert explosion.numero_latex(181_440) == r"181\,440"
    assert explosion.numero_latex(factorial(20)).startswith(r"\(2.43")
    assert explosion.tiempo_legible(43.6) == "43.6 s"
    assert explosion.tiempo_legible(0.5) == "menos de 1 s"
    # Texto de la sección 1.1: con 20 ciudades, "casi dos años".
    segundos = factorial(19) // 2 / explosion.EVALUACIONES_POR_SEGUNDO
    assert explosion.tiempo_legible(segundos) == "1.9 años"


def test_optimo_de_eil51_en_bestsolutions():
    assert leer_mejores_conocidos()["eil51"] == 426


def test_linea_de_tiempo_ordena_periodos_e_hitos():
    """Figura 1.2: los periodos cubren el eje sin huecos; cada hito
    cae antes de HOY, y los métodos de población (capítulos 12 a 15)
    van debajo del eje."""
    lt = figura_linea_tiempo
    assert lt.PERIODOS[0][1] == lt.INICIO
    assert lt.PERIODOS[-1][2] == lt.FIN
    assert all(a[2] == b[1]
               for a, b in zip(lt.PERIODOS, lt.PERIODOS[1:]))
    anios = [hito[0] for hito in lt.HITOS]
    assert len(set(anios)) == len(anios)
    for anio, _, capitulo, altura, lado in lt.HITOS:
        assert lt.INICIO < anio <= lt.HOY
        assert 7 <= capitulo <= 15
        assert -lt.ALTO_ABAJO < altura < lt.ALTO_ARRIBA
        assert (altura < 0) == (capitulo >= 12)
        assert lado in ("left", "right")


@SOLO_CON_LIBRO
def test_linea_de_tiempo_usa_los_anios_del_texto():
    """Los años y los nombres de los periodos de la Figura 1.2 son
    los de la sección 1.4."""
    ruta = CODIGO.parent / "capitulos" / "cap01" / "sec01_4_historia.tex"
    texto = " ".join(ruta.read_text(encoding="utf-8").split())
    for anio, *_ in figura_linea_tiempo.HITOS:
        assert str(anio) in texto, anio
    for nombre, *_ in figura_linea_tiempo.PERIODOS:
        assert rf"\textbf{{{nombre}}}" in texto, nombre
