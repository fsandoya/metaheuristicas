"""Pruebas del flow shop con el ejemplo 5 x 5 del capítulo de GRASP.

Los trabajos se numeran 1..5 en el libro y 0..4 en Python.
"""

from itertools import permutations

import pytest

from mh.flowshop import (
    es_permutacion,
    makespan,
    tiempo_flujo_total,
    tiempos_terminacion,
)
from mh.instancias import leer_flowshop_simple


@pytest.fixture
def p(carpeta_libro):
    archivo = carpeta_libro / "fssp5x5_libro.txt"
    return leer_flowshop_simple(archivo).tiempos


def _ultima_columna(secuencia_libro, p):
    """Tiempos de terminación del último trabajo en cada máquina."""
    secuencia = [j - 1 for j in secuencia_libro]
    c = tiempos_terminacion(secuencia, p)
    return [fila[-1] for fila in c]


def test_correcciones_a_la_traza_de_la_segunda_edicion(p):
    # La 2.ª edición publica [6, 10, 13, 21, 25] y [9, 13, 19, 27, 37].
    assert _ultima_columna((2, 4), p) == [6, 10, 13, 22, 26]
    assert _ultima_columna((2, 3, 1), p) == [9, 14, 20, 28, 38]


def test_makespan_de_la_secuencia_grasp(p):
    assert makespan([1, 2, 3, 4, 0], p) == 51  # (2,3,4,5,1)


def test_optimo_por_fuerza_bruta(p):
    valores = {s: makespan(s, p) for s in permutations(range(5))}
    optimo = min(valores.values())
    optimas = [s for s, v in valores.items() if v == optimo]
    assert optimo == 45
    assert len(optimas) == 3
    assert (1, 0, 2, 3, 4) in optimas  # (2,1,3,4,5) en el libro


def test_un_solo_trabajo_y_secuencia_vacia(p):
    assert makespan([0], p) == sum(fila[0] for fila in p)
    assert makespan([], p) == 0
    assert tiempo_flujo_total([], p) == 0


def test_flujo_total_suma_las_terminaciones(p):
    c = tiempos_terminacion([0, 1], p)
    assert tiempo_flujo_total([0, 1], p) == c[-1][0] + c[-1][1]


def test_es_permutacion():
    assert es_permutacion([4, 2, 0, 1, 3], 5)
    assert not es_permutacion([4, 2, 0, 1], 5)
    assert not es_permutacion([4, 2, 0, 1, 1], 5)
