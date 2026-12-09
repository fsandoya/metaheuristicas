"""Pruebas de la evaluación del TSP, con fuerza bruta en casos chicos."""

from itertools import permutations

from mh.instancias import leer_tsplib
from mh.tsp import ciclo_canonico, es_ciclo_valido, longitud_ciclo

# Ejercicio 3.4.5.1 de la 2.ª edición (4 ciudades).
D4 = [[0, 12, 14, 42], [12, 0, 9, 13], [14, 9, 0, 15], [42, 13, 15, 0]]


def _optimo_fuerza_bruta(d):
    n = len(d)
    return min(
        (longitud_ciclo((0, *resto), d), (0, *resto))
        for resto in permutations(range(1, n))
    )


def test_longitud_incluye_arco_de_regreso():
    # 1-2-3-4-1 en la numeración del libro: 12 + 9 + 15 + 42 = 78
    assert longitud_ciclo([0, 1, 2, 3], D4) == 78


def test_optimo_de_cuatro_ciudades():
    valor, ciclo = _optimo_fuerza_bruta(D4)
    assert valor == 54
    assert ciclo_canonico(ciclo) == [0, 1, 3, 2]  # 1-2-4-3-1


def test_validez_del_ciclo():
    assert es_ciclo_valido([2, 0, 3, 1], 4)
    assert not es_ciclo_valido([0, 1, 1, 3], 4)
    assert not es_ciclo_valido([0, 1, 2], 4)


def test_ciclo_canonico_ignora_rotacion_y_sentido():
    a = ciclo_canonico([2, 3, 0, 1])
    b = ciclo_canonico([1, 0, 3, 2])
    assert a == b == [0, 1, 2, 3]


def test_ejemplo_tabu_del_libro(carpeta_libro):
    inst = leer_tsplib(carpeta_libro / "tsp10_tabu_libro.tsp")
    d = inst.distancias
    inicial = list(range(10))  # 1-2-...-10 en el libro
    assert round(longitud_ciclo(inicial, d), 2) == 89.18
    final_libro = [c - 1 for c in [5, 6, 9, 4, 10, 2, 8, 3, 7, 1]]
    assert round(longitud_ciclo(final_libro, d), 2) == 36.79
    # 36.79 es el óptimo: lo confirma la fuerza bruta (9! ciclos)
    valor, _ = _optimo_fuerza_bruta(d)
    assert round(valor, 2) == 36.79
