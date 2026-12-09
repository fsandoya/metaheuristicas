"""Pruebas de la mochila 0-1 y del problema de la diversidad máxima."""

from itertools import combinations, product

from mh.mdp import diversidad
from mh.mochila import (
    InstanciaMochila,
    es_factible,
    peso_total,
    valor_total,
)

# Matriz del ejercicio del MDP de la 2.ª edición (ubicación de botaderos).
D8 = [
    [0, 5, 1, 6, 3, 12, 4, 2],
    [5, 0, 2, 8, 6, 9, 8, 5],
    [1, 2, 0, 10, 4, 8, 3, 8],
    [6, 8, 10, 0, 11, 3, 7, 7],
    [3, 6, 4, 11, 0, 6, 6, 3],
    [12, 9, 8, 3, 6, 0, 9, 2],
    [4, 8, 3, 7, 6, 9, 0, 1],
    [2, 5, 8, 7, 3, 2, 1, 0],
]


def _desde_libro(elementos):
    return [e - 1 for e in elementos]


def test_matriz_del_ejercicio_es_simetrica():
    assert all(D8[i][j] == D8[j][i] for i in range(8) for j in range(8))


def test_diversidad_cuenta_cada_par_una_vez():
    assert diversidad(_desde_libro([2, 5, 7]), D8) == 20
    assert diversidad(_desde_libro([1, 5, 8]), D8) == 8


def test_optimos_por_fuerza_bruta():
    for m, valor, mejor in [(3, 26, [2, 6, 7]), (4, 47, [1, 2, 6, 7])]:
        optimo = max(
            (diversidad(h, D8), h) for h in combinations(range(8), m)
        )
        assert optimo == (valor, tuple(_desde_libro(mejor)))


def test_mochila_contra_enumeracion():
    inst = InstanciaMochila([10, 7, 12, 4], [5, 4, 6, 3], capacidad=10)
    factibles = [
        x for x in product((0, 1), repeat=4) if es_factible(x, inst)
    ]
    mejor = max(factibles, key=lambda x: valor_total(x, inst))
    assert valor_total(mejor, inst) == 19  # objetos 2 y 3: 7 + 12
    assert peso_total(mejor, inst) == 10
    assert not es_factible([1, 1, 1, 0], inst)
    assert not es_factible([1, 0, 2, 0], inst)
