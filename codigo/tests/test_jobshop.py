"""Pruebas de la decodificación del job shop."""

from itertools import permutations

import pytest

from mh.instancias import InstanciaJobShop
from mh.jobshop import es_secuencia_valida, programa_semiactivo

# Trabajo 0: máquina 0 (3), luego máquina 1 (2).
# Trabajo 1: máquina 1 (4), luego máquina 0 (1).
INST = InstanciaJobShop("mini", [[(0, 3), (1, 2)], [(1, 4), (0, 1)]])


def test_programa_calculado_a_mano():
    # Orden 0, 1, 0, 1: J0 en M0 [0,3); J1 en M1 [0,4);
    # J0 en M1 espera a M1: [4,6); J1 en M0 espera a su op. previa: [4,5)
    cmax, inicios = programa_semiactivo([0, 1, 0, 1], INST)
    assert cmax == 6
    assert inicios == {(0, 0): 0, (1, 0): 0, (0, 1): 4, (1, 1): 4}


def test_optimo_por_enumeracion():
    secuencias = set(permutations([0, 0, 1, 1]))
    mejor = min(programa_semiactivo(s, INST)[0] for s in secuencias)
    # Cota inferior: la máquina 1 trabaja 2 + 4 = 6 unidades.
    assert mejor == 6


def test_secuencia_invalida():
    assert not es_secuencia_valida([0, 0, 0, 1], INST)
    with pytest.raises(ValueError):
        programa_semiactivo([0, 1, 1], INST)
