"""Pruebas de las funciones de distancia de TSPLIB."""

import pytest

from mh.distancias import (
    att,
    ceil_2d,
    euc_2d,
    euclidiana,
    geo,
    matriz_distancias,
    nint,
)


def test_nint_redondea_al_mas_cercano():
    assert nint(2.4) == 2
    assert nint(2.5) == 3
    assert nint(0.0) == 0


def test_euclidiana_y_redondeos():
    assert euclidiana((0, 0), (3, 4)) == 5.0
    assert euc_2d((0, 0), (1, 1)) == 1  # 1.414... -> 1
    assert ceil_2d((0, 0), (1, 1)) == 2


def test_att_redondea_hacia_arriba_si_nint_queda_corto():
    # r = sqrt(100 / 10) = 3.162...; nint(r) = 3 < r, luego d = 4
    assert att((0, 0), (10, 0)) == 4


def test_att_valor_exacto():
    # r = sqrt(160 / 10) = 4 exacto, nint(r) = r
    assert att((0, 0), (12, 4)) == 4


def test_geo_un_grado_de_latitud():
    # 1 grado = PI/180 rad; 6378.388 * 0.0174533 = 111.32 -> int(112.32)
    assert geo((0.0, 0.0), (1.0, 0.0)) == 112
    assert geo((1.0, 0.0), (0.0, 0.0)) == 112


@pytest.mark.parametrize("tipo", ["EUC_2D", "CEIL_2D", "ATT", "REAL"])
def test_matriz_simetrica_con_diagonal_nula(tipo):
    puntos = [(0, 0), (3, 4), (6, 0), (2, 7)]
    d = matriz_distancias(puntos, tipo)
    assert d.shape == (4, 4)
    assert (d == d.T).all()
    assert all(d[i, i] == 0 for i in range(4))


def test_tipo_desconocido():
    with pytest.raises(ValueError):
        matriz_distancias([(0, 0), (1, 1)], "MAN_3D")
