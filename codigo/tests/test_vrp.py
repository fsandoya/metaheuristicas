"""Pruebas de la evaluación del CVRP con el ejemplo de 10 clientes."""

import pytest

from mh.instancias import leer_cvrplib
from mh.vrp import (
    carga_ruta,
    costo_ruta,
    costo_solucion,
    es_factible,
    problemas_solucion,
)

AHORROS = [[2, 1, 9, 3, 7], [5, 6, 8, 10], [4]]
BARRIDO_FASE1 = [[9, 2, 1, 5], [4, 6, 8], [10, 7, 3]]


@pytest.fixture
def vrp10(carpeta_libro):
    # El ejemplo del libro usa distancias euclidianas sin redondeo.
    return leer_cvrplib(
        carpeta_libro / "vrp10_libro.vrp", tipo_distancia="REAL"
    )


def test_costos_publicados_en_el_libro(vrp10):
    d = vrp10.distancias
    assert round(costo_solucion(AHORROS, d), 2) == 204.20
    assert round(costo_solucion(BARRIDO_FASE1, d), 2) == 226.37


def test_cargas_de_la_solucion_de_ahorros(vrp10):
    cargas = [carga_ruta(r, vrp10.demandas) for r in AHORROS]
    assert cargas == [94, 95, 29]
    assert es_factible(AHORROS, vrp10, max_vehiculos=3)


def test_costo_de_ruta_vacia_y_unitaria(vrp10):
    d = vrp10.distancias
    assert costo_ruta([], d) == 0
    assert costo_ruta([4], d) == pytest.approx(2 * d[0, 4])


def test_detecta_violaciones(vrp10):
    malas = [[2, 1, 9, 3, 7, 4], [5, 6, 8, 10, 10]]
    problemas = problemas_solucion(malas, vrp10, max_vehiculos=1)
    texto = " ".join(problemas)
    assert "carga 123 > capacidad 100" in texto
    assert "repetidos: [10]" in texto
    assert "2 rutas > 1 vehículos" in texto
    assert not es_factible([[1, 2, 3]], vrp10)  # faltan clientes
