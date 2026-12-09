"""Pruebas de la lectura de instancias."""

import pytest

from mh.instancias import (
    generar_puntos,
    leer_cvrplib,
    leer_flowshop_simple,
    leer_jobshop_orlib,
    leer_solucion_cvrplib,
    leer_taillard,
    leer_tsplib,
)

TSP_COORD = """NAME : cuadrado4
TYPE : TSP
DIMENSION : 4
EDGE_WEIGHT_TYPE : EUC_2D
NODE_COORD_SECTION
1 0 0
2 0 10
3 10 10
4 10 0
EOF
"""

# Misma matriz (12, 14, 42 / 9, 13 / 15) en tres formatos explícitos.
MATRICES = {
    "FULL_MATRIX": "0 12 14 42\n12 0 9 13\n14 9 0 15\n42 13 15 0",
    "UPPER_ROW": "12 14 42\n9 13\n15",
    "LOWER_DIAG_ROW": "0\n12 0\n14 9 0\n42 13 15 0",
}


def _tsp_explicito(formato: str) -> str:
    return (
        "NAME : ej4\nTYPE : TSP\nDIMENSION : 4\n"
        "EDGE_WEIGHT_TYPE : EXPLICIT\n"
        f"EDGE_WEIGHT_FORMAT : {formato}\n"
        f"EDGE_WEIGHT_SECTION\n{MATRICES[formato]}\nEOF\n"
    )


def test_tsplib_coordenadas(tmp_path):
    archivo = tmp_path / "c4.tsp"
    archivo.write_text(TSP_COORD, encoding="utf-8")
    inst = leer_tsplib(archivo)
    assert inst.nombre == "cuadrado4"
    assert inst.n == 4
    assert inst.distancias[0, 2] == 14  # nint(14.142...)
    assert inst.coordenadas[3] == (10.0, 0.0)


def test_tsplib_distancia_real(tmp_path):
    archivo = tmp_path / "c4.tsp"
    archivo.write_text(TSP_COORD, encoding="utf-8")
    inst = leer_tsplib(archivo, tipo_distancia="REAL")
    assert inst.distancias[0, 2] == pytest.approx(200 ** 0.5)


@pytest.mark.parametrize("formato", sorted(MATRICES))
def test_tsplib_formatos_explicitos(tmp_path, formato):
    archivo = tmp_path / "e4.tsp"
    archivo.write_text(_tsp_explicito(formato), encoding="utf-8")
    d = leer_tsplib(archivo).distancias
    esperado = [[0, 12, 14, 42], [12, 0, 9, 13],
                [14, 9, 0, 15], [42, 13, 15, 0]]
    assert d.tolist() == esperado
    assert d.dtype.kind == "i"


def test_cvrplib_ejemplo_del_libro(carpeta_libro):
    inst = leer_cvrplib(carpeta_libro / "vrp10_libro.vrp")
    assert inst.num_clientes == 10
    assert inst.capacidad == 100
    assert inst.coordenadas[0] == (39.0, 39.0)
    assert inst.demandas[0] == 0
    assert sum(inst.demandas) == 218
    assert inst.num_vehiculos is None


def test_cvrplib_deposito_que_no_es_el_primero(tmp_path):
    texto = (
        "NAME : P-n3-k1\nTYPE : CVRP\nDIMENSION : 3\n"
        "EDGE_WEIGHT_TYPE : EUC_2D\nCAPACITY : 10\n"
        "NODE_COORD_SECTION\n1 5 5\n2 0 0\n3 9 9\n"
        "DEMAND_SECTION\n1 4\n2 0\n3 6\n"
        "DEPOT_SECTION\n2\n-1\nEOF\n"
    )
    archivo = tmp_path / "p.vrp"
    archivo.write_text(texto, encoding="utf-8")
    inst = leer_cvrplib(archivo)
    assert inst.coordenadas == [(0.0, 0.0), (5.0, 5.0), (9.0, 9.0)]
    assert inst.demandas == [0, 4, 6]
    assert inst.num_vehiculos == 1


def test_solucion_cvrplib(tmp_path):
    archivo = tmp_path / "x.sol"
    archivo.write_text(
        "Route #1: 2 1 9 3 7\nRoute #2: 5 6 8 10\nRoute #3: 4\n"
        "Cost 204\n",
        encoding="utf-8",
    )
    rutas, costo = leer_solucion_cvrplib(archivo)
    assert rutas == [[2, 1, 9, 3, 7], [5, 6, 8, 10], [4]]
    assert costo == 204


def test_taillard_dos_bloques(tmp_path):
    bloque = (
        "number of jobs, number of machines, initial seed, "
        "upper bound and lower bound :\n"
        "  3  2  12345  20  18\n"
        "processing times :\n"
        " 1 2 3\n 4 5 6\n"
    )
    archivo = tmp_path / "tai_mini.txt"
    archivo.write_text(bloque + bloque, encoding="utf-8")
    instancias = leer_taillard(archivo)
    assert len(instancias) == 2
    inst = instancias[1]
    assert inst.nombre == "tai_mini_2"
    assert inst.tiempos == [[1, 2, 3], [4, 5, 6]]
    assert (inst.num_maquinas, inst.num_trabajos) == (2, 3)
    assert (inst.cota_superior, inst.cota_inferior) == (20, 18)


def test_flowshop_simple_del_libro(carpeta_libro):
    inst = leer_flowshop_simple(carpeta_libro / "fssp5x5_libro.txt")
    assert inst.num_maquinas == 5
    assert inst.num_trabajos == 5
    # trabajo 1 del libro (índice 0): 2, 4, 6, 8, 10 en las 5 máquinas
    assert [fila[0] for fila in inst.tiempos] == [2, 4, 6, 8, 10]


def test_jobshop_orlib(tmp_path):
    archivo = tmp_path / "js.txt"
    archivo.write_text("2 2\n0 3 1 2\n1 4 0 1\n", encoding="utf-8")
    inst = leer_jobshop_orlib(archivo)
    assert inst.operaciones == [[(0, 3), (1, 2)], [(1, 4), (0, 1)]]
    assert inst.num_maquinas == 2


def test_generar_puntos_es_reproducible():
    assert generar_puntos(5, semilla=7) == generar_puntos(5, semilla=7)
    assert generar_puntos(5, semilla=7) != generar_puntos(5, semilla=8)
    assert all(0 <= x <= 100 and 0 <= y <= 100
               for x, y in generar_puntos(50, semilla=1))
