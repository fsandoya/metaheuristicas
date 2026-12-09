"""Integridad de las instancias de la literatura en codigo/instancias.

Las copias se tomaron de réplicas (ver los FUENTE.md). Estas pruebas
comprueban que cada archivo es coherente con los valores publicados.
"""

import itertools
import re
from pathlib import Path

import pytest

from conftest import CODIGO
from cap04.ejemplo_torneo import calendarios
from mh.flowshop import cota_inferior_taillard, makespan
from mh.instancias import (
    generar_taillard,
    instancia_taillard,
    leer_cvrplib,
    leer_flowshop_simple,
    leer_optimos_tsplib,
    leer_solucion_cvrplib,
    leer_taillard,
    leer_tour_tsplib,
    leer_tsplib,
    leer_ttp_robinx,
)
from mh.torneo import distancia_y_violaciones, tabla_de
from mh.tsp import es_ciclo_valido, longitud_ciclo
from mh.vrp import costo_solucion, es_factible

INSTANCIAS = CODIGO / "instancias"
TSPLIB = INSTANCIAS / "tsplib"
TAILLARD = INSTANCIAS / "taillard" / "taillard1993.txt"
ROBINX = INSTANCIAS / "robinx"


def optimos_tsplib() -> dict[str, int]:
    """Valores de bestSolutions.txt de TSPLIB."""
    texto = (TSPLIB / "bestSolutions.txt").read_text(encoding="utf-8")
    pares = re.findall(r"^\s*(\w+)\s*:\s*(\d+)", texto, re.M)
    return {nombre: int(valor) for nombre, valor in pares}


@pytest.mark.parametrize(
    "tour", sorted(TSPLIB.glob("*.opt.tour")), ids=lambda p: p.name
)
def test_tour_optimo_tsplib(tour: Path):
    nombre = tour.name.removesuffix(".opt.tour")
    instancia = leer_tsplib(TSPLIB / f"{nombre}.tsp")
    ciclo = leer_tour_tsplib(tour)
    assert es_ciclo_valido(ciclo, instancia.n)
    longitud = longitud_ciclo(ciclo, instancia.distancias)
    assert longitud == optimos_tsplib()[nombre]


def test_todas_las_tsp_tienen_optimo_publicado():
    optimos = optimos_tsplib()
    for archivo in TSPLIB.glob("*.tsp"):
        assert archivo.stem in optimos, archivo.name


SOLUCIONES_CVRP = sorted((INSTANCIAS / "cvrplib").glob("*/*.sol"))


@pytest.mark.parametrize("sol", SOLUCIONES_CVRP, ids=lambda p: p.stem)
def test_solucion_publicada_cvrplib(sol: Path):
    instancia = leer_cvrplib(sol.with_suffix(".vrp"))
    rutas, declarado = leer_solucion_cvrplib(sol)
    assert instancia.nombre == sol.stem
    assert es_factible(rutas, instancia)
    assert costo_solucion(rutas, instancia.distancias) == declarado


def test_generador_taillard_reproduce_ta001():
    referencia = leer_taillard(
        INSTANCIAS / "taillard" / "referencia_ta001.txt"
    )[0]
    generada = instancia_taillard("ta001", TAILLARD)
    assert generada.tiempos == referencia.tiempos
    assert generada.cota_superior == referencia.cota_superior == 1278
    assert generada.cota_inferior == referencia.cota_inferior == 1232


def test_cota_inferior_coincide_con_la_publicada_en_las_120():
    lineas = [
        x.split()
        for x in TAILLARD.read_text(encoding="utf-8").splitlines()
        if x.startswith("ta")
    ]
    assert len(lineas) == 120
    for nombre, n, m, semilla, _, inferior in lineas:
        tiempos = generar_taillard(int(semilla), int(n), int(m))
        assert cota_inferior_taillard(tiempos) == int(inferior), nombre


def test_cota_inferior_no_supera_el_optimo():
    tiempos = leer_flowshop_simple(
        INSTANCIAS / "libro" / "fssp5x5_libro.txt"
    ).tiempos
    optimo = min(
        makespan(s, tiempos)
        for s in itertools.permutations(range(len(tiempos[0])))
    )
    assert optimo == 45
    assert cota_inferior_taillard(tiempos) <= optimo


EQUIPOS_NL = ["ATL", "NYM", "PHI", "MON", "FLA", "PIT", "CIN", "CHI"]


@pytest.mark.parametrize("n", [4, 6, 8])
def test_instancias_nl_de_robinx(n):
    """Matriz completa, simétrica y con ceros en la diagonal; cada
    instancia contiene a las menores."""
    instancia = leer_ttp_robinx(ROBINX / f"NL{n}.xml")
    assert instancia.nombre == f"NL{n}"
    assert instancia.n == n
    assert instancia.equipos == EQUIPOS_NL[:n]
    c = instancia.distancias
    for i in range(n):
        assert c[i][i] == 0
        for j in range(i):
            assert c[i][j] == c[j][i] > 0
    mayor = leer_ttp_robinx(ROBINX / "NL8.xml").distancias
    assert c == [fila[:n] for fila in mayor[:n]]


def test_todas_las_nl_tienen_optimo_publicado():
    optimos = leer_optimos_tsplib(ROBINX / "optimos.txt")
    assert optimos == {"NL4": 8276, "NL6": 23916, "NL8": 39721}
    assert {p.stem for p in ROBINX.glob("*.xml")} == set(optimos)


def test_optimo_de_nl4_por_enumeracion():
    """El mejor de los 5760 calendarios de doble vuelta que cumple las
    dos reglas mide lo que publica RobinX."""
    c = leer_ttp_robinx(ROBINX / "NL4.xml").distancias
    valores = [distancia_y_violaciones(tabla_de(cal, 4), c)
               for cal in calendarios(4)]
    optimo = min(d for d, v in valores if v == 0)
    assert optimo == leer_optimos_tsplib(ROBINX / "optimos.txt")["NL4"]


def test_lector_de_robinx_rechaza_archivos_incompletos(tmp_path):
    texto = (ROBINX / "NL4.xml").read_text(encoding="utf-8")
    sin_una = texto.replace(
        '<distance dist="745" team1="0" team2="1"/>', "")
    ruta = tmp_path / "incompleta.xml"
    ruta.write_text(sin_una, encoding="utf-8")
    with pytest.raises(ValueError):
        leer_ttp_robinx(ruta)
