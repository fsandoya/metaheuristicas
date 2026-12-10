"""Pruebas del apéndice A.

Las dos primeras son las que el apéndice muestra como ejemplo de
pytest (Código A.4): la matriz de distancias con numpy frente a la de
mh, y el descenso 2-opt frente a la fuerza bruta. Las demás comprueban
los ejemplos de numpy, de las semillas y de la figura contra lo que
escribieron sus scripts, la versión mínima de Python en el texto y la
referencia de mh: que cubre todos los módulos y todos los algoritmos
del libro y que cada función existe.
"""

import re

import numpy as np
import pytest

from apA import TABLAS, semillas, versiones
from apA import numpy_distancias as nd
from apA import referencia_mh as ref
from apA.figura_descenso import trayectoria
from conftest import SOLO_CON_LIBRO
from mh.aleatorio import crear_generador
from mh.busqueda_local import descenso, es_optimo_local
from mh.distancias import matriz_distancias
from mh.instancias import leer_tsplib
from mh.rutas import INSTANCIAS, RAIZ_LIBRO
from mh.tsp import (
    ciclo_aleatorio,
    ciclo_optimo_enumeracion,
    listas_candidatos,
    longitud_ciclo,
    vecindad_2opt,
)

TSPLIB = INSTANCIAS / "tsplib"


# [pruebas_ini]
@pytest.mark.parametrize("nombre", ["eil51", "kroA100", "a280"])
def test_numpy_da_la_misma_matriz_que_mh(nombre):
    instancia = leer_tsplib(TSPLIB / f"{nombre}.tsp")
    puntos = np.array(instancia.coordenadas, dtype=float)
    d = nd.matriz_euc_2d(puntos)
    assert np.array_equal(d, instancia.distancias)


@pytest.mark.parametrize("semilla", range(1, 11))
def test_el_descenso_no_baja_del_optimo(semilla):
    """Siete ciudades al azar: el óptimo local del descenso 2-opt no
    puede ser mejor que el óptimo, calculado por enumeración."""
    rng = crear_generador(semilla)
    puntos = [(rng.uniform(0, 100), rng.uniform(0, 100))
              for _ in range(7)]
    d = matriz_distancias(puntos, "REAL")
    ciclo = ciclo_aleatorio(7, rng)
    vecindad = vecindad_2opt(d)
    x, valor = descenso(ciclo, longitud_ciclo(ciclo, d), vecindad)
    _, optimo = ciclo_optimo_enumeracion(d)
    assert valor == pytest.approx(longitud_ciclo(x, d))
    assert es_optimo_local(x, vecindad)
    assert valor >= optimo - 1e-9
# [pruebas_fin]


@pytest.mark.parametrize("semilla", range(1, 6))
def test_numpy_con_puntos_reales_al_azar(semilla):
    puntos = nd.puntos_al_azar(200, semilla)
    lista = [tuple(p) for p in puntos.tolist()]
    d = matriz_distancias(lista)
    assert np.array_equal(nd.matriz_euc_2d(puntos), d)
    assert nd.candidatos(d, 10).tolist() == listas_candidatos(d, 10)


@pytest.mark.parametrize("nombre", ["eil51", "kroA100"])
def test_candidatos_con_numpy_iguales_a_los_de_mh(nombre):
    d = leer_tsplib(TSPLIB / f"{nombre}.tsp").distancias
    for k in (1, 5, 10):
        assert nd.candidatos(d, k).tolist() == listas_candidatos(d, k)


def leer_cifras(nombre: str) -> dict[str, str]:
    """Macros \\cifra... de un archivo de tablas/apA."""
    texto = (TABLAS / nombre).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\cifra(\w+)\{([^}]*)\}", texto))


def test_semillas_repiten_y_coinciden_con_el_libro():
    assert semillas.dos_ciclos(1) == semillas.dos_ciclos(1)
    primero, segundo = semillas.dos_ciclos(1)
    assert primero != segundo
    assert sorted(primero) == sorted(segundo) == list(range(8))
    assert semillas.dos_ciclos(1) != semillas.dos_ciclos(2)
    texto = (TABLAS / "semillas.txt").read_text(encoding="utf-8")
    assert texto.splitlines() == semillas.informe()


def test_figura_del_descenso_coincide_con_sus_cifras():
    evaluaciones, longitudes, optimo = trayectoria(1)
    cifras = leer_cifras("descenso_cifras.tex")
    assert int(cifras["ApDescensoInicial"]) == longitudes[0]
    assert int(cifras["ApDescensoFinal"]) == longitudes[-1]
    assert int(cifras["ApDescensoOptimo"]) == optimo == 426
    assert int(cifras["ApDescensoMovimientos"]) == len(longitudes) - 1
    total = int(cifras["ApDescensoEvaluaciones"].replace(r"\,", ""))
    assert total == evaluaciones[-1]
    assert all(b < a for a, b in zip(longitudes, longitudes[1:]))
    figura = RAIZ_LIBRO / "figuras" / "apA" / "descenso_eil51.pdf"
    assert figura.exists()


@SOLO_CON_LIBRO
def test_version_minima_de_python_en_todo_el_libro():
    minima = versiones.versiones_minimas()["python"]
    assert minima == "3.12"
    assert set(versiones.PAQUETES) <= set(versiones.versiones_minimas())
    textos = [
        RAIZ_LIBRO / "capitulos" / "cap01" / "sec01_7_entorno.tex",
        RAIZ_LIBRO / "preliminares" / "como_usar.tex",
    ]
    for ruta in textos:
        texto = " ".join(ruta.read_text(encoding="utf-8").split())
        texto = texto.replace("~", " ")
        assert f"Python {minima} o posterior" in texto
    entorno = (RAIZ_LIBRO / "capitulos" / "cap01" /
               "sec01_7_entorno.tex").read_text(encoding="utf-8")
    assert "cinco paquetes" in entorno and "scipy" in entorno


def test_tabla_de_versiones_con_los_dos_entornos():
    """El registro tiene el entorno del libro y el de la comprobación
    con la versión mínima. (No exige el número de pruebas: el script
    lo anota después de correrlas, incluida esta.)"""
    entornos = versiones.leer_entornos()
    assert set(entornos) == set(versiones.PAPELES)
    minima = versiones.versiones_minimas()["python"]
    assert entornos["comprobacion"]["python"].startswith(minima + ".")
    cifras = leer_cifras("versiones_cifras.tex")
    pruebas = entornos["libro"]["pruebas"] or "--"
    assert cifras["ApPruebas"] == pruebas
    segundos = versiones.segundos(entornos["libro"])
    assert cifras["ApSegundosPruebas"] == str(segundos)


def test_la_referencia_cubre_todos_los_modulos():
    assert set(ref.MODULOS) == set(ref.modulos_mh())
    cifras = leer_cifras("referencia_cifras.tex")
    assert int(cifras["ApModulos"]) == len(ref.modulos_mh())
    total = sum(ref.publicas(m) for m in ref.modulos_mh())
    assert int(cifras["ApFunciones"]) == total


@SOLO_CON_LIBRO
def test_la_referencia_cubre_todos_los_algoritmos():
    etiquetas = [e for e, _ in ref.algoritmos_del_libro()]
    assert len(etiquetas) == len(set(etiquetas))
    assert set(etiquetas) == set(ref.ALGORITMOS)
    sin_funcion = {e for e, f in ref.ALGORITMOS.items() if not f}
    assert sin_funcion == set(ref.ESQUEMAS)
    for funciones in ref.ALGORITMOS.values():
        for nombre in funciones:
            assert ref.existe(nombre), nombre


@SOLO_CON_LIBRO
def test_tablas_de_la_referencia_al_dia(tmp_path):
    texto = (TABLAS / "algoritmos.tex").read_text(encoding="utf-8")
    assert texto == ref.tabla_algoritmos()
    nueva = ref.escribir_modulos(tmp_path / "modulos.tex")
    assert nueva.read_text(encoding="utf-8") == (
        TABLAS / "modulos.tex").read_text(encoding="utf-8")
    ayuda = (TABLAS / "ayuda_gap.txt").read_text(encoding="utf-8")
    assert ayuda.startswith("gap(")
    assert "Gap porcentual respecto del óptimo" in ayuda
