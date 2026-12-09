"""Pruebas del capítulo 4: problemas de optimización combinatoria.

Se prueban los módulos nuevos de mh contra la fuerza bruta o contra
cálculos a mano, y que las tablas y cifras del libro coincidan con lo
que calcula el código.
"""

import math
import re
from itertools import combinations, permutations, product

import pytest

from cap04 import (
    ejemplo_asignacion,
    ejemplo_carga,
    ejemplo_ciudades,
    ejemplo_horarios,
    ejemplo_produccion,
    ejemplo_torneo,
    ejemplo_vrp,
)
from cap04.datos import ciudades_ecuador, distancias_mtop, ejemplos
from conftest import CODIGO
from mh.aleatorio import crear_generador
from mh.asignacion import (
    cargas_gap,
    costo_gap,
    costo_qap,
    es_factible_gap,
    gap_enumeracion,
    qap_enumeracion,
)
from mh.conjuntos import (
    costo,
    es_empaquetamiento,
    es_particion,
    es_recubrimiento,
    matriz_cobertura,
    optimo_enumeracion,
    veces_cubierto,
)
from mh.contenedores import (
    cargas,
    contenedores_exacto,
    cota_l1,
    es_factible,
    num_contenedores,
)
from mh.graficos import (
    crear_figura,
    diagrama_gantt,
    dibujar_red,
    guardar_figura,
)
from mh.horarios import (
    coloreo_exacto,
    costo_proximidad,
    es_horario_factible,
    num_franjas,
)
from mh.instancias import InstanciaCVRP, leer_cvrplib
from mh.maquina import (
    num_atrasados,
    regla_edd,
    regla_spt,
    regla_wspt,
    retraso_maximo,
    suma_terminaciones,
    tardanza_total,
    terminaciones,
)
from mh.mdp import dispersion, diversidad, mdp_enumeracion
from mh.torneo import (
    distancia_equipo,
    distancia_total,
    es_doble_round_robin,
    rachas_excedidas,
    repeticiones,
    sedes,
)
from mh.torneo import es_factible as es_factible_torneo
from mh.tsp import held_karp
from mh.vrp import costo_solucion, cvrp_exacto, es_factible as vrp_ok
from mh.vrp import mejor_ruta

TABLAS = CODIGO.parent / "tablas" / "cap04"
FIGURAS = CODIGO.parent / "figuras" / "cap04"


def leer_cifras(nombre: str) -> dict[str, str]:
    """Macros \\cifra... de un archivo de tablas/cap04."""
    texto = (TABLAS / nombre).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\cifra(\w+)\{(.*)\}", texto))


def entero(texto: str) -> int:
    """Cifra entera escrita con espacio fino: 20\\,160 -> 20160."""
    return int(texto.replace(r"\,", ""))


# ---------------------------------------------------------------------
# Recubrimiento, partición y empaquetamiento
# ---------------------------------------------------------------------

A_PEQUENA = [[1, 1, 0, 0],
             [0, 1, 1, 0],
             [1, 0, 0, 1],
             [0, 0, 1, 1]]


def test_tipos_de_solucion_de_conjuntos():
    assert veces_cubierto([1, 1, 0, 0], A_PEQUENA) == [2, 1, 1, 0]
    assert not es_recubrimiento([1, 1, 0, 0], A_PEQUENA)
    assert es_recubrimiento([1, 0, 1, 0], A_PEQUENA)
    assert es_particion([1, 0, 1, 0], A_PEQUENA)
    assert es_empaquetamiento([1, 0, 0, 0], A_PEQUENA)
    assert not es_empaquetamiento([1, 1, 0, 0], A_PEQUENA)
    assert costo([1, 0, 1, 0], [3, 4, 5, 6]) == 8


@pytest.mark.parametrize("semilla", range(5))
def test_optimo_enumeracion_contra_definicion(semilla):
    rng = crear_generador(semilla)
    a = [[rng.randint(0, 1) for _ in range(6)] for _ in range(5)]
    c = [rng.randint(1, 9) for _ in range(6)]
    optimos, valor = optimo_enumeracion(a, c, es_recubrimiento)
    factibles = [x for x in product((0, 1), repeat=6)
                 if all(any(a[i][j] and x[j] for j in range(6))
                        for i in range(5))]
    if not factibles:
        assert (optimos, valor) == ([], None)
        return
    mejor = min(costo(x, c) for x in factibles)
    assert valor == mejor
    assert sorted(map(tuple, optimos)) == sorted(
        x for x in factibles if costo(x, c) == mejor)
    _, maximo = optimo_enumeracion(a, c, es_empaquetamiento, "max")
    assert maximo == max(costo(x, c) for x in product((0, 1), repeat=6)
                         if es_empaquetamiento(x, a))


def test_matriz_cobertura():
    c = [[0, 5, 9], [5, 0, 3], [9, 3, 0]]
    assert matriz_cobertura(c, 5) == [[1, 1, 0], [1, 1, 1], [0, 1, 1]]
    with pytest.raises(ValueError):
        optimo_enumeracion(A_PEQUENA, [1] * 4, es_recubrimiento, "x")


# ---------------------------------------------------------------------
# Contenedores
# ---------------------------------------------------------------------

def bpp_fuerza_bruta(pesos, capacidad):
    """Menor número de contenedores probando todas las asignaciones."""
    n = len(pesos)
    return min(num_contenedores(asg)
               for asg in product(range(n), repeat=n)
               if es_factible(asg, pesos, capacidad))


@pytest.mark.parametrize("semilla", range(6))
def test_contenedores_exacto_contra_fuerza_bruta(semilla):
    rng = crear_generador(semilla)
    pesos = [rng.randint(1, 9) for _ in range(6)]
    asignacion, num = contenedores_exacto(pesos, 10)
    assert es_factible(asignacion, pesos, 10)
    assert num == num_contenedores(asignacion)
    assert num == bpp_fuerza_bruta(pesos, 10)
    assert num >= cota_l1(pesos, 10)


def test_contenedores_casos_conocidos():
    assert cota_l1([6, 6, 6, 6], 10) == 3
    assert contenedores_exacto([6, 6, 6, 6], 10)[1] == 4
    assert cargas([0, 1, 0], [3, 4, 5]) == [8, 4]
    assert not es_factible([0, 0], [6, 6], 10)
    with pytest.raises(ValueError):
        contenedores_exacto([11], 10)


# ---------------------------------------------------------------------
# Asignación cuadrática y generalizada
# ---------------------------------------------------------------------

def test_costo_qap_a_mano():
    t = [[0, 2, 0], [0, 0, 3], [1, 0, 0]]
    c = [[0, 4, 6], [4, 0, 5], [6, 5, 0]]
    # π = (2, 0, 1): t01 c20 + t12 c01 + t20 c12 = 2*6 + 3*4 + 1*5
    assert costo_qap([2, 0, 1], t, c) == 29


@pytest.mark.parametrize("semilla", range(3))
def test_qap_enumeracion(semilla):
    rng = crear_generador(semilla)
    t = [[rng.randint(0, 5) for _ in range(5)] for _ in range(5)]
    c = [[abs(i - k) * rng.randint(1, 3) for k in range(5)]
         for i in range(5)]
    pi, valor = qap_enumeracion(t, c)
    assert valor == min(costo_qap(p, t, c)
                        for p in permutations(range(5)))
    assert costo_qap(pi, t, c) == valor


def test_gap():
    datos = ejemplos()["tecnicos"]
    c, a, b = datos["costos"], datos["horas"], datos["disponibles"]
    asignacion, valor, factibles = gap_enumeracion(c, a, b)
    assert es_factible_gap(asignacion, a, b)
    todas = [x for x in product(range(3), repeat=7)
             if all(sum(a[i][j] for j in range(7) if x[j] == i) <= b[i]
                    for i in range(3))]
    assert factibles == len(todas)
    assert valor == min(costo_gap(x, c) for x in todas)
    assert cargas_gap([0, 0, 1, 2, 2, 2, 2], a) == [7, 3, 15]
    assert not es_factible_gap([0] * 6, a, b)
    assert gap_enumeracion(c, a, [0, 0, 0]) == (None, None, 0)


# ---------------------------------------------------------------------
# Diversidad máxima
# ---------------------------------------------------------------------

@pytest.mark.parametrize("semilla", range(3))
def test_mdp_enumeracion(semilla):
    rng = crear_generador(semilla)
    n = 7
    c = [[0] * n for _ in range(n)]
    for i, j in combinations(range(n), 2):
        c[i][j] = c[j][i] = rng.randint(1, 50)
    for objetivo in (diversidad, dispersion):
        s, valor = mdp_enumeracion(c, 3, objetivo)
        assert valor == max(objetivo(x, c)
                            for x in combinations(range(n), 3))
        assert objetivo(s, c) == valor
    assert dispersion([0, 1, 2], c) == min(c[0][1], c[0][2], c[1][2])


# ---------------------------------------------------------------------
# Ruteo de vehículos
# ---------------------------------------------------------------------

def vrp_fuerza_bruta(inst: InstanciaCVRP) -> float:
    """Mejor solución probando cada partición y cada orden."""
    def particiones(elementos):
        if not elementos:
            yield []
            return
        primero, resto = elementos[0], elementos[1:]
        for k in range(len(resto) + 1):
            for grupo in combinations(resto, k):
                otros = [e for e in resto if e not in grupo]
                for p in particiones(otros):
                    yield [[primero, *grupo], *p]

    mejor = math.inf
    for p in particiones(list(range(1, inst.num_clientes + 1))):
        if any(sum(inst.demandas[c] for c in g) > inst.capacidad
               for g in p):
            continue
        total = sum(min(costo_solucion([list(r)], inst.distancias)
                        for r in permutations(g)) for g in p)
        mejor = min(mejor, total)
    return mejor


@pytest.mark.parametrize("semilla", range(3))
def test_cvrp_exacto_contra_fuerza_bruta(semilla):
    rng = crear_generador(semilla)
    puntos = [(rng.randint(0, 50), rng.randint(0, 50)) for _ in range(7)]
    d = [[round(math.dist(p, q)) for q in puntos] for p in puntos]
    demandas = [0, *[rng.randint(1, 9) for _ in range(6)]]
    inst = InstanciaCVRP("prueba", puntos, demandas, 15, d)
    rutas, valor, _ = cvrp_exacto(inst)
    assert vrp_ok(rutas, inst)
    assert costo_solucion(rutas, d) == valor
    assert valor == vrp_fuerza_bruta(inst)


def test_mejor_ruta_un_cliente():
    d = [[0, 3, 4], [3, 0, 5], [4, 5, 0]]
    assert mejor_ruta([2], d) == ([2], 8)
    assert mejor_ruta([1, 2], d)[1] == 12


# ---------------------------------------------------------------------
# Una máquina
# ---------------------------------------------------------------------

def test_terminaciones_con_preparacion():
    p = [2, 3, 1]
    s = [[0, 1, 2], [1, 0, 4], [2, 3, 0]]
    assert terminaciones([0, 1, 2], p) == {0: 2, 1: 5, 2: 6}
    # sin preparación antes del primer trabajo: 2, +1+3, +4+1
    assert terminaciones([0, 1, 2], p, s) == {0: 2, 1: 6, 2: 11}


@pytest.mark.parametrize("semilla", range(5))
def test_reglas_optimas(semilla):
    """SPT minimiza la suma de C_j, WSPT la suma ponderada y EDD el
    mayor retraso (se comprueba contra todas las secuencias)."""
    rng = crear_generador(semilla)
    n = 6
    p = [rng.randint(1, 9) for _ in range(n)]
    d = [rng.randint(5, 30) for _ in range(n)]
    w = [rng.randint(1, 4) for _ in range(n)]
    todas = list(permutations(range(n)))
    assert suma_terminaciones(regla_spt(p), p) == min(
        suma_terminaciones(s, p) for s in todas)
    assert suma_terminaciones(regla_wspt(p, w), p, w) == min(
        suma_terminaciones(s, p, w) for s in todas)
    assert retraso_maximo(regla_edd(d), p, d) == min(
        retraso_maximo(s, p, d) for s in todas)


def test_tardanzas_a_mano():
    p, d, w = [3, 2, 4], [2, 6, 5], [1, 2, 3]
    # C = 3, 5, 9: T = 1, 0, 4
    assert tardanza_total([0, 1, 2], p, d) == 5
    assert tardanza_total([0, 1, 2], p, d, w) == 1 + 0 + 12
    assert num_atrasados([0, 1, 2], p, d) == 2
    assert retraso_maximo([0, 1, 2], p, d) == 4


# ---------------------------------------------------------------------
# Torneo itinerante
# ---------------------------------------------------------------------

CALENDARIO = [[(0, 1), (2, 3)], [(2, 0), (3, 1)], [(3, 0), (1, 2)],
              [(1, 0), (3, 2)], [(0, 2), (1, 3)], [(0, 3), (2, 1)]]


def test_torneo_a_mano():
    c = [[0, 1, 2, 3], [1, 0, 4, 5], [2, 4, 0, 6], [3, 5, 6, 0]]
    assert es_doble_round_robin(CALENDARIO, 4)
    assert sedes(CALENDARIO, 0) == [0, 2, 3, 1, 0, 0]
    # equipo 0: 0 -> 0 -> 2 -> 3 -> 1 -> 0 -> 0 -> casa
    assert distancia_equipo(CALENDARIO, 0, c) == 0 + 2 + 6 + 5 + 1
    assert distancia_total(CALENDARIO, c) == sum(
        distancia_equipo(CALENDARIO, e, c) for e in range(4))
    assert repeticiones(CALENDARIO) == 0
    assert rachas_excedidas(CALENDARIO, 4, 3) == 0
    assert rachas_excedidas(CALENDARIO, 4, 2) > 0
    assert es_factible_torneo(CALENDARIO, 4)
    assert not es_doble_round_robin(CALENDARIO[:5], 4)


def test_calendarios_de_cuatro_equipos():
    todos = list(ejemplo_torneo.calendarios(4))
    assert len(todos) == len({str(c) for c in todos})
    assert all(es_doble_round_robin(c, 4) for c in todos)
    cifras = leer_cifras("torneo_cifras.tex")
    assert entero(cifras["TtpCalendarios"]) == len(todos)
    repetido = [[(0, 1), (2, 3)], [(1, 0), (3, 2)]] + CALENDARIO[2:]
    assert repeticiones(repetido) == 2


# ---------------------------------------------------------------------
# Horarios
# ---------------------------------------------------------------------

def cromatico_fuerza_bruta(s) -> int:
    n = len(s)
    for k in range(1, n + 1):
        for f in product(range(k), repeat=n):
            if es_horario_factible(f, s):
                return k
    return n


@pytest.mark.parametrize("semilla", range(5))
def test_coloreo_exacto(semilla):
    rng = crear_generador(semilla)
    n = 6
    s = [[0] * n for _ in range(n)]
    for i, k in combinations(range(n), 2):
        if rng.random() < 0.5:
            s[i][k] = s[k][i] = rng.randint(1, 5)
    franja = coloreo_exacto(s)
    assert es_horario_factible(franja, s)
    assert num_franjas(franja) == cromatico_fuerza_bruta(s)


def test_costo_proximidad_a_mano():
    s = [[0, 3, 2], [3, 0, 0], [2, 0, 0]]
    # separaciones: 0-1 una franja (16), 0-2 tres franjas (4)
    assert costo_proximidad([0, 1, 3], s, 10) == (3 * 16 + 2 * 4) / 10
    assert costo_proximidad([0, 6, 3], s, 10) == 2 * 4 / 10
    assert not es_horario_factible([0, 0, 1], s)


# ---------------------------------------------------------------------
# Gráficos
# ---------------------------------------------------------------------

def test_diagrama_gantt(tmp_path):
    figura, ejes = crear_figura()
    diagrama_gantt(ejes, [(0, 0, 3, "1"), (1, 3, 2, "1")],
                   ["M1", "M2"], [0, 0])
    assert guardar_figura(figura, tmp_path / "g.pdf").exists()


def test_dibujar_red_con_rellenos(tmp_path):
    figura, ejes = crear_figura()
    dibujar_red(ejes, [(0, 0), (1, 0), (0, 1)], [(0, 1), (1, 2)],
                rotulos=["A", "B", "C"], rellenos=["white", "0.5", "0.8"])
    fondos = {texto.get_text(): texto.get_bbox_patch().get_facecolor()
              for texto in ejes.texts
              if texto.get_text() in ("A", "B", "C")}
    assert fondos["A"][:3] == (1.0, 1.0, 1.0)
    assert fondos["B"][:3] == pytest.approx((0.5, 0.5, 0.5))
    assert guardar_figura(figura, tmp_path / "r.pdf").exists()


# ---------------------------------------------------------------------
# Scripts del capítulo y cifras del libro
# ---------------------------------------------------------------------

def test_scripts_del_capitulo():
    for modulo in (ejemplo_ciudades, ejemplo_carga, ejemplo_asignacion,
                   ejemplo_vrp, ejemplo_produccion, ejemplo_torneo,
                   ejemplo_horarios):
        modulo.main()
    for nombre in ("ciudades", "vrp10", "gantt_pfsp", "conflictos"):
        assert (FIGURAS / f"{nombre}.pdf").exists()


def test_cifras_de_las_ciudades():
    nombres, _, c = ciudades_ecuador()
    assert len(c) == 9 and c[0][4] == 390  # Quito-Guayaquil
    cifras = leer_cifras("ciudades_cifras.tex")
    ciclo, km = held_karp(c)
    assert entero(cifras["CiuKm"]) == km == entero(cifras["CiuKmRed"])
    assert entero(cifras["CiuCiclos"]) == math.factorial(8) // 2
    a = matriz_cobertura(c, entero(cifras["CiuRadio"]))
    minimo = min(sum(x) for x in product((0, 1), repeat=9)
                 if es_recubrimiento(x, a))
    assert entero(cifras["CiuCentros"]) == minimo
    m = entero(cifras["CiuM"])
    assert entero(cifras["CiuDiversidad"]) == max(
        diversidad(s, c) for s in combinations(range(9), m))
    assert entero(cifras["CiuDispersion"]) == max(
        dispersion(s, c) for s in combinations(range(9), m))


def test_cifras_de_carga_y_asignacion():
    datos = ejemplos()
    cifras = leer_cifras("carga_cifras.tex")
    pesos = datos["contenedores"]["pesos"]
    assert entero(cifras["BppOptimo"]) == contenedores_exacto(
        pesos, 10)[1] == cota_l1(pesos, 10) == entero(cifras["BppCota"])
    cifras = leer_cifras("asignacion_cifras.tex")
    tec = datos["tecnicos"]
    _, valor, _ = gap_enumeracion(tec["costos"], tec["horas"],
                                  tec["disponibles"])
    assert entero(cifras["GapOptimo"]) == valor
    assert entero(cifras["GapBarata"]) < valor


def test_cifras_del_vrp():
    inst = leer_cvrplib(CODIGO / "instancias" / "libro"
                        / "vrp10_libro.vrp", tipo_distancia="REAL")
    cifras = leer_cifras("vrp_cifras.tex")
    rutas, valor, _ = cvrp_exacto(inst)
    assert cifras["VrpCosto"] == f"{valor:.2f}"
    assert entero(cifras["VrpRutas"]) == len(rutas) == entero(
        cifras["VrpMinimo"])
    assert entero(cifras["VrpParticiones"]) == 115975  # Bell B(10)


def test_cifras_de_produccion():
    cifras = leer_cifras("produccion_cifras.tex")
    assert cifras["FsCmax"] == cifras["FsOptimo"] == "45"
    assert entero(cifras["MaqT"]) < entero(cifras["MaqEddT"])


def test_cifras_del_torneo_y_horarios():
    c = distancias_mtop(["Quito", "Guayaquil", "Cuenca", "Loja"])
    cifras = leer_cifras("torneo_cifras.tex")
    assert entero(cifras["TtpQuitoLoja"]) == c[0][3]
    assert entero(cifras["TtpOptimo"]) <= entero(cifras["TtpRachaDos"])
    cifras = leer_cifras("horarios_cifras.tex")
    assert cifras["ExaFranjas"] == "4"
    assert float(cifras["ExaCostoMasUna"]) < float(cifras["ExaCostoMin"])
