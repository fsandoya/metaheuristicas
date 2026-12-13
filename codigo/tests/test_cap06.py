"""Pruebas del capítulo 6: heurísticas constructivas.

Cada heurística se prueba en instancias pequeñas al azar: factibilidad
de la solución, comparación con un método exacto y, en el TSP con
distancias euclidianas, las garantías de la literatura. Las trazas y
cifras de los ejemplos se recalculan con el código.
"""

import csv
import math
import random
import re
from itertools import combinations, permutations

import pytest

from cap02.experimento_arbol_tsp import ciclo_del_arbol
from cap04.datos import ciudades_ecuador
from cap06 import experimento, figuras_ejemplos
from cap06.ejemplo_ciudades import emparejamientos
from mh.arboles import prim
from mh.contenedores import (
    cargas,
    contenedores_exacto,
    es_factible as bpp_factible,
    num_contenedores,
    primer_ajuste,
    primer_ajuste_decreciente,
)
from mh.experimentos import gap
from mh.flowshop import es_permutacion, makespan, neh
from mh.grafos import costo_total, red_completa
from mh.instancias import (
    InstanciaCVRP,
    leer_cvrplib,
    leer_flowshop_simple,
    leer_optimos_tsplib,
    leer_tsplib,
)
from mh.mdp import diversidad, mdp_enumeracion, mdp_voraz
from mh.rutas import INSTANCIAS, RAIZ_LIBRO
from mh.tsp import (
    REGLAS_INSERCION,
    atajos,
    christofides,
    emparejamiento_minimo,
    es_ciclo_valido,
    held_karp,
    incremento,
    insercion,
    longitud_ciclo,
    mejor_posicion,
    vecino_mas_cercano,
)
from mh.vrp import (
    ahorro,
    ahorros,
    angulos,
    barrido,
    barrido_rotaciones,
    costo_ruta,
    costo_solucion,
    cvrp_exacto,
    es_factible,
    particion_optima,
    unir_rutas,
)

TABLAS = RAIZ_LIBRO / "tablas" / "cap06"
SEMILLAS = range(25)


def cifras(archivo: str) -> dict[str, str]:
    """Lee las macros \\def\\cifraX{valor} de un archivo de cifras."""
    texto = (TABLAS / archivo).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\cifra(\w+)\{(.*)\}", texto))


def puntos_al_azar(n: int, semilla: int) -> list[tuple[float, float]]:
    """n puntos uniformes en el cuadrado [0, 100]^2."""
    rng = random.Random(semilla)
    return [(rng.uniform(0, 100), rng.uniform(0, 100))
            for _ in range(n)]


def euclidianas(puntos) -> list[list[float]]:
    """Distancias euclidianas sin redondeo: cumplen la desigualdad
    triangular, condición de las garantías del capítulo."""
    return [[math.dist(a, b) for b in puntos] for a in puntos]


def cvrp_al_azar(n: int, semilla: int, capacidad: int = 50):
    """CVRP con n clientes al azar y demandas entre 1 y 20."""
    rng = random.Random(1000 + semilla)
    puntos = puntos_al_azar(n + 1, semilla)
    demandas = [0] + [rng.randint(1, 20) for _ in range(n)]
    return InstanciaCVRP(f"azar{semilla}", puntos, demandas, capacidad,
                         euclidianas(puntos))


# ---------------------------------------------------------------------
# Vecino más cercano e inserción
# ---------------------------------------------------------------------


def test_vecino_mas_cercano_a_mano():
    # Cuatro ciudades en una recta: 0, 1, 3 y 7.
    x = [0, 1, 3, 7]
    d = [[abs(a - b) for b in x] for a in x]
    traza = []
    assert vecino_mas_cercano(d, 0, traza) == [0, 1, 2, 3]
    assert traza == [(0, 1, 1), (1, 2, 2), (2, 3, 4)]
    assert vecino_mas_cercano(d, 2) == [2, 1, 0, 3]


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_vecino_mas_cercano_es_ciclo_y_su_traza_suma(semilla):
    d = euclidianas(puntos_al_azar(12, semilla))
    for inicio in (0, 5):
        traza = []
        ciclo = vecino_mas_cercano(d, inicio, traza)
        assert es_ciclo_valido(ciclo, 12) and ciclo[0] == inicio
        suma = sum(km for _, _, km in traza) + d[ciclo[-1]][inicio]
        assert suma == pytest.approx(longitud_ciclo(ciclo, d))
        # cada paso elige la ciudad libre más cercana
        visitadas = {inicio}
        for actual, siguiente, km in traza:
            libres = set(range(12)) - visitadas
            assert km == min(d[actual][j] for j in libres)
            visitadas.add(siguiente)


def test_incremento_y_mejor_posicion():
    x = [0, 10, 4]
    d = [[abs(a - b) for b in x] for a in x]
    ciclo = [0, 1]  # 0-10-0: longitud 20
    assert incremento(ciclo, 0, 2, d) == 0  # 4 está entre 0 y 10
    assert mejor_posicion(ciclo, 2, d) == (0, 0)
    assert incremento([0], 0, 1, d) == 20  # ciclo de una ciudad


@pytest.mark.parametrize("regla", REGLAS_INSERCION)
@pytest.mark.parametrize("semilla", SEMILLAS)
def test_insercion_es_ciclo_y_su_traza_suma(regla, semilla):
    d = euclidianas(puntos_al_azar(11, semilla))
    rng = random.Random(semilla)
    traza = []
    ciclo = insercion(d, regla, 3, rng, traza)
    assert es_ciclo_valido(ciclo, 11) and ciclo[0] == 3
    assert len(traza) == 10
    suma = sum(t[3] for t in traza)
    assert suma == pytest.approx(longitud_ciclo(ciclo, d))


def test_insercion_reglas_de_seleccion():
    # Ciudades en una recta: 0, 2, 5 y 9; se empieza en 0.
    x = [0, 2, 5, 9]
    d = [[abs(a - b) for b in x] for a in x]
    traza = []
    insercion(d, "cercana", 0, traza=traza)
    assert [t[0] for t in traza] == [1, 2, 3]
    traza = []
    insercion(d, "lejana", 0, traza=traza)
    assert [t[0] for t in traza] == [3, 2, 1]


def test_insercion_errores():
    d = [[0, 1], [1, 0]]
    with pytest.raises(ValueError):
        insercion(d, "aleatoria")
    with pytest.raises(ValueError):
        insercion(d, "otra")


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_garantias_con_desigualdad_triangular(semilla):
    """Rosenkrantz, Stearns y Lewis (1977): inserción más cercana y
    más barata, a lo sumo 2 veces el óptimo; toda inserción, a lo sumo
    log2(n) + 1. Christofides y el doble árbol: 3/2 y 2."""
    n = 9
    d = euclidianas(puntos_al_azar(n, semilla))
    _, opt = held_karp(d)
    rng = random.Random(semilla)
    tope = (math.ceil(math.log2(n)) + 1) * opt
    for regla in ("cercana", "barata"):
        assert longitud_ciclo(insercion(d, regla), d) <= 2 * opt + 1e-9
    for regla in ("lejana", "aleatoria"):
        largo = longitud_ciclo(insercion(d, regla, 0, rng), d)
        assert opt - 1e-9 <= largo <= tope
    assert longitud_ciclo(christofides(d), d) <= 1.5 * opt + 1e-9
    arbol = prim(red_completa(d))
    doble = longitud_ciclo(ciclo_del_arbol(n, arbol), d)
    assert doble <= 2 * costo_total(arbol) + 1e-9 <= 2 * opt + 1e-9
    tope_vmc = (math.ceil(math.log2(n)) + 1) / 2 * opt
    for inicio in range(n):
        assert longitud_ciclo(vecino_mas_cercano(d, inicio), d) \
            <= tope_vmc + 1e-9


# ---------------------------------------------------------------------
# Christofides
# ---------------------------------------------------------------------


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_emparejamiento_minimo_igual_a_la_enumeracion(semilla):
    rng = random.Random(semilla)
    k = rng.choice([2, 4, 6, 8])
    vertices = sorted(rng.sample(range(15), k))
    d = euclidianas(puntos_al_azar(15, semilla))
    pares = emparejamiento_minimo(vertices, d)
    assert sorted(v for par in pares for v in par) == vertices
    mejor = min(sum(d[a][b] for a, b in p)
                for p in emparejamientos(vertices))
    assert sum(d[a][b] for a, b in pares) == pytest.approx(mejor)


def test_emparejamientos_cuenta():
    # (2k - 1)!! emparejamientos perfectos de 2k vértices
    assert len(emparejamientos([0, 1, 2, 3])) == 3
    assert len(emparejamientos(list(range(6)))) == 15
    assert len(emparejamientos(list(range(8)))) == 105


def test_atajos():
    assert atajos([0, 2, 1, 4, 2, 3, 0]) == [0, 2, 1, 4, 3]


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_christofides_pasos(semilla):
    d = euclidianas(puntos_al_azar(14, semilla))
    pasos = {}
    ciclo = christofides(d, pasos)
    assert es_ciclo_valido(ciclo, 14)
    grado = [0] * 14
    for i, j in [(a, b) for a, b, _ in pasos["arbol"]] + \
            pasos["emparejamiento"]:
        grado[i] += 1
        grado[j] += 1
    assert all(g % 2 == 0 for g in grado)
    assert len(pasos["circuito"]) == 14 + len(pasos["emparejamiento"])
    assert atajos(pasos["circuito"]) == ciclo
    # los atajos no alargan el circuito si hay desigualdad triangular
    circuito = sum(d[a][b] for a, b in zip(pasos["circuito"],
                                           pasos["circuito"][1:]))
    assert longitud_ciclo(ciclo, d) <= circuito + 1e-9


# ---------------------------------------------------------------------
# Ahorros, barrido y partición óptima
# ---------------------------------------------------------------------


def test_ahorro_y_unir_rutas():
    d = [[0, 3, 4], [3, 0, 5], [4, 5, 0]]
    assert ahorro(1, 2, d) == 2
    assert ahorro(1, 2, d, lam=2) == -3
    assert unir_rutas([3, 1], 1, [2, 5], 2) == [3, 1, 2, 5]
    assert unir_rutas([1, 3], 1, [5, 2], 2) == [3, 1, 2, 5]


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_ahorros_factible_y_no_mejor_que_el_exacto(semilla):
    inst = cvrp_al_azar(8, semilla)
    _, optimo, _ = cvrp_exacto(inst)
    for lam in (1.0, 0.6, 1.4):
        traza = []
        rutas = ahorros(inst, lam, traza)
        assert es_factible(rutas, inst)
        assert costo_solucion(rutas, inst.distancias) >= optimo - 1e-9
        # cada unión baja el costo en exactamente s_ij con lambda = 1
        if lam == 1.0:
            uniones = sum(s for s, _, _, dec in traza if dec == "unir")
            separado = sum(2 * inst.distancias[0][i] for i in range(1, 9))
            costo = costo_solucion(rutas, inst.distancias)
            assert costo == pytest.approx(separado - uniones)


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_barrido_factible_y_por_sectores(semilla):
    inst = cvrp_al_azar(9, semilla)
    theta = angulos(inst)
    orden = sorted(theta, key=lambda i: (theta[i], i))
    for inicio in (0, 4):
        rutas = barrido(inst, inicio)
        assert es_factible(rutas, inst)
        # los clientes de cada ruta son consecutivos en el orden rotado
        rotado = orden[inicio:] + orden[:inicio]
        posicion = {c: k for k, c in enumerate(rotado)}
        for r in rutas:
            k = sorted(posicion[c] for c in r)
            assert k == list(range(k[0], k[0] + len(r)))
    mejor, k = barrido_rotaciones(inst)
    costos = [costo_solucion(barrido(inst, s), inst.distancias)
              for s in range(9)]
    assert costo_solucion(mejor, inst.distancias) == min(costos)
    assert costos[k] == min(costos)


def particion_fuerza_bruta(recorrido, inst):
    """Mejor partición del recorrido en tramos consecutivos factibles,
    revisando los 2^(n-1) cortes posibles."""
    n, mejor = len(recorrido), math.inf
    for mascara in range(1 << (n - 1)):
        rutas, actual = [], [recorrido[0]]
        for k in range(1, n):
            if mascara >> (k - 1) & 1:
                rutas.append(actual)
                actual = []
            actual.append(recorrido[k])
        rutas.append(actual)
        if es_factible(rutas, inst):
            mejor = min(mejor, costo_solucion(rutas, inst.distancias))
    return mejor


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_particion_optima_igual_a_la_fuerza_bruta(semilla):
    inst = cvrp_al_azar(9, semilla)
    recorrido = list(range(1, 10))
    random.Random(semilla).shuffle(recorrido)
    rutas = particion_optima(recorrido, inst)
    assert es_factible(rutas, inst)
    assert [c for r in rutas for c in r] == recorrido
    assert costo_solucion(rutas, inst.distancias) == pytest.approx(
        particion_fuerza_bruta(recorrido, inst))


# ---------------------------------------------------------------------
# NEH, primer ajuste y diversidad voraz
# ---------------------------------------------------------------------


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_neh_permutacion_y_traza(semilla):
    rng = random.Random(semilla)
    m, n = rng.randint(2, 5), rng.randint(2, 7)
    p = [[rng.randint(1, 20) for _ in range(n)] for _ in range(m)]
    traza = []
    secuencia = neh(p, traza)
    assert es_permutacion(secuencia, n)
    assert len(traza) == n - 1
    for k, (_, valores, elegida) in enumerate(traza, start=2):
        assert len(valores) == k and valores[elegida] == min(valores)
        assert valores.index(min(valores)) == elegida
    assert traza == [] or traza[-1][1][traza[-1][2]] == \
        makespan(secuencia, p)
    optimo = min(makespan(s, p) for s in permutations(range(n)))
    assert makespan(secuencia, p) >= optimo


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_primer_ajuste(semilla):
    rng = random.Random(semilla)
    capacidad = 20
    pesos = [rng.randint(1, capacidad) for _ in range(rng.randint(1, 10))]
    ff = primer_ajuste(pesos, capacidad)
    ffd = primer_ajuste_decreciente(pesos, capacidad)
    _, optimo = contenedores_exacto(pesos, capacidad)
    for asignacion in (ff, ffd):
        assert bpp_factible(asignacion, pesos, capacidad)
        # nunca hay dos contenedores que cabrían en uno solo
        c = cargas(asignacion, pesos)
        assert all(a + b > capacidad for a, b in combinations(c, 2))
    assert num_contenedores(ffd) <= 11 / 9 * optimo + 6 / 9  # Dósa
    assert num_contenedores(ff) >= optimo


def test_primer_ajuste_respeta_el_orden():
    pesos, capacidad = [2, 2, 3, 4, 5, 6, 6, 7], 10
    assert num_contenedores(primer_ajuste(pesos, capacidad)) == 5
    assert num_contenedores(
        primer_ajuste_decreciente(pesos, capacidad)) == 4


@pytest.mark.parametrize("semilla", SEMILLAS)
def test_mdp_voraz(semilla):
    d = euclidianas(puntos_al_azar(10, semilla))
    m = random.Random(semilla).randint(2, 6)
    traza = []
    elegidos = mdp_voraz(d, m, traza)
    assert len(set(elegidos)) == m and len(traza) == m - 1
    _, optimo = mdp_enumeracion(d, m)
    assert diversidad(elegidos, d) <= optimo + 1e-9
    # la diversidad es la suma de los aportes de cada paso
    assert sum(a for _, a in traza) == pytest.approx(
        diversidad(elegidos, d))


# ---------------------------------------------------------------------
# Ejemplos y experimento del capítulo
# ---------------------------------------------------------------------


def test_cifras_de_las_nueve_ciudades():
    c = cifras("ciudades_cifras.tex")
    assert c["ConsOptimo"] == "1721" and c["ConsVmc"] == "2056"
    assert c["ConsLejana"] == "1721" and c["ConsAgm"] == "1242"
    assert int(c["ConsAgm"]) + int(c["ConsParejasUnoKm"]) == \
        int(c["ConsCircuitoKm"])
    assert int(c["ConsParejasUnoKm"]) < int(c["ConsParejasDosKm"]) \
        < int(c["ConsParejasTresKm"])


def test_trazas_de_las_nueve_ciudades():
    vmc = (TABLAS / "traza_vmc.tex").read_text(encoding="utf-8")
    assert "Zamora & Quito (regreso) & 698 & 2056" in vmc
    ins = (TABLAS / "traza_insercion.tex").read_text(encoding="utf-8")
    assert ins.rstrip().splitlines()[-3].endswith("& 1721 \\\\")


def test_ahorros_en_los_diez_clientes():
    inst = leer_cvrplib(INSTANCIAS / "libro" / "vrp10_libro.vrp",
                        tipo_distancia="REAL")
    rutas = ahorros(inst)
    _, optimo, _ = cvrp_exacto(inst)
    assert costo_solucion(rutas, inst.distancias) == pytest.approx(optimo)
    c = cifras("vrp_cifras.tex")
    assert c["AhoCosto"] == "204.20" and c["BarMejorCosto"] == "205.96"
    assert float(c["AhoSUnoDos"]) == pytest.approx(
        ahorro(1, 2, inst.distancias), abs=0.005)
    assert costo_ruta([4], inst.distancias) == pytest.approx(
        2 * inst.distancias[0][4])


def test_neh_en_los_cinco_trabajos():
    p = leer_flowshop_simple(INSTANCIAS / "libro"
                             / "fssp5x5_libro.txt").tiempos
    secuencia = neh(p)
    assert makespan(secuencia, p) == 45
    c = cifras("neh_cifras.tex")
    assert c["NehSecuencia"] == "-".join(str(j + 1) for j in secuencia)
    assert c["NehCmax"] == c["NehOptimo"] == "45"


def test_cifras_bpp_mdp():
    c = cifras("bpp_mdp_cifras.tex")
    assert c["FfPallets"] == "5" and c["FfdPallets"] == "4"
    assert c["FfdPallets"] == c["FfdCota"]
    assert c["MdpVorazValor"] == c["MdpOptimoValor"]


def leer_experimento() -> dict[tuple[str, str], list[int]]:
    """Longitudes del Experimento 6.1, por instancia y método."""
    datos: dict[tuple[str, str], list[int]] = {}
    with experimento.CSV.open(encoding="utf-8") as archivo:
        for fila in csv.DictReader(archivo):
            clave = (fila["instancia"], fila["metodo"])
            datos.setdefault(clave, []).append(int(fila["longitud"]))
    return datos


def test_experimento_csv_completo():
    datos = leer_experimento()
    for nombre in experimento.NOMBRES:
        n = leer_tsplib(experimento.TSPLIB / f"{nombre}.tsp").n
        assert len(datos[(nombre, "vmc")]) == n
        assert len(datos[(nombre, "aleatoria")]) == 10
        for metodo in ("cercana", "barata", "lejana", "arbol",
                       "christofides"):
            assert len(datos[(nombre, metodo)]) == 1


@pytest.mark.parametrize("nombre", ["bays29", "eil51"])
def test_experimento_reproduce_el_csv(nombre):
    datos = leer_experimento()
    d = leer_tsplib(experimento.TSPLIB / f"{nombre}.tsp").distancias
    d = d.tolist()
    for metodo, construir in experimento.constructivas(d).items():
        largos = [longitud_ciclo(c, d) for c in construir()]
        assert largos == datos[(nombre, metodo)]


def test_experimento_tabla_y_cifras():
    datos = leer_experimento()
    ruta = experimento.TSPLIB / "bestSolutions.txt"
    optimos = leer_optimos_tsplib(ruta)
    lejana = [gap(datos[(x, "lejana")][0], optimos[x])
              for x in experimento.NOMBRES]
    c = cifras("experimento_cifras.tex")
    assert float(c["ExpLejana"]) == pytest.approx(
        sum(lejana) / len(lejana), abs=0.05)
    tabla = (TABLAS / "experimento.tex").read_text(encoding="utf-8")
    assert f"{sum(lejana) / len(lejana):.1f}" in tabla
    # el doble árbol coincide con la tabla del capítulo 2
    ruta = RAIZ_LIBRO / "tablas" / "cap02" / "arbol_tsp.tex"
    arbol2 = ruta.read_text(encoding="utf-8")
    doble = datos[("bays29", "arbol")][0]
    assert f"bays29 & 29 & 1557 & 2020 & {doble}" in arbol2


def test_estados_de_la_figura_de_la_insercion():
    """Figura 6.2: tras k pasos, el ciclo parcial tiene k + 1
    ciudades y mide la suma de los aumentos; el último estado es el
    ciclo de la heurística, y los pasos llenan los paneles."""
    fe = figuras_ejemplos
    _, _, c = ciudades_ecuador()
    traza = []
    ciclo = insercion(c, "lejana", fe.INICIO, traza=traza)
    estados = fe.estados_insercion(traza, fe.INICIO)
    assert estados[0] == set() and len(estados) == len(traza) + 1
    largo = 0
    for k, aristas in enumerate(estados[1:], start=1):
        largo += traza[k - 1][3]
        assert len({v for e in aristas for v in e}) == k + 1
        # con dos ciudades, el ciclo recorre dos veces la misma arista
        veces = 2 if k == 1 else 1
        assert len(aristas) == (1 if k == 1 else k + 1)
        assert veces * sum(c[a][b] for a, b in aristas) == largo
    assert estados[-1] == {fe.arista(ciclo[k - 1], ciclo[k])
                           for k in range(len(ciclo))}
    assert largo == longitud_ciclo(ciclo, c)
    assert len(traza) % fe.PASOS_POR_PANEL == 0


def test_rutas_de_la_figura_del_ahorro():
    """Figura 6.4(c): cuando la heurística de ahorros revisa el par
    rechazado, las rutas reparten a todos los clientes, y el primero
    del par está en medio de la suya."""
    fe = figuras_ejemplos
    inst = leer_cvrplib(fe.RUTA, tipo_distancia="REAL")
    i, j = fe.PAR_RECHAZADO
    rutas = fe.rutas_al_revisar(inst, (i, j))
    assert sorted(v for r in rutas for v in r) == list(
        range(1, inst.num_clientes + 1))
    assert es_factible(rutas, inst)
    ruta_i = next(r for r in rutas if i in r)
    assert i not in (ruta_i[0], ruta_i[-1]) and j not in ruta_i
    with pytest.raises(ValueError):
        fe.rutas_al_revisar(inst, (i, i))
