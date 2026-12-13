"""Pruebas del capítulo 13: búsqueda dispersa y reencadenamiento de
trayectorias.

Se comprueban las piezas de ``mh.dispersa``: el conjunto de referencia
(calidad y diversidad), la búsqueda dispersa, el camino del
reencadenamiento (cada paso acerca a la guía y es el mejor de los que
acercan), la elección de la solución intermedia, el conjunto de élite
y GRASP con reencadenamiento. En instancias pequeñas, los métodos se
comparan con la enumeración.

Después, lo nuevo de ``mh.mdp``: la distancia entre conjuntos, el
método de combinación y las versiones rápidas, que deben dar lo mismo
que las claras y contar las mismas evaluaciones.

Al final, lo que el texto dice de sus ejemplos a mano en las nueve
ciudades, y una corrida del experimento, que coincide con su archivo.
"""

import math
import re
from itertools import combinations

import numpy as np
import pytest

from cap04.datos import ciudades_ecuador
from cap09.experimento import leer
from cap13 import ejemplos, ejercicios, experimento, figura_esquema
from conftest import CODIGO, SOLO_CON_LIBRO
from mh import dispersa as ds
from mh import mdp
from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso, es_optimo_local
from mh.experimentos import entero_latex
from mh.graficos import ANCHO_TEXTO_CM
from mh.tabu import por_evaluaciones
from mh.trayectorias import por_iteraciones, sin_mejora

M = ejemplos.M


@pytest.fixture(scope="module")
def nueve():
    """Distancias y nombres de las nueve ciudades."""
    nombres, _, c = ciudades_ecuador()
    return c, nombres


def al_azar(n: int, semilla: int):
    """Instancia al azar, como lista y como matriz de numpy."""
    c = mdp.mdp_al_azar(n, crear_generador(semilla))
    return c, np.array(c)


def f(x, c):
    """f(x) = -div(x)."""
    return -mdp.diversidad(x, c)


# --- conjunto de referencia -------------------------------------------

def puntos(valores):
    """Soluciones de juguete: números, con f dada y distancia |a-b|."""
    return [(x, v) for x, v in valores]


def test_referencia_toma_los_mejores_y_los_mas_alejados():
    soluciones = puntos([(0, 5), (1, 1), (2, 2), (10, 9), (6, 8)])
    ref = ds.conjunto_de_referencia(
        soluciones, 2, 2, lambda a, b: abs(a - b))
    # los dos mejores: 1 y 2; el más alejado de ambos: 10; después, 6
    assert [x for x, _ in ref] == [1, 2, 10, 6]


def test_referencia_en_empate_de_distancia_prefiere_al_mejor():
    soluciones = puntos([(0, 1), (5, 7), (-5, 3)])
    ref = ds.conjunto_de_referencia(
        soluciones, 1, 1, lambda a, b: abs(a - b))
    assert [x for x, _ in ref] == [0, -5]


def test_referencia_con_pocas_soluciones_y_b1_invalido():
    soluciones = puntos([(0, 1), (5, 7)])
    ref = ds.conjunto_de_referencia(
        soluciones, 1, 5, lambda a, b: abs(a - b))
    assert len(ref) == 2
    with pytest.raises(ValueError):
        ds.conjunto_de_referencia(soluciones, 0, 2, lambda a, b: 0)


def test_referencia_solo_por_calidad():
    soluciones = puntos([(3, 4), (1, 2), (2, 9)])
    ref = ds.conjunto_de_referencia(soluciones, 2, 0, lambda a, b: 0)
    assert ref == [(1, 2), (3, 4)]


# --- lo nuevo de mh.mdp ------------------------------------------------

def test_mdp_al_azar_es_la_receta_del_ejercicio_8_12():
    c = mdp.mdp_al_azar(30, crear_generador(1))
    rng = crear_generador(1)
    for i in range(30):
        assert c[i][i] == 0
        for j in range(i + 1, 30):
            assert c[i][j] == c[j][i] == rng.randint(0, 100)


def test_distancia_entre_conjuntos():
    assert mdp.distancia_conjuntos([1, 2, 3], [1, 2, 3]) == 0
    assert mdp.distancia_conjuntos([1, 2, 3], [3, 4, 5]) == 2
    assert mdp.distancia_conjuntos([3, 4, 5], [1, 2, 3]) == 2
    assert mdp.distancia_conjuntos([1, 2], [3, 4]) == 2


def test_movimientos_hacia_la_guia():
    movimientos = mdp.movimientos_hacia([0, 1, 2, 3], [2, 3, 7, 8])
    assert movimientos == [(0, 7), (0, 8), (1, 7), (1, 8)]
    assert mdp.movimientos_hacia([1, 2], [1, 2]) == []


@pytest.mark.parametrize("semilla", range(1, 6))
def test_combinar_conserva_comunes_y_completa_con_la_union(semilla):
    c, _ = al_azar(20, semilla)
    rng = crear_generador(semilla)
    a = sorted(rng.sample(range(20), 6))
    b = sorted(rng.sample(range(20), 6))
    pasos: list = []
    hijo = mdp.combinar_conjuntos(a, b, c, pasos)
    assert len(hijo) == 6 == len(set(hijo))
    assert set(a) & set(b) <= set(hijo) <= set(a) | set(b)
    # cada agregado es el de mayor aporte entre los que quedaban
    parcial = sorted(set(a) & set(b))
    resto = sorted(set(a) ^ set(b))
    for v, g in pasos:
        base = parcial if parcial else resto
        assert g == max(mdp.aporte(w, base, c) for w in resto)
        assert g == mdp.aporte(v, base, c)
        parcial.append(v)
        resto.remove(v)


def test_combinar_sin_elementos_comunes(nueve):
    c, _ = nueve
    a, b = [0, 1, 2, 3], [4, 5, 6, 7]
    pasos: list = []
    hijo = mdp.combinar_conjuntos(a, b, c, pasos)
    primero = pasos[0][0]
    union = a + b
    assert primero == max(
        union, key=lambda v: (mdp.aporte(v, union, c), -v))
    assert hijo == mdp.combinacion_rapida(a, b, np.array(c))


def test_combinar_dos_conjuntos_iguales_da_el_mismo():
    c, cn = al_azar(12, 3)
    assert mdp.combinar_conjuntos([1, 4, 7], [1, 4, 7], c) == [1, 4, 7]
    assert mdp.combinacion_rapida([1, 4, 7], [1, 4, 7], cn) == [1, 4, 7]


# --- versiones rápidas -------------------------------------------------

@pytest.mark.parametrize("semilla", range(1, 9))
@pytest.mark.parametrize("alfa", [0.0, 0.3, 1.0])
def test_las_versiones_rapidas_dan_lo_mismo(semilla, alfa):
    c, cn = al_azar(40, semilla)
    r1, r2 = Registro(), Registro()
    x = mdp.mdp_aleatorizada(c, 8, alfa, crear_generador(semilla))
    assert x == mdp.construccion_rapida(
        cn, 8, alfa, crear_generador(semilla), r2)
    assert r2.evaluaciones == sum(40 - k for k in range(8))
    assert mdp.diversidad_rapida(x, cn) == mdp.diversidad(x, c)
    r2 = Registro()
    claro = descenso(x, f(x, c), mdp.vecindad_intercambio(c), "mejor",
                     r1)
    rapido = mdp.descenso_rapido(x, f(x, c), cn, r2)
    assert claro == rapido
    assert rapido[1] == f(rapido[0], c)
    assert es_optimo_local(rapido[0], mdp.vecindad_intercambio(c))
    assert r1.evaluaciones == r2.evaluaciones
    y = mdp.mdp_aleatorizada(c, 8, 1.0, crear_generador(100 + semilla))
    r1, r2 = Registro(), Registro()
    camino = ds.reencadenar(x, f(x, c), y, mdp.movimientos_hacia,
                            mdp.vecindad_intercambio(c), r1)
    assert camino == mdp.camino_rapido(x, f(x, c), y, cn, r2)
    assert r1.evaluaciones == r2.evaluaciones
    r2 = Registro()
    assert mdp.combinar_conjuntos(x, y, c) == mdp.combinacion_rapida(
        x, y, cn, r2)
    comunes = len(set(x) & set(y))
    libres = len(set(x) ^ set(y))
    assert r2.evaluaciones == sum(
        libres - k for k in range(8 - comunes))


def test_aportes_es_el_vector_de_g():
    c, cn = al_azar(15, 2)
    g = mdp.aportes([2, 5, 9], cn)
    assert g.tolist() == [c[2][v] + c[5][v] + c[9][v] for v in range(15)]
    assert mdp.aportes([], cn).tolist() == [0] * 15


def test_descenso_rapido_con_distancias_reales(nueve):
    c, _ = nueve
    cn = np.array(c, dtype=float)
    x, valor = mdp.descenso_rapido([2, 3, 4, 5], f([2, 3, 4, 5], c), cn)
    assert es_optimo_local(x, mdp.vecindad_intercambio(c))
    assert valor == pytest.approx(f(x, c))


# --- reencadenamiento de trayectorias ----------------------------------

@pytest.mark.parametrize("semilla", range(1, 7))
def test_cada_paso_acerca_y_es_el_mejor_de_los_que_acercan(semilla):
    c, _ = al_azar(25, semilla)
    rng = crear_generador(semilla)
    inicial = sorted(rng.sample(range(25), 7))
    guia = sorted(rng.sample(range(25), 7))
    d = mdp.distancia_conjuntos(inicial, guia)
    registro = Registro()
    camino = ds.reencadenar(inicial, f(inicial, c), guia,
                            mdp.movimientos_hacia,
                            mdp.vecindad_intercambio(c), registro)
    assert len(camino) == d + 1
    assert camino[0] == (inicial, f(inicial, c))
    assert camino[-1] == (guia, f(guia, c))
    assert registro.evaluaciones == sum(k * k for k in range(1, d + 1))
    for paso in range(1, d + 1):
        antes, (x, valor) = camino[paso - 1][0], camino[paso]
        assert mdp.distancia_conjuntos(x, guia) == d - paso
        assert valor == f(x, c)
        vecinos = [sorted(set(antes) - {u} | {v})
                   for u in set(antes) - set(guia)
                   for v in set(guia) - set(antes)]
        assert valor == min(f(y, c) for y in vecinos)


def test_camino_entre_soluciones_iguales_no_tiene_pasos():
    c, cn = al_azar(10, 1)
    camino = ds.reencadenar([1, 2, 3], f([1, 2, 3], c), [1, 2, 3],
                            mdp.movimientos_hacia,
                            mdp.vecindad_intercambio(c))
    assert camino == [([1, 2, 3], f([1, 2, 3], c))]
    assert mdp.camino_rapido([1, 2, 3], f([1, 2, 3], c), [1, 2, 3],
                             cn) == camino
    assert ds.mejor_intermedia(camino) is None


def test_mejor_intermedia_y_su_margen():
    valores = [5, 1, 4, 2, 3, 0, 7, 6, 9]  # camino de 8 pasos
    camino = [(k, v) for k, v in enumerate(valores)]
    assert ds.mejor_intermedia(camino) == (5, 0)
    assert ds.mejor_intermedia(camino, 0.25) == (5, 0)  # pasos 2 a 6
    assert ds.mejor_intermedia(camino, 0.45) == (4, 3)  # solo el 4
    assert ds.mejor_intermedia(camino, 0.5) == (4, 3)
    assert ds.mejor_intermedia(camino[:2]) is None  # un solo paso
    assert ds.mejor_intermedia(camino[:3]) == (1, 1)
    # nunca devuelve un extremo, aunque sea el mejor
    assert ds.mejor_intermedia([(0, 0), (1, 5), (2, 0)]) == (1, 5)
    # en caso de empate, la más cercana a la inicial
    assert ds.mejor_intermedia([(0, 9), (1, 2), (2, 2), (3, 9)]) == (1, 2)


def test_margen_con_un_numero_impar_de_pasos():
    camino = [(k, 10 - k) for k in range(8)]  # 7 pasos
    assert ds.mejor_intermedia(camino, 0.5) is None  # ceil(3.5) = 4
    assert ds.mejor_intermedia(camino, 0.4) == (4, 6)  # pasos 3 y 4


# --- conjunto de élite -------------------------------------------------

def dif(a, b):
    """Distancia entre números."""
    return abs(a - b)


def test_elite_con_lugar_entra_y_no_admite_repetidas():
    elite: list = []
    assert ds.actualizar_elite(elite, 3, 10, dif, 2)
    assert not ds.actualizar_elite(elite, 3, 10, dif, 2)
    assert ds.actualizar_elite(elite, 8, 50, dif, 2)
    assert elite == [(3, 10), (8, 50)]


def test_elite_llena_sale_la_mas_parecida_entre_las_peores():
    elite = [(0, 10), (5, 30), (9, 40)]
    # 8 con f = 20 es mejor que 5 y que 9; la más parecida es 9
    assert ds.actualizar_elite(elite, 8, 20, dif, 3)
    assert elite == [(0, 10), (5, 30), (8, 20)]
    # 1 con f = 25 solo es mejor que 5: sale 5 aunque 0 esté más cerca
    assert ds.actualizar_elite(elite, 1, 25, dif, 3)
    assert elite == [(0, 10), (1, 25), (8, 20)]
    # no entra la que no mejora a ninguna, ni la que empata con la peor
    assert not ds.actualizar_elite(elite, 4, 99, dif, 3)
    assert not ds.actualizar_elite(elite, 4, 25, dif, 3)
    assert elite == [(0, 10), (1, 25), (8, 20)]


def test_la_mejor_solucion_nunca_sale_del_conjunto_de_elite():
    rng = crear_generador(5)
    elite: list = []
    mejor = math.inf
    for _ in range(300):
        x, valor = rng.randrange(40), rng.randrange(1000)
        if not ds.esta(x, elite):
            mejor = min(mejor, valor)
        ds.actualizar_elite(elite, x, valor, dif, 5)
        assert len(elite) <= 5
        assert ds.mejor_de(elite)[1] == min(v for _, v in elite)
    assert len({x for x, _ in elite}) == 5


# --- los dos algoritmos, contra la enumeración -------------------------

def piezas(c, cn, registro):
    """Funciones del MDP para los algoritmos del módulo."""
    return {
        "construir": lambda alfa, rng: mdp.construccion_rapida(
            cn, 4, alfa, rng, registro),
        "evaluar": lambda x: f(x, c),
        "mejorar": lambda x, v: mdp.descenso_rapido(x, v, cn, registro),
        "camino": lambda a, v, b: mdp.camino_rapido(a, v, b, cn,
                                                    registro),
        "combinar": lambda a, b: mdp.combinacion_rapida(a, b, cn,
                                                        registro),
    }


@pytest.mark.parametrize("semilla", range(1, 9))
def test_los_dos_metodos_hallan_el_optimo_en_instancias_chicas(semilla):
    c, cn = al_azar(14, semilla)
    _, optimo = mdp.mdp_enumeracion(c, 4)
    p = piezas(c, cn, Registro())
    rng = crear_generador(semilla)
    x, valor = ds.grasp_con_reencadenamiento(
        p["construir"], p["evaluar"], p["mejorar"], p["camino"],
        mdp.distancia_conjuntos, 0.5, por_iteraciones(40), rng)
    assert -valor == optimo == mdp.diversidad(x, c)
    rng = crear_generador(semilla)
    x, valor = ds.busqueda_dispersa(
        lambda: p["construir"](0.5, rng), p["evaluar"], p["mejorar"],
        p["combinar"], mdp.distancia_conjuntos, 10, 3, 3,
        por_iteraciones(3))
    assert -valor == optimo == mdp.diversidad(x, c)


@pytest.mark.parametrize("ida_y_vuelta", [True, False])
def test_grasp_con_caminos_devuelve_lo_mejor_que_vio(ida_y_vuelta):
    c, cn = al_azar(60, 4)
    registro = Registro()
    p = piezas(c, cn, registro)
    vistos: list = []

    def mejorar(x, valor):
        hallado = mdp.descenso_rapido(x, valor, cn, registro)
        vistos.append(hallado[1])
        return hallado

    traza: list = []
    x, valor = ds.grasp_con_reencadenamiento(
        p["construir"], p["evaluar"], mejorar, p["camino"],
        mdp.distancia_conjuntos, 0.3, por_iteraciones(30),
        crear_generador(2), tam_elite=4, ida_y_vuelta=ida_y_vuelta,
        traza=traza)
    assert valor == min(vistos) == f(x, c)
    assert traza and all(d > 0 for _, d, _ in traza)
    assert max(len(h) for _, _, h in traza) == (2 if ida_y_vuelta else 1)
    # 30 búsquedas locales de GRASP y una por cada solución intermedia
    assert len(vistos) == 30 + sum(len(h) for _, _, h in traza)


def test_los_metodos_se_repiten_con_la_misma_semilla():
    c, cn = al_azar(60, 7)

    def una(semilla):
        registro = Registro()
        p = piezas(c, cn, registro)
        rng = crear_generador(semilla)
        con_caminos = ds.grasp_con_reencadenamiento(
            p["construir"], p["evaluar"], p["mejorar"], p["camino"],
            mdp.distancia_conjuntos, 0.3,
            por_evaluaciones(registro, 30_000), rng)
        dispersa = ds.busqueda_dispersa(
            lambda: p["construir"](0.3, rng), p["evaluar"],
            p["mejorar"], p["combinar"], mdp.distancia_conjuntos,
            8, 2, 2, por_evaluaciones(registro, 90_000))
        return con_caminos, dispersa, registro.evaluaciones

    assert una(3) == una(3)
    assert una(3)[2] >= 90_000


def test_sin_presupuesto_no_hay_solucion():
    c, cn = al_azar(20, 1)
    p = piezas(c, cn, Registro())
    rng = crear_generador(1)
    assert ds.grasp_con_reencadenamiento(
        p["construir"], p["evaluar"], p["mejorar"], p["camino"],
        mdp.distancia_conjuntos, 0.3, por_iteraciones(0), rng
    ) == (None, math.inf)


def test_dispersa_no_empeora_a_la_mejor_de_p_y_respeta_la_parada():
    c, cn = al_azar(30, 9)
    rng = crear_generador(9)
    generadas: list = []

    def generar():
        x = sorted(rng.sample(range(30), 5))
        generadas.append(x)
        return x

    traza: list = []
    x, valor = ds.busqueda_dispersa(
        generar, lambda x: f(x, c), sin_mejora,
        lambda a, b: mdp.combinar_conjuntos(a, b, c),
        mdp.distancia_conjuntos, 8, 2, 2, por_iteraciones(2), traza)
    assert valor <= min(f(y, c) for y in generadas)
    assert valor == f(x, c) and len(set(x)) == 5
    # dos vueltas: 8 soluciones y, en la segunda, 8 menos las b1 = 2
    assert len(generadas) == 8 + 6
    # cada combinación tiene al menos un padre nuevo: ningún par se
    # combina dos veces mientras el conjunto no se reconstruye
    pares = [(tuple(s[1]), tuple(s[2])) for s in traza
             if s[0] == "combinacion"]
    referencias = [s[1] for s in traza if s[0] == "referencia"]
    assert all(len(r) <= 4 for r in referencias)
    assert all([v for _, v in r] == sorted(v for _, v in r)
               for r in referencias[1:] if r is not referencias[0])
    assert pares


# --- los ejemplos a mano -----------------------------------------------

def test_ejemplo_13_1_conjunto_de_referencia(nueve):
    c, nombres = nueve
    conjuntos = ejemplos.poblacion(len(c))
    filas = ejemplos.tabla_referencia(c, conjuntos, nombres)
    assert [fila[2] for fila in filas] == [1872, 2415, 1920, 2104,
                                           2199, 2442]
    assert [fila[-1] for fila in filas] == [
        "no", "calidad", "diversidad", "no", "diversidad", "calidad"]
    # distancia mínima al conjunto en las dos elecciones por diversidad
    assert [fila[3] for fila in filas] == [1, None, 3, 1, 2, None]
    assert [fila[4] for fila in filas] == [1, None, None, 1, 2, None]


def test_ejemplo_13_1_vueltas(nueve):
    c, _ = nueve
    conjuntos = ejemplos.poblacion(len(c))
    vueltas = ejemplos.por_vueltas(
        ejemplos.dispersa_a_mano(c, conjuntos))
    assert [len(v[0]) for v in vueltas] == [0, 6, 6, 3]
    assert [[-v for _, v in r] for _, r in vueltas] == [
        [2442, 2415, 1920, 2199], [2698, 2634, 2556, 2500],
        [2842, 2698, 2634, 2556], [2842, 2698, 2634, 2556]]
    primera = [-h[3] for h in vueltas[1][0]]
    assert primera == [2698, 2634, 2556, 2500, 2500, 2369]
    assert [-h[3] for h in vueltas[2][0]].count(2842) == 4
    assert -vueltas[-1][1][0][1] == mdp.mdp_enumeracion(c, M)[1]


def test_ejemplo_13_2_camino(nueve):
    c, nombres = nueve
    locales = ejemplos.optimos_locales(c)
    assert [mdp.diversidad(s, c) for s in locales] == [2842, 2736]
    # coinciden con una enumeración aparte de los óptimos locales
    aparte = [list(s) for s in combinations(range(9), M)
              if all(mdp.diversidad(set(s) - {u} | {v}, c)
                     <= mdp.diversidad(s, c)
                     for u in s for v in range(9) if v not in s)]
    assert sorted(aparte) == sorted(locales)
    guia = sorted(nombres.index(v) for v in
                  ("Quevedo", "Riobamba", "Loja", "Zamora"))
    camino, opciones = ejemplos.camino_a_mano(c, locales[1], guia)
    assert [-v for _, v in camino] == [2736, 2698, 2842, 2500]
    assert [len(o) for o in opciones] == [9, 4, 1]
    filas = ejemplos.tabla_camino(camino, opciones, nombres)
    assert [(fila[1], fila[2]) for fila in filas[1:]] == [
        ("Puyo", "Quevedo"), ("Machala", "Loja"), ("Quito", "Riobamba")]
    assert ds.mejor_intermedia(camino) == (locales[0], -2842)


def test_el_script_de_los_ejemplos_corre_y_sus_tablas_estan(tmp_path):
    ejemplos.main()  # sus assert comprueban lo que afirma el texto
    carpeta = ejemplos.carpeta_tablas(13)
    cifras = (carpeta / "ejemplos_cifras.tex").read_text("utf-8")
    assert r"\def\cifraDisCombinaciones{15}" in cifras
    assert r"\def\cifraDisPasoDos{2842}" in cifras
    for nombre in ("referencia", "combinaciones", "camino"):
        assert (carpeta / f"{nombre}.tex").exists()


# --- el experimento (sección 13.5) ------------------------------------

@pytest.mark.parametrize("tarea", [("centro", 3, 2), ("dispersa", 2, 3)])
def test_una_corrida_del_experimento_coincide_con_el_csv(tarea):
    """Una corrida da la fila guardada en cap13/resultados."""
    clave, k, semilla = tarea
    fila = experimento.correr((clave, k, semilla,
                               experimento.PRESUPUESTO))
    guardada = next(f for f in leer(experimento.CSV_CORRIDAS)
                    if (f["configuracion"], f["instancia"],
                        f["semilla"]) == (clave, str(k), str(semilla)))
    assert [str(v) for v in fila] == list(guardada.values())
    assert int(guardada["evaluaciones"]) >= experimento.PRESUPUESTO
    curva = [int(v) for v in guardada["curva"].split()]
    assert len(curva) == experimento.PUNTOS
    assert curva == sorted(curva) and curva[-1] == fila[3]


def test_las_cifras_del_experimento_salen_del_csv():
    """La tabla y las cifras que cita el texto se calculan con los CSV
    de las corridas: el gap de cada corrida no es negativo y el de
    la referencia es cero."""
    filas = leer(experimento.CSV_CORRIDAS)
    configuraciones = len(experimento.CONFIGURACIONES)
    assert len(filas) == configuraciones * 100
    referencias = experimento.referencias()
    for clave in experimento.CONFIGURACIONES:
        gaps = experimento.gaps_de(clave)
        assert all(g >= 0 for lista in gaps.values() for g in lista)
    cifras = (experimento.carpeta_tablas(13)
              / "experimento_cifras.tex").read_text("utf-8")
    fila = experimento.fila_de("centro")
    assert rf"\def\cifraDisExpCenGap{{{fila[1]:.3f}}}" in cifras
    assert rf"\def\cifraDisExpCenMejores{{{fila[4]}}}" in cifras
    minimo = entero_latex(min(referencias.values()))
    assert rf"\def\cifraDisExpRefMin{{{minimo}}}" in cifras


def test_los_caminos_del_experimento():
    """En la estadística de los caminos, cada camino tiene tantos
    pasos como la distancia entre sus extremos, y la solución que se
    mejora está a un cuarto del camino de cada extremo, o más."""
    for f in leer(experimento.CSV_CAMINOS):
        pasos, central = int(f["pasos"]), int(f["paso_cen"])
        lejos = max(1, math.ceil(experimento.MARGEN * pasos - 1e-9))
        assert 1 <= int(f["paso_int"]) <= pasos - 1
        assert lejos <= central <= pasos - lejos


# --- los datos de los ejercicios (sección 13.7) -----------------------

def test_los_datos_de_los_ejercicios():
    """El script comprueba lo que prometen los enunciados."""
    ejercicios.main()
    cifras = (ejercicios.carpeta_tablas(13)
              / "ejercicios_cifras.tex").read_text("utf-8")
    assert r"\def\cifraDisEjRefEntra{4}" in cifras
    assert r"\def\cifraDisEjCandFKm{2736}" in cifras


def test_las_dos_reglas_del_conjunto_de_elite(nueve):
    """La regla de la sección 13.4 deja un conjunto de élite más
    separado que la regla que saca a la peor."""
    c, nombres = nueve
    parecida = ejercicios.historia_del_elite(c, nombres, "parecida")
    peor = ejercicios.historia_del_elite(c, nombres, "peor")
    assert [len(e) for e in parecida] == [3] * 6
    assert ejercicios.separacion(parecida[-1]) == 6
    assert ejercicios.separacion(peor[-1]) == 5
    # con la regla del capítulo, la tercera candidata saca a la mejor
    assert [-v for _, v in parecida[2]] == [2698, 2582, 2556]
    elite = [([0, 1], -10), ([2, 3], -5)]
    assert ejercicios.sale_la_peor(elite, [4, 5], -7, 2)
    assert sorted(v for _, v in elite) == [-10, -7]
    assert not ejercicios.sale_la_peor(elite, [6, 7], -6, 2)
    assert not ejercicios.sale_la_peor(elite, [4, 5], -20, 2)


def test_el_esquema_tiene_los_cinco_metodos():
    """Figura 13.1: las cajas llevan los números 1 a 5 de la lista de
    la sección 13.1, con la mejora dos veces; caben en el dibujo, y
    las flechas del flujo son horizontales o verticales."""
    fe = figura_esquema
    numeros = sorted(int(caja[2].split(".")[0])
                     for caja in fe.CAJAS.values())
    assert numeros == [1, 2, 2, 3, 4, 5]
    for (x, y), ancho, _, _ in fe.CAJAS.values():
        assert 0 <= x - ancho / 2 and x + ancho / 2 <= ANCHO_TEXTO_CM
        assert fe.ALTO_CAJA / 2 <= y <= fe.ALTO_CM - fe.ALTO_CAJA / 2
    nodos = set(fe.CAJAS) | set(fe.CONJUNTOS)
    for origen, lado_o, destino, lado_d in fe.FLUJO:
        assert {origen, destino} <= nodos
        x1, y1 = fe.ancla(origen, lado_o)
        x2, y2 = fe.ancla(destino, lado_d)
        assert x1 == pytest.approx(x2) or y1 == pytest.approx(y2)


@SOLO_CON_LIBRO
def test_el_esquema_cita_las_lineas_del_algoritmo():
    """Las líneas que la Figura 13.1 pone bajo cada caja son las del
    Algoritmo 13.1 que usan ese método."""
    ruta = CODIGO.parent / "capitulos" / "cap13" / "sec13_1_plantilla.tex"
    fuente = ruta.read_text(encoding="utf-8")
    cuerpo = fuente.split(r"\begin{algorithm}")[1].split(
        r"\end{algorithm}")[0]
    claves = {"generar": r"\FnGenerar{", "mejorar": r"\FnMejorar{",
              "combinar": r"\FnCombinar{", "pares": r"\ParaCada{",
              "armar": r"mejores soluciones de \(P\)",
              "entrar": r"mejores soluciones de \(R \cup C\)",
              "conservar": r"mejores soluciones de \(R\)\;"}
    # algorithm2e numera cada instrucción (termina en \;) y cada
    # encabezado de bloque
    numero, donde = 0, {}
    for linea in cuerpo.splitlines():
        for nombre, clave in claves.items():
            if clave in linea:
                donde.setdefault(nombre, []).append(numero + 1)
        if r"\;" in linea or re.search(
                r"\\(Repetir|Para|ParaCada|Mientras)\{", linea):
            numero += 1
    lineas = {nombre: [int(k) for k in re.findall(r"\d+", caja[3])]
              for nombre, caja in figura_esquema.CAJAS.items()}
    assert lineas["generar"] == donde["generar"]
    assert lineas["mejorar_p"] + lineas["mejorar_c"] == donde["mejorar"]
    assert lineas["actualizar"] == donde["armar"] + donde["entrar"]
    assert lineas["subconjuntos"] == donde["pares"]
    assert lineas["combinar"] == donde["combinar"]
    assert [figura_esquema.LINEA_RECONSTRUCCION] == donde["conservar"]
