"""Pruebas del capítulo 14: enjambre de partículas, colonias de
hormigas, búsqueda armónica y ubicación de centros.

``mh.ubicacion``: el costo se compara con su definición, Weiszfeld con
el cruce de las diagonales y con una malla fina, y la heurística de
Cooper con la enumeración de todas las particiones en instancias
pequeñas. ``mh.enjambre``: la constricción, los vecindarios, el
movimiento y sus bordes, y el PSO en la esfera. ``mh.hormigas``: las
probabilidades, la ruleta, la feromona y el MAX-MIN Ant System frente
a la enumeración. ``mh.armonica``: la búsqueda armónica y la
estrategia evolutiva (mu + 1) evalúan exactamente los mismos puntos.

Al final, lo que el texto dice de sus ejemplos a mano y una corrida
del experimento, que coincide con su archivo.
"""

import itertools
import math
import random

import numpy as np
import pytest

from cap09.experimento import leer
from cap14 import ejemplos, experimento, figura_velocidad
from mh import armonica as hs
from mh import enjambre as en
from mh import hormigas as ho
from mh import ubicacion as ub
from mh.aleatorio import crear_generador_np
from mh.busqueda_local import Registro
from mh.tabu import por_evaluaciones
from mh.trayectorias import por_iteraciones
from mh.tsp import (
    descenso_2opt_rapido,
    enumerar_ciclos,
    listas_candidatos,
    longitud_ciclo,
)


def instancia(n: int, semilla: int, grupos: int = 3):
    """Clientes en grupos, de la receta del experimento."""
    return ub.clientes_en_grupos(n, grupos, crear_generador_np(semilla))


# --- mh.ubicacion -----------------------------------------------------

@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_el_costo_es_la_definicion_y_cuenta_n_por_p(semilla):
    puntos, pesos = instancia(15, semilla)
    centros = crear_generador_np(semilla + 10).uniform(0, 100, (4, 2))
    registro = Registro()
    valor = ub.costo(centros, puntos, pesos, registro)
    esperado = sum(w * min(math.dist(a, y) for y in centros)
                   for a, w in zip(puntos, pesos))
    assert valor == pytest.approx(esperado)
    assert registro.evaluaciones == 15 * 4
    cercano, f = ub.asignar(centros, puntos, pesos)
    assert f == pytest.approx(esperado)
    for a, k in zip(puntos, cercano):
        assert math.dist(a, centros[k]) == pytest.approx(
            min(math.dist(a, y) for y in centros))


def test_asignar_desempata_por_el_menor_indice():
    puntos = np.array([[0.0, 0.0], [10.0, 0.0]])
    centros = np.array([[5.0, 1.0], [5.0, -1.0]])
    cercano, _ = ub.asignar(centros, puntos, np.ones(2))
    assert list(cercano) == [0, 0]


def test_vector_y_centros_ida_y_vuelta():
    z = np.arange(6.0)
    centros = ub.como_centros(z, 3)
    assert centros.tolist() == [[0, 1], [2, 3], [4, 5]]
    assert ub.como_vector(centros).tolist() == z.tolist()


def es_convexo(puntos: np.ndarray) -> bool:
    """Si los giros entre lados consecutivos tienen todos el mismo
    signo."""
    giros = []
    for k in range(len(puntos)):
        p, q, r = (puntos[(k + i) % len(puntos)] for i in range(3))
        giros.append((q[0] - p[0]) * (r[1] - q[1])
                     - (q[1] - p[1]) * (r[0] - q[0]))
    return all(g > 0 for g in giros) or all(g < 0 for g in giros)


@pytest.mark.parametrize("semilla", range(5))
def test_con_cuatro_puntos_el_optimo_es_el_cruce_de_diagonales(semilla):
    """Para los vértices de un cuadrilátero convexo con pesos iguales,
    la mediana es el cruce de las diagonales (ejercicio del texto)."""
    rng = crear_generador_np(semilla)
    while True:  # se sortea hasta que el cuadrilátero sea convexo
        angulos = np.sort(rng.uniform(0, 2 * math.pi, 4))
        radios = rng.uniform(20, 60, 4)
        puntos = np.array([[r * math.cos(t), r * math.sin(t)]
                           for r, t in zip(radios, angulos)])
        if es_convexo(puntos):
            break
    a, b, c, d = puntos
    optimo = ub.weiszfeld(puntos, np.ones(4), tolerancia=1e-11,
                          max_pasos=100_000)
    cruce = ejemplos.cruce_de_diagonales(a, b, c, d)
    assert np.allclose(optimo, cruce, atol=1e-5)


@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_el_paso_de_weiszfeld_no_empeora(semilla):
    puntos, pesos = instancia(12, semilla, grupos=2)
    rng = crear_generador_np(semilla)
    for _ in range(50):
        y = rng.uniform(0, 100, 2)
        nuevo = ub.paso_weiszfeld(y, puntos, pesos)
        assert (ub.costo(nuevo, puntos, pesos)
                <= ub.costo(y, puntos, pesos) + 1e-9)


@pytest.mark.parametrize("semilla", [1, 2])
def test_weiszfeld_no_pierde_contra_una_malla_fina(semilla):
    puntos, pesos = instancia(10, semilla, grupos=2)
    y = ub.weiszfeld(puntos, pesos, tolerancia=1e-9, max_pasos=10_000)
    xs = np.linspace(0, 100, 201)
    malla = min(ub.costo(np.array([a, b]), puntos, pesos)
                for a in xs for b in xs)
    assert ub.costo(y, puntos, pesos) <= malla + 1e-9


def test_weiszfeld_desde_un_cliente_parte_del_centroide():
    puntos = np.array([[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]])
    pesos = np.ones(3)
    desde_cliente = ub.weiszfeld(puntos, pesos, puntos[0])
    assert np.allclose(desde_cliente, ub.weiszfeld(puntos, pesos))
    assert np.all(np.isfinite(desde_cliente))


def test_un_cliente_solo_atrae_a_su_centro():
    puntos, pesos = np.array([[3.0, 7.0]]), np.array([5.0])
    assert np.allclose(ub.weiszfeld(puntos, pesos, np.zeros(2)),
                       puntos[0])


def mejor_por_enumeracion(puntos, pesos, p):
    """Óptimo del problema de Weber con p centros: cada partición de
    los clientes en p grupos no vacíos, con cada centro en su mediana
    (n pequeño)."""
    n = len(puntos)
    mejor = math.inf
    for etiquetas in itertools.product(range(p), repeat=n - 1):
        grupo = np.array((0,) + etiquetas)  # el cliente 0, al grupo 0
        if len(set(grupo)) < p:
            continue
        valor = sum(
            ub.costo(ub.weiszfeld(puntos[grupo == k], pesos[grupo == k],
                                  tolerancia=1e-9, max_pasos=10_000),
                     puntos[grupo == k], pesos[grupo == k])
            for k in range(p))
        mejor = min(mejor, valor)
    return mejor


@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_cooper_no_mejora_el_optimo_por_enumeracion(semilla):
    """Ninguna salida de Cooper baja del óptimo (lo que delataría un
    error en el costo), y el mejor de los arranques desde pares de
    clientes llega a él en estas instancias chicas."""
    puntos, pesos = instancia(8, semilla, grupos=2)
    optimo = mejor_por_enumeracion(puntos, pesos, 2)
    valores = []
    for i, j in itertools.combinations(range(8), 2):
        _, valor = ub.cooper(puntos[[i, j]], puntos, pesos,
                             tolerancia=1e-9)
        assert valor >= optimo - 1e-6
        valores.append(valor)
    assert min(valores) == pytest.approx(optimo, rel=1e-6)


@pytest.mark.parametrize("semilla", [1, 2, 3, 4])
def test_cooper_no_empeora_y_termina_en_un_punto_fijo(semilla):
    puntos, pesos = instancia(60, semilla, grupos=5)
    rng = crear_generador_np(semilla)
    inicio = rng.uniform(0, 100, (5, 2))
    centros, valor = ub.cooper(inicio, puntos, pesos)
    assert valor <= ub.costo(inicio, puntos, pesos)
    assert valor == pytest.approx(ub.costo(centros, puntos, pesos))
    cercano, _ = ub.asignar(centros, puntos, pesos)
    assert len(set(cercano.tolist())) == 5  # ningún centro vacío
    otra, _ = ub.cooper(centros, puntos, pesos)
    assert np.allclose(otra, centros, atol=1e-2)


def test_cooper_con_todos_los_centros_en_el_mismo_lugar():
    puntos, pesos = instancia(30, 7)
    inicio = np.repeat(puntos[:1], 4, axis=0)
    centros, valor = ub.cooper(inicio, puntos, pesos)
    cercano, _ = ub.asignar(centros, puntos, pesos)
    assert math.isfinite(valor)
    assert len(set(cercano.tolist())) == 4


def test_reubicar_no_deja_vacio_a_otro_centro():
    """El cliente más costoso es el único del centro 1: el centro vacío
    debe tomar otro."""
    puntos = np.array([[0.0, 0], [1, 0], [2, 0], [100, 0]])
    pesos = np.array([1.0, 1, 1, 50])
    centros = np.array([[1.0, 0], [90, 0], [50, 50]])
    cercano = np.array([0, 0, 0, 1])
    ub.reubicar_vacio(centros, puntos, pesos, cercano)
    assert sorted(set(cercano.tolist())) == [0, 1, 2]


def test_con_un_centro_cooper_es_weiszfeld():
    puntos, pesos = instancia(20, 3)
    centros, _ = ub.cooper(np.zeros((1, 2)), puntos, pesos)
    assert np.allclose(centros[0], ub.weiszfeld(puntos, pesos),
                       atol=1e-2)


def test_la_instancia_se_repite_y_queda_en_el_cuadrado():
    a, wa = instancia(200, 4, grupos=12)
    b, wb = instancia(200, 4, grupos=12)
    assert np.array_equal(a, b) and np.array_equal(wa, wb)
    assert a.min() >= 0 and a.max() <= 100
    assert set(wa.tolist()) <= set(range(1, 11))


# --- mh.enjambre ------------------------------------------------------

def test_constriccion_de_clerc_y_kennedy():
    assert en.constriccion() == pytest.approx(0.72984, abs=1e-5)
    assert en.PHI == pytest.approx(1.49618, abs=1e-5)
    with pytest.raises(ValueError):
        en.constriccion(4.0)


def test_mejores_del_vecindario():
    valores = np.array([5.0, 1.0, 3.0, 1.0, 9.0])
    globales = en.mejores_del_vecindario(valores, "global")
    assert globales.tolist() == [1] * 5
    # anillo: {4,0,1}, {0,1,2}, {1,2,3}, {2,3,4}, {3,4,0}
    assert en.mejores_del_vecindario(valores, "anillo").tolist() == [
        1, 1, 1, 3, 3]
    with pytest.raises(ValueError):
        en.mejores_del_vecindario(valores, "estrella")


def test_mover_sigue_las_ecuaciones_y_respeta_la_caja():
    x = np.array([[1.0, 1.0]])
    v = np.array([[2.0, -1.0]])
    b = np.array([[3.0, 1.0]])
    g = np.array([[1.0, 5.0]])
    u1, u2 = np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]])
    nx, nv = en.mover(x, v, b, g, u1, u2, 0.5, 2.0, 2.0,
                      np.array([0.0, 0.0]), np.array([10.0, 3.0]))
    # v = 0.5 (2, -1) + 2(0.5)(2, 0) + 2(0.5)(0, 4) = (3, 3.5)
    # x = (4, 4.5): la segunda coordenada sale de la caja
    assert nx.tolist() == [[4.0, 3.0]]
    assert nv.tolist() == [[3.0, 0.0]]


def esfera(z: np.ndarray) -> float:
    return float(np.sum(z * z))


def test_pso_minimiza_la_esfera_y_se_repite():
    lo, hi = [-5.0] * 5, [5.0] * 5
    a = en.pso(esfera, lo, hi, 20, por_iteraciones(150),
               crear_generador_np(3))
    b = en.pso(esfera, lo, hi, 20, por_iteraciones(150),
               crear_generador_np(3))
    assert a[1] < 1e-4
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]


@pytest.mark.parametrize("vecindario", ["global", "anillo"])
def test_pso_devuelve_lo_mejor_que_evaluo(vecindario):
    vistos = []

    def f(z):
        vistos.append((float(np.sum(np.abs(z - 1))), z.copy()))
        return vistos[-1][0]

    mejor, valor = en.pso(f, [-3.0] * 3, [3.0] * 3, 6,
                          por_iteraciones(20), crear_generador_np(1),
                          vecindario=vecindario)
    assert valor == min(v for v, _ in vistos)
    assert len(vistos) == 6 * 21
    assert all(np.all(np.abs(z) <= 3) for _, z in vistos)
    assert f(mejor) == valor


def test_pso_con_mejora_guarda_las_posiciones_mejoradas():
    """Con ``mejorar`` (lamarckiano), la posición de cada partícula es
    la que devuelve la búsqueda local."""
    def redondear(z):
        z = np.round(z)
        return z, esfera(z)

    traza: list = []
    en.pso(esfera, [-4.0] * 2, [4.0] * 2, 5, por_iteraciones(3),
           crear_generador_np(2), mejorar=redondear, traza=traza)
    for t in traza:
        assert np.array_equal(t["x"], np.round(t["x"]))


def test_menor_valor_de_posicion():
    assert en.menor_valor_de_posicion([0.8, -0.3, 1.2, 0.1, -1.0]) == [
        4, 1, 3, 0, 2]
    assert en.menor_valor_de_posicion([0.5, 0.5, 0.1]) == [2, 0, 1]


# --- mh.hormigas ------------------------------------------------------

def test_probabilidades_y_ruleta():
    d = ejemplos.leer_tsplib(ejemplos.RUTA_TSP5).distancias
    eta = ho.visibilidad(d)
    tau = [[1.0] * 5 for _ in range(5)]
    tau[0][2] = tau[2][0] = 3.0
    probs = ho.probabilidades(0, [1, 2, 4], tau, eta, 1.0, 2.0)
    pesos = [1 / 24 ** 2, 3 / 24 ** 2, 1 / 23 ** 2]
    assert probs == pytest.approx([w / sum(pesos) for w in pesos])
    assert ho.elegir_ruleta([0.2, 0.5, 0.3], 0.0) == 0
    assert ho.elegir_ruleta([0.2, 0.5, 0.3], 0.2) == 1
    assert ho.elegir_ruleta([0.2, 0.5, 0.3], 0.6999) == 1
    assert ho.elegir_ruleta([0.2, 0.5, 0.3], 0.9999999) == 2


@pytest.mark.parametrize("con_candidatos", [False, True])
def test_cada_hormiga_construye_una_permutacion(con_candidatos):
    rng = random.Random(4)
    n = 12
    d = [[0 if i == j else abs(i - j) + (i * j) % 7 for j in range(n)]
         for i in range(n)]
    tau = [[1.0] * n for _ in range(n)]
    candidatos = listas_candidatos(d, 3) if con_candidatos else None
    for _ in range(30):
        ciclo = ho.construir(n, tau, ho.visibilidad(d), 1.0, 2.0, rng,
                             candidatos=candidatos)
        assert sorted(ciclo) == list(range(n))


def test_la_feromona_se_evapora_se_deposita_y_se_recorta():
    n = 4
    tau = [[1.0] * n for _ in range(n)]
    tau[0][2] = tau[2][0] = 0.001
    ho.actualizar_feromona(tau, [0, 1, 2, 3], 10.0, 0.5, 0.05, 0.55)
    assert tau[0][1] == pytest.approx(0.55)  # 0.5 + 0.1, recortado
    assert tau[1][3] == pytest.approx(0.5)  # solo evaporación
    assert tau[0][2] == pytest.approx(0.05)  # recortado por abajo
    assert all(tau[i][j] == tau[j][i] for i in range(n)
               for j in range(n))
    assert ho.limites(100.0, 0.02, 50) == pytest.approx((0.005, 0.5))


def test_mmas_halla_el_optimo_del_ejemplo_de_cinco_ciudades():
    d = ejemplos.leer_tsplib(ejemplos.RUTA_TSP5).distancias
    ciclo, valor = ho.mmas(d, 3, por_iteraciones(5), random.Random(2))
    assert valor == 77 == longitud_ciclo(ciclo, d)


@pytest.mark.parametrize("semilla", [1, 2])
def test_mmas_con_2opt_llega_al_optimo_de_ocho_ciudades(semilla):
    rng = random.Random(semilla)
    pts = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(8)]
    d = [[math.dist(a, b) for b in pts] for a in pts]
    optimo = min(longitud_ciclo(c, d) for c in enumerar_ciclos(8))
    candidatos = listas_candidatos(d, 5)
    ciclo, valor = ho.mmas(
        d, 5, por_iteraciones(10), random.Random(semilla),
        mejorar=lambda c: descenso_2opt_rapido(c, d, candidatos))
    assert valor == pytest.approx(optimo)
    assert valor == pytest.approx(longitud_ciclo(ciclo, d))


def test_la_traza_del_mmas_respeta_los_limites():
    d = ejemplos.leer_tsplib(ejemplos.RUTA_TSP5).distancias
    traza: list = []
    ho.mmas(d, 2, por_iteraciones(6), random.Random(3), rho=0.3,
            traza=traza)
    for t in traza:
        tau_min, tau_max = t["limites"]
        assert all(tau_min - 1e-15 <= x <= tau_max + 1e-15
                   for fila in t["tau"] for x in fila)


# --- mh.armonica ------------------------------------------------------

@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_la_busqueda_armonica_es_una_ee_mu_mas_uno(semilla):
    """Con los mismos parámetros y la misma semilla, las dos versiones
    evalúan exactamente los mismos puntos, en el mismo orden."""
    def grabadora(lista):
        def f(z):
            lista.append(z.copy())
            return float(np.sum((z - 0.3) ** 2) + np.sum(np.sin(5 * z)))
        return f

    lo, hi = [-2.0] * 4, [2.0] * 4
    a, b = [], []
    ra = hs.busqueda_armonica(grabadora(a), lo, hi, 6, 0.9, 0.3, 0.05,
                              por_iteraciones(300),
                              crear_generador_np(semilla))
    rb = hs.ee_mu_mas_uno(grabadora(b), lo, hi, 6, 0.9, 0.3, 0.05,
                          por_iteraciones(300),
                          crear_generador_np(semilla))
    assert len(a) == len(b) == 306
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert np.array_equal(ra[0], rb[0]) and ra[1] == rb[1]


def test_sin_mutacion_ni_reinicio_solo_se_recombina():
    """Con p_rec = 1 y p_mut = 0, cada coordenada del hijo es la de
    algún padre."""
    rng = crear_generador_np(5)
    poblacion = rng.uniform(0, 1, (4, 6))
    lo, hi = np.zeros(6), np.ones(6)
    for _ in range(50):
        y = hs.hijo(poblacion, lo, hi, 1.0, 0.0, np.full(6, 0.1), rng)
        for j in range(6):
            assert y[j] in poblacion[:, j]


def test_la_ee_respeta_la_caja_y_no_empeora():
    vistos: list = []

    def f(z):
        vistos.append(float(esfera(z - 1)))
        assert np.all((z >= -1) & (z <= 2))
        return vistos[-1]

    _, valor = hs.ee_mu_mas_uno(f, [-1.0] * 3, [2.0] * 3, 5, 0.9, 0.5,
                                0.1, por_iteraciones(200),
                                crear_generador_np(1))
    assert valor == min(vistos)


# --- los ejemplos a mano ----------------------------------------------

def test_ejemplo_14_1_la_traza_del_pso():
    traza, inicial, valores = ejemplos.traza_pso()
    km, puntos, pesos = ejemplos.datos_pso()
    assert [km[c] for c in ejemplos.INICIALES] == [(60, 219), (5, -29),
                                                   (88, -110)]
    uno = traza[0]
    # la partícula 1 es la mejor al inicio: no se mueve
    assert np.array_equal(uno["x"][0], inicial[0])
    # partícula 2, iteración 1: v = phi2 U2 (g - x), pues v = 0 y b = x
    esperado = ejemplos.PHI * uno["u2"][1] * (inicial[0] - inicial[1])
    assert np.allclose(uno["v"][1], esperado)
    assert np.allclose(uno["x"][1], inicial[1] + esperado)
    for t in traza:
        for x, fx in zip(t["x"], t["fx"]):
            assert fx == pytest.approx(ub.costo(x, puntos, pesos))
        assert np.all(t["fb"] <= t["fx"] + 1e-12)
    assert [round(min(t["fb"]), 1) for t in traza] == [586.7, 561.7]


def test_ejemplo_14_2_las_hormigas():
    primera = ejemplos.traza_hormigas()[0]
    pasos = primera["pasos"]
    ciclos = [c for c, _ in primera["ciclos"]]
    esperados = ["ABDECA", "ACEBDA"]
    assert [ejemplos.letras(c) for c in ciclos] == [
        "-".join(rf"\({x}\)" for x in e) for e in esperados]
    d = ejemplos.leer_tsplib(ejemplos.RUTA_TSP5).distancias
    # desde A, con la feromona inicial igual, p es proporcional a 1/c^2
    _, libres, probs, _, _ = pasos[0][0]
    pesos = [1 / d[0][j] ** 2 for j in libres]
    assert probs == pytest.approx([w / sum(pesos) for w in pesos])
    assert primera["mejor"][1] == 77


def test_el_script_de_los_ejemplos_corre_y_sus_tablas_estan():
    ejemplos.main()  # sus assert comprueban lo que afirma el texto
    carpeta = ejemplos.carpeta_tablas(14)
    cifras = (carpeta / "ejemplos_cifras.tex").read_text("utf-8")
    assert r"\def\cifraPsoEjCruceX{133.53}" in cifras
    assert r"\def\cifraPsoEjAcoHUnoL{83}" in cifras
    assert r"\def\cifraPsoEjSpvOrden{5, 2, 4, 1 y 3}" in cifras
    for nombre in ("ciudades", "pso_traza", "hormigas"):
        assert (carpeta / f"{nombre}.tex").exists()
    assert (ejemplos.carpeta_figuras(14) / "pso_mano.pdf").exists()


# --- el experimento (sección 14.5) ------------------------------------

@pytest.mark.parametrize("tarea", [("pso", 3, 2), ("armonica", 5, 7)])
def test_una_corrida_del_experimento_coincide_con_el_csv(tarea):
    """Una corrida da la fila guardada en cap14/resultados."""
    clave, k, semilla = tarea
    fila = experimento.correr((clave, k, semilla,
                               experimento.PRESUPUESTO))
    guardada = next(f for f in leer(experimento.CSV_CORRIDAS)
                    if (f["configuracion"], f["instancia"],
                        f["semilla"]) == (clave, str(k), str(semilla)))
    assert [str(v) for v in fila] == list(guardada.values())
    assert int(guardada["distancias"]) >= experimento.PRESUPUESTO
    curva = [float(v) for v in guardada["curva"].split()]
    assert len(curva) == experimento.PUNTOS
    assert curva == sorted(curva, reverse=True)
    assert curva[-1] == pytest.approx(float(fila[3]), abs=1e-4)


def test_la_mejor_solucion_guardada_vale_lo_que_dice():
    """Los centros guardados de cada corrida dan su valor."""
    for f in leer(experimento.CSV_CORRIDAS)[::37]:
        puntos, pesos = experimento.instancia(int(f["instancia"]))
        z = np.array(f["centros"].split(), dtype=float)
        valor = ub.costo(ub.como_centros(z, experimento.P), puntos, pesos)
        assert valor == pytest.approx(float(f["mejor"]), abs=0.05)


def test_las_cifras_del_experimento_salen_del_csv():
    filas = leer(experimento.CSV_CORRIDAS)
    assert len(filas) == len(experimento.CONFIGURACIONES) * 100
    for clave in experimento.CONFIGURACIONES:
        gaps = experimento.gaps_de(clave)
        assert all(g >= 0 for lista in gaps.values() for g in lista)
    cifras = (experimento.carpeta_tablas(14)
              / "experimento_cifras.tex").read_text("utf-8")
    fila = experimento.fila_de("pso_cooper")
    assert rf"\def\cifraPsoExpPsoCoopGap{{{fila[2]:.3f}}}" in cifras
    assert rf"\def\cifraPsoExpPsoCoopLlegan{{{fila[5]}}}" in cifras


def test_lo_que_dice_el_texto_del_experimento():
    """Las frases de la sección 14.5 que no son cifras."""
    filas = {c: experimento.fila_de(c)
             for c in experimento.CONFIGURACIONES}
    promedio = {c: f[2] for c, f in filas.items()}
    desv = {c: f[3] for c, f in filas.items()}
    # PSO + Cooper es el mejor; el PSO solo, el de mayor desviación
    assert min(promedio, key=promedio.get) == "pso_cooper"
    assert max(desv, key=desv.get) == "pso"
    # sin búsqueda local, la búsqueda armónica no llega nunca, el PSO sí
    assert filas["armonica"][5] == 0 < filas["pso"][5]
    # con Cooper, los tres quedan por debajo del 0.1 %
    for c in ("cooper", "pso_cooper", "armonica_cooper"):
        assert promedio[c] < 0.1
    assert experimento.cifras_de_las_largas()["LargaMejora"] == 0


def test_el_presupuesto_se_cuenta_en_distancias():
    corrida = experimento.Corrida(1, presupuesto=10 ** 9)
    corrida.costo(np.zeros(2 * experimento.P))
    assert corrida.registro.evaluaciones == experimento.N * experimento.P
    parada = por_evaluaciones(corrida.registro, 2000)
    assert parada(0)


def test_terminos_de_la_figura_de_la_velocidad():
    """Figura 14.1: los tres términos suman la velocidad de
    ``mover``; la inercia acorta la velocidad anterior, y cada
    atracción cae dentro de su rectángulo, que pasa de la meta."""
    fv = figura_velocidad
    inercia, hacia_b, hacia_g = fv.terminos()
    nueva_x, nueva_v = en.mover(fv.X, fv.V, fv.B, fv.G, fv.U1, fv.U2,
                                en.OMEGA, en.PHI, en.PHI, *fv.CAJA)
    assert nueva_v == pytest.approx(inercia + hacia_b + hacia_g)
    assert nueva_x == pytest.approx(fv.X + nueva_v)
    assert len(fv.X) == 2 and 0 < en.OMEGA < 1 < en.PHI
    assert inercia == pytest.approx(en.OMEGA * fv.V)
    for termino, meta in ((hacia_b, fv.B), (hacia_g, fv.G)):
        parte = termino / (en.PHI * (meta - fv.X))
        assert np.all((0 < parte) & (parte < 1))
