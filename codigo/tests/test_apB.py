"""Pruebas del apéndice B: los modelos exactos de mh.exactos con
HiGHS, contra la enumeración, la fuerza bruta, Held y Karp y
cvrp_exacto, en instancias pequeñas."""

import math
import re
from itertools import combinations, permutations

import numpy as np
import pytest

from apB import RESULTADOS, TABLAS
from apB.recubrimiento import recubrimiento_highs
from cap04.datos import ciudades_ecuador
from cap04.ejemplo_ciudades import RADIO
from mh.aleatorio import crear_generador
from mh.conjuntos import (
    costo,
    es_recubrimiento,
    matriz_cobertura,
    optimo_enumeracion,
)
from mh.exactos import (
    Modelo,
    agregar_subciclo,
    capacidad_violada,
    cota_dfj,
    cota_mtz,
    cvrp_dos_indices,
    flow_shop_posicional,
    modelo_dos_indices,
    modelo_grados,
    subciclo_violado,
    tsp_dfj,
    tsp_mtz,
)
from mh.experimentos import entero_latex
from mh.flowshop import es_permutacion, makespan
from mh.instancias import InstanciaCVRP
from mh.tsp import es_ciclo_valido, held_karp, longitud_ciclo
from mh.vrp import costo_solucion, cvrp_exacto, es_factible


def puntos_al_azar(semilla: int, n: int) -> list[tuple[int, int]]:
    rng = crear_generador(semilla)
    return [(rng.randint(0, 100), rng.randint(0, 100)) for _ in range(n)]


def distancias_simetricas(semilla: int, n: int) -> list[list[int]]:
    puntos = puntos_al_azar(semilla, n)
    return [[round(math.dist(p, q)) for q in puntos] for p in puntos]


def tsp_fuerza_bruta(d) -> float:
    """Ciclo más corto, también si d no es simétrica."""
    n = len(d)
    return min(longitud_ciclo([0, *resto], d)
               for resto in permutations(range(1, n)))


# ---------------------------------------------------------------------
# El modelo y el Código B.1
# ---------------------------------------------------------------------

def test_modelo_pequeno_a_mano():
    # max x0 + x1 con 2 x0 + 2 x1 <= 3, enteras: el óptimo es 1, y la
    # relajación lineal da 1.5
    modelo = Modelo(2)
    modelo.costos[:] = -1
    modelo.enteras[:] = 1
    modelo.restriccion([(0, 2.0), (1, 2.0)], -np.inf, 3)
    entera = modelo.resolver()
    assert entera.optimo and entera.valor == pytest.approx(-1)
    assert modelo.resolver(relajacion=True).valor == pytest.approx(-1.5)


def test_modelo_infactible():
    modelo = Modelo(1)
    modelo.cota_sup[:] = 1
    modelo.restriccion([(0, 1.0)], 2, np.inf)
    with pytest.raises(ValueError):
        modelo.resolver()


@pytest.mark.parametrize("semilla", range(5))
def test_recubrimiento_igual_a_la_enumeracion(semilla):
    rng = crear_generador(semilla)
    m, n = 7, 9
    a = [[int(rng.random() < 0.35) for _ in range(n)] for _ in range(m)]
    for fila in a:
        fila[rng.randrange(n)] = 1  # cada elemento en algún conjunto
    c = [rng.randint(1, 9) for _ in range(n)]
    elegidos, valor = recubrimiento_highs(a, c)
    x = [int(j in elegidos) for j in range(n)]
    _, optimo = optimo_enumeracion(a, c, es_recubrimiento)
    assert es_recubrimiento(x, a)
    assert valor == pytest.approx(optimo) == costo(x, c)


def test_recubrimiento_de_las_nueve_ciudades():
    _, _, km = ciudades_ecuador()
    a = matriz_cobertura(km, RADIO)
    elegidos, valor = recubrimiento_highs(a, [1] * len(km))
    optimos, optimo = optimo_enumeracion(a, [1] * len(km),
                                         es_recubrimiento)
    assert valor == optimo == 3
    assert [int(j in elegidos) for j in range(len(km))] in optimos


# ---------------------------------------------------------------------
# El agente viajero
# ---------------------------------------------------------------------

@pytest.mark.parametrize("semilla", range(6))
def test_dfj_igual_a_held_karp(semilla):
    n = 5 + semilla
    d = distancias_simetricas(semilla, n)
    r = tsp_dfj(d)
    assert r.optimo and es_ciclo_valido(r.solucion, n)
    assert r.valor == longitud_ciclo(r.solucion, d) == held_karp(d)[1]
    assert r.cota == pytest.approx(r.valor)
    assert r.rondas == len(r.traza)
    assert r.desigualdades == sum(len(p) for _, p in r.traza[:-1])


def test_dfj_rondas_crecen_y_la_ultima_es_un_ciclo():
    _, _, km = ciudades_ecuador()
    r = tsp_dfj(km)
    valores = [v for v, _ in r.traza]
    assert valores == sorted(valores)  # cada ronda agrega restricciones
    for _, partes in r.traza[:-1]:
        assert len(partes) > 1
        assert sorted(c for S in partes for c in S) == list(range(9))
        assert all(len(S) >= 3 for S in partes)
    assert r.traza[-1][1] == [list(range(9))]
    assert r.valor == held_karp(km)[1] == 1721


@pytest.mark.parametrize("semilla", range(4))
def test_mtz_asimetrico_igual_a_la_fuerza_bruta(semilla):
    rng = crear_generador(semilla)
    n = 6
    d = [[0 if i == j else rng.randint(1, 50) for j in range(n)]
         for i in range(n)]
    r = tsp_mtz(d)
    assert r.optimo and es_ciclo_valido(r.solucion, n)
    assert r.valor == longitud_ciclo(r.solucion, d) == tsp_fuerza_bruta(d)


@pytest.mark.parametrize("semilla", range(4))
def test_separacion_exacta_de_subciclos(semilla):
    """subciclo_violado encuentra un S violado si y solo si existe, en
    las soluciones fraccionarias de las rondas de cota_dfj."""
    n = 7
    d = distancias_simetricas(10 + semilla, n)
    modelo, aristas = modelo_grados(d)
    for _ in range(50):
        x = modelo.resolver(relajacion=True).x

        def exceso(S):
            dentro = sum(x[k] for k, (i, j) in enumerate(aristas)
                         if i in S and j in S)
            return dentro - (len(S) - 1)
        hay = any(exceso(set(S)) > 1e-6
                  for t in range(2, n - 1)
                  for S in combinations(range(n), t))
        S = subciclo_violado(x, aristas, n)
        assert (S is not None) == hay
        if S is None:
            break
        assert exceso(set(S)) > 1e-6
        agregar_subciclo(modelo, aristas, S)
    else:
        pytest.fail("la separación no terminó")


@pytest.mark.parametrize("semilla", range(4))
def test_cotas_no_superan_el_optimo(semilla):
    n = 8
    d = distancias_simetricas(20 + semilla, n)
    optimo = held_karp(d)[1]
    lp_dfj, _ = cota_dfj(d)
    assert cota_mtz(d) <= lp_dfj + 1e-6 <= optimo + 2e-6


def test_limite_de_tiempo_da_una_cota():
    d = distancias_simetricas(3, 40)
    r = tsp_dfj(d, limite=0.0)
    assert not r.optimo and r.solucion is None and r.valor is None
    completo = tsp_dfj(d)
    assert completo.optimo and r.cota <= completo.valor


# ---------------------------------------------------------------------
# El ruteo de vehículos
# ---------------------------------------------------------------------

def instancia_cvrp(semilla: int, clientes: int = 6) -> InstanciaCVRP:
    rng = crear_generador(semilla)
    puntos = [(rng.randint(0, 50), rng.randint(0, 50))
              for _ in range(clientes + 1)]
    d = [[round(math.dist(p, q)) for q in puntos] for p in puntos]
    demandas = [0, *[rng.randint(1, 9) for _ in range(clientes)]]
    return InstanciaCVRP("prueba", puntos, demandas, 15, d)


@pytest.mark.parametrize("semilla", range(5))
def test_dos_indices_igual_a_cvrp_exacto(semilla):
    inst = instancia_cvrp(semilla)
    r = cvrp_dos_indices(inst)
    _, optimo, _ = cvrp_exacto(inst)
    assert r.optimo and es_factible(r.solucion, inst)
    assert r.valor == costo_solucion(r.solucion, inst.distancias)
    assert r.valor == pytest.approx(optimo)


def test_dos_indices_con_pocos_vehiculos():
    inst = instancia_cvrp(7)
    minimo = math.ceil(sum(inst.demandas) / inst.capacidad)
    r = cvrp_dos_indices(inst, max_vehiculos=minimo)
    libre = cvrp_dos_indices(inst)
    assert r.optimo and len(r.solucion) <= minimo
    assert es_factible(r.solucion, inst, minimo)
    assert r.valor >= libre.valor - 1e-9


def test_capacidad_violada_en_una_ruta_cargada():
    inst = instancia_cvrp(1)
    modelo, aristas = modelo_dos_indices(inst)
    indice = {e: k for k, e in enumerate(aristas)}
    x = np.zeros(len(aristas))
    ruta = [0, 1, 2, 3, 4, 5, 6, 0]  # todos en un vehículo
    for a, b in zip(ruta, ruta[1:]):
        x[indice[(min(a, b), max(a, b))]] = 1
    violados = capacidad_violada(x, aristas, inst)
    total = sum(inst.demandas)
    assert (violados == [list(range(1, 7))]) == (total > 15)


# ---------------------------------------------------------------------
# El flow shop
# ---------------------------------------------------------------------

@pytest.mark.parametrize("semilla", range(5))
def test_posicional_igual_a_la_fuerza_bruta(semilla):
    rng = crear_generador(semilla)
    m, n = 3, 5
    p = [[rng.randint(1, 20) for _ in range(n)] for _ in range(m)]
    r = flow_shop_posicional(p)
    assert r.optimo and es_permutacion(r.solucion, n)
    assert r.valor == makespan(r.solucion, p)
    assert r.valor == min(makespan(list(s), p)
                          for s in permutations(range(n)))


# ---------------------------------------------------------------------
# Las cifras y tablas del apéndice
# ---------------------------------------------------------------------

def leer_cifras(nombre: str) -> dict[str, str]:
    texto = (TABLAS / nombre).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\cifra(\w+)\{(.*)\}", texto))


def scipy_del_libro() -> bool:
    """Indica si scipy es la versión que produjo las salidas del
    libro (Tabla A.1).

    Los nodos que explora HiGHS cambian con la versión de scipy
    (sección B.2); los óptimos y las demás cifras, no.
    """
    from importlib.metadata import version

    from apA.versiones import leer_entornos
    libro = leer_entornos().get("libro", {})
    return libro.get("scipy") == version("scipy")


def test_cifras_de_los_ejemplos_al_dia():
    from apB import ejemplos
    cifras = leer_cifras("ejemplos_cifras.tex")
    con_nodos = scipy_del_libro()
    for parte in (ejemplos.recubrimientos, ejemplos.gira_ciudades,
                  ejemplos.gasolineras, ejemplos.diez_clientes,
                  ejemplos.flow_shop_pequeno, ejemplos.cifras_largas):
        for clave, valor in parte().items():
            if clave.endswith("Nodos") and not con_nodos:
                continue
            if isinstance(valor, int):
                valor = entero_latex(valor)
            assert cifras[clave] == str(valor), clave


def test_experimento_demuestra_los_optimos_publicados():
    from cap09.experimento import leer
    filas = leer(RESULTADOS / "experimento.csv")
    assert len(filas) == 10
    for f in filas:
        publicado = int(f["publicado"])
        if f["optimo"] == "1":
            assert int(f["valor"]) == publicado, f["instancia"]
        assert float(f["cota"]) <= publicado + 1e-6
        assert (float(f["cota_mtz"]) <= float(f["cota_dfj"]) + 1e-6
                <= publicado + 2e-6)
