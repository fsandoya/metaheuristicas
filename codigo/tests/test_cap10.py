"""Pruebas del capítulo 10: recocido simulado.

Se comprueba la regla de Metropolis (y, con una cadena de cinco
estados a temperatura constante, que las visitas siguen la distribución
de Boltzmann), que el recocido devuelva la mejor solución que vio con
su valor correcto, que el perfil y la traza registren lo que dice el
Algoritmo 10.1, que con temperatura casi nula no acepte subidas y que
la temperatura inicial y el factor de enfriamiento cumplan sus
fórmulas. En el TSP, que el vecino al azar sea uno de los vecinos 2-opt
con su longitud, que todos salgan con la misma frecuencia y que el
recocido salga del óptimo local de 1854 km de las nueve ciudades.

En el torneo itinerante, que la tabla y la lista de fechas sean dos
formas del mismo calendario, que los cinco movimientos conserven la
doble vuelta y hagan lo que dicen, que la distancia y las violaciones
coincidan con las funciones del capítulo 4, y que el recocido con los
cinco movimientos encuentre el óptimo de NL4.

Al final, que los scripts del capítulo den lo que el texto dice: la
traza de la Tabla 10.1, el calendario de seis equipos de la Tabla 10.2
y los datos del ejercicio de la máquina.
"""

import copy
import math
import random
from collections import Counter

import pytest

from cap04.datos import ciudades_ecuador, distancias_mtop
from cap04.ejemplo_torneo import calendarios
from cap09.ejemplo_ils import ciclo_inicial
from cap10 import ejemplo_ciudades, ejemplo_torneo, ejercicio_maquina
from mh.busqueda_local import es_optimo_local
from mh.instancias import leer_ttp_robinx
from mh.rutas import INSTANCIAS
from mh.torneo import (
    MOVIMIENTOS,
    calendario_de,
    distancia_total,
    distancia_y_violaciones,
    es_doble_round_robin,
    fechas_gemelas,
    intercambiar_equipos,
    intercambiar_fechas,
    intercambiar_localias,
    intercambio_parcial_de_equipos,
    intercambio_parcial_de_fechas,
    metodo_del_circulo,
    movimiento_al_azar,
    rachas_excedidas,
    repeticiones,
    tabla_de,
    vecino_torneo,
    vecinos,
)
from mh.recocido import (
    factor_de_enfriamiento,
    probabilidad_de_aceptar,
    recocido,
    temperatura_inicial,
)
from mh.tsp import (
    ciclo_canonico,
    es_ciclo_valido,
    held_karp,
    invertir_tramo,
    longitud_ciclo,
    movimientos_inversion,
    vecindad_2opt,
    vecino_2opt_al_azar,
)

# ----------------------------------------------------------------------
# Un problema de juguete: cinco estados en un anillo
# ----------------------------------------------------------------------

ALTURAS = [0, 2, 1, 3, 1]


def vecino_anillo(x: int, valor: float, rng: random.Random):
    """Un paso a la izquierda o a la derecha en el anillo."""
    y = (x + rng.choice((-1, 1))) % len(ALTURAS)
    return y, ALTURAS[y]


def vecino_escalera(x: int, valor: float, rng: random.Random):
    """Sube siempre tres unidades: todas las propuestas empeoran."""
    return x + 1, valor + 3


def vecino_plano(x: int, valor: float, rng: random.Random):
    """Ningún vecino cambia el valor."""
    return x + 1, valor


# ----------------------------------------------------------------------
# La regla de Metropolis
# ----------------------------------------------------------------------

@pytest.mark.parametrize("delta", [-5, -0.1, 0])
def test_metropolis_acepta_lo_que_no_empeora(delta):
    assert probabilidad_de_aceptar(delta, 1e-9) == 1.0


@pytest.mark.parametrize("delta, temperatura", [
    (49, 100), (323, 100), (1, 0.5), (10, 1000),
])
def test_metropolis_formula(delta, temperatura):
    esperado = math.exp(-delta / temperatura)
    assert probabilidad_de_aceptar(delta, temperatura) == esperado
    assert 0 < esperado < 1


def test_metropolis_es_monotona():
    """Baja con el empeoramiento y sube con la temperatura."""
    por_delta = [probabilidad_de_aceptar(d, 50) for d in range(0, 500, 7)]
    assert por_delta == sorted(por_delta, reverse=True)
    por_t = [probabilidad_de_aceptar(100, t) for t in range(1, 500, 7)]
    assert por_t == sorted(por_t)


def test_ejemplo_del_texto():
    """Con T = 100: la subida de 49 km, 0.61; la de 323 km, 0.04."""
    assert round(probabilidad_de_aceptar(49, 100), 2) == 0.61
    assert round(probabilidad_de_aceptar(323, 100), 2) == 0.04


def test_distribucion_de_boltzmann():
    """A temperatura constante y con propuestas simétricas, la
    fracción del tiempo en cada estado es proporcional a e^(-f/T)."""
    temperatura, pasos = 1.5, 200_000
    traza: list = []
    recocido(0, ALTURAS[0], vecino_anillo, temperatura, 1.0, pasos, 1,
             random.Random(1), traza=traza)
    valor, tiempo = ALTURAS[0], Counter()
    for _, valor_y, _, p, u in traza:
        if u < p:
            valor = valor_y
        tiempo[valor] += 1
    pesos = Counter()
    for altura in ALTURAS:
        pesos[altura] += math.exp(-altura / temperatura)
    total = sum(pesos.values())
    for altura, peso in pesos.items():
        assert tiempo[altura] / pasos == pytest.approx(peso / total,
                                                       abs=0.01)


# ----------------------------------------------------------------------
# El Algoritmo 10.1
# ----------------------------------------------------------------------

def test_recocido_registra_el_perfil():
    perfil: list = []
    recocido(0, 0, vecino_anillo, 8.0, 0.5, 30, 6, random.Random(3),
             perfil=perfil)
    assert [fila[0] for fila in perfil] == [30, 60, 90, 120, 150, 180]
    assert [fila[1] for fila in perfil] == [8, 4, 2, 1, 0.5, 0.25]
    mejores = [fila[3] for fila in perfil]
    assert mejores == sorted(mejores, reverse=True)
    assert all(fila[3] <= fila[2] for fila in perfil)
    assert all(0 <= fila[4] <= 1 for fila in perfil)


def test_recocido_registra_la_traza():
    traza: list = []
    recocido(1, ALTURAS[1], vecino_anillo, 2.0, 0.5, 40, 3,
             random.Random(5), traza=traza)
    assert len(traza) == 120
    assert [fila[0] for fila in traza[::40]] == [2.0, 1.0, 0.5]
    valor = ALTURAS[1]
    for temperatura, valor_y, delta, p, u in traza:
        assert delta == valor_y - valor
        assert p == probabilidad_de_aceptar(delta, temperatura)
        assert 0 <= u < 1
        if u < p:  # se aceptó: el vecino pasa a ser la solución actual
            valor = valor_y


def test_recocido_frio_no_acepta_subidas():
    """Con T casi nula es una búsqueda local estocástica."""
    traza: list = []
    x, valor = recocido(3, ALTURAS[3], vecino_anillo, 1e-9, 1.0, 200, 1,
                        random.Random(2), traza=traza)
    assert all(delta <= 0 for _, _, delta, p, u in traza if u < p)
    assert valor == ALTURAS[x] <= 1


def test_recocido_caliente_acepta_casi_todo():
    perfil: list = []
    recocido(0, 0, vecino_anillo, 1e9, 1.0, 500, 1, random.Random(2),
             perfil=perfil)
    assert perfil[0][4] > 0.99


def test_recocido_devuelve_la_mejor_y_no_la_ultima():
    """Si todo empeora, la mejor solución es la inicial."""
    perfil: list = []
    x, valor = recocido(0, 10, vecino_escalera, 1e9, 1.0, 50, 1,
                        random.Random(1), perfil=perfil)
    assert (x, valor) == (0, 10)
    assert perfil[0][2] == 10 + 3 * 50  # la actual subió 50 veces
    assert perfil[0][3] == 10


def test_recocido_es_reproducible():
    args = (2, ALTURAS[2], vecino_anillo, 3.0, 0.8, 25, 10)
    a, b, c = [], [], []
    recocido(*args, random.Random(7), traza=a)
    recocido(*args, random.Random(7), traza=b)
    recocido(*args, random.Random(8), traza=c)
    assert a == b
    assert a != c


def test_recocido_con_factible():
    """Solo las soluciones factibles pueden ser la mejor."""
    def pares(x):
        return x % 2 == 0

    x, valor = recocido(1, ALTURAS[1], vecino_anillo, 5.0, 0.9, 50, 20,
                        random.Random(1), factible=pares)
    assert x in (0, 2, 4)
    assert valor == ALTURAS[x] == 0  # el estado 0 es factible y óptimo
    nada = recocido(1, ALTURAS[1], vecino_anillo, 5.0, 0.9, 50, 5,
                    random.Random(1), factible=lambda x: False)
    assert nada == (None, math.inf)


# ----------------------------------------------------------------------
# Temperatura inicial y enfriamiento
# ----------------------------------------------------------------------

@pytest.mark.parametrize("aceptacion", [0.2, 0.5, 0.9])
def test_temperatura_inicial_formula(aceptacion):
    """Si todas las subidas miden 3, T0 = -3 / ln(aceptación), y con
    esa temperatura se aceptan justo con esa probabilidad."""
    t0 = temperatura_inicial(0, 0, vecino_escalera, random.Random(1),
                             aceptacion, muestras=50)
    assert t0 == pytest.approx(-3 / math.log(aceptacion))
    assert probabilidad_de_aceptar(3, t0) == pytest.approx(aceptacion)


def test_temperatura_inicial_sin_subidas():
    with pytest.raises(ValueError):
        temperatura_inicial(0, 0, vecino_plano, random.Random(1))


def test_temperatura_inicial_crece_con_la_aceptacion():
    valores = [temperatura_inicial(0, 0, vecino_anillo, random.Random(4),
                                   a) for a in (0.1, 0.3, 0.6, 0.9)]
    assert valores == sorted(valores)


@pytest.mark.parametrize("t0, t_final, niveles", [
    (100, 1, 20), (1629.2, 3.3, 2020), (5, 5, 2),
])
def test_factor_de_enfriamiento(t0, t_final, niveles):
    beta = factor_de_enfriamiento(t0, t_final, niveles)
    assert 0 < beta <= 1
    assert t0 * beta ** (niveles - 1) == pytest.approx(t_final)
    perfil: list = []
    recocido(0, 0, vecino_anillo, t0, beta, 1, niveles, random.Random(1),
             perfil=perfil)
    assert perfil[-1][1] == pytest.approx(t_final)


def test_factor_de_enfriamiento_necesita_dos_temperaturas():
    with pytest.raises(ValueError):
        factor_de_enfriamiento(10, 1, 1)


# ----------------------------------------------------------------------
# El TSP: las nueve ciudades
# ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def nueve():
    _, _, c = ciudades_ecuador()
    return c, ciclo_inicial(c)


def test_vecino_2opt_es_un_vecino_con_su_longitud(nueve):
    c, t = nueve
    vecino = vecino_2opt_al_azar(c)
    vecinos = {tuple(ciclo_canonico(invertir_tramo(t, i, j)))
               for i, j in movimientos_inversion(len(t))}
    rng = random.Random(1)
    for _ in range(300):
        y, valor = vecino(t, longitud_ciclo(t, c), rng)
        assert es_ciclo_valido(y, len(c))
        assert valor == longitud_ciclo(y, c)
        assert tuple(ciclo_canonico(y)) in vecinos


def test_vecino_2opt_es_uniforme(nueve):
    """Los 27 vecinos salen con la misma frecuencia."""
    c, t = nueve
    vecino = vecino_2opt_al_azar(c)
    rng, veces = random.Random(2), Counter()
    for _ in range(27_000):
        y, _ = vecino(t, 0, rng)
        veces[tuple(y)] += 1
    assert len(veces) == 27
    assert all(850 <= v <= 1150 for v in veces.values())


def test_nueve_ciudades_el_inicio_es_un_optimo_local(nueve):
    c, t = nueve
    assert longitud_ciclo(t, c) == 1854
    assert es_optimo_local(t, vecindad_2opt(c))
    assert held_karp(c)[1] == 1721


def test_recocido_sale_del_optimo_local(nueve):
    """Con T0 = 100, beta = 0.9 y L = 27, la mayoría de las corridas
    llega al óptimo; el descenso no sale de 1854 km."""
    c, t = nueve
    vecino = vecino_2opt_al_azar(c)
    exitos = 0
    for semilla in range(1, 201):
        x, valor = recocido(t, 1854, vecino, 100, 0.9, 27, 20,
                            random.Random(semilla))
        assert es_ciclo_valido(x, len(c))
        assert valor == longitud_ciclo(x, c)
        assert 1721 <= valor <= 1854
        exitos += valor == 1721
    assert exitos > 120


# ----------------------------------------------------------------------
# El torneo itinerante: la tabla y los cinco movimientos
# ----------------------------------------------------------------------

TAMANOS = (4, 6, 8, 10)


def paseo(n: int, semilla: int, pasos: int = 60):
    """Tablas de un paseo al azar con los cinco movimientos."""
    rng = random.Random(semilla)
    tabla = metodo_del_circulo(n, rng)
    for _ in range(pasos):
        tabla = movimiento_al_azar(tabla, MOVIMIENTOS, rng)
        yield tabla


def es_tabla_valida(tabla, n: int) -> bool:
    calendario = calendario_de(tabla)
    return (es_doble_round_robin(calendario, n)
            and tabla_de(calendario, n) == tabla)


def clave(tabla) -> tuple:
    return tuple(map(tuple, tabla))


def test_tabla_y_calendario_son_lo_mismo():
    """En los 5760 calendarios de cuatro equipos, ir y volver da el
    mismo calendario (salvo el orden de los partidos en la fecha)."""
    for calendario in calendarios(4):
        tabla = tabla_de(calendario, 4)
        vuelta = calendario_de(tabla)
        assert [sorted(f) for f in vuelta] == [
            sorted(f) for f in calendario]
        for r, fecha in enumerate(calendario):
            for local, visitante in fecha:
                assert tabla[local][r] == (visitante, True)
                assert tabla[visitante][r] == (local, False)


@pytest.mark.parametrize("n", (4, 6, 8, 10, 12, 16))
def test_metodo_del_circulo(n):
    for rng in (None, random.Random(n)):
        tabla = metodo_del_circulo(n, rng)
        assert es_tabla_valida(tabla, n)
        assert repeticiones(calendario_de(tabla)) == 0
        mitad = n - 1  # la vuelta invierte las localías de la ida
        for fila in tabla:
            for r in range(mitad):
                rival, en_casa = fila[r]
                assert fila[r + mitad] == (rival, not en_casa)


def test_metodo_del_circulo_reparte_los_equipos():
    a = metodo_del_circulo(8, random.Random(1))
    b = metodo_del_circulo(8, random.Random(1))
    c = metodo_del_circulo(8, random.Random(2))
    assert a == b != c
    assert metodo_del_circulo(8) != a


@pytest.mark.parametrize("n", (4, 6, 8, 10, 12))
def test_fechas_gemelas_del_circulo(n):
    """Cada fecha de la ida tiene su gemela en la vuelta, y solo esa."""
    for rng in (None, random.Random(n)):
        assert fechas_gemelas(metodo_del_circulo(n, rng)) == n - 1


def test_fechas_gemelas_con_cuatro_equipos():
    """Cuatro equipos solo se pueden emparejar de tres formas, y cada
    una se usa dos veces: todo calendario tiene tres parejas."""
    assert all(fechas_gemelas(tabla_de(calendario, 4)) == 3
               for calendario in calendarios(4))


@pytest.mark.parametrize("n", TAMANOS)
def test_los_movimientos_simples_conservan_las_fechas_gemelas(n):
    for tabla in paseo(n, semilla=5, pasos=12):
        gemelas = fechas_gemelas(tabla)
        for tipo in ("localias", "fechas", "equipos"):
            assert all(fechas_gemelas(vecina) == gemelas
                       for vecina in vecinos(tabla, tipo))


@pytest.mark.parametrize("tipo", ("parcial_fechas", "parcial_equipos"))
def test_los_movimientos_parciales_cambian_las_fechas_gemelas(tipo):
    cambia = False
    for tabla in paseo(8, semilla=6, pasos=20):
        gemelas = fechas_gemelas(tabla)
        cambia = cambia or any(fechas_gemelas(vecina) != gemelas
                               for vecina in vecinos(tabla, tipo))
    assert cambia


def test_del_circulo_con_seis_equipos_solo_sale_el_parcial_de_equipos():
    """Desde el calendario del círculo con seis equipos, el intercambio
    parcial de fechas todavía no cambia las fechas gemelas; el de
    equipos, sí."""
    tabla = metodo_del_circulo(6)
    por_fechas = {fechas_gemelas(v) for v in vecinos(tabla,
                                                    "parcial_fechas")}
    por_equipos = {fechas_gemelas(v) for v in vecinos(tabla,
                                                     "parcial_equipos")}
    assert por_fechas == {5}
    assert min(por_equipos) < 5


@pytest.mark.parametrize("n", TAMANOS)
@pytest.mark.parametrize("tipo", MOVIMIENTOS)
def test_los_movimientos_conservan_la_doble_vuelta(n, tipo):
    for tabla in paseo(n, semilla=n, pasos=8):
        antes = copy.deepcopy(tabla)
        vistos = 0
        for vecina in vecinos(tabla, tipo):
            assert es_tabla_valida(vecina, n)
            vistos += 1
        assert vistos > 0
        assert tabla == antes  # no modifican la tabla que reciben


@pytest.mark.parametrize("n", TAMANOS)
def test_intercambiar_localias(n):
    for tabla in paseo(n, semilla=1, pasos=10):
        nueva = intercambiar_localias(tabla, 0, n - 1)
        assert intercambiar_localias(nueva, 0, n - 1) == tabla
        cambios = [(e, r) for e in range(n) for r in range(len(tabla[0]))
                   if nueva[e][r] != tabla[e][r]]
        assert len(cambios) == 4  # dos partidos, dos celdas cada uno
        for e, r in cambios:
            rival, en_casa = tabla[e][r]
            assert {e, rival} == {0, n - 1}
            assert nueva[e][r] == (rival, not en_casa)


@pytest.mark.parametrize("n", TAMANOS)
def test_intercambiar_fechas(n):
    for tabla in paseo(n, semilla=2, pasos=10):
        nueva = intercambiar_fechas(tabla, 1, 4)
        assert intercambiar_fechas(nueva, 1, 4) == tabla
        for antes, ahora in zip(tabla, nueva):
            assert (ahora[1], ahora[4]) == (antes[4], antes[1])
            resto = [r for r in range(len(antes)) if r not in (1, 4)]
            assert [ahora[r] for r in resto] == [antes[r] for r in resto]


@pytest.mark.parametrize("n", TAMANOS)
def test_intercambiar_equipos(n):
    i, j = 1, 2
    for tabla in paseo(n, semilla=3, pasos=10):
        nueva = intercambiar_equipos(tabla, i, j)
        assert intercambiar_equipos(nueva, i, j) == tabla
        for r in range(len(tabla[0])):
            if tabla[i][r][0] == j:  # juegan entre sí: no cambia
                assert nueva[i][r] == tabla[i][r]
                assert nueva[j][r] == tabla[j][r]
            else:
                assert nueva[i][r] == tabla[j][r]
                assert nueva[j][r] == tabla[i][r]


@pytest.mark.parametrize("n", TAMANOS)
def test_intercambio_parcial_de_fechas(n):
    k, m = 0, 3
    for tabla in paseo(n, semilla=4, pasos=10):
        for i in range(n):
            nueva = intercambio_parcial_de_fechas(tabla, i, k, m)
            assert es_tabla_valida(nueva, n)
            assert intercambio_parcial_de_fechas(nueva, i, k, m) == tabla
            assert nueva[i][k] == tabla[i][m]
            assert nueva[i][m] == tabla[i][k]
            resto = [r for r in range(len(tabla[0])) if r not in (k, m)]
            for antes, ahora in zip(tabla, nueva):
                iguales = (ahora[k], ahora[m]) == (antes[k], antes[m])
                cambiadas = (ahora[k], ahora[m]) == (antes[m], antes[k])
                assert iguales or cambiadas
                assert [ahora[r] for r in resto] == [
                    antes[r] for r in resto]


def test_intercambio_parcial_de_fechas_puede_ser_parcial():
    """Con seis equipos o más hay casos en que no cambian todos los
    equipos, y otros en que el intercambio es el de las fechas enteras."""
    tamanos = Counter()
    for tabla in paseo(8, semilla=5, pasos=40):
        nueva = intercambio_parcial_de_fechas(tabla, 0, 2, 9)
        tamanos[sum(1 for a, b in zip(tabla, nueva) if a != b)] += 1
    assert min(tamanos) < 8
    assert all(t % 2 == 0 and t >= 2 for t in tamanos)


@pytest.mark.parametrize("n", TAMANOS)
def test_intercambio_parcial_de_equipos(n):
    i, j = 0, 3
    for tabla in paseo(n, semilla=6, pasos=10):
        for k in range(len(tabla[0])):
            nueva = intercambio_parcial_de_equipos(tabla, i, j, k)
            if tabla[i][k][0] == j:
                assert nueva is None
                continue
            assert es_tabla_valida(nueva, n)
            assert nueva[i][k] == tabla[j][k]
            assert nueva[j][k] == tabla[i][k]
            assert intercambio_parcial_de_equipos(nueva, i, j, k) == tabla
            for r in range(len(tabla[0])):
                igual = (nueva[i][r], nueva[j][r]) == (
                    tabla[i][r], tabla[j][r])
                cambiado = (nueva[i][r], nueva[j][r]) == (
                    tabla[j][r], tabla[i][r])
                assert igual or cambiado
            # las filas de i y de j conservan sus partidos
            assert sorted(nueva[i]) == sorted(tabla[i])
            assert sorted(nueva[j]) == sorted(tabla[j])


def test_intercambio_parcial_de_equipos_puede_ser_parcial():
    fechas = Counter()
    for tabla in paseo(8, semilla=7, pasos=40):
        nueva = intercambio_parcial_de_equipos(tabla, 1, 5, 0)
        if nueva is not None:
            fechas[sum(1 for r in range(14)
                       if nueva[1][r] != tabla[1][r])] += 1
    assert min(fechas) < 12  # no siempre cambian las 12 fechas
    assert min(fechas) >= 2


@pytest.mark.parametrize("n", TAMANOS)
def test_distancia_y_violaciones_coincide_con_el_capitulo_4(n):
    ciudades = ["Quito", "Guayaquil", "Cuenca", "Loja", "Ambato",
                "Manta", "Machala", "Ibarra", "Riobamba", "Portoviejo"]
    c = distancias_mtop(ciudades[:n])
    for tabla in paseo(n, semilla=8, pasos=80):
        calendario = calendario_de(tabla)
        distancia, violaciones = distancia_y_violaciones(tabla, c)
        assert distancia == distancia_total(calendario, c)
        assert violaciones == (rachas_excedidas(calendario, n)
                               + repeticiones(calendario))


def test_distancia_y_violaciones_con_otro_maximo():
    c = distancias_mtop(["Quito", "Guayaquil", "Cuenca", "Loja",
                         "Ambato", "Manta"])
    for tabla in paseo(6, semilla=9, pasos=40):
        calendario = calendario_de(tabla)
        for maximo in (1, 2, 3):
            _, violaciones = distancia_y_violaciones(tabla, c, maximo)
            assert violaciones == (
                rachas_excedidas(calendario, 6, maximo)
                + repeticiones(calendario))


def test_optimo_de_cuatro_equipos_del_capitulo_4():
    """El mejor de los 5760 calendarios: 5709 km (Ejemplo 4.9)."""
    c = distancias_mtop(["Quito", "Guayaquil", "Cuenca", "Loja"])
    valores = [distancia_y_violaciones(tabla_de(cal, 4), c)
               for cal in calendarios(4)]
    assert len(valores) == 5760
    assert sum(1 for _, v in valores if v == 0) == 1920
    assert min(d for d, v in valores if v == 0) == 5709


def test_vecinos_cuenta_los_movimientos():
    tabla = metodo_del_circulo(6)
    cuantos = {tipo: sum(1 for _ in vecinos(tabla, tipo))
               for tipo in MOVIMIENTOS}
    assert cuantos["localias"] == cuantos["equipos"] == 15
    assert cuantos["fechas"] == 45
    assert cuantos["parcial_fechas"] == 6 * 45
    # 15 pares por 10 fechas, menos las 2 fechas en que cada par juega
    assert cuantos["parcial_equipos"] == 15 * (10 - 2)
    with pytest.raises(ValueError):
        list(vecinos(tabla, "otro"))


@pytest.mark.parametrize("tipos", [
    ("localias",), ("fechas", "equipos"),
    ("parcial_fechas", "parcial_equipos"), MOVIMIENTOS,
])
def test_movimiento_al_azar_da_un_vecino(tipos):
    rng = random.Random(10)
    tabla = metodo_del_circulo(6, rng)
    posibles = {clave(v) for tipo in tipos for v in vecinos(tabla, tipo)}
    vistos = {clave(movimiento_al_azar(tabla, tipos, rng))
              for _ in range(3000)}
    assert vistos <= posibles
    assert len(vistos) > 0.9 * len(posibles)


def test_vecino_torneo_da_el_costo_penalizado():
    c = distancias_mtop(["Quito", "Guayaquil", "Cuenca", "Loja",
                         "Ambato", "Manta"])
    peso = 700
    vecino = vecino_torneo(c, MOVIMIENTOS, peso)
    rng = random.Random(11)
    tabla, con_violaciones = metodo_del_circulo(6, rng), 0
    for _ in range(300):
        tabla, valor = vecino(tabla, 0, rng)
        distancia, violaciones = distancia_y_violaciones(tabla, c)
        assert valor == distancia + peso * violaciones
        con_violaciones += violaciones > 0
    assert con_violaciones > 0
    with pytest.raises(ValueError):
        vecino_torneo(c, ("localias", "otro"), peso)


def test_recocido_encuentra_el_optimo_de_nl4():
    """NL4 tiene óptimo 8276 (por enumeración en
    test_instancias_literatura.py); el recocido con los cinco
    movimientos lo encuentra y devuelve un calendario factible."""
    c = leer_ttp_robinx(INSTANCIAS / "robinx" / "NL4.xml").distancias
    peso = 1000
    vecino = vecino_torneo(c, MOVIMIENTOS, peso)

    def factible(tabla) -> bool:
        return distancia_y_violaciones(tabla, c)[1] == 0

    exitos = 0
    for semilla in range(1, 6):
        rng = random.Random(semilla)
        x = metodo_del_circulo(4, rng)
        distancia, violaciones = distancia_y_violaciones(x, c)
        valor = distancia + peso * violaciones
        t0 = temperatura_inicial(x, valor, vecino, rng)
        beta = factor_de_enfriamiento(t0, 0.002 * t0, 50)
        mejor, valor_mejor = recocido(x, valor, vecino, t0, beta, 100,
                                      50, rng, factible=factible)
        assert es_tabla_valida(mejor, 4)
        assert distancia_y_violaciones(mejor, c) == (valor_mejor, 0)
        assert valor_mejor >= 8276
        exitos += valor_mejor == 8276
    assert exitos >= 4


# ----------------------------------------------------------------------
# Los scripts del capítulo
# ----------------------------------------------------------------------

def test_traza_del_ejemplo_de_las_nueve_ciudades(nueve):
    """La corrida de la Tabla 10.1 (semilla 1): la primera subida que
    se acepta es la propuesta 3, y el óptimo llega en la 66."""
    c, t = nueve
    mejor, traza, propuestos = ejemplo_ciudades.corrida(t, c, 1)
    valores = ejemplo_ciudades.actuales(traza, 1854)
    assert mejor == 1721
    assert len(traza) == len(propuestos) == 540
    temperatura, valor_y, delta, p, u = traza[2]
    assert (temperatura, valor_y, delta) == (100, 1909, 55)
    assert p == pytest.approx(math.exp(-0.55)) and u < p
    assert valores[:3] == [1854, 1854, 1909]
    assert ejemplo_ciudades.mejoras(valores, 1854) == [
        (39, 1793), (46, 1728), (66, 1721)]
    for (x, y), fila in zip(propuestos, traza):
        assert fila[1] == longitud_ciclo(y, c)
        assert fila[2] == fila[1] - longitud_ciclo(x, c)


def test_calendario_del_ejemplo_de_seis_equipos():
    """El calendario inicial de la Tabla 10.2 cumple las dos reglas y
    ningún vecino tiene menor costo; el movimiento parcial del
    ejercicio cambia cuatro filas en otras fechas que el del texto."""
    c = distancias_mtop(ejemplo_torneo.SEDES_SEIS)
    peso = ejemplo_torneo.peso_de(c)
    inicio = ejemplo_torneo.calendario_del_ejemplo(c, peso)
    assert es_tabla_valida(inicio, 6)
    distancia, violaciones = distancia_y_violaciones(inicio, c)
    assert violaciones == 0
    for tipo in MOVIMIENTOS:
        for vecino in vecinos(inicio, tipo):
            d, v = distancia_y_violaciones(vecino, c)
            assert vecino == inicio or d + peso * v > distancia
    del_texto = ejemplo_torneo.elegir_movimientos(inicio)
    del_ejercicio = ejemplo_torneo.parcial_del_ejercicio(inicio)
    assert del_ejercicio[1:] != del_texto["parcial_fechas"][1][1:]
    nueva = intercambio_parcial_de_fechas(inicio, *del_ejercicio)
    assert sum(1 for a, b in zip(inicio, nueva) if a != b) == 4


def test_con_cuatro_equipos_los_parciales_no_dan_vecinos_nuevos():
    """En una muestra de calendarios de cuatro equipos, los vecinos de
    los movimientos parciales ya están entre los de los simples."""
    tablas = [tabla_de(cal, 4) for cal in calendarios(4)][::40]
    for tabla in tablas:
        simples = {clave(v) for tipo in ("localias", "fechas", "equipos")
                   for v in vecinos(tabla, tipo)}
        parciales = {clave(v)
                     for tipo in ("parcial_fechas", "parcial_equipos")
                     for v in vecinos(tabla, tipo)}
        assert parciales <= simples


def test_ejercicio_de_la_maquina():
    """La secuencia de referencia da 81, y el orden de los trabajos
    importa por los tiempos de preparación."""
    tardanza = ejercicio_maquina.tardanza_ponderada
    assert tardanza(ejercicio_maquina.REFERENCIA) == pytest.approx(81)
    # a mano: 4 termina en 6; 1, en 6 + 0 + 5 = 11 (2 de tardanza)
    assert tardanza((4, 1)) == pytest.approx(2)
    # 2 termina en 8; 1, en 8 + 3 + 5 = 16 (7 de tardanza)
    assert tardanza((2, 1)) == pytest.approx(7)
    assert tardanza((4, 1, 5, 3, 6, 2)) == pytest.approx(51.6)
