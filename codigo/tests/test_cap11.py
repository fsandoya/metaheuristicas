"""Pruebas del capítulo 11: búsqueda tabú.

Se comprueba la memoria (un atributo prohibido en la iteración k con
tenencia l es tabú de la k + 1 a la k + l), la tenencia al azar y, con
problemas de juguete, lo que dice el Algoritmo 11.1: la búsqueda va al
mejor vecino permitido aunque empeore, un movimiento tabú solo se hace
si lleva a una solución mejor que la mejor encontrada (aspiración), una
iteración sin vecinos permitidos pasa sin moverse, y se devuelve la
mejor solución con su valor. También la penalización por frecuencia de
la sección 11.4.

En la máquina de seis trabajos, la tardanza ponderada coincide con el
cálculo directo, y la búsqueda con "tabú hasta" hace los mismos
movimientos que una versión escrita aparte con una lista de las últimas
parejas. En el agente viajero, los atributos del 2-opt son las aristas
que cambian, y la búsqueda llega al óptimo de las nueve ciudades.

Al final, que los scripts del capítulo den lo que el texto dice: la
traza de la máquina, con su aspiración, la tabla de las tenencias en
las nueve ciudades y una corrida del experimento.
"""

import random
from collections import deque
from itertools import permutations

import pytest

from cap04.datos import ciudades_ecuador
from cap09.ejemplo_ils import ciclo_inicial
from cap10 import ejercicio_maquina
from cap09.experimento import leer
from cap11 import (
    ejemplo_ciudades,
    ejemplo_maquina,
    ejercicios,
    experimento,
)
from mh.busqueda_local import Registro, Vecindad, descenso
from mh.flowshop import intercambiar
from mh.maquina import (
    tardanza_ponderada,
    tardanza_total,
    terminaciones,
    vecindad_intercambio,
)
from mh.tabu import (
    Memoria,
    pareja_intercambiada,
    por_evaluaciones,
    sortear_tenencia,
    tabu,
)
from mh.trayectorias import por_iteraciones
from mh.tsp import (
    arista,
    aristas_2opt,
    atributos_2opt,
    ciclo_aleatorio,
    es_ciclo_valido,
    held_karp,
    invertir_tramo,
    longitud_ciclo,
    movimientos_inversion,
    vecindad_2opt,
)

# ----------------------------------------------------------------------
# La memoria y la tenencia
# ----------------------------------------------------------------------

@pytest.mark.parametrize("tenencia", [1, 3, 7])
def test_un_atributo_es_tabu_durante_la_tenencia(tenencia):
    memoria = Memoria()
    memoria.prohibir(("a",), 10, tenencia)
    assert not memoria.es_tabu(("b",), 11)
    for k in range(11, 11 + tenencia):
        assert memoria.es_tabu(("a",), k)
        assert memoria.es_tabu(("b", "a"), k)  # basta con uno
    assert not memoria.es_tabu(("a",), 11 + tenencia)


def test_con_tenencia_cero_nada_es_tabu():
    memoria = Memoria()
    memoria.prohibir(("a",), 4, 0)
    assert not memoria.es_tabu(("a",), 5)


def test_la_memoria_cuenta_las_frecuencias():
    memoria = Memoria()
    for k in (1, 2, 5):
        memoria.prohibir(("a", "b"), k, 2)
    memoria.prohibir(("b",), 6, 2)
    assert memoria.frecuencia(("a",)) == 3
    assert memoria.frecuencia(("a", "b", "c")) == 7
    assert memoria.hasta == {"a": 7, "b": 8}


def test_sortear_tenencia():
    assert sortear_tenencia(4, None) == 4
    rng = random.Random(1)
    sorteadas = {sortear_tenencia((3, 6), rng) for _ in range(200)}
    assert sorteadas == {3, 4, 5, 6}
    with pytest.raises(ValueError):
        sortear_tenencia((3, 6), None)


def test_pareja_intercambiada():
    revisar, prohibir = pareja_intercambiada([4, 0, 2, 5], (1, 3))
    assert revisar == prohibir == (frozenset({0, 5}),)
    otra, _ = pareja_intercambiada([5, 4, 2, 0], (0, 3))
    assert otra == revisar  # la misma pareja en otras posiciones


# ----------------------------------------------------------------------
# Problemas de juguete
# ----------------------------------------------------------------------

ALTURAS = [5, 3, 4, 6, 2, 7]  # mínimo local en 1 y global en 4


def vecindad_linea() -> Vecindad:
    """Puntos 0, ..., 5 en una línea: un paso a la izquierda o a la
    derecha."""
    return Vecindad(
        "línea",
        lambda x: [d for d in (-1, 1) if 0 <= x + d < len(ALTURAS)],
        lambda x, d: ALTURAS[x + d] - ALTURAS[x],
        lambda x, d: x + d,
    )


def atributos_linea(x: int, d: int):
    """Es tabú volver a un punto del que se acaba de salir."""
    return (x + d,), (x,)


def visitados_linea(registro: Registro, x: int) -> list[int]:
    """Los puntos por los que pasa la búsqueda, sin el inicial."""
    puntos = []
    for _, d, _, _, _ in registro.pasos:
        x += d
        puntos.append(x)
    return puntos


def test_sin_memoria_la_busqueda_va_y_vuelve():
    registro = Registro()
    x, valor = tabu(0, ALTURAS[0], vecindad_linea(), atributos_linea, 0,
                    por_iteraciones(7), registro=registro)
    assert visitados_linea(registro, 0) == [1, 2, 1, 2, 1, 2, 1]
    assert (x, valor) == (1, 3)


@pytest.mark.parametrize("tenencia", [1, 2, 3])
def test_con_memoria_sale_del_minimo_local(tenencia):
    """Sube de 3 a 4 y a 6 para llegar al mínimo global, 2."""
    registro = Registro()
    x, valor = tabu(0, ALTURAS[0], vecindad_linea(), atributos_linea,
                    tenencia, por_iteraciones(4), registro=registro)
    assert visitados_linea(registro, 0) == [1, 2, 3, 4]
    assert [paso[2] for paso in registro.pasos] == [-2, 1, 2, -4]
    assert (x, valor) == (4, 2)


def test_devuelve_la_mejor_y_no_la_ultima():
    registro = Registro()
    x, valor = tabu(0, ALTURAS[0], vecindad_linea(), atributos_linea, 2,
                    por_iteraciones(5), registro=registro)
    assert visitados_linea(registro, 0)[-1] == 5  # termina en 7
    assert registro.pasos[-1][3] == 7
    assert (x, valor) == (4, 2)


def test_cuenta_las_evaluaciones_y_para_por_presupuesto():
    """En la línea, cada iteración evalúa uno o dos vecinos."""
    registro = Registro()
    tabu(0, ALTURAS[0], vecindad_linea(), atributos_linea, 2,
         por_evaluaciones(registro, 6), registro=registro)
    # iteraciones: 1 vecino, luego 2, 2 y 2: la cuarta llega a 7
    assert registro.evaluaciones == 7
    assert len(registro.pasos) == 4
    assert [paso[4] for paso in registro.pasos] == [1, 3, 5, 7]


VALORES_BITS = {(0, 0, 0, 0): 10, (1, 0, 0, 0): 5, (1, 1, 0, 0): 6,
                (1, 1, 1, 0): 7, (0, 1, 1, 0): 1}


def vecindad_bits(valores: dict) -> Vecindad:
    """Vectores de cuatro bits: un movimiento cambia un bit. Los
    vectores que no están en ``valores`` valen 100 o más."""
    def f(x):
        return valores.get(x, 100 + sum(b << i for i, b in enumerate(x)))

    def cambiar(x, i):
        return x[:i] + (1 - x[i],) + x[i + 1:]

    return Vecindad("bits", lambda x: range(len(x)),
                    lambda x, i: f(cambiar(x, i)) - f(x), cambiar)


def atributos_bits(x, i):
    """Es tabú volver a cambiar el mismo bit."""
    return (i,), (i,)


def test_aspiracion_acepta_un_movimiento_tabu_que_mejora_el_mejor():
    """En la iteración 4, cambiar el bit 0 es tabú (hasta la 4), pero
    lleva a un valor de 1, mejor que el mejor encontrado, 5."""
    registro, aspirados = Registro(), []
    x, valor = tabu((0, 0, 0, 0), 10, vecindad_bits(VALORES_BITS),
                    atributos_bits, 3, por_iteraciones(4),
                    registro=registro, aspirados=aspirados)
    assert [paso[1] for paso in registro.pasos] == [0, 1, 2, 0]
    assert [paso[3] for paso in registro.pasos] == [5, 6, 7, 1]
    assert aspirados == [4]
    assert (x, valor) == ((0, 1, 1, 0), 1)


def test_sin_mejorar_el_mejor_no_hay_aspiracion():
    """El mismo caso, pero el vecino tabú vale 5.5: no supera a 5, y
    la búsqueda toma el único movimiento que no es tabú."""
    valores = VALORES_BITS | {(0, 1, 1, 0): 5.5}
    registro, aspirados = Registro(), []
    x, valor = tabu((0, 0, 0, 0), 10, vecindad_bits(valores),
                    atributos_bits, 3, por_iteraciones(4),
                    registro=registro, aspirados=aspirados)
    assert [paso[1] for paso in registro.pasos] == [0, 1, 2, 3]
    assert aspirados == []
    assert registro.pasos[-1][3] >= 100
    assert (x, valor) == ((1, 0, 0, 0), 5)


def test_si_todos_los_vecinos_son_tabu_la_iteracion_pasa():
    """Un solo movimiento, con tenencia 3: se hace en las iteraciones
    1, 5 y 9; en las demás es tabú y no mejora el mejor valor."""
    vecindad = Vecindad("uno", lambda x: [0],
                        lambda x, m: 1 - 2 * x, lambda x, m: 1 - x)
    registro = Registro()
    x, valor = tabu(1, 1, vecindad, lambda x, m: (("bit",), ("bit",)),
                    3, por_iteraciones(10), registro=registro)
    assert [paso[4] for paso in registro.pasos] == [1, 5, 9]
    assert registro.evaluaciones == 10
    assert (x, valor) == (0, 0)


def test_con_la_vecindad_vacia_termina():
    vecindad = Vecindad("vacía", lambda x: [], lambda x, m: 0,
                        lambda x, m: x)
    registro = Registro()
    resultado = tabu("x", 3, vecindad, lambda x, m: ((), ()), 2,
                     por_evaluaciones(registro, 100), registro=registro)
    assert resultado == ("x", 3)
    assert registro.evaluaciones == 0


def vecindad_estrella() -> Vecindad:
    """Un mínimo local A con dos vecinos peores: B (+1) y C (+2)."""
    valores = {"A": 0, "B": 1, "C": 2}
    return Vecindad(
        "estrella", lambda x: ["B", "C"] if x == "A" else ["A"],
        lambda x, m: valores[m] - valores[x], lambda x, m: m)


def atributos_estrella(x: str, m: str):
    """El atributo es el vecino que se visita, a la ida y a la vuelta."""
    otro = m if x == "A" else x
    return (otro,), (otro,)


def test_sin_penalizacion_siempre_elige_el_mismo_vecino():
    registro = Registro()
    tabu("A", 0, vecindad_estrella(), atributos_estrella, 0,
         por_iteraciones(8), registro=registro)
    assert [paso[1] for paso in registro.pasos] == ["B", "A"] * 4


def test_la_penalizacion_por_frecuencia_lleva_al_otro_vecino():
    """Con gamma = 0.6, la segunda vez B cuesta 1 + 0.6 * 2 = 2.2 (su
    atributo se prohibió a la ida y a la vuelta), más que C. Volver a
    A mejora, y los movimientos que mejoran no se penalizan."""
    registro, memoria = Registro(), Memoria()
    tabu("A", 0, vecindad_estrella(), atributos_estrella, 0,
         por_iteraciones(8), gamma=0.6, memoria=memoria,
         registro=registro)
    assert [paso[1] for paso in registro.pasos] == [
        "B", "A", "C", "A", "B", "A", "C", "A"]
    assert [paso[2] for paso in registro.pasos][:4] == [1, -1, 2, -2]
    assert memoria.veces == {"B": 4, "C": 4}


def test_la_tenencia_al_azar_es_reproducible():
    _, _, c = ciudades_ecuador()
    t = ciclo_inicial(c)
    corridas = []
    for semilla in (1, 1, 2):
        registro = Registro()
        tabu(t, 1854, vecindad_2opt(c), atributos_2opt, (1, 6),
             por_iteraciones(30), rng=random.Random(semilla),
             registro=registro)
        corridas.append([paso[1] for paso in registro.pasos])
    assert corridas[0] == corridas[1] != corridas[2]
    with pytest.raises(ValueError):
        tabu(t, 1854, vecindad_2opt(c), atributos_2opt, (1, 6),
             por_iteraciones(3))


# ----------------------------------------------------------------------
# La máquina de seis trabajos
# ----------------------------------------------------------------------

P, D, W, S = (ejercicio_maquina.PROCESO, ejercicio_maquina.ENTREGA,
              ejercicio_maquina.PESO, ejercicio_maquina.PREPARACION)


def test_tardanza_ponderada_coincide_con_el_capitulo_10():
    """En las 720 secuencias, con los trabajos numerados desde 0."""
    for s in permutations(range(6)):
        esperado = ejercicio_maquina.tardanza_ponderada(
            [j + 1 for j in s])
        assert tardanza_ponderada(s, P, D, W, S) == pytest.approx(
            esperado)


def test_tardanza_ponderada_a_mano():
    # 3 termina en 6; 0, en 6 + 0 + 5 = 11: tardanza 2, con peso 1
    assert tardanza_ponderada((3, 0), P, D, W, S) == pytest.approx(2)
    # 1 termina en 8; 0, en 8 + 3 + 5 = 16: tardanza 7
    assert tardanza_ponderada((1, 0), P, D, W, S) == pytest.approx(7)
    assert terminaciones((1, 0), P, S) == {1: 8, 0: 16}


def test_tardanza_ponderada_sin_preparacion():
    unos = [1] * 6
    for s in list(permutations(range(6)))[::37]:
        assert tardanza_ponderada(s, P, D, unos) == tardanza_total(
            s, P, D)


def test_vecindad_intercambio_de_la_maquina():
    vecindad = ejemplo_maquina.vecindad_intercambio(
        ejemplo_maquina.evaluar)
    x = ejemplo_maquina.inicial()
    movimientos = list(vecindad.movimientos(x))
    assert len(movimientos) == 15
    for m in movimientos:
        y = vecindad.aplicar(x, m)
        assert sorted(y) == list(range(6))
        assert sum(1 for a, b in zip(x, y) if a != b) == 2
        assert vecindad.delta(x, m) == pytest.approx(
            ejemplo_maquina.evaluar(y) - ejemplo_maquina.evaluar(x))
    assert x == ejemplo_maquina.inicial()  # no cambia la secuencia


def tabu_con_lista(x, evaluar, tenencia: int, iteraciones: int):
    """Búsqueda tabú escrita aparte, con la lista de las últimas
    ``tenencia`` parejas intercambiadas. Devuelve los valores de las
    secuencias visitadas."""
    lista: deque = deque(maxlen=tenencia) if tenencia else deque()
    valor = mejor = evaluar(x)
    visitados = []
    for _ in range(iteraciones):
        candidatos = []
        for i in range(len(x) - 1):
            for j in range(i + 1, len(x)):
                y = intercambiar(x, i, j)
                pareja = frozenset((x[i], x[j]))
                if pareja not in lista or evaluar(y) < mejor - 1e-9:
                    candidatos.append((evaluar(y), i, j, pareja))
        valor = min(c[0] for c in candidatos)
        _, i, j, pareja = next(
            c for c in candidatos if c[0] < valor + 1e-9)
        x = intercambiar(x, i, j)
        if tenencia:
            lista.append(pareja)
        mejor = min(mejor, valor)
        visitados.append(valor)
    return visitados


@pytest.mark.parametrize("tenencia", [0, 1, 2, 3, 4, 5])
def test_tabu_hasta_equivale_a_la_lista_tabu(tenencia):
    """Guardar hasta qué iteración es tabú cada pareja da la misma
    búsqueda que guardar la lista de las últimas parejas."""
    _, _, registro, _, _ = ejemplo_maquina.correr(tenencia, 40)
    esperados = tabu_con_lista(ejemplo_maquina.inicial(),
                               ejemplo_maquina.evaluar, tenencia, 40)
    assert [paso[3] for paso in registro.pasos] == pytest.approx(
        esperados)


def test_la_maquina_llega_al_optimo_con_tenencia_3():
    """El óptimo por enumeración es 51.6; el descenso se queda en
    56.2 y la búsqueda tabú llega en la iteración 13."""
    todas = {s: ejemplo_maquina.evaluar(s)
             for s in permutations(range(6))}
    optimo = min(todas.values())
    assert optimo == pytest.approx(51.6)
    x = ejemplo_maquina.inicial()
    _, local = descenso(
        x, todas[tuple(x)],
        vecindad_intercambio(ejemplo_maquina.evaluar), "mejor")
    assert local == pytest.approx(56.2)
    mejor, visitadas, registro, aspirados, _ = ejemplo_maquina.correr(
        3, 13)
    assert mejor == pytest.approx(optimo)
    assert registro.evaluaciones == 13 * 15
    assert aspirados == [5]
    for secuencia, paso in zip(visitadas[1:], registro.pasos):
        assert sorted(secuencia) == list(range(6))  # factible
        assert paso[3] == pytest.approx(todas[tuple(secuencia)])
    assert [j + 1 for j in visitadas[-1]] == [4, 1, 5, 3, 6, 2]


# ----------------------------------------------------------------------
# El agente viajero: las aristas como atributos
# ----------------------------------------------------------------------

def aristas_de(ciclo) -> set:
    """Las aristas de un ciclo, con el extremo menor primero."""
    return {arista(ciclo[k - 1], ciclo[k]) for k in range(len(ciclo))}


def test_arista():
    assert arista(7, 2) == arista(2, 7) == (2, 7)


@pytest.mark.parametrize("n", [5, 9, 14])
def test_aristas_2opt_son_las_que_cambian(n):
    ciclo = ciclo_aleatorio(n, random.Random(n))
    for m in movimientos_inversion(n):
        salen, entran = aristas_2opt(ciclo, m)
        antes, despues = aristas_de(ciclo), aristas_de(
            invertir_tramo(ciclo, *m))
        assert set(salen) == antes - despues
        assert set(entran) == despues - antes
        assert atributos_2opt(ciclo, m) == (entran, salen)


@pytest.fixture(scope="module")
def nueve():
    _, _, c = ciudades_ecuador()
    return c, ciclo_inicial(c)


def test_tabu_llega_al_optimo_de_las_nueve_ciudades(nueve):
    c, t = nueve
    optimo = held_karp(c)[1]
    registro = Registro()
    x, valor = tabu(t, longitud_ciclo(t, c), vecindad_2opt(c),
                    atributos_2opt, 3, por_iteraciones(20),
                    registro=registro)
    assert valor == optimo == 1721
    assert es_ciclo_valido(x, len(c)) and longitud_ciclo(x, c) == valor
    assert registro.evaluaciones == 20 * 27
    y = t
    for _, m, delta, longitud, _ in registro.pasos:
        y = invertir_tramo(y, *m)
        assert es_ciclo_valido(y, len(c))
        assert longitud == longitud_ciclo(y, c)
    assert [paso[3] for paso in registro.pasos[:5]] == [
        1854, 1903, 1728, 1793, 1721]


def test_una_arista_que_sale_no_vuelve_mientras_es_tabu(nueve):
    """Con la regla del texto, ninguna arista que salió en las últimas
    l iteraciones vuelve a entrar, salvo por aspiración."""
    c, t = nueve
    tenencia = 4
    registro, aspirados = Registro(), []
    tabu(t, longitud_ciclo(t, c), vecindad_2opt(c), atributos_2opt,
         tenencia, por_iteraciones(60), registro=registro,
         aspirados=aspirados)
    assert len(registro.pasos) == 60
    recientes: deque = deque(maxlen=tenencia)
    y = t
    for k, (_, m, _, _, _) in enumerate(registro.pasos, start=1):
        salen, entran = aristas_2opt(y, m)
        prohibidas = {a for grupo in recientes for a in grupo}
        if k not in aspirados:
            assert not prohibidas & set(entran)
        recientes.append(salen)
        y = invertir_tramo(y, *m)


# ----------------------------------------------------------------------
# Los scripts del capítulo
# ----------------------------------------------------------------------

def test_traza_del_ejemplo_de_la_maquina():
    """La Tabla 11.3: valores de las 13 iteraciones."""
    _, visitadas, registro, aspirados, memoria = ejemplo_maquina.correr(
        ejemplo_maquina.TENENCIA, 13)
    assert [paso[3] for paso in registro.pasos] == pytest.approx([
        56.2, 57.0, 58.5, 56.5, 56.0, 59.0, 56.2, 57.4, 60.4, 67.1,
        67.1, 59.4, 51.6])
    assert visitadas[7] == visitadas[1]  # vuelve a la secuencia de 56.2
    assert aspirados == [5]


def test_vecindad_de_la_iteracion_de_la_aspiracion():
    """La Tabla 11.4: 15 vecinos, tres parejas tabú, y el único vecino
    que mejora es tabú."""
    filas, datos = ejemplo_maquina.filas_vecindad(5)
    assert len(filas) == 15
    assert datos["VecTabues"] == 3
    assert datos["VecMejoran"] == 1
    assert datos["VecElegidoTabu"] == "sí"
    assert datos["VecMejorLibre"] == "64.0"
    elegidas = [fila for fila in filas if "textbf" in fila[0]]
    assert elegidas == [[r"\textbf{1 y 2}", r"\textbf{56.0}",
                         r"\(\mathbf{-0.5}\)", r"\textbf{5}"]]


def test_ciclos_de_la_maquina_con_tenencias_cortas():
    """Sin memoria alterna entre dos secuencias; con tenencia 1 o 2
    repite seis, y con la penalización de la sección 11.4 sale."""
    for tenencia, largo in ((0, 2), (1, 6), (2, 6)):
        _, visitadas, _, _, _ = ejemplo_maquina.correr(tenencia, 40)
        assert ejemplo_maquina.periodo(visitadas) == largo
    cifras = ejemplo_maquina.cifras_tenencias(51.6)
    assert cifras["CortasMejor"] == "56.0"
    assert cifras["FrecLlegada"] == 25


def test_tabla_de_las_nueve_ciudades(nueve):
    c, _ = nueve
    resumen = ejemplo_ciudades.resumen
    sin_memoria = resumen("salen", 0, c, 1721)
    assert sin_memoria["llegada"] is None and sin_memoria["periodo"] == 2
    tres = resumen("salen", 3, c, 1721)
    assert (tres["llegada"], tres["periodo"], tres["paradas"]) == (
        5, 9, 0)
    larga = resumen("salen", 12, c, 1721)
    assert larga["llegada"] == 5 and larga["periodo"] is None
    assert larga["paradas"] > 0 and larga["peor"] > tres["peor"]
    al_reves = resumen("entran", 4, c, 1721)
    assert al_reves["llegada"] > 5 and al_reves["paradas"] > 0


@pytest.mark.parametrize("regla, tenencia", [
    ("salen", 3), ("salen", 12), ("entran", 2), ("entran", 4),
    ("entran", 12)])
def test_la_llegada_al_optimo_cuenta_iteraciones(nueve, regla, tenencia):
    """La columna Llega de la Tabla 11.5 es una iteración, no un número
    de movimientos: con una iteración menos la búsqueda no tiene el
    óptimo, y con esa iteración sí, aunque antes haya habido
    iteraciones sin ningún vecino permitido."""
    c, _ = nueve
    fila = ejemplo_ciudades.resumen(regla, tenencia, c, 1721)
    llegada = fila["llegada"]
    t = ciclo_inicial(c)
    atributos = ejemplo_ciudades.REGLAS[regla]
    mejores = []
    for iteraciones in (llegada - 1, llegada):
        _, mejor = tabu(t, longitud_ciclo(t, c), vecindad_2opt(c),
                        atributos, tenencia, por_iteraciones(iteraciones))
        mejores.append(mejor)
    assert mejores[0] > 1721 == mejores[1]


def test_calculo_a_mano_de_la_secuencia_inicial():
    """Lo que la sección 11.1 calcula a mano: 7 + 3 + 39 + 32 = 81."""
    cifras = ejemplo_maquina.cifras_a_mano()
    assert cifras["ManoTerminan"] == "8, 16, 19, 22, 33 y 39"
    assert cifras["ManoAtrasados"] == "1, 3, 5 y 4"
    assert eval(cifras["ManoSuma"]) == 81
    assert ejemplo_maquina.evaluar(ejemplo_maquina.inicial()) == 81


def test_datos_de_los_ejercicios():
    """La máquina de cuatro trabajos cumple lo que dice su script (el
    descenso no llega al óptimo y la búsqueda tabú sí), y el caso de
    10 ciudades tiene las longitudes del enunciado."""
    cifras = ejercicios.cifras_maquina()
    assert cifras["InicialValor"] == 75
    todas = [ejercicios.evaluar(s) for s in permutations(range(4))]
    assert todas.count(min(todas)) == 1
    diez = ejercicios.cifras_diez()
    assert (diez["DiezInicial"], diez["DiezOptimo"]) == ("89.18", "36.79")


def test_una_corrida_del_experimento_coincide_con_el_csv():
    """La corrida con memoria de largo plazo y la semilla 1 da la fila
    guardada en cap11/resultados/experimento.csv."""
    fila, perfil = experimento.correr(("frecuencia", 1))
    guardada = next(f for f in leer(experimento.CSV_CORRIDAS)
                    if (f["configuracion"], f["semilla"])
                    == ("frecuencia", "1"))
    assert [str(v) for v in fila] == list(guardada.values())
    assert len(perfil) == -(-int(guardada["iteraciones"])
                            // experimento.PASO)
