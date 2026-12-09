"""Problema del agente viajero (TSP): evaluación y métodos.

Una solución es un ciclo hamiltoniano representado como una
permutación de las ciudades 0, 1, ..., n-1. El arco de regreso a la
primera ciudad está implícito: no se repite la ciudad inicial.

Además de la evaluación, el módulo tiene la enumeración (capítulo 1),
el algoritmo exacto de Held y Karp (capítulo 3), las heurísticas
constructivas del capítulo 6 (vecino más cercano, inserción y
Christofides) y las vecindades de la búsqueda local del capítulo 7
(2-opt y Or-opt, completas o con listas de candidatos, y el 2-opt con
bits de no mirar), y el doble puente, la perturbación de la búsqueda
local iterada (capítulo 9). También da el vecino al azar del recocido
simulado (capítulo 10) y los atributos de un movimiento 2-opt para la
búsqueda tabú (capítulo 11).
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from itertools import combinations, permutations

import networkx as nx

from mh.arboles import prim
from mh.busqueda_local import TOLERANCIA, Registro, Vecindad
from mh.grafos import red_completa
from mh.recorridos import circuito_euleriano

Numero = int | float
REGLAS_INSERCION = ("cercana", "lejana", "barata", "aleatoria")


def _escalar(valor: Numero) -> Numero:
    """Convierte escalares de numpy a int o float de Python."""
    return valor.item() if hasattr(valor, "item") else valor


def es_ciclo_valido(ciclo: Sequence[int], n: int) -> bool:
    """Indica si ``ciclo`` visita cada ciudad 0, ..., n-1 una sola vez."""
    return len(ciclo) == n and sorted(ciclo) == list(range(n))


def longitud_ciclo(
    ciclo: Sequence[int], distancias: Sequence[Sequence[Numero]]
) -> Numero:
    """Longitud total del ciclo, incluido el arco de regreso.

    Para k = 0 el índice ``ciclo[k - 1]`` es la última ciudad, de modo
    que el primer término de la suma es justamente el arco de regreso.
    """
    total: Numero = 0
    for k in range(len(ciclo)):
        total += distancias[ciclo[k - 1]][ciclo[k]]
    return _escalar(total)


def ciclo_canonico(ciclo: Sequence[int]) -> list[int]:
    """Representante único de un ciclo simétrico.

    Rota el ciclo para que empiece en la ciudad 0 y elige el sentido de
    recorrido cuyo segundo elemento es menor. Dos ciclos iguales salvo
    rotación o sentido tienen el mismo representante.
    """
    lista = list(ciclo)
    inicio = lista.index(0)
    rotado = lista[inicio:] + lista[:inicio]
    inverso = [rotado[0]] + rotado[:0:-1]
    return min(rotado, inverso)


def ciclo_aleatorio(n: int, rng: random.Random) -> list[int]:
    """Ciclo al azar, todos con igual probabilidad, desde la ciudad 0."""
    resto = list(range(1, n))
    rng.shuffle(resto)
    return [0, *resto]


# [enumeracion_ini]
def enumerar_ciclos(n: int) -> Iterator[list[int]]:
    """Genera cada ciclo de n ciudades una sola vez.

    Todos empiezan en la ciudad 0. De las dos secuencias que recorren
    el mismo ciclo en sentidos opuestos solo se genera aquella cuya
    segunda ciudad es menor que la última: son (n - 1)!/2 ciclos.
    """
    if n < 3:
        raise ValueError("se necesitan al menos 3 ciudades")
    for resto in permutations(range(1, n)):
        if resto[0] < resto[-1]:
            yield [0, *resto]


def ciclo_optimo_enumeracion(
    distancias: Sequence[Sequence[Numero]],
) -> tuple[list[int], Numero]:
    """Resuelve el TSP evaluando todos los ciclos (solo n pequeño)."""
    mejor_ciclo: list[int] = []
    mejor_valor: Numero | None = None
    for ciclo in enumerar_ciclos(len(distancias)):
        valor = longitud_ciclo(ciclo, distancias)
        if mejor_valor is None or valor < mejor_valor:
            mejor_ciclo, mejor_valor = ciclo, valor
    return mejor_ciclo, mejor_valor
# [enumeracion_fin]


# [inversion_ini]
def movimientos_inversion(n: int) -> list[tuple[int, int]]:
    """Pares (i, j) de posiciones cuyo tramo se puede invertir.

    La posición 0 queda fija. Se excluye (1, n - 1): invertir todo
    salvo la primera ciudad da el mismo ciclo en sentido contrario.
    Quedan n(n - 3)/2 movimientos, uno por vecino distinto.
    """
    return [
        (i, j)
        for i in range(1, n - 1)
        for j in range(i + 1, n)
        if (i, j) != (1, n - 1)
    ]


def invertir_tramo(ciclo: Sequence[int], i: int, j: int) -> list[int]:
    """Copia del ciclo con el tramo de las posiciones i..j invertido."""
    ciclo = list(ciclo)
    return ciclo[:i] + ciclo[i : j + 1][::-1] + ciclo[j + 1 :]
# [inversion_fin]


# [held_karp_ini]
def held_karp(
    distancias: Sequence[Sequence[Numero]],
    tablas: dict | None = None,
) -> tuple[list[int], Numero]:
    """TSP exacto por programación dinámica (Algoritmo 3.4).

    H[(S, j)] es la longitud del camino más corto que sale de la ciudad
    0, visita las ciudades del conjunto S y termina en j, que está en
    S. S se guarda como un entero cuyo bit k vale 1 si la ciudad k está
    en S. Tiempo O(n^2 2^n) y memoria O(n 2^n). Si se da el diccionario
    tablas, se guardan en él H y pred, para mostrarlas.
    """
    n = len(distancias)
    if n < 3:
        raise ValueError("se necesitan al menos 3 ciudades")
    H: dict[tuple[int, int], Numero] = {}
    pred: dict[tuple[int, int], int] = {}  # ciudad anterior a j
    for j in range(1, n):  # línea 1
        H[(1 << j, j)], pred[(1 << j, j)] = distancias[0][j], 0
    for tamano in range(2, n):  # línea 2
        for S in combinations(range(1, n), tamano):  # línea 3
            mascara = sum(1 << k for k in S)
            for j in S:  # línea 4
                sin_j = mascara & ~(1 << j)
                H[(mascara, j)], pred[(mascara, j)] = min(  # línea 5
                    (H[(sin_j, i)] + distancias[i][j], i)
                    for i in S if i != j)
    todas = (1 << n) - 2  # las ciudades 1, ..., n-1
    longitud, j = min((H[(todas, j)] + distancias[j][0], j)
                      for j in range(1, n))  # línea 6
    ciclo, mascara = [], todas  # línea 7: se reconstruye hacia atrás
    while j != 0:  # línea 8
        ciclo.append(j)  # línea 9: al final se invierte
        mascara, j = mascara & ~(1 << j), pred[(mascara, j)]
    if tablas is not None:
        tablas.update(H=H, pred=pred)
    return [0, *reversed(ciclo)], _escalar(longitud)  # línea 10
# [held_karp_fin]


# [vmc_ini]
def vecino_mas_cercano(
    distancias: Sequence[Sequence[Numero]],
    inicio: int = 0,
    traza: list | None = None,
) -> list[int]:
    """Heurística del vecino más cercano (Algoritmo 6.2).

    Los empates se deciden por el menor índice. Si se da ``traza``,
    guarda en ella (actual, siguiente, distancia) en cada paso.
    """
    n = len(distancias)
    ciclo = [inicio]  # línea 1
    libres = [j for j in range(n) if j != inicio]
    while libres:  # línea 2
        actual = ciclo[-1]  # línea 3: la ciudad libre más cercana
        siguiente = min(libres, key=lambda j: (distancias[actual][j], j))
        ciclo.append(siguiente)  # línea 4
        libres.remove(siguiente)
        if traza is not None:
            traza.append((actual, siguiente,
                          _escalar(distancias[actual][siguiente])))
    return ciclo  # línea 5: el arco de regreso está implícito
# [vmc_fin]


def incremento(
    ciclo: Sequence[int], k: int, v: int,
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Aumento de la longitud si v se inserta entre ciclo[k] y la
    ciudad siguiente: c_av + c_vb - c_ab."""
    a, b = ciclo[k], ciclo[(k + 1) % len(ciclo)]
    return distancias[a][v] + distancias[v][b] - distancias[a][b]


def mejor_posicion(
    ciclo: Sequence[int], v: int, distancias: Sequence[Sequence[Numero]]
) -> tuple[Numero, int]:
    """Menor incremento al insertar v y la posición k donde se logra
    (en un empate, la primera)."""
    return min((incremento(ciclo, k, v, distancias), k)
               for k in range(len(ciclo)))


def elegir_ciudad(
    regla: str, libres: list[int], cercania: dict[int, Numero],
    ciclo: list[int], distancias: Sequence[Sequence[Numero]],
    rng: random.Random | None,
) -> int:
    """Ciudad que se inserta según la regla (línea 3 del
    Algoritmo 6.3). cercania[v] es c(v, S); empates: menor índice."""
    if regla == "cercana":
        return min(libres, key=lambda v: (cercania[v], v))
    if regla == "lejana":
        return max(libres, key=lambda v: (cercania[v], -v))
    if regla == "barata":
        return min(libres, key=lambda v: (
            mejor_posicion(ciclo, v, distancias)[0], v))
    if regla == "aleatoria":
        return rng.choice(libres)
    raise ValueError(f"regla desconocida: {regla}")


# [insercion_ini]
def insercion(
    distancias: Sequence[Sequence[Numero]],
    regla: str = "lejana",
    inicio: int = 0,
    rng: random.Random | None = None,
    traza: list | None = None,
) -> list[int]:
    """Heurística de inserción (Algoritmo 6.3).

    ``regla`` es "cercana", "lejana", "barata" o "aleatoria"; la
    aleatoria necesita ``rng``. Si se da ``traza``, guarda en ella
    (v, a, b, incremento) en cada paso: v quedó entre a y b.
    """
    if regla == "aleatoria" and rng is None:
        raise ValueError("la regla aleatoria necesita un generador")
    n = len(distancias)
    ciclo = [inicio]  # línea 1
    libres = [v for v in range(n) if v != inicio]
    cercania = {v: distancias[inicio][v] for v in libres}  # c(v, S)
    while libres:  # línea 2
        v = elegir_ciudad(regla, libres, cercania, ciclo,
                          distancias, rng)  # línea 3
        aumento, k = mejor_posicion(ciclo, v, distancias)  # línea 4
        ciclo.insert(k + 1, v)  # línea 5
        libres.remove(v)
        for w in libres:  # línea 6
            cercania[w] = min(cercania[w], distancias[v][w])
        if traza is not None:
            b = ciclo[(k + 2) % len(ciclo)]
            traza.append((v, ciclo[k], b, _escalar(aumento)))
    return ciclo  # línea 7
# [insercion_fin]


def emparejamiento_minimo(
    vertices: Sequence[int], distancias: Sequence[Sequence[Numero]]
) -> list[tuple[int, int]]:
    """Emparejamiento perfecto de costo mínimo entre un número par de
    vértices, con networkx (algoritmo de Edmonds)."""
    grafo = nx.Graph()
    for a, b in combinations(vertices, 2):
        grafo.add_edge(a, b, weight=_escalar(distancias[a][b]))
    pares = nx.min_weight_matching(grafo)
    return sorted((min(a, b), max(a, b)) for a, b in pares)


def atajos(circuito: Sequence[int]) -> list[int]:
    """Ciclo que visita las ciudades en el orden en que aparecen por
    primera vez en el circuito: salta las ya visitadas."""
    ciclo, vistas = [], set()
    for v in circuito:
        if v not in vistas:
            vistas.add(v)
            ciclo.append(v)
    return ciclo


# [christofides_ini]
def christofides(
    distancias: Sequence[Sequence[Numero]], pasos: dict | None = None
) -> list[int]:
    """Heurística de Christofides (Algoritmo 6.4).

    Si se da el diccionario ``pasos``, guarda en él el árbol, los
    vértices de grado impar, el emparejamiento y el circuito.
    """
    n = len(distancias)
    arbol = prim(red_completa(distancias))  # línea 1 (Algoritmo 2.4)
    grado = [0] * n
    for i, j, _ in arbol:
        grado[i] += 1
        grado[j] += 1
    impares = [v for v in range(n) if grado[v] % 2 == 1]  # línea 2
    pares = emparejamiento_minimo(impares, distancias)  # línea 3
    multigrafo = [(i, j) for i, j, _ in arbol] + pares  # línea 4
    circuito = circuito_euleriano(n, multigrafo, 0)  # línea 5
    ciclo = atajos(circuito)  # línea 6
    if pasos is not None:
        pasos.update(arbol=arbol, impares=impares,
                     emparejamiento=pares, circuito=circuito)
    return ciclo  # línea 7
# [christofides_fin]


# ----------------------------------------------------------------------
# Búsqueda local (capítulo 7)
# ----------------------------------------------------------------------

def inversiones(n: int) -> Iterator[tuple[int, int]]:
    """Los movimientos de movimientos_inversion, generados uno a uno
    (en el mismo orden) para no armar la lista completa."""
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            if (i, j) != (1, n - 1):
                yield i, j


# [delta_2opt_ini]
def delta_2opt(
    ciclo: Sequence[int], i: int, j: int,
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Cambio de longitud al invertir el tramo de las posiciones i a j
    (ecuación 7.1): salen {a, b} y {d, e}; entran {a, d} y {b, e}.

    Supone distancias simétricas y cuesta O(1), frente a O(n) de
    recalcular la longitud de todo el ciclo.
    """
    a, b = ciclo[i - 1], ciclo[i]
    d, e = ciclo[j], ciclo[(j + 1) % len(ciclo)]
    return (distancias[a][d] + distancias[b][e]
            - distancias[a][b] - distancias[d][e])


def vecindad_2opt(distancias: Sequence[Sequence[Numero]]) -> Vecindad:
    """Vecindad 2-opt completa, con evaluación incremental."""
    return Vecindad(
        "2-opt",
        lambda ciclo: inversiones(len(ciclo)),
        lambda ciclo, m: delta_2opt(ciclo, m[0], m[1], distancias),
        lambda ciclo, m: invertir_tramo(ciclo, m[0], m[1]),
    )
# [delta_2opt_fin]


def movimientos_or_opt(
    n: int, largos: Sequence[int] = (1, 2, 3)
) -> Iterator[tuple[int, int, int, bool]]:
    """Movimientos (i, k, p, invertido) del Or-opt.

    El tramo de k ciudades que empieza en la posición i (i >= 1: la
    ciudad de la posición 0 no se mueve) pasa a la arista p, la que une
    las posiciones p y p + 1 (módulo n), al derecho o invertido. Se
    omiten las aristas que tocan el tramo. Un tramo de una ciudad no se
    invierte.
    """
    for k in largos:
        for i in range(1, n - k + 1):
            for p in range(n):
                if i - 1 <= p <= i + k - 1:
                    continue
                yield i, k, p, False
                if k > 1:
                    yield i, k, p, True


def delta_or_opt(
    ciclo: Sequence[int], movimiento: tuple[int, int, int, bool],
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Cambio de longitud de un movimiento Or-opt, en O(1).

    Al sacar el tramo s..t de entre a y b se ahorra c_as + c_tb - c_ab;
    al ponerlo en la arista {u, v} se gasta c_us + c_tv - c_uv (con s y
    t intercambiados si el tramo va invertido).
    """
    i, k, p, invertido = movimiento
    n = len(ciclo)
    s, t = ciclo[i], ciclo[i + k - 1]
    a, b = ciclo[i - 1], ciclo[(i + k) % n]
    u, v = ciclo[p], ciclo[(p + 1) % n]
    ahorro = distancias[a][s] + distancias[t][b] - distancias[a][b]
    if invertido:
        s, t = t, s
    gasto = distancias[u][s] + distancias[t][v] - distancias[u][v]
    return gasto - ahorro


def mover_tramo(
    ciclo: Sequence[int], movimiento: tuple[int, int, int, bool]
) -> list[int]:
    """Copia del ciclo con el movimiento Or-opt aplicado."""
    i, k, p, invertido = movimiento
    tramo = list(ciclo[i:i + k])
    if invertido:
        tramo.reverse()
    resto = list(ciclo[:i]) + list(ciclo[i + k:])
    lugar = resto.index(ciclo[p]) + 1
    return resto[:lugar] + tramo + resto[lugar:]


def vecindad_or_opt(
    distancias: Sequence[Sequence[Numero]],
    largos: Sequence[int] = (1, 2, 3),
) -> Vecindad:
    """Vecindad Or-opt completa: tramos de 1 a 3 ciudades."""
    return Vecindad(
        "Or-opt",
        lambda ciclo: movimientos_or_opt(len(ciclo), largos),
        lambda ciclo, m: delta_or_opt(ciclo, m, distancias),
        mover_tramo,
    )


# [candidatos_ini]
def listas_candidatos(
    distancias: Sequence[Sequence[Numero]], k: int
) -> list[list[int]]:
    """Los k vecinos más cercanos de cada ciudad, del más cercano al
    más lejano (en un empate, el de menor índice)."""
    n = len(distancias)
    return [
        sorted((j for j in range(n) if j != i),
               key=lambda j: (distancias[i][j], j))[:k]
        for i in range(n)
    ]


def inversiones_candidatas(
    ciclo: Sequence[int], distancias: Sequence[Sequence[Numero]],
    candidatos: Sequence[Sequence[int]],
) -> Iterator[tuple[int, int]]:
    """Movimientos 2-opt cuya arista nueva {a, d} une a la ciudad a con
    uno de sus candidatos d más cercano que su vecino actual en el
    ciclo (criterio de ganancia). Cada movimiento sale una sola vez."""
    n = len(ciclo)
    pos = {v: k for k, v in enumerate(ciclo)}
    vistos = set()
    for a in ciclo:
        for sentido in (1, -1):  # arista con el sucesor o el predecesor
            b = ciclo[(pos[a] + sentido) % n]
            for d in candidatos[a]:
                if distancias[a][d] >= distancias[a][b]:
                    break  # las listas están ordenadas
                if sentido == 1:
                    e1, e2 = sorted((pos[a], pos[d]))
                else:
                    e1, e2 = sorted(((pos[a] - 1) % n, (pos[d] - 1) % n))
                if e2 - e1 < 2 or (e1, e2) == (0, n - 1):
                    continue  # aristas contiguas: no hay movimiento
                if (e1 + 1, e2) not in vistos:
                    vistos.add((e1 + 1, e2))
                    yield e1 + 1, e2
# [candidatos_fin]


def vecindad_2opt_candidatos(
    distancias: Sequence[Sequence[Numero]],
    candidatos: Sequence[Sequence[int]],
) -> Vecindad:
    """Vecindad 2-opt restringida por las listas de candidatos."""
    return Vecindad(
        "2-opt",
        lambda ciclo: inversiones_candidatas(ciclo, distancias,
                                             candidatos),
        lambda ciclo, m: delta_2opt(ciclo, m[0], m[1], distancias),
        lambda ciclo, m: invertir_tramo(ciclo, m[0], m[1]),
    )


def or_opt_candidatos(
    ciclo: Sequence[int], candidatos: Sequence[Sequence[int]],
    largos: Sequence[int] = (1, 2, 3),
) -> Iterator[tuple[int, int, int, bool]]:
    """Movimientos Or-opt que ponen un extremo del tramo junto a uno de
    sus candidatos: el tramo va a una de las dos aristas de ese
    candidato. Cada movimiento sale una sola vez."""
    n = len(ciclo)
    pos = {v: k for k, v in enumerate(ciclo)}
    for k in largos:
        for i in range(1, n - k + 1):
            extremos = (ciclo[i], ciclo[i + k - 1])
            aristas = set()
            for c in (c for x in extremos for c in candidatos[x]):
                for p in (pos[c], (pos[c] - 1) % n):
                    if not i - 1 <= p <= i + k - 1:
                        aristas.add(p)
            for p in sorted(aristas):
                yield i, k, p, False
                if k > 1:
                    yield i, k, p, True


def vecindad_or_opt_candidatos(
    distancias: Sequence[Sequence[Numero]],
    candidatos: Sequence[Sequence[int]],
    largos: Sequence[int] = (1, 2, 3),
) -> Vecindad:
    """Vecindad Or-opt restringida por las listas de candidatos."""
    return Vecindad(
        "Or-opt",
        lambda ciclo: or_opt_candidatos(ciclo, candidatos, largos),
        lambda ciclo, m: delta_or_opt(ciclo, m, distancias),
        mover_tramo,
    )


def invertir_ciclico(
    ciclo: list[int], pos: list[int], i: int, j: int
) -> None:
    """Invierte en su lugar el tramo de las posiciones i a j, que puede
    dar la vuelta por el final, y actualiza las posiciones."""
    n = len(ciclo)
    largo = (j - i) % n + 1
    for s in range(largo // 2):
        x, y = (i + s) % n, (j - s) % n
        ciclo[x], ciclo[y] = ciclo[y], ciclo[x]
        pos[ciclo[x]], pos[ciclo[y]] = x, y


def aplicar_2opt_corto(
    ciclo: list[int], pos: list[int], e1: int, e2: int
) -> None:
    """Quita las aristas de las posiciones e1 < e2 e invierte el más
    corto de los dos tramos que quedan: el ciclo resultante es el
    mismo, recorrido en uno u otro sentido."""
    n = len(ciclo)
    if e2 - e1 <= n - (e2 - e1):
        invertir_ciclico(ciclo, pos, e1 + 1, e2)
    else:
        invertir_ciclico(ciclo, pos, e2 + 1, e1)


# [mejora_desde_ini]
def mejora_desde(
    a: int, ciclo: list[int], pos: list[int],
    distancias: Sequence[Sequence[Numero]],
    candidatos: Sequence[Sequence[int]], registro: Registro,
) -> tuple[Numero, int, int, tuple[int, ...]] | None:
    """Primer movimiento 2-opt que mejora y agrega una arista {a, d}
    con d candidato de a (líneas 5 a 13 del Algoritmo 7.2)."""
    n = len(ciclo)
    for sentido in (1, -1):  # línea 5: sucesor y predecesor
        b = ciclo[(pos[a] + sentido) % n]
        for d in candidatos[a]:  # línea 6
            if distancias[a][d] >= distancias[a][b]:
                break  # línea 7: ninguno de los siguientes sirve
            e = ciclo[(pos[d] + sentido) % n]  # línea 8
            registro.evaluaciones += 1
            delta = (distancias[a][d] + distancias[b][e]
                     - distancias[a][b] - distancias[d][e])  # línea 9
            if delta < -TOLERANCIA:  # línea 10
                x, y = (a, d) if sentido == 1 else (b, e)
                e1, e2 = sorted((pos[x], pos[y]))
                return delta, e1, e2, (a, b, d, e)
    return None
# [mejora_desde_fin]


# [no_mirar_ini]
def descenso_2opt_rapido(
    ciclo: Sequence[int], distancias: Sequence[Sequence[Numero]],
    candidatos: Sequence[Sequence[int]],
    registro: Registro | None = None,
) -> tuple[list[int], Numero]:
    """Descenso 2-opt con listas de candidatos y bits de no mirar
    (Algoritmo 7.2). en_cola[v] es verdadero si el bit de v está
    apagado. Devuelve el óptimo local, desde la misma ciudad inicial,
    y su longitud."""
    registro = registro if registro is not None else Registro()
    n = len(ciclo)
    t = list(ciclo)
    pos = [0] * n
    for k, v in enumerate(t):
        pos[v] = k
    valor = longitud_ciclo(t, distancias)
    mejoro = True
    while mejoro:  # líneas 1 y 14: hasta una pasada sin movimientos
        mejoro = False
        cola, en_cola = deque(t), [True] * n  # línea 2
        while cola:  # línea 3
            a = cola.popleft()  # línea 4: se enciende su bit
            en_cola[a] = False
            hallado = mejora_desde(a, t, pos, distancias, candidatos,
                                   registro)
            if hallado is None:
                continue
            delta, e1, e2, extremos = hallado
            aplicar_2opt_corto(t, pos, e1, e2)  # línea 11
            valor += delta
            registro.anotar("2-opt", (e1 + 1, e2), delta, valor)
            mejoro = True
            for v in extremos:  # línea 12: se apagan cuatro bits
                if not en_cola[v]:
                    cola.append(v)
                    en_cola[v] = True
    k = t.index(ciclo[0])
    return t[k:] + t[:k], valor
# [no_mirar_fin]


# ----------------------------------------------------------------------
# Perturbación de la búsqueda local iterada (capítulo 9)
# ----------------------------------------------------------------------

# [doble_puente_ini]
def doble_puente(
    ciclo: Sequence[int], cortes: Sequence[int]
) -> list[int]:
    """Doble puente (Martin, Otto y Felten, 1991). Con los cortes
    a < b < c < d se quitan las aristas que llegan a las posiciones a,
    b, c y d; quedan los tramos A = [a, b), B = [b, c), C = [c, d) y
    D = [d, a), que da la vuelta, y se unen en el orden A D C B.
    Cambia cuatro aristas, sin invertir ningún tramo."""
    a, b, c, d = cortes
    t = list(ciclo)
    return t[a:b] + t[d:] + t[:a] + t[c:d] + t[b:c]


def doble_puente_aleatorio(
    ciclo: Sequence[int], rng: random.Random
) -> list[int]:
    """Doble puente con cuatro cortes al azar: cada uno de los C(n, 4)
    dobles puentes tiene la misma probabilidad."""
    cortes = sorted(rng.sample(range(len(ciclo)), 4))
    return doble_puente(ciclo, cortes)
# [doble_puente_fin]

# ----------------------------------------------------------------------
# Vecino al azar para el recocido simulado (capítulo 10)
# ----------------------------------------------------------------------

# [vecino_2opt_ini]
def vecino_2opt_al_azar(
    distancias: Sequence[Sequence[Numero]],
) -> Callable[[Sequence[int], Numero, random.Random], tuple]:
    """Función ``vecino(ciclo, valor, rng)`` para ``mh.recocido``:
    sortea uno de los n(n - 3)/2 movimientos 2-opt, todos con la misma
    probabilidad, y devuelve el ciclo vecino y su longitud, calculada
    con el incremento, en O(1)."""
    movimientos = movimientos_inversion(len(distancias))

    def vecino(ciclo: Sequence[int], valor: Numero,
               rng: random.Random) -> tuple[list[int], Numero]:
        i, j = rng.choice(movimientos)
        delta = delta_2opt(ciclo, i, j, distancias)
        return invertir_tramo(ciclo, i, j), valor + delta

    return vecino
# [vecino_2opt_fin]

# ----------------------------------------------------------------------
# Atributos del 2-opt para la búsqueda tabú (capítulo 11)
# ----------------------------------------------------------------------

Arista = tuple[int, int]
Par = tuple[Arista, Arista]


def arista(a: int, b: int) -> Arista:
    """La arista {a, b}, con el extremo menor primero."""
    return (a, b) if a < b else (b, a)


# [atributos_2opt_ini]
def aristas_2opt(
    ciclo: Sequence[int], m: tuple[int, int]
) -> tuple[Par, Par]:
    """Las dos aristas que salen y las dos que entran con el
    movimiento 2-opt m = (i, j)."""
    i, j = m
    a, b = ciclo[i - 1], ciclo[i]
    d, e = ciclo[j], ciclo[(j + 1) % len(ciclo)]
    return (arista(a, b), arista(d, e)), (arista(a, d), arista(b, e))


def atributos_2opt(
    ciclo: Sequence[int], m: tuple[int, int]
) -> tuple[Par, Par]:
    """Atributos (revisar, prohibir) para ``mh.tabu``: el movimiento
    es tabú si alguna de las aristas que entran es tabú, y al hacerlo
    quedan tabú las dos que salen."""
    salen, entran = aristas_2opt(ciclo, m)
    return entran, salen
# [atributos_2opt_fin]
