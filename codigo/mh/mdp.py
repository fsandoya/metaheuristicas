"""Problema de la diversidad máxima (MDP).

Dado un conjunto de n elementos con distancias c_ij, se busca un
subconjunto M de m elementos que maximice la suma de las distancias
entre sus pares de elementos distintos. El módulo tiene la enumeración
(capítulo 4), la constructiva voraz (capítulo 6), la vecindad por
intercambio de la búsqueda local (capítulo 7), la construcción
aleatorizada de GRASP (capítulo 8), la sacudida de la búsqueda de
vecindad variable (capítulo 9) y lo que piden la búsqueda dispersa y
el reencadenamiento de trayectorias (capítulo 13): una distancia entre
conjuntos, un método de combinación, los intercambios que acercan un
conjunto a otro y versiones rápidas, con numpy, de la construcción,
del descenso, del camino y de la combinación.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from itertools import combinations

import numpy as np

from mh.busqueda_local import TOLERANCIA, Registro, Vecindad
from mh.grasp import Piezas, construccion_aleatorizada, lrc_valor
from mh.tsp import Numero, _escalar


def diversidad(
    subconjunto: Iterable[int], distancias: Sequence[Sequence[Numero]]
) -> Numero:
    """div(M): suma de c_ij sobre los pares i < j de M.

    Cada par se cuenta una sola vez.
    """
    elementos = sorted(subconjunto)
    total: Numero = 0
    for i, j in combinations(elementos, 2):
        total += distancias[i][j]
    return _escalar(total)


def dispersion(
    subconjunto: Iterable[int], distancias: Sequence[Sequence[Numero]]
) -> Numero:
    """Menor distancia c_ij entre dos elementos distintos de M.

    Es el objetivo de la variante MaxMin (problema de la dispersión).
    """
    elementos = sorted(subconjunto)
    return _escalar(min(distancias[i][j]
                        for i, j in combinations(elementos, 2)))


def mdp_enumeracion(
    distancias: Sequence[Sequence[Numero]],
    m: int,
    objetivo: Callable[..., Numero] = diversidad,
) -> tuple[list[int], Numero]:
    """Mejor subconjunto de m elementos, revisando los C(n, m).

    ``objetivo`` es ``diversidad`` (MaxSum) o ``dispersion`` (MaxMin).
    En caso de empate devuelve el primero en orden lexicográfico.
    Solo sirve para n pequeño.
    """
    n = len(distancias)
    mejor = max(combinations(range(n), m),
                key=lambda s: objetivo(s, distancias))
    return list(mejor), objetivo(mejor, distancias)


# [mdp_voraz_ini]
def mdp_voraz(
    distancias: Sequence[Sequence[Numero]], m: int,
    traza: list | None = None,
) -> list[int]:
    """Constructiva voraz para el MDP (sección 6.8).

    Empieza con el elemento de mayor suma de distancias a todos y
    agrega, uno a uno, el que más aumenta div(M): el de mayor aporte
    g(v) = suma de c_uv sobre u en M. Empates: el menor índice. Si se
    da ``traza``, guarda en ella (elemento, aporte) en cada paso.
    """
    n = len(distancias)
    suma = [sum(distancias[i]) for i in range(n)]
    primero = max(range(n), key=lambda i: (suma[i], -i))
    elegidos = [primero]
    aporte = [distancias[primero][v] for v in range(n)]
    while len(elegidos) < m:
        libres = [v for v in range(n) if v not in elegidos]
        v = max(libres, key=lambda v: (aporte[v], -v))
        if traza is not None:
            traza.append((v, _escalar(aporte[v])))
        elegidos.append(v)
        for w in range(n):  # actualiza los aportes en O(n)
            aporte[w] += distancias[v][w]
    return sorted(elegidos)
# [mdp_voraz_fin]


# ----------------------------------------------------------------------
# Búsqueda local (capítulo 7)
# ----------------------------------------------------------------------

def aporte(
    v: int, subconjunto: Iterable[int],
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """g(v): suma de las distancias de v a los elementos del conjunto."""
    return sum(distancias[u][v] for u in subconjunto if u != v)


# [delta_mdp_ini]
def delta_intercambio(
    subconjunto: Sequence[int], u: int, v: int,
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Δf de sacar u de M y poner v en su lugar, con f = -div(M)
    (el libro minimiza). div cambia en g(v) - g(u) - c_uv: cuesta
    O(m), frente a O(m^2) de recalcular div."""
    cambio = (aporte(v, subconjunto, distancias)
              - aporte(u, subconjunto, distancias) - distancias[u][v])
    return -cambio


def vecindad_intercambio(
    distancias: Sequence[Sequence[Numero]],
) -> Vecindad:
    """Vecindad por intercambio de un elemento: m(n - m) vecinos."""
    n = len(distancias)
    return Vecindad(
        "intercambio",
        lambda s: ((u, v) for u in s for v in range(n) if v not in s),
        lambda s, mov: delta_intercambio(s, mov[0], mov[1], distancias),
        lambda s, mov: sorted([w for w in s if w != mov[0]] + [mov[1]]),
    )
# [delta_mdp_fin]


# ----------------------------------------------------------------------
# Construcción aleatorizada para GRASP (capítulo 8)
# ----------------------------------------------------------------------

# [mdp_aleatorizada_ini]
def piezas_mdp(distancias: Sequence[Sequence[Numero]], m: int) -> Piezas:
    """Construcción para el MDP (sección 8.5). Como en la voraz de la
    sección 6.8, el primer elemento se juzga por su suma de distancias
    a todos, y los demás por su aporte g(v) al conjunto parcial."""
    n = len(distancias)
    suma = [sum(fila) for fila in distancias]

    def candidatos(s: list[int]) -> list[int]:
        return [v for v in range(n) if v not in s] if len(s) < m else []

    def valor(s: list[int], v: int) -> Numero:
        return suma[v] if not s else aporte(v, s, distancias)

    return Piezas(candidatos, valor, lambda s, v: s + [v])


def mdp_aleatorizada(
    distancias: Sequence[Sequence[Numero]], m: int, alfa: float,
    rng: random.Random, traza: list | None = None,
) -> list[int]:
    """Conjunto de la construcción aleatorizada (Algoritmo 8.1). Como g
    se maximiza, la LRC tiene los candidatos con g(v) mayor o igual que
    g_max - α(g_max - g_min). Con α = 0 da el conjunto de ``mdp_voraz``,
    salvo en los empates, que se deciden al azar."""
    elegidos = construccion_aleatorizada(
        [], piezas_mdp(distancias, m),
        lambda g: lrc_valor(g, alfa, maximizar=True), rng, traza=traza)
    return sorted(elegidos)
# [mdp_aleatorizada_fin]


# ----------------------------------------------------------------------
# Búsqueda de vecindad variable (capítulo 9)
# ----------------------------------------------------------------------

# [sacudida_mdp_ini]
def intercambios_al_azar(
    subconjunto: Sequence[int], k: int, n: int, rng: random.Random
) -> list[int]:
    """Sacudida de la VNS (sección 9.3): saca k elementos de M al azar
    y pone en su lugar k de los que están fuera, también al azar. Da un
    conjunto al azar de N_k(M), los que comparten m - k elementos con M,
    todos con la misma probabilidad."""
    fuera = [v for v in range(n) if v not in subconjunto]
    salen = rng.sample(list(subconjunto), k)
    entran = rng.sample(fuera, k)
    return sorted([u for u in subconjunto if u not in salen] + entran)
# [sacudida_mdp_fin]


# ----------------------------------------------------------------------
# Búsqueda dispersa y reencadenamiento de trayectorias (capítulo 13)
# ----------------------------------------------------------------------

def mdp_al_azar(
    n: int, rng: random.Random, maximo: int = 100
) -> list[list[int]]:
    """Instancia del MDP con distancias enteras al azar entre 0 y
    ``maximo``, todas con la misma probabilidad: una matriz simétrica
    con ceros en la diagonal. Es la receta del Ejercicio 8.12."""
    c = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            c[i][j] = c[j][i] = rng.randint(0, maximo)
    return c


# [combinar_mdp_ini]
def distancia_conjuntos(a: Iterable[int], b: Iterable[int]) -> int:
    """d(A, B) = |A \\ B|: los elementos de A que no están en B. Si
    los dos conjuntos tienen m elementos, es el número de intercambios
    que llevan de uno al otro."""
    otros = set(b)
    return sum(1 for u in a if u not in otros)


def movimientos_hacia(
    x: Sequence[int], guia: Sequence[int]
) -> list[tuple[int, int]]:
    """Intercambios (u, v) que acercan x a la guía: sale un elemento u
    que la guía no tiene y entra uno v de la guía que le falta a x."""
    return [(u, v) for u in x if u not in guia
            for v in guia if v not in x]


def combinar_conjuntos(
    a: Sequence[int], b: Sequence[int],
    distancias: Sequence[Sequence[Numero]],
    traza: list | None = None,
) -> list[int]:
    """Método de combinación de la sección 13.2. El hijo conserva los
    elementos comunes de a y b y se completa, uno a uno, con el de
    mayor aporte g(v) entre los que están en uno solo de los dos
    (empates: el menor índice). Si no hay comunes, el primero es el de
    mayor suma de distancias a los demás de la unión. ``traza`` guarda
    (elemento, aporte) de cada paso."""
    hijo = sorted(set(a) & set(b))
    resto = sorted(set(a) ^ set(b))
    while len(hijo) < len(a):
        base = hijo if hijo else resto
        g = {v: aporte(v, base, distancias) for v in resto}
        v = max(resto, key=lambda v: (g[v], -v))
        if traza is not None:
            traza.append((v, _escalar(g[v])))
        hijo.append(v)
        resto.remove(v)
    return sorted(hijo)
# [combinar_mdp_fin]


# Versiones rápidas: guardan el vector de aportes g, con g[v] = suma
# de c[u][v] sobre u en M, y lo actualizan en O(n) después de cada
# cambio. numpy calcula de una vez los Δf de todos los intercambios.
# Dan lo mismo que las versiones claras; c es una matriz de numpy.

def aportes(subconjunto: Iterable[int], c: np.ndarray) -> np.ndarray:
    """Vector g de los aportes de todos los elementos al conjunto."""
    indices = np.asarray(sorted(subconjunto), dtype=int)
    return c[indices].sum(axis=0)


def _cuenta(registro: Registro | None) -> Registro:
    """El registro dado o uno nuevo."""
    return registro if registro is not None else Registro()


def diversidad_rapida(
    subconjunto: Iterable[int], c: np.ndarray
) -> Numero:
    """div(M) con numpy: la suma del triángulo superior de la
    submatriz de M."""
    indices = sorted(subconjunto)
    return _escalar(np.triu(c[np.ix_(indices, indices)], 1).sum())


def construccion_rapida(
    c: np.ndarray, m: int, alfa: float, rng: random.Random,
    registro: Registro | None = None,
) -> list[int]:
    """La construcción de ``mdp_aleatorizada`` con numpy: con el mismo
    generador da el mismo conjunto. Cuenta una evaluación por cada
    candidato al que se le calcula g."""
    registro = _cuenta(registro)
    dentro = np.zeros(len(c), dtype=bool)
    g = c.sum(axis=1)  # primer elemento: suma de distancias a todos
    for paso in range(m):
        libres = np.flatnonzero(~dentro)
        gl = g[libres]
        registro.evaluaciones += len(libres)
        umbral = gl.max() - alfa * (gl.max() - gl.min())
        lrc = libres[umbral - gl <= TOLERANCIA]
        lrc = lrc[np.argsort(-g[lrc], kind="stable")]
        v = lrc[min(int(rng.random() * len(lrc)), len(lrc) - 1)]
        dentro[v] = True
        g = c[v].copy() if paso == 0 else g + c[v]
    return np.flatnonzero(dentro).tolist()


# [descenso_rapido_ini]
def descenso_rapido(
    x: Sequence[int], valor: Numero, c: np.ndarray,
    registro: Registro | None = None,
) -> tuple[list[int], Numero]:
    """Descenso por intercambio con la regla de la mejor mejora.
    ``valor`` es f(x) = -div(x). Da el mismo óptimo local que el
    Algoritmo 7.1 con ``vecindad_intercambio`` y la regla "mejor"."""
    registro = _cuenta(registro)
    dentro = np.zeros(len(c), dtype=bool)
    dentro[list(x)] = True
    g = aportes(x, c)
    while True:
        us, vs = np.flatnonzero(dentro), np.flatnonzero(~dentro)
        # Δf de cada intercambio: g(u) + c_uv - g(v), fila u, columna v
        delta = g[us][:, None] + c[np.ix_(us, vs)] - g[vs][None, :]
        registro.evaluaciones += delta.size
        i, j = divmod(int(delta.argmin()), len(vs))
        if delta[i, j] >= -TOLERANCIA:  # ningún intercambio mejora
            return us.tolist(), valor
        u, v = us[i], vs[j]
        dentro[u], dentro[v] = False, True
        g += c[v] - c[u]  # los aportes se actualizan en O(n)
        valor += _escalar(delta[i, j])
# [descenso_rapido_fin]


def camino_rapido(
    inicial: Sequence[int], valor: Numero, guia: Sequence[int],
    c: np.ndarray, registro: Registro | None = None,
) -> list[tuple[list[int], Numero]]:
    """El camino del Algoritmo 13.2 entre dos conjuntos, con numpy: el
    mismo que da ``mh.dispersa.reencadenar`` con ``movimientos_hacia``
    y ``vecindad_intercambio``."""
    registro = _cuenta(registro)
    dentro = np.zeros(len(c), dtype=bool)
    dentro[list(inicial)] = True
    g = aportes(inicial, c)
    salen = sorted(set(inicial) - set(guia))
    entran = sorted(set(guia) - set(inicial))
    camino = [(sorted(inicial), valor)]
    while salen:
        us, vs = np.asarray(salen), np.asarray(entran)
        delta = g[us][:, None] + c[np.ix_(us, vs)] - g[vs][None, :]
        registro.evaluaciones += delta.size
        i, j = divmod(int(delta.argmin()), len(vs))
        u, v = salen.pop(i), entran.pop(j)
        dentro[u], dentro[v] = False, True
        g += c[v] - c[u]
        valor += _escalar(delta[i, j])
        camino.append((np.flatnonzero(dentro).tolist(), valor))
    return camino


def combinacion_rapida(
    a: Sequence[int], b: Sequence[int], c: np.ndarray,
    registro: Registro | None = None,
) -> list[int]:
    """El hijo de ``combinar_conjuntos`` con numpy. Cuenta una
    evaluación por cada candidato al que se le calcula g."""
    registro = _cuenta(registro)
    hijo = sorted(set(a) & set(b))
    resto = sorted(set(a) ^ set(b))
    g = aportes(hijo if hijo else resto, c)
    while len(hijo) < len(a):
        registro.evaluaciones += len(resto)
        v = resto.pop(int(g[resto].argmax()))
        g = c[v].copy() if not hijo else g + c[v]
        hijo.append(v)
    return sorted(hijo)
