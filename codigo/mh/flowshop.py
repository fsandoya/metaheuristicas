"""Evaluación de secuencias del flow shop de permutación (PFSP).

Una secuencia es una permutación (o una secuencia parcial) de los
trabajos 0, ..., n-1. Todas las máquinas procesan los trabajos en ese
mismo orden. ``tiempos[i][j]`` es el tiempo del trabajo j en la máquina
i. Los tiempos de terminación se calculan con la recursión

    C[i][k] = max(C[i-1][k], C[i][k-1]) + p[i][π_k],

donde π_k es el trabajo en la posición k y los términos con índice -1
valen cero.

El módulo tiene también la heurística NEH (capítulo 6), las vecindades
por inserción y por intercambio de la búsqueda local (capítulo 7), dos
construcciones aleatorizadas para GRASP (capítulo 8), las piezas del
voraz iterado y las inserciones al azar de la ILS y la VNS
(capítulo 9).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence

from mh.busqueda_local import Vecindad
from mh.grasp import Piezas, construccion_aleatorizada, lrc_valor


# [terminacion_ini]
def tiempos_terminacion(
    secuencia: Sequence[int], tiempos: Sequence[Sequence[int]]
) -> list[list[int]]:
    """Matriz C: C[i][k] es cuándo la máquina i termina la posición k."""
    m = len(tiempos)
    c = [[0] * len(secuencia) for _ in range(m)]
    for k, trabajo in enumerate(secuencia):  # línea 1
        for i in range(m):  # línea 2
            libre_trabajo = c[i - 1][k] if i > 0 else 0  # línea 3
            libre_maquina = c[i][k - 1] if k > 0 else 0  # línea 4
            inicio = max(libre_trabajo, libre_maquina)
            c[i][k] = inicio + tiempos[i][trabajo]  # línea 5
    return c  # línea 6
# [terminacion_fin]


def makespan(
    secuencia: Sequence[int], tiempos: Sequence[Sequence[int]]
) -> int:
    """Instante en que la última máquina termina el último trabajo."""
    if not secuencia:
        return 0
    return tiempos_terminacion(secuencia, tiempos)[-1][-1]


def tiempo_flujo_total(
    secuencia: Sequence[int], tiempos: Sequence[Sequence[int]]
) -> int:
    """Suma de los tiempos de terminación de los trabajos (flowtime)."""
    if not secuencia:
        return 0
    return sum(tiempos_terminacion(secuencia, tiempos)[-1])


def es_permutacion(secuencia: Sequence[int], n: int) -> bool:
    """Indica si la secuencia tiene cada trabajo 0, ..., n-1 una vez."""
    return len(secuencia) == n and sorted(secuencia) == list(range(n))


# [cota_taillard_ini]
def cota_inferior_taillard(tiempos: Sequence[Sequence[int]]) -> int:
    """Cota inferior del makespan usada por Taillard (1993).

    Es el máximo entre la carga de cada trabajo y, para cada máquina
    i, su carga total más el menor tiempo que un trabajo necesita
    antes de llegar a i y el menor que necesita después de salir.
    """
    m, n = len(tiempos), len(tiempos[0])
    carga_trabajo = max(
        sum(tiempos[i][j] for i in range(m)) for j in range(n)
    )
    mejor = carga_trabajo
    for i in range(m):
        antes = min(
            sum(tiempos[k][j] for k in range(i)) for j in range(n)
        )
        despues = min(
            sum(tiempos[k][j] for k in range(i + 1, m)) for j in range(n)
        )
        mejor = max(mejor, antes + sum(tiempos[i]) + despues)
    return mejor
# [cota_taillard_fin]


# [neh_ini]
def neh(
    tiempos: Sequence[Sequence[int]], traza: list | None = None
) -> list[int]:
    """Heurística NEH de Nawaz, Enscore y Ham (Algoritmo 6.7).

    Ordena los trabajos de mayor a menor tiempo total y los inserta uno
    a uno en la posición que da el menor makespan parcial. Los empates
    se deciden por el menor índice y por la primera posición. Si se da
    ``traza``, guarda en ella (trabajo, makespans, posición elegida).
    """
    m, n = len(tiempos), len(tiempos[0])
    total = [sum(tiempos[i][j] for i in range(m))
             for j in range(n)]  # línea 1
    orden = sorted(range(n), key=lambda j: (-total[j], j))  # línea 2
    secuencia = [orden[0]]  # línea 3
    for j in orden[1:]:  # línea 4
        candidatas = [secuencia[:k] + [j] + secuencia[k:]
                      for k in range(len(secuencia) + 1)]  # línea 5
        valores = [makespan(s, tiempos) for s in candidatas]
        k = valores.index(min(valores))  # línea 6
        secuencia = candidatas[k]
        if traza is not None:
            traza.append((j, valores, k))
    return secuencia  # línea 7
# [neh_fin]


# ----------------------------------------------------------------------
# Búsqueda local (capítulo 7)
# ----------------------------------------------------------------------

def movimientos_insercion(n: int) -> Iterator[tuple[int, int]]:
    """Movimientos (i, k): el trabajo de la posición i pasa a la
    posición k. Se omiten los pares (i, i - 1), que repiten el
    intercambio de dos trabajos vecinos: quedan (n - 1)^2 vecinos."""
    for i in range(n):
        for k in range(n):
            if k not in (i, i - 1):
                yield i, k


def reinsertar(secuencia: Sequence[int], i: int, k: int) -> list[int]:
    """Copia de la secuencia con el trabajo de la posición i movido a
    la posición k."""
    nueva = list(secuencia)
    nueva.insert(k, nueva.pop(i))
    return nueva


def movimientos_intercambio(n: int) -> Iterator[tuple[int, int]]:
    """Movimientos (i, j), i < j: se intercambian dos posiciones."""
    for i in range(n - 1):
        for j in range(i + 1, n):
            yield i, j


def intercambiar(secuencia: Sequence[int], i: int, j: int) -> list[int]:
    """Copia de la secuencia con las posiciones i y j intercambiadas."""
    nueva = list(secuencia)
    nueva[i], nueva[j] = nueva[j], nueva[i]
    return nueva


def vecindad_insercion(tiempos: Sequence[Sequence[int]]) -> Vecindad:
    """Vecindad por inserción para el makespan. Cada Δf recalcula el
    makespan en O(nm); la aceleración de Taillard evalúa las n
    posiciones de un mismo trabajo en O(nm) en total."""
    return Vecindad(
        "inserción",
        lambda s: movimientos_insercion(len(s)),
        lambda s, m: (makespan(reinsertar(s, *m), tiempos)
                      - makespan(s, tiempos)),
        lambda s, m: reinsertar(s, *m),
    )


def vecindad_intercambio(tiempos: Sequence[Sequence[int]]) -> Vecindad:
    """Vecindad por intercambio de dos trabajos para el makespan."""
    return Vecindad(
        "intercambio",
        lambda s: movimientos_intercambio(len(s)),
        lambda s, m: (makespan(intercambiar(s, *m), tiempos)
                      - makespan(s, tiempos)),
        lambda s, m: intercambiar(s, *m),
    )


# ----------------------------------------------------------------------
# Construcciones aleatorizadas para GRASP (capítulo 8)
# ----------------------------------------------------------------------

def sin_secuenciar(secuencia: Sequence[int], n: int) -> list[int]:
    """Trabajos que aún no están en la secuencia parcial."""
    return [j for j in range(n) if j not in secuencia]


# [al_final_ini]
def piezas_al_final(tiempos: Sequence[Sequence[int]]) -> Piezas:
    """Construcción de la 2.ª edición (sección 8.1): g(j) es el makespan
    de la secuencia parcial con j al final, y el trabajo elegido se
    agrega al final. Es miope; el libro la usa en los ejemplos de las
    secciones 8.1 y 8.3 y en la comparación de la sección 8.4.
    """
    n = len(tiempos[0])
    return Piezas(lambda s: sin_secuenciar(s, n),
                  lambda s, j: makespan(s + [j], tiempos),
                  lambda s, j: s + [j])
# [al_final_fin]


# [insertando_ini]
def mejor_insercion(
    secuencia: Sequence[int], trabajo: int,
    tiempos: Sequence[Sequence[int]],
) -> tuple[int, int]:
    """(posición, makespan) de la mejor inserción del trabajo en la
    secuencia parcial. Empates: la primera posición."""
    valores = [makespan([*secuencia[:k], trabajo, *secuencia[k:]],
                        tiempos) for k in range(len(secuencia) + 1)]
    k = valores.index(min(valores))
    return k, valores[k]


def piezas_insercion(tiempos: Sequence[Sequence[int]]) -> Piezas:
    """Construcción por inserción (sección 8.4): g(j) es el makespan de
    la mejor inserción de j en la secuencia parcial, y el trabajo
    elegido se inserta en esa posición."""
    n = len(tiempos[0])

    def agregar(s: list[int], j: int) -> list[int]:
        k, _ = mejor_insercion(s, j, tiempos)
        return s[:k] + [j] + s[k:]

    return Piezas(lambda s: sin_secuenciar(s, n),
                  lambda s, j: mejor_insercion(s, j, tiempos)[1],
                  agregar)


def construir_insertando(
    tiempos: Sequence[Sequence[int]], alfa: float, rng: random.Random,
    traza: list | None = None,
) -> list[int]:
    """Secuencia de la construcción aleatorizada por inserción, con la
    LRC por valor de parámetro alfa (Algoritmo 8.1)."""
    return construccion_aleatorizada(
        [], piezas_insercion(tiempos), lambda g: lrc_valor(g, alfa),
        rng, traza=traza)
# [insertando_fin]


def construir_al_final(
    tiempos: Sequence[Sequence[int]], alfa: float, rng: random.Random,
    traza: list | None = None,
) -> list[int]:
    """Secuencia de la construcción aleatorizada de la 2.ª edición."""
    return construccion_aleatorizada(
        [], piezas_al_final(tiempos), lambda g: lrc_valor(g, alfa),
        rng, traza=traza)


# ----------------------------------------------------------------------
# Voraz iterado (capítulo 9)
# ----------------------------------------------------------------------

# [voraz_iterado_ini]
def destruir(
    secuencia: Sequence[int], d: int, rng: random.Random
) -> tuple[list[int], list[int]]:
    """Destrucción (líneas 1 a 4 del Algoritmo 9.2): quita d trabajos
    al azar, uno a uno. Devuelve la secuencia parcial y los trabajos
    quitados, en el orden en que salieron."""
    parcial, quitados = list(secuencia), []  # línea 1
    for _ in range(d):  # línea 2
        j = parcial.pop(rng.randrange(len(parcial)))  # líneas 3 y 4
        quitados.append(j)
    return parcial, quitados


def reconstruir(
    parcial: Sequence[int], quitados: Sequence[int],
    tiempos: Sequence[Sequence[int]],
) -> tuple[list[int], int]:
    """Reconstrucción (líneas 5 a 7 del Algoritmo 9.2): reinserta los
    trabajos quitados, en ese orden, cada uno en su mejor posición,
    como NEH. Devuelve la secuencia y su makespan."""
    secuencia = list(parcial)
    valor = makespan(secuencia, tiempos)
    for j in quitados:  # línea 5
        k, valor = mejor_insercion(secuencia, j, tiempos)  # línea 6
        secuencia.insert(k, j)
    return secuencia, valor  # línea 7
# [voraz_iterado_fin]


def perturbacion_voraz(
    tiempos: Sequence[Sequence[int]], d: int
) -> Callable[[Sequence[int], random.Random], list[int]]:
    """Perturbación del voraz iterado: destruir y reconstruir."""
    def perturbar(secuencia: Sequence[int],
                  rng: random.Random) -> list[int]:
        parcial, quitados = destruir(secuencia, d, rng)
        return reconstruir(parcial, quitados, tiempos)[0]
    return perturbar


def temperatura_ruiz(
    tiempos: Sequence[Sequence[int]], factor: float = 0.4
) -> float:
    """Temperatura constante de Ruiz y Stützle (2007): el factor por el
    tiempo medio de una operación, dividido entre 10."""
    m, n = len(tiempos), len(tiempos[0])
    return factor * sum(map(sum, tiempos)) / (10 * n * m)


def inserciones_al_azar(
    secuencia: Sequence[int], k: int, rng: random.Random
) -> list[int]:
    """k movimientos de inserción al azar, uno tras otro: la
    perturbación de la ILS y la sacudida de la VNS en el flow shop
    (secciones 9.3 y 9.5)."""
    nueva = list(secuencia)
    for _ in range(k):
        i, j = rng.sample(range(len(nueva)), 2)
        nueva.insert(j, nueva.pop(i))
    return nueva
