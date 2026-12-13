"""Algoritmos genéticos y meméticos.

Capítulo 12.

Un algoritmo genético mantiene un conjunto de soluciones, la
población, y crea soluciones nuevas combinando dos de las que tiene
(cruce) y cambiándolas un poco al azar (mutación). Las mejores tienen
más oportunidades de ser padres (selección) y de seguir en la
población (reemplazo).

Ninguna función depende del problema. Cada problema aporta su
codificación (una cadena de bits, una permutación o un vector de
claves aleatorias), la función ``aptitud`` y los operadores que
corresponden a esa codificación. Convención: la aptitud se maximiza;
si el problema es de minimización, la aptitud es -f.

* ``genetico``: reemplazo generacional con elitismo (Algoritmo 12.1).
* ``cruce_orden``: cruce de orden para permutaciones (Algoritmo 12.2).
* ``genetico_estable``: reemplazo de estado estable; con una búsqueda
  local es un algoritmo memético (Algoritmo 12.3).
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Sequence
from typing import Any

from mh.busqueda_local import Numero
from mh.grasp import elegir_indice
from mh.trayectorias import Parada

Aptitud = Callable[[Any], Numero]
Seleccion = Callable[[Sequence[Numero], random.Random], int]
Cruce = Callable[[Sequence, Sequence, random.Random], list]
Mutacion = Callable[[list, random.Random], list]
Ajuste = Callable[[list], list]


# ----------------------------------------------------------------------
# Selección (sección 12.2)
# ----------------------------------------------------------------------

# [seleccion_ini]
def torneo(k: int = 2) -> Seleccion:
    """Selección por torneo: se toman k individuos al azar, con
    repetición, y gana el de mayor aptitud (en un empate, el primero
    que salió). Devuelve la función que elige el índice del ganador."""
    def elegir(aptitudes: Sequence[Numero], rng: random.Random) -> int:
        ganador = rng.randrange(len(aptitudes))
        for _ in range(k - 1):
            rival = rng.randrange(len(aptitudes))
            if aptitudes[rival] > aptitudes[ganador]:
                ganador = rival
        return ganador
    return elegir


def ruleta(aptitudes: Sequence[Numero], rng: random.Random) -> int:
    """Selección proporcional: el individuo i sale con probabilidad
    a_i / (a_1 + ... + a_mu). Las aptitudes no pueden ser negativas y
    alguna debe ser positiva."""
    if min(aptitudes) < 0 or max(aptitudes) <= 0:
        raise ValueError("la ruleta necesita aptitudes no negativas")
    return elegir_indice(aptitudes, rng.random())
# [seleccion_fin]


# ----------------------------------------------------------------------
# Cadenas binarias (sección 12.3)
# ----------------------------------------------------------------------

def cadena_al_azar(n: int, rng: random.Random) -> list[int]:
    """Cadena de n bits; cada uno vale 1 con probabilidad 1/2."""
    return [rng.randint(0, 1) for _ in range(n)]


def hijo_un_punto(p1: Sequence, p2: Sequence, c: int) -> list:
    """Los c primeros genes de p1 y el resto de p2."""
    return [*p1[:c], *p2[c:]]


def cruce_un_punto(p1: Sequence, p2: Sequence,
                   rng: random.Random) -> list:
    """Cruce de un punto, con el corte c al azar entre 1 y n - 1."""
    return hijo_un_punto(p1, p2, rng.randrange(1, len(p1)))


def cruce_uniforme(p1: Sequence, p2: Sequence,
                   rng: random.Random) -> list:
    """Cruce uniforme: cada gen viene de p1 o de p2 con la misma
    probabilidad."""
    return [a if rng.random() < 0.5 else b for a, b in zip(p1, p2)]


def mutacion_de_bits(pm: float) -> Mutacion:
    """Mutación de una cadena binaria: cada bit cambia con
    probabilidad pm."""
    def mutar(x: list, rng: random.Random) -> list:
        return [1 - b if rng.random() < pm else b for b in x]
    return mutar


# ----------------------------------------------------------------------
# Permutaciones (sección 12.3)
# ----------------------------------------------------------------------

# [orden_ini]
def hijo_orden(p1: Sequence, p2: Sequence, i: int, j: int) -> list:
    """Cruce de orden (OX) con los cortes i < j (Algoritmo 12.2). El
    hijo copia el tramo de las posiciones i a j - 1 de p1 y completa,
    desde la posición j y dando la vuelta, con los elementos que
    faltan en el orden en que están en p2 a partir de su posición j."""
    n = len(p1)
    hijo: list = [None] * n
    hijo[i:j] = p1[i:j]  # línea 1
    copiados = set(p1[i:j])
    k = j % n  # línea 2
    for t in range(n):  # línea 3: p2 desde la posición j
        v = p2[(j + t) % n]
        if v not in copiados:  # línea 4
            hijo[k] = v
            k = (k + 1) % n
    return hijo  # línea 5
# [orden_fin]


def cruce_orden(p1: Sequence, p2: Sequence, rng: random.Random) -> list:
    """Cruce de orden con dos cortes al azar, 0 <= i < j <= n."""
    i, j = sorted(rng.sample(range(len(p1) + 1), 2))
    return hijo_orden(p1, p2, i, j)


def mutacion_por_inversion(pm: float) -> Mutacion:
    """Con probabilidad pm invierte un tramo al azar de la
    permutación: un movimiento 2-opt al azar (capítulo 7)."""
    def mutar(x: list, rng: random.Random) -> list:
        if rng.random() < pm:
            i, j = sorted(rng.sample(range(len(x)), 2))
            x = [*x[:i], *reversed(x[i:j + 1]), *x[j + 1:]]
        return x
    return mutar


def mutacion_por_intercambio(pm: float) -> Mutacion:
    """Con probabilidad pm intercambia dos posiciones al azar."""
    def mutar(x: list, rng: random.Random) -> list:
        if rng.random() < pm:
            i, j = rng.sample(range(len(x)), 2)
            x = list(x)
            x[i], x[j] = x[j], x[i]
        return x
    return mutar


def mutacion_por_insercion(pm: float) -> Mutacion:
    """Con probabilidad pm saca un elemento al azar y lo inserta en
    otra posición al azar."""
    def mutar(x: list, rng: random.Random) -> list:
        if rng.random() < pm:
            i, k = rng.sample(range(len(x)), 2)
            x = list(x)
            x.insert(k, x.pop(i))
        return x
    return mutar


# ----------------------------------------------------------------------
# Claves aleatorias (sección 12.3)
# ----------------------------------------------------------------------

def claves_al_azar(n: int, rng: random.Random) -> list[float]:
    """Vector de n claves al azar en [0, 1)."""
    return [rng.random() for _ in range(n)]


def decodificar_claves(claves: Sequence[float]) -> list[int]:
    """Permutación que ordena las claves de menor a mayor (los
    empates, por índice): el decodificador de Bean (1994)."""
    return sorted(range(len(claves)), key=claves.__getitem__)


# ----------------------------------------------------------------------
# Los algoritmos
# ----------------------------------------------------------------------

def num_distintos(poblacion: Sequence[Sequence]) -> int:
    """Cuántos individuos distintos hay en la población."""
    return len({tuple(x) for x in poblacion})


# [genetico_ini]
def genetico(
    poblacion: Sequence[list], aptitud: Aptitud, seleccionar: Seleccion,
    cruzar: Cruce, mutar: Mutacion, generaciones: int,
    rng: random.Random, pc: float = 0.9, elite: int = 1,
    ajustar: Ajuste | None = None, historia: list | None = None,
) -> tuple[list, Numero]:
    """Algoritmo genético con reemplazo generacional (Algoritmo 12.1).

    ``poblacion`` son los mu individuos iniciales. En cada generación
    pasan sin cambios los ``elite`` mejores y el resto se crea con
    selección, cruce (con probabilidad ``pc``) y mutación. ``ajustar``,
    si se da, se aplica a cada hijo antes de evaluarlo: una reparación
    (sección 12.4) o una búsqueda local (sección 12.5). ``historia``
    recibe, por generación, (mejor aptitud, aptitud promedio,
    individuos distintos). Devuelve el mejor individuo encontrado y su
    aptitud.
    """
    pob = [list(x) for x in poblacion]  # línea 1
    apt = [aptitud(x) for x in pob]
    mu = len(pob)
    campeon = max(range(mu), key=apt.__getitem__)
    mejor, apt_mejor = pob[campeon], apt[campeon]
    for _ in range(generaciones):  # línea 2
        orden = sorted(range(mu), key=apt.__getitem__, reverse=True)
        nueva = [pob[i] for i in orden[:elite]]  # línea 3: la élite
        apt_nueva = [apt[i] for i in orden[:elite]]
        while len(nueva) < mu:  # línea 4
            p1 = pob[seleccionar(apt, rng)]  # línea 5
            p2 = pob[seleccionar(apt, rng)]
            if rng.random() < pc:  # línea 6
                hijo = cruzar(p1, p2, rng)
            else:
                hijo = list(p1)
            hijo = mutar(hijo, rng)  # línea 7
            if ajustar is not None:
                hijo = ajustar(hijo)
            nueva.append(hijo)  # línea 8
            apt_nueva.append(aptitud(hijo))
        pob, apt = nueva, apt_nueva  # línea 9
        campeon = max(range(mu), key=apt.__getitem__)
        if apt[campeon] > apt_mejor:
            mejor, apt_mejor = pob[campeon], apt[campeon]
        if historia is not None:
            historia.append((apt[campeon], statistics.fmean(apt),
                             num_distintos(pob)))
    return mejor, apt_mejor  # línea 10
# [genetico_fin]


# [estable_ini]
def genetico_estable(
    poblacion: Sequence[list], aptitud: Aptitud, seleccionar: Seleccion,
    cruzar: Cruce, mutar: Mutacion, parada: Parada,
    rng: random.Random, ajustar: Ajuste | None = None,
    historia: list | None = None,
) -> tuple[list, Numero]:
    """Algoritmo genético de estado estable (Algoritmo 12.3).

    En cada iteración nace un solo hijo, de dos padres distintos. El
    hijo entra en lugar del peor individuo si es mejor que él y si
    ningún otro tiene su misma aptitud, para que la población no se
    llene de copias. Con ``ajustar`` igual a una búsqueda local es un
    algoritmo memético; en ese caso los individuos de ``poblacion``
    deben ser ya óptimos locales. ``parada(k)`` recibe los hijos
    creados. ``historia`` recibe (k, mejor aptitud, aptitud promedio)
    cada vez que un hijo entra. Devuelve el mejor individuo y su
    aptitud.
    """
    pob = [list(x) for x in poblacion]  # línea 1
    apt = [aptitud(x) for x in pob]
    mu = len(pob)
    k = 0
    while not parada(k):  # línea 2
        k += 1
        a = seleccionar(apt, rng)  # línea 3
        b = seleccionar(apt, rng)
        while b == a:
            b = seleccionar(apt, rng)
        hijo = mutar(cruzar(pob[a], pob[b], rng), rng)  # línea 4
        if ajustar is not None:  # línea 5
            hijo = ajustar(hijo)
        apt_hijo = aptitud(hijo)
        peor = min(range(mu), key=apt.__getitem__)  # línea 6
        if apt_hijo > apt[peor] and apt_hijo not in apt:  # línea 7
            pob[peor], apt[peor] = hijo, apt_hijo  # línea 8
            if historia is not None:
                historia.append((k, max(apt), statistics.fmean(apt)))
    campeon = max(range(mu), key=apt.__getitem__)
    return pob[campeon], apt[campeon]  # línea 9
# [estable_fin]
