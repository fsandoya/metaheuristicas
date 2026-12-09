"""Búsqueda tabú.

Capítulo 11.

La búsqueda tabú va en cada iteración al mejor vecino permitido,
aunque empeore, y usa una memoria para no deshacer lo que acaba de
hacer (Algoritmo 11.1). La memoria no guarda soluciones, sino
atributos: la pareja de trabajos que se intercambió, las aristas que
salieron del ciclo. Un atributo prohibido es tabú durante un número de
iteraciones, la tenencia.

Ninguna función depende del problema. Cada problema aporta una
vecindad (``mh.busqueda_local.Vecindad``) y una función
``atributos(x, m)`` que devuelve dos grupos de atributos del
movimiento m desde x:

* ``revisar``: el movimiento es tabú si alguno de ellos es tabú;
* ``prohibir``: los que quedan tabú cuando el movimiento se hace.

Con el intercambio de dos trabajos, los dos grupos son la pareja
intercambiada (``pareja_intercambiada``). En el 2-opt del agente
viajero se prohíben las aristas que salen y se revisan las que entran
(``mh.tsp.atributos_2opt``). Convención: f se minimiza, como en
``mh.busqueda_local``.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from mh.busqueda_local import TOLERANCIA, Numero, Registro, Vecindad
from mh.trayectorias import Parada

Grupo = Iterable[Hashable]
Atributos = Callable[[Any, Any], tuple[Grupo, Grupo]]
Tenencia = int | tuple[int, int]


@dataclass
class Memoria:
    """Memoria de la búsqueda tabú.

    ``hasta[a]`` es la última iteración en la que el atributo a es
    tabú (corto plazo); ``veces[a]``, cuántas veces se lo ha prohibido
    (frecuencia, largo plazo).
    """

    hasta: dict[Hashable, int] = field(default_factory=dict)
    veces: dict[Hashable, int] = field(default_factory=dict)

    def es_tabu(self, atributos: Grupo, k: int) -> bool:
        """Alguno de los atributos es tabú en la iteración k."""
        return any(self.hasta.get(a, 0) >= k for a in atributos)

    def prohibir(self, atributos: Grupo, k: int, tenencia: int) -> None:
        """Los atributos son tabú hasta la iteración k + tenencia."""
        for a in atributos:
            self.hasta[a] = k + tenencia
            self.veces[a] = self.veces.get(a, 0) + 1

    def frecuencia(self, atributos: Grupo) -> int:
        """Veces que se han prohibido los atributos, en total."""
        return sum(self.veces.get(a, 0) for a in atributos)


def pareja_intercambiada(
    secuencia: Sequence[Hashable], m: tuple[int, int]
) -> tuple[Grupo, Grupo]:
    """Atributos del intercambio de las posiciones m = (i, j): la
    pareja de elementos que cambian de lugar. Es tabú volver a
    intercambiar la misma pareja."""
    pareja = frozenset((secuencia[m[0]], secuencia[m[1]]))
    return (pareja,), (pareja,)


def sortear_tenencia(tenencia: Tenencia,
                     rng: random.Random | None) -> int:
    """La tenencia fija, o un entero al azar del intervalo dado."""
    if isinstance(tenencia, int):
        return tenencia
    if rng is None:
        raise ValueError("la tenencia al azar necesita un generador")
    return rng.randint(*tenencia)


def por_evaluaciones(registro: Registro, total: int) -> Parada:
    """Criterio de parada: se detiene al terminar la iteración en la
    que el registro llega a ``total`` evaluaciones."""
    return lambda k: registro.evaluaciones >= total


# [tabu_ini]
def elegir_vecino(
    x: Any, valor: Numero, valor_mejor: Numero, vecindad: Vecindad,
    atributos: Atributos, memoria: Memoria, k: int, gamma: float,
    registro: Registro,
) -> tuple[Numero, Any, bool] | None:
    """El mejor movimiento permitido en la iteración k (líneas 4 a 6
    del Algoritmo 11.1): no es tabú, o lo es pero lleva a una solución
    mejor que la mejor encontrada (aspiración). Devuelve (Δf,
    movimiento, si era tabú), o None si no hay ninguno. En un empate
    queda el primero. Con gamma > 0, a los movimientos que no mejoran
    se les suma gamma por la frecuencia de sus atributos antes de
    compararlos (sección 11.4)."""
    elegido, nota_elegido = None, 0.0
    for m in vecindad.movimientos(x):
        delta = vecindad.delta(x, m)
        registro.evaluaciones += 1
        revisar, prohibir = atributos(x, m)
        es_tabu = memoria.es_tabu(revisar, k)
        aspira = valor + delta < valor_mejor - TOLERANCIA
        if es_tabu and not aspira:  # línea 4: no está permitido
            continue
        nota = delta
        if gamma and delta > -TOLERANCIA:
            nota += gamma * memoria.frecuencia(prohibir)
        if elegido is None or nota < nota_elegido - TOLERANCIA:
            elegido, nota_elegido = (delta, m, es_tabu), nota  # línea 6
    return elegido


def tabu(
    x: Any, valor: Numero, vecindad: Vecindad, atributos: Atributos,
    tenencia: Tenencia, parada: Parada,
    rng: random.Random | None = None, gamma: float = 0.0,
    memoria: Memoria | None = None, registro: Registro | None = None,
    aspirados: list[int] | None = None,
) -> tuple[Any, Numero]:
    """Búsqueda tabú (Algoritmo 11.1) desde x, con f(x) = valor.

    ``tenencia`` es un entero o un intervalo (mínima, máxima); con un
    intervalo se sortea en cada movimiento y hace falta ``rng``.
    ``parada(k)`` recibe las iteraciones hechas. ``registro`` cuenta
    las evaluaciones y guarda los movimientos; ``memoria`` queda con
    los atributos tabú y sus frecuencias; ``aspirados`` recibe las
    iteraciones en las que se hizo un movimiento tabú por aspiración.
    Devuelve la mejor solución encontrada y su valor.
    """
    memoria = memoria if memoria is not None else Memoria()
    registro = registro if registro is not None else Registro()
    mejor, valor_mejor = x, valor  # línea 1
    k = 0
    while not parada(k):  # línea 2
        k += 1  # línea 3
        antes = registro.evaluaciones
        elegido = elegir_vecino(x, valor, valor_mejor, vecindad,
                                atributos, memoria, k, gamma, registro)
        if elegido is None:  # línea 5: no hay vecinos permitidos
            if registro.evaluaciones == antes:
                break  # la vecindad está vacía: no hay nada que hacer
            continue
        delta, m, era_tabu = elegido
        plazo = sortear_tenencia(tenencia, rng)
        memoria.prohibir(atributos(x, m)[1], k, plazo)  # línea 7
        x = vecindad.aplicar(x, m)  # línea 8
        valor += delta
        registro.anotar(vecindad.nombre, m, delta, valor)
        if era_tabu and aspirados is not None:
            aspirados.append(k)
        if valor < valor_mejor - TOLERANCIA:  # línea 9
            mejor, valor_mejor = x, valor
    return mejor, valor_mejor  # línea 10
# [tabu_fin]
