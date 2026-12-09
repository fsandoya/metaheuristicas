"""Matheurísticas: una metaheurística y un modelo de programación
entera que trabajan juntos.

Capítulo 15.

El ALNS del capítulo 9 guarda en un conjunto R' las rutas de las
soluciones buenas que encuentra. Al terminar, la partición de
conjuntos (ecuación 4.10, con R' en lugar de todas las rutas) elige la
mejor combinación de esas rutas (Algoritmo 15.1). El modelo se
resuelve con HiGHS, el solver de programación entera que trae SciPy
(``scipy.optimize.milp``).

Un conjunto de rutas es un diccionario: la clave es el conjunto de
clientes de la ruta, y el valor, (costo, ruta). De cada conjunto de
clientes se guarda solo la ruta más barata que se haya visto.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from mh.busqueda_local import TOLERANCIA, Numero
from mh.instancias import InstanciaCVRP
from mh.trayectorias import Aceptacion, Operador, Parada, alns
from mh.vrp import Rutas, costo_ruta, costo_solucion

ConjuntoRutas = dict[frozenset[int], tuple[float, list[int]]]


# [guardar_rutas_ini]
def guardar_rutas(
    conjunto: ConjuntoRutas,
    rutas: Rutas,
    distancias: Sequence[Sequence[Numero]],
) -> int:
    """Agrega a ``conjunto`` las rutas de una solución (líneas 1 y 5
    del Algoritmo 15.1, donde se llama R'). Si ya hay una ruta con los
    mismos clientes, se queda la más barata. Devuelve cuántas entradas
    cambiaron."""
    cambios = 0
    for ruta in rutas:
        if not ruta:
            continue
        clave = frozenset(ruta)
        costo = costo_ruta(ruta, distancias)
        anterior = conjunto.get(clave)
        if anterior is None or costo < anterior[0] - TOLERANCIA:
            conjunto[clave] = (costo, list(ruta))
            cambios += 1
    return cambios
# [guardar_rutas_fin]


def particion_conjuntos(
    conjunto: ConjuntoRutas, n: int, max_rutas: int | None = None
) -> tuple[list[list[int]], float]:
    """Resuelve la partición de conjuntos (ecuación 4.10) con las rutas
    de ``conjunto`` (línea 6 del Algoritmo 15.1): elige rutas que
    visiten a cada cliente 1, ..., n exactamente una vez, con el menor
    costo total y, si se da ``max_rutas`` (K), a lo sumo K rutas.
    HiGHS lo resuelve hasta el óptimo (sin tolerancia ni límite de
    tiempo). Lanza ValueError si no hay ninguna partición posible."""
    # [particion_ini]
    claves = list(conjunto)
    costos = np.array([conjunto[c][0] for c in claves], dtype=float)
    filas = [i - 1 for c in claves for i in sorted(c)]
    columnas = [j for j, c in enumerate(claves) for _ in c]
    a = csc_matrix((np.ones(len(filas)), (filas, columnas)),
                   shape=(n, len(claves)))  # los a_iR
    restricciones = [LinearConstraint(a, 1, 1)]
    if max_rutas is not None:
        restricciones.append(
            LinearConstraint(np.ones((1, len(claves))), 0, max_rutas))
    res = milp(costos, constraints=restricciones,
               integrality=np.ones(len(claves)), bounds=Bounds(0, 1),
               options={"mip_rel_gap": 0.0})
    if res.status != 0:
        raise ValueError(f"la partición no tiene solución: {res.message}")
    usadas = np.flatnonzero(res.x > 0.5)
    elegidas = [conjunto[claves[j]][1] for j in usadas]
    return elegidas, float(res.fun)
    # [particion_fin]


@dataclass
class ResultadoMatheuristica:
    """Lo que devuelve ``alns_particion``."""

    alns: list[list[int]]  # mejor solución del ALNS, x gorro
    valor_alns: float
    mejor: list[list[int]]  # la mejor entre x gorro y la partición
    valor: float
    rutas_guardadas: int  # |R'| al final
    segundos_alns: float = 0.0  # dependen del equipo
    segundos_particion: float = 0.0


# [alns_particion_ini]
def alns_particion(
    instancia: InstanciaCVRP,
    x: Rutas,
    destruir: Sequence[Operador],
    reparar: Sequence[Callable[[tuple, random.Random], Rutas]],
    aceptar: Aceptacion,
    parada: Parada,
    rng: random.Random,
    umbral: float = math.inf,
    **opciones,
) -> ResultadoMatheuristica:
    """ALNS con partición de conjuntos (Algoritmo 15.1) desde x.

    Corre el ALNS de ``mh.trayectorias`` (Algoritmo 9.4); cada vez que
    una reparación da una solución x' con f(x') <= (1 + umbral)
    f(x gorro), donde x gorro es la mejor solución vista hasta ese
    momento (incluida x'), sus rutas entran en R'. Al final resuelve
    la partición de conjuntos con R'. Con ``umbral`` infinito guarda
    todas las rutas. ``opciones`` pasa al ALNS (segmento, reaccion,
    puntos)."""
    d = instancia.distancias.tolist()
    conjunto: ConjuntoRutas = {}
    guardar_rutas(conjunto, x, d)  # línea 1
    mejor_visto = [costo_solucion(x, d)]  # f(x gorro)

    def con_registro(reparacion):
        def envuelta(parcial, generador):
            y = reparacion(parcial, generador)  # línea 3
            valor = costo_solucion(y, d)
            # f(x gorro) ya con x', como después de la línea 4
            mejor_visto[0] = min(mejor_visto[0], valor)
            if valor <= (1 + umbral) * mejor_visto[0]:  # línea 5
                guardar_rutas(conjunto, y, d)
            return y
        return envuelta

    inicio = time.perf_counter()
    sombrero, valor_sombrero, _ = alns(  # líneas 2 a 5
        x, lambda r: costo_solucion(r, d), destruir,
        [con_registro(r) for r in reparar], aceptar, parada, rng,
        **opciones)
    medio = time.perf_counter()
    elegidas, valor = particion_conjuntos(  # línea 6
        conjunto, instancia.num_clientes)
    fin = time.perf_counter()
    if valor < valor_sombrero - TOLERANCIA:  # línea 7
        mejor, valor_mejor = elegidas, valor
    else:
        mejor, valor_mejor = sombrero, valor_sombrero
    return ResultadoMatheuristica(  # línea 8
        sombrero, valor_sombrero, mejor, valor_mejor, len(conjunto),
        medio - inicio, fin - medio)
# [alns_particion_fin]
