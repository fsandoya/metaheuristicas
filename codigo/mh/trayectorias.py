"""Búsqueda local iterada, vecindad variable y vecindades grandes.

Capítulo 9.

El multiarranque del capítulo 8 reinicia la búsqueda local desde cero.
Los métodos de este módulo la reinician cerca del óptimo local actual:

* la búsqueda local iterada (ILS) perturba el óptimo local y vuelve a
  aplicar la búsqueda local (Algoritmo 9.1);
* la búsqueda de vecindad variable (VNS) hace lo mismo, pero con una
  perturbación (sacudida) cada vez más fuerte mientras no mejore
  (Algoritmo 9.3);
* la búsqueda en vecindades grandes (LNS) destruye parte de la solución
  y la repara; su versión adaptativa (ALNS) elige entre varios
  operadores según su éxito (Algoritmo 9.4).

Ninguna función depende del problema: cada problema aporta su
perturbación, su sacudida o sus operadores, y su búsqueda local (ver
``mh.tsp``, ``mh.flowshop``, ``mh.mdp`` y ``mh.vrp``). Convención: f se
minimiza, como en ``mh.busqueda_local``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence
from typing import Any

from mh.busqueda_local import TOLERANCIA, Numero
from mh.grasp import elegir_indice

Mejora = Callable[[Any, Numero], tuple[Any, Numero]]
Parada = Callable[[int], bool]
Aceptacion = Callable[[Numero, Numero, random.Random], bool]
Operador = Callable[[Any, random.Random], Any]


def por_iteraciones(total: int) -> Parada:
    """Criterio de parada: se detiene tras ``total`` iteraciones."""
    return lambda k: k >= total


def sin_mejora(x: Any, valor: Numero) -> tuple[Any, Numero]:
    """Búsqueda local que no hace nada (VNS reducida)."""
    return x, valor


# [aceptacion_ini]
def aceptar_mejor(actual: Numero, nuevo: Numero,
                  rng: random.Random) -> bool:
    """Acepta la nueva si no es peor que la actual (mueve en empates)."""
    return nuevo <= actual + TOLERANCIA


def aceptar_siempre(actual: Numero, nuevo: Numero,
                    rng: random.Random) -> bool:
    """Acepta siempre la nueva: un paseo al azar entre óptimos locales."""
    return True


def aceptar_con_temperatura(temperatura: float) -> Aceptacion:
    """Acepta la nueva si no es peor que la actual y, si es peor, con
    probabilidad e^(-Δf/T), con T constante (como el recocido del
    capítulo 10)."""
    def aceptar(actual: Numero, nuevo: Numero,
                rng: random.Random) -> bool:
        delta = nuevo - actual
        return (delta <= TOLERANCIA
                or rng.random() < math.exp(-delta / temperatura))
    return aceptar
# [aceptacion_fin]


# [ils_ini]
def ils(
    x: Any,
    evaluar: Callable[[Any], Numero],
    mejorar: Mejora,
    perturbar: Operador,
    aceptar: Aceptacion,
    parada: Parada,
    rng: random.Random,
    historia: list | None = None,
) -> tuple[Any, Numero]:
    """Búsqueda local iterada (Algoritmo 9.1) desde x.
    ``perturbar(x, rng)`` da la solución perturbada, x', y
    ``mejorar(x', f(x'))`` devuelve el óptimo local x'' y su valor.
    ``historia`` guarda (f del óptimo local nuevo, f de la solución
    actual) de cada iteración."""
    x, valor = mejorar(x, evaluar(x))  # línea 1
    mejor, valor_mejor = x, valor  # línea 2
    k = 0
    while not parada(k):  # línea 3
        y = perturbar(x, rng)  # línea 4: x'
        y, valor_y = mejorar(y, evaluar(y))  # línea 5: x''
        if aceptar(valor, valor_y, rng):  # línea 6
            x, valor = y, valor_y
        if valor_y < valor_mejor - TOLERANCIA:  # línea 7
            mejor, valor_mejor = y, valor_y
        k += 1
        if historia is not None:
            historia.append((valor_y, valor))
    return mejor, valor_mejor  # línea 8
# [ils_fin]


# [vns_ini]
def vns(
    x: Any,
    evaluar: Callable[[Any], Numero],
    mejorar: Mejora,
    sacudir: Callable[[Any, int, random.Random], Any],
    k_max: int,
    parada: Parada,
    rng: random.Random,
    historia: list | None = None,
) -> tuple[Any, Numero]:
    """Búsqueda de vecindad variable (Algoritmo 9.3) desde x.
    ``sacudir(x, k, rng)`` da un punto al azar de la vecindad N_k(x).
    Con ``mejorar`` = descenso es la VNS básica; con la VND, la
    general, y con ``sin_mejora``, la reducida. ``historia`` guarda
    (k, f del óptimo local nuevo, f de x) de cada iteración."""
    x, valor = mejorar(x, evaluar(x))  # línea 1
    k, iteracion = 1, 0
    while not parada(iteracion):  # línea 2
        y = sacudir(x, k, rng)  # línea 3: sacudida, x'
        y, valor_y = mejorar(y, evaluar(y))  # línea 4: x''
        if historia is not None:
            historia.append((k, valor_y, valor))
        if valor_y < valor - TOLERANCIA:  # línea 5
            x, valor, k = y, valor_y, 1  # línea 6
        else:
            k = k + 1 if k < k_max else 1  # líneas 7 y 8
        iteracion += 1
    return x, valor  # línea 9
# [vns_fin]


# [alns_ini]
def alns(
    x: Any,
    evaluar: Callable[[Any], Numero],
    destruir: Sequence[Operador],
    reparar: Sequence[Operador],
    aceptar: Aceptacion,
    parada: Parada,
    rng: random.Random,
    segmento: int = 100,
    reaccion: float = 0.1,
    puntos: tuple[float, float, float] = (33, 9, 13),
    historia: list | None = None,
) -> tuple[Any, Numero, list[list[float]]]:
    """Búsqueda adaptativa en vecindades grandes (Algoritmo 9.4).
    Cada operador de ``destruir`` y de ``reparar`` recibe (x, rng).
    Con un solo operador de cada tipo es la LNS. ``puntos`` son los que
    gana el par usado si da una mejor solución global, si mejora a x o
    si es aceptado siendo peor que x; ``reaccion`` es r. Devuelve la
    mejor solución, su valor y los pesos finales (destrucción,
    reparación)."""
    valor = evaluar(x)
    mejor, valor_mejor = x, valor  # línea 1
    pesos = [[1.0] * len(destruir), [1.0] * len(reparar)]
    ganados = [[0.0] * len(destruir), [0.0] * len(reparar)]
    usos = [[0] * len(destruir), [0] * len(reparar)]
    k = 0
    while not parada(k):  # línea 2
        elegidos = [elegir_indice(w, rng.random()) for w in pesos]  # 3
        des, rep = elegidos
        y = reparar[rep](destruir[des](x, rng), rng)  # línea 4
        valor_y = evaluar(y)
        aceptada = aceptar(valor, valor_y, rng)  # línea 5
        if valor_y < valor_mejor - TOLERANCIA:  # línea 6
            mejor, valor_mejor, premio = y, valor_y, puntos[0]
        elif valor_y < valor - TOLERANCIA:
            premio = puntos[1]
        elif aceptada and valor_y > valor + TOLERANCIA:
            premio = puntos[2]
        else:
            premio = 0.0
        if aceptada:  # línea 7
            x, valor = y, valor_y
        for t in (0, 1):  # línea 8
            ganados[t][elegidos[t]] += premio
            usos[t][elegidos[t]] += 1
        k += 1
        if k % segmento == 0:  # línea 9
            actualizar_pesos(pesos, ganados, usos, reaccion)
        if historia is not None:
            historia.append((des, rep, valor_y, valor))
    return mejor, valor_mejor, pesos  # línea 10
# [alns_fin]


def actualizar_pesos(
    pesos: list[list[float]],
    ganados: list[list[float]],
    usos: list[list[int]],
    reaccion: float,
) -> None:
    """Fin de un segmento (línea 9 del Algoritmo 9.4): el peso w de cada
    operador usado pasa a (1 - r) w + r m, con m el promedio de los
    puntos que ganó en las veces que se usó en el segmento; luego los
    puntos y los usos vuelven a 0. Los no usados conservan su peso."""
    for w, g, u in zip(pesos, ganados, usos):
        for i in range(len(w)):
            if u[i]:
                media = g[i] / u[i]
                w[i] = (1 - reaccion) * w[i] + reaccion * media
            g[i], u[i] = 0.0, 0
