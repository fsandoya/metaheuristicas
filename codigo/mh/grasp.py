"""Multiarranque y GRASP (capítulo 8).

GRASP (greedy randomized adaptive search procedure) repite dos fases:
una construcción voraz aleatorizada y una búsqueda local. Este módulo
reúne las piezas que no dependen del problema:

* la lista restringida de candidatos (LRC), por valor y por
  cardinalidad, y la elección dentro de ella, uniforme o sesgada por
  el rango (funciones de sesgo de Bresina, 1996);
* la construcción aleatorizada (Algoritmo 8.1);
* el multiarranque y GRASP (Algoritmo 8.2) y GRASP reactivo
  (Algoritmo 8.3).

Cada problema aporta sus candidatos, su función voraz g y su búsqueda
local (ver ``mh.flowshop`` y ``mh.mdp``). Convención: f se minimiza,
como en ``mh.busqueda_local``; la función voraz g puede minimizarse
(el makespan parcial) o maximizarse (el aporte en el MDP).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

from mh.busqueda_local import TOLERANCIA, Numero

Sesgo = Callable[[int], float]
Mejora = Callable[[Any, Numero], tuple[Any, Numero]]


# [lrc_ini]
def umbral_lrc(
    valores: Mapping[Any, Numero], alfa: float, maximizar: bool = False
) -> float:
    """Umbral de la LRC por valor: g_min + α(g_max - g_min) si g se
    minimiza y g_max - α(g_max - g_min) si se maximiza."""
    if not 0 <= alfa <= 1:
        raise ValueError("alfa debe estar en [0, 1]")
    g_min, g_max = min(valores.values()), max(valores.values())
    if maximizar:
        return g_max - alfa * (g_max - g_min)
    return g_min + alfa * (g_max - g_min)


def lrc_valor(
    valores: Mapping[Any, Numero], alfa: float, maximizar: bool = False
) -> list:
    """LRC por valor: los candidatos cuyo g no es peor que el umbral,
    del mejor al peor (empates: en el orden de ``valores``)."""
    umbral = umbral_lrc(valores, alfa, maximizar)
    signo = -1 if maximizar else 1
    lista = [c for c, g in valores.items()
             if signo * (g - umbral) <= TOLERANCIA]
    return sorted(lista, key=lambda c: signo * valores[c])


def lrc_cardinalidad(
    valores: Mapping[Any, Numero], k: int, maximizar: bool = False
) -> list:
    """LRC por cardinalidad: los k mejores candidatos (todos, si hay
    menos de k), del mejor al peor."""
    if k < 1:
        raise ValueError("k debe ser positivo")
    signo = -1 if maximizar else 1
    return sorted(valores, key=lambda c: signo * valores[c])[:k]
# [lrc_fin]


# [sesgo_ini]
def sesgo_uniforme(r: int) -> float:
    """Todos los candidatos de la LRC valen lo mismo (GRASP básico)."""
    return 1.0


def sesgo_lineal(r: int) -> float:
    """Peso 1/r del candidato de rango r (r = 1 es el mejor)."""
    return 1 / r


def sesgo_logaritmico(r: int) -> float:
    """Peso 1/ln(r + 1)."""
    return 1 / math.log(r + 1)


def sesgo_exponencial(r: int) -> float:
    """Peso e^(-r)."""
    return math.exp(-r)


def sesgo_polinomial(n: float) -> Sesgo:
    """Sesgo polinomial de orden n: peso r^(-n)."""
    return lambda r: r ** -n


def probabilidades(tamano: int, sesgo: Sesgo = sesgo_uniforme
                   ) -> list[float]:
    """Probabilidad de elegir cada rango r = 1, ..., tamano:
    sesgo(r) dividido entre la suma de los pesos de la LRC."""
    pesos = [sesgo(r) for r in range(1, tamano + 1)]
    return [w / sum(pesos) for w in pesos]


def elegir_indice(pesos: Sequence[float], u: float) -> int:
    """Ruleta: con u en [0, 1), el primer índice k cuyo peso acumulado
    supera u veces la suma de los pesos."""
    objetivo, acumulado = u * sum(pesos), 0.0
    for k, peso in enumerate(pesos):
        acumulado += peso
        if objetivo < acumulado:
            return k
    return len(pesos) - 1  # solo si el redondeo deja fuera a u


def elegir_con_sesgo(
    lista: Sequence[Any], u: float, sesgo: Sesgo = sesgo_uniforme
) -> Any:
    """Candidato de la LRC (ordenada del mejor al peor) que toca al
    número u. Con el sesgo uniforme es el de la posición int(u·|LRC|),
    contada desde 0."""
    pesos = [sesgo(r) for r in range(1, len(lista) + 1)]
    return lista[elegir_indice(pesos, u)]
# [sesgo_fin]


# [construccion_ini]
class Piezas(NamedTuple):
    """Lo que la construcción necesita del problema: los elementos
    que se pueden agregar a s (ninguno si s está completa), la
    función voraz g(e, S) y la solución parcial con e agregado."""

    candidatos: Callable[[Any], list]
    valor: Callable[[Any, Any], Numero]
    agregar: Callable[[Any, Any], Any]


def construccion_aleatorizada(
    s: Any,
    piezas: Piezas,
    lrc: Callable[[dict], list],
    rng: random.Random,
    sesgo: Sesgo = sesgo_uniforme,
    traza: list | None = None,
) -> Any:
    """Construcción voraz aleatorizada (Algoritmo 8.1) desde s;
    ``lrc(g)`` arma la LRC con los valores de g. ``traza`` guarda
    (valores, LRC, u, elegido) de cada paso."""
    libres = piezas.candidatos(s)  # línea 1
    while libres:  # línea 2
        g = {e: piezas.valor(s, e) for e in libres}  # línea 3
        lista = lrc(g)  # línea 4
        u = rng.random()  # línea 5
        e = elegir_con_sesgo(lista, u, sesgo)
        s = piezas.agregar(s, e)  # línea 6
        if traza is not None:
            traza.append((g, lista, u, e))
        libres = piezas.candidatos(s)  # línea 7
    return s  # línea 8
# [construccion_fin]


def distribucion_construccion(
    s: Any,
    piezas: Piezas,
    lrc: Callable[[dict], list],
    sesgo: Sesgo = sesgo_uniforme,
    clave: Callable[[Any], Any] = tuple,
) -> dict[Any, float]:
    """Probabilidad exacta de cada solución que puede dar la
    construcción aleatorizada, recorriendo todas sus ramas. Solo sirve
    para instancias pequeñas. Cada solución se guarda como
    ``clave(s)``: una tupla, o un conjunto congelado en el MDP."""
    resultado: dict[Any, float] = {}

    def recorrer(s: Any, probabilidad: float) -> None:
        libres = piezas.candidatos(s)
        if not libres:
            k = clave(s)
            resultado[k] = resultado.get(k, 0.0) + probabilidad
            return
        lista = lrc({e: piezas.valor(s, e) for e in libres})
        for e, p in zip(lista, probabilidades(len(lista), sesgo)):
            recorrer(piezas.agregar(s, e), probabilidad * p)

    recorrer(s, 1.0)
    return resultado


# [multiarranque_ini]
def multiarranque(
    generar: Callable[[random.Random], Any],
    evaluar: Callable[[Any], Numero],
    mejorar: Mejora,
    iteraciones: int,
    rng: random.Random,
    historia: list | None = None,
) -> tuple[Any, Numero]:
    """Multiarranque (Algoritmo 8.2 con cualquier generador).
    ``mejorar(x, f(x))`` devuelve (x', f(x')). ``historia`` guarda
    (f generada, f mejorada) de cada iteración."""
    mejor, valor_mejor = None, math.inf  # línea 1
    for _ in range(iteraciones):  # línea 2
        x = generar(rng)  # línea 3
        valor = evaluar(x)
        x, valor_x = mejorar(x, valor)  # línea 4
        if historia is not None:
            historia.append((valor, valor_x))
        if valor_x < valor_mejor:  # línea 5
            mejor, valor_mejor = x, valor_x  # línea 6
    return mejor, valor_mejor  # línea 7


def grasp(
    construir: Callable[[float, random.Random], Any],
    evaluar: Callable[[Any], Numero],
    mejorar: Mejora,
    alfa: float,
    iteraciones: int,
    rng: random.Random,
    historia: list | None = None,
) -> tuple[Any, Numero]:
    """GRASP (Algoritmo 8.2): el multiarranque en el que cada solución
    sale de ``construir(alfa, rng)``, una construcción aleatorizada."""
    return multiarranque(lambda r: construir(alfa, r), evaluar,
                         mejorar, iteraciones, rng, historia)
# [multiarranque_fin]


# [reactivo_ini]
def grasp_reactivo(
    construir: Callable[[float, random.Random], Any],
    evaluar: Callable[[Any], Numero],
    mejorar: Mejora,
    alfas: Sequence[float],
    iteraciones: int,
    periodo: int,
    rng: random.Random,
    exponente: float = 1.0,
    historia: list | None = None,
) -> tuple[Any, Numero, list[float]]:
    """GRASP reactivo (Algoritmo 8.3; Prais y Ribeiro, 2000), con
    f > 0. Los pesos (ecuación 8.4) se elevan a ``exponente``
    (Ejercicio 8.8). ``historia`` guarda (α, f construida, f mejorada)
    de cada iteración. Devuelve la mejor solución, su f y las p."""
    m = len(alfas)
    p = [1 / m] * m  # línea 1
    suma, usos = [0.0] * m, [0] * m
    mejor, valor_mejor = None, math.inf  # línea 2
    for k in range(1, iteraciones + 1):  # línea 3
        i = elegir_indice(p, rng.random())  # línea 4
        x = construir(alfas[i], rng)  # línea 5
        valor = evaluar(x)
        x, valor_x = mejorar(x, valor)  # línea 6
        if valor_x <= 0:
            raise ValueError("GRASP reactivo supone f > 0")
        suma[i] += valor_x  # línea 7
        usos[i] += 1
        if historia is not None:
            historia.append((alfas[i], valor, valor_x))
        if valor_x < valor_mejor:  # línea 8
            mejor, valor_mejor = x, valor_x  # línea 9
        if k % periodo == 0:  # línea 10
            pesos = [(valor_mejor * usos[j] / suma[j]) ** exponente
                     if usos[j] else 1.0 for j in range(m)]  # línea 11
            p = [w / sum(pesos) for w in pesos]  # línea 12
    return mejor, valor_mejor, p  # línea 13
# [reactivo_fin]
