"""Búsqueda dispersa y reencadenamiento de trayectorias (capítulo 13).

Los dos métodos combinan pocas soluciones, elegidas por su calidad y
por su diversidad, y no sortean nada al combinarlas. Este módulo reúne
lo que no depende del problema:

* el conjunto de referencia y la búsqueda dispersa (Algoritmo 13.1);
* el reencadenamiento de trayectorias (Algoritmo 13.2) y la elección
  de la solución del camino que se mejora;
* el conjunto de élite y GRASP con reencadenamiento de trayectorias
  (Algoritmo 13.3).

Cada problema aporta su distancia entre soluciones, su método de
combinación y los movimientos que acercan una solución a otra (ver
``mh.mdp``). Convención: f se minimiza, como en ``mh.busqueda_local``.
Una solución evaluada es el par (x, f(x)); dos soluciones son la misma
si son iguales con ``==``.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterable, Sequence
from itertools import combinations
from typing import Any

from mh.busqueda_local import Numero, Registro, Vecindad
from mh.grasp import Mejora, elegir_indice
from mh.trayectorias import Parada

Evaluada = tuple[Any, Numero]
Distancia = Callable[[Any, Any], Numero]
Camino = Callable[[Any, Numero, Any], Sequence[Evaluada]]


def esta(x: Any, soluciones: Iterable[Evaluada]) -> bool:
    """Indica si x es una de las soluciones evaluadas."""
    return any(x == y for y, _ in soluciones)


def mejor_de(soluciones: Sequence[Evaluada]) -> Evaluada:
    """La de menor f (la primera, si hay empate); (None, inf) si no
    hay ninguna."""
    return min(soluciones, key=lambda e: e[1], default=(None, math.inf))


# [referencia_ini]
def conjunto_de_referencia(
    soluciones: Sequence[Evaluada], b1: int, b2: int,
    distancia: Distancia,
) -> list[Evaluada]:
    """Conjunto de referencia: las b1 mejores soluciones y, una a una,
    las b2 más alejadas de las ya elegidas. La más alejada es la de
    mayor distancia mínima a las del conjunto (empates: la mejor)."""
    if b1 < 1:
        raise ValueError("b1 debe ser positivo")
    orden = sorted(soluciones, key=lambda e: e[1])
    referencia, resto = orden[:b1], orden[b1:]
    for _ in range(min(b2, len(resto))):
        lejania = [min(distancia(x, y) for y, _ in referencia)
                   for x, _ in resto]
        referencia.append(resto.pop(lejania.index(max(lejania))))
    return referencia
# [referencia_fin]


# [dispersa_ini]
def busqueda_dispersa(
    generar: Callable[[], Any],
    evaluar: Callable[[Any], Numero],
    mejorar: Mejora,
    combinar: Callable[[Any, Any], Any],
    distancia: Distancia,
    tam_p: int,
    b1: int,
    b2: int,
    parada: Parada,
    traza: list | None = None,
) -> Evaluada:
    """Búsqueda dispersa (Algoritmo 13.1). ``parada(k)`` recibe el
    número de vueltas completas del ciclo exterior y se consulta
    también antes de cada búsqueda local, para que un presupuesto de
    evaluaciones corte a tiempo. ``traza`` guarda ("referencia", R)
    cada vez que el conjunto cambia y ("combinacion", x, y, z, f(z)).
    Devuelve la mejor solución y su f."""
    referencia: list[Evaluada] = []  # línea 1
    vueltas = 0
    while True:  # línea 2
        poblacion = referencia[:b1]  # línea 3
        for _ in range(tam_p - len(poblacion)):  # línea 4
            if parada(vueltas):
                break
            x = generar()  # línea 5
            x, valor = mejorar(x, evaluar(x))
            if not esta(x, poblacion):  # línea 6: P es un conjunto
                poblacion.append((x, valor))
        referencia = conjunto_de_referencia(
            poblacion, b1, b2, distancia)  # línea 7
        _anotar(traza, "referencia", list(referencia))
        nuevas = list(referencia)  # línea 8
        while nuevas and not parada(vueltas):  # línea 9
            hijos: list[Evaluada] = []  # línea 10
            for (x, _), (y, _) in combinations(referencia, 2):
                if parada(vueltas):
                    break
                if not (esta(x, nuevas) or esta(y, nuevas)):
                    continue  # línea 11: pares con alguna nueva
                z = combinar(x, y)  # línea 12
                z, valor = mejorar(z, evaluar(z))
                _anotar(traza, "combinacion", x, y, z, valor)
                if not esta(z, referencia) and not esta(z, hijos):
                    hijos.append((z, valor))  # línea 13
            anterior = referencia
            referencia = sorted(  # línea 14: gana R en los empates
                anterior + hijos, key=lambda e: e[1])[:b1 + b2]
            nuevas = [e for e in referencia
                      if not esta(e[0], anterior)]  # línea 15
            _anotar(traza, "referencia", list(referencia))
        vueltas += 1
        if parada(vueltas):  # línea 16
            return mejor_de(referencia)  # línea 17
# [dispersa_fin]


def _anotar(traza: list | None, *suceso: Any) -> None:
    """Guarda un suceso en la traza, si se pidió."""
    if traza is not None:
        traza.append(suceso)


# [reencadenar_ini]
def reencadenar(
    inicial: Any,
    valor: Numero,
    guia: Any,
    hacia: Callable[[Any, Any], Iterable[Any]],
    vecindad: Vecindad,
    registro: Registro | None = None,
) -> list[Evaluada]:
    """Reencadenamiento de trayectorias (Algoritmo 13.2). ``valor`` es
    f de la solución inicial y ``hacia(x, guia)`` da los movimientos
    de la vecindad que acercan x a la guía. En cada paso se aplica el
    de menor Δf, aunque empeore (empates: el primero). Devuelve el
    camino: las soluciones desde la inicial hasta la guía, con su f."""
    registro = registro if registro is not None else Registro()
    x, camino = inicial, [(inicial, valor)]  # línea 1
    while True:
        movimientos = list(hacia(x, guia))  # línea 3
        if not movimientos:  # línea 2: x ya es la guía
            return camino  # línea 7
        deltas = [vecindad.delta(x, m) for m in movimientos]
        registro.evaluaciones += len(deltas)
        k = deltas.index(min(deltas))  # línea 4
        x = vecindad.aplicar(x, movimientos[k])  # línea 5
        valor += deltas[k]
        camino.append((x, valor))  # línea 6


def mejor_intermedia(
    camino: Sequence[Evaluada], margen: float = 0.0
) -> Evaluada | None:
    """La mejor solución del camino entre las que están al menos a
    ``margen`` · d pasos de cada extremo, y nunca a menos de uno,
    donde d es el número de pasos del camino (empates: la más cercana
    a la inicial). Devuelve None si no hay ninguna."""
    pasos = len(camino) - 1
    lejos = max(1, math.ceil(margen * pasos - 1e-9))
    tramo = camino[lejos:pasos - lejos + 1]
    return mejor_de(tramo) if tramo else None
# [reencadenar_fin]


# [elite_ini]
def actualizar_elite(
    elite: list[Evaluada], x: Any, valor: Numero,
    distancia: Distancia, tamano: int,
) -> bool:
    """Intenta meter x en el conjunto de élite, que se modifica. No
    entra si ya está. Si hay lugar, entra. Si el conjunto está lleno,
    entra solo si es mejor que alguna, y sale la más parecida a x
    entre las que son peores que x. Indica si entró."""
    if esta(x, elite):
        return False
    if len(elite) < tamano:
        elite.append((x, valor))
        return True
    peores = [k for k, (_, v) in enumerate(elite) if v > valor]
    if not peores:
        return False
    k = min(peores, key=lambda k: distancia(x, elite[k][0]))
    elite[k] = (x, valor)
    return True
# [elite_fin]


# [grasp_pr_ini]
def grasp_con_reencadenamiento(
    construir: Callable[[float, random.Random], Any],
    evaluar: Callable[[Any], Numero],
    mejorar: Mejora,
    camino: Camino,
    distancia: Distancia,
    alfa: float,
    parada: Parada,
    rng: random.Random,
    tam_elite: int = 10,
    margen: float = 0.25,
    ida_y_vuelta: bool = True,
    traza: list | None = None,
) -> Evaluada:
    """GRASP con reencadenamiento de trayectorias (Algoritmo 13.3).
    ``camino(inicial, f(inicial), guia)`` da el camino del Algoritmo
    13.2 y ``margen`` es el de ``mejor_intermedia``. Sin
    ``ida_y_vuelta`` solo se recorre el camino que sale de x.
    ``traza`` guarda (f(x), distancia a la guía, [f de cada solución
    intermedia mejorada]) en las iteraciones con camino. Devuelve la
    mejor solución y su f."""
    elite: list[Evaluada] = []  # línea 1
    k = 0
    while not parada(k):  # línea 2
        x = construir(alfa, rng)  # línea 3
        x, valor = mejorar(x, evaluar(x))
        pesos = [distancia(x, y) for y, _ in elite]
        if sum(pesos) > 0:  # línea 4: hay una de élite distinta de x
            i = elegir_indice(pesos, rng.random())  # línea 5
            guia, valor_guia = elite[i]
            extremos = [((x, valor), guia)]  # línea 6
            if ida_y_vuelta:
                extremos.append(((guia, valor_guia), x))
            halladas = []
            for (a, valor_a), b in extremos:
                z = mejor_intermedia(camino(a, valor_a, b), margen)
                if z is None:  # línea 7: el camino es muy corto
                    continue
                z, valor_z = mejorar(*z)  # línea 8
                actualizar_elite(elite, z, valor_z, distancia,
                                 tam_elite)  # línea 9
                halladas.append(valor_z)
            _anotar(traza, valor, pesos[i], halladas)
        actualizar_elite(elite, x, valor, distancia,
                         tam_elite)  # línea 10
        k += 1
    return mejor_de(elite)  # línea 11
# [grasp_pr_fin]
