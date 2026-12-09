"""Un algoritmo genético en la diversidad máxima (secciones 12.1 y
12.4).

Nueve ciudades, m = 4. Un individuo es una cadena de nueve bits, uno
por ciudad, que vale 1 si la ciudad se elige. El cruce de un punto y
la mutación de bits no respetan la restricción de elegir m ciudades.
El script compara tres maneras de tratarla:

- rechazar: la aptitud es div(M) si la cadena tiene m unos, y 0 si no;
- penalizar: a div(M) se le resta RHO por cada ciudad que sobra o que
  falta;
- reparar: a cada hijo se le quitan o se le añaden ciudades, según su
  aporte g(v) (sección 6.8), hasta que tiene m.

Genera:

- tablas/cap12/poblacion.tex y tablas/cap12/generacion.tex: la
  población inicial y los hijos de la primera generación con la
  semilla SEMILLA y la aptitud que rechaza (Ejemplo 12.1);
- tablas/cap12/mdp_cifras.tex: las cifras que cita el texto, entre
  ellas cuántas de las corridas con las semillas 1 a CORRIDAS llegan
  al óptimo con cada manera.

Uso, desde la carpeta codigo/:  python -m cap12.ejemplo_mdp
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterable, Sequence
from itertools import combinations, permutations
from math import ceil, comb

from cap04.datos import ciudades_ecuador
from mh.aleatorio import crear_generador
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.genetico import (
    cruce_un_punto,
    genetico,
    hijo_un_punto,
    mutacion_de_bits,
    torneo,
)
from mh.mdp import aporte, diversidad, mdp_enumeracion
from mh.rutas import carpeta_tablas

M = 4
MU = 6  # individuos de la población
PC = 0.9  # probabilidad de cruce
GENERACIONES = 10
SEMILLA = 565  # la corrida del Ejemplo 12.1
CORRIDAS = 200
RHO = 2000  # penalización por ciudad que sobra o que falta
RHO_BAJA = 1500
MANERAS = ("rechazar", "penalizar", "reparar")
FUENTE = (f"cap12/ejemplo_mdp.py, semilla {SEMILLA} y semillas "
          f"1-{CORRIDAS}")


def cadena(conjunto: Iterable[int], n: int) -> list[int]:
    """Cadena de n bits con unos en las posiciones del conjunto."""
    conjunto = set(conjunto)
    return [1 if v in conjunto else 0 for v in range(n)]


def elegidos(x: Sequence[int]) -> list[int]:
    """El conjunto M de la cadena: las posiciones de sus unos."""
    return [v for v, bit in enumerate(x) if bit]


def aptitud_que_rechaza(c, m: int) -> Callable[[Sequence[int]], int]:
    """div(M) si la cadena tiene m unos; 0 si tiene más o menos."""
    def aptitud(x: Sequence[int]) -> int:
        return diversidad(elegidos(x), c) if sum(x) == m else 0
    return aptitud


def aptitud_penalizada(c, m: int,
                       rho: float) -> Callable[[Sequence[int]], float]:
    """div(M) menos rho por cada ciudad que sobra o que falta."""
    def aptitud(x: Sequence[int]) -> float:
        return diversidad(elegidos(x), c) - rho * abs(sum(x) - m)
    return aptitud


# [reparar_ini]
def reparar(x: Sequence[int], c, m: int) -> list[int]:
    """Cadena con m unos: si sobran ciudades, sale la que menos aporta
    a la diversidad; si faltan, entra la que más aporta."""
    conjunto = elegidos(x)
    while len(conjunto) > m:
        conjunto.remove(
            min(conjunto, key=lambda v: aporte(v, conjunto, c)))
    while len(conjunto) < m:
        fuera = [v for v in range(len(x)) if v not in conjunto]
        conjunto.append(
            max(fuera, key=lambda v: aporte(v, conjunto, c)))
    return cadena(conjunto, len(x))
# [reparar_fin]


def poblacion_al_azar(mu: int, n: int, m: int,
                      rng: random.Random) -> list[list[int]]:
    """mu cadenas al azar con m unos cada una."""
    return [cadena(rng.sample(range(n), m), n) for _ in range(mu)]


def correr(semilla: int, manera: str, c, generaciones: int = GENERACIONES,
           rho: float = RHO, eventos: list | None = None,
           historia: list | None = None) -> tuple[int, list[int]]:
    """Una corrida del Algoritmo 12.1. Devuelve la mayor diversidad
    entre los individuos evaluados que tienen M unos (0 si no hubo
    ninguno) y el mejor individuo según la aptitud. ``eventos``
    recibe, en orden, los padres elegidos, los cortes y las
    mutaciones."""
    n = len(c)
    rng = crear_generador(semilla)
    poblacion = poblacion_al_azar(MU, n, M, rng)
    aptitud = {"rechazar": aptitud_que_rechaza(c, M),
               "penalizar": aptitud_penalizada(c, M, rho),
               "reparar": aptitud_que_rechaza(c, M)}[manera]
    factible = [0]

    def evaluar(x):
        if sum(x) == M:
            factible[0] = max(factible[0], diversidad(elegidos(x), c))
        return aptitud(x)

    elegir, mutar_bits = torneo(2), mutacion_de_bits(1 / n)

    def seleccionar(aptitudes, r):
        i = elegir(aptitudes, r)
        if eventos is not None:
            eventos.append(("padre", i))
        return i

    def cruzar(p1, p2, r):
        corte = r.randrange(1, n)  # como mh.genetico.cruce_un_punto
        if eventos is not None:
            eventos.append(("corte", corte))
        return hijo_un_punto(p1, p2, corte)

    def mutar(x, r):
        y = mutar_bits(x, r)
        if eventos is not None:
            eventos.append(("mutacion", list(x), y))
        return y

    ajustar = None
    if manera == "reparar":
        def ajustar(x):
            return reparar(x, c, M)
    mejor, _ = genetico(poblacion, evaluar, seleccionar, cruzar, mutar,
                        generaciones, rng, pc=PC, ajustar=ajustar,
                        historia=historia)
    return factible[0], mejor


def hijos_de(eventos: list) -> list[tuple]:
    """Agrupa los eventos por hijo: (padre 1, padre 2, corte o None,
    cadena tras el cruce, cadena tras la mutación)."""
    hijos, k = [], 0
    while k < len(eventos):
        p1, p2 = eventos[k][1], eventos[k + 1][1]
        k += 2
        corte = None
        if eventos[k][0] == "corte":
            corte = eventos[k][1]
            k += 1
        _, antes, despues = eventos[k]
        k += 1
        hijos.append((p1, p2, corte, antes, despues))
    return hijos


def al_azar(semilla: int, evaluaciones: int, c) -> int:
    """La mayor diversidad de ``evaluaciones`` conjuntos al azar."""
    rng = crear_generador(semilla)
    return max(diversidad(rng.sample(range(len(c)), M), c)
               for _ in range(evaluaciones))


def hijos_factibles(n: int, m: int) -> tuple[int, int]:
    """De los hijos del cruce de un punto entre dos cadenas distintas
    con m unos, con todos los cortes: cuántos tienen m unos, y cuántos
    son en total."""
    cadenas = [cadena(s, n) for s in combinations(range(n), m)]
    buenos = total = 0
    for p1, p2 in permutations(cadenas, 2):
        for corte in range(1, n):
            total += 1
            buenos += sum(hijo_un_punto(p1, p2, corte)) == m
    return buenos, total


def mutacion_factible(n: int, m: int, pm: float) -> float:
    """Probabilidad de que una cadena con m unos siga con m unos tras
    la mutación de bits: deben cambiar k unos y k ceros."""
    return sum(comb(m, k) * comb(n - m, k) * pm ** (2 * k)
               * (1 - pm) ** (n - 2 * k) for k in range(m + 1))


def penalizacion_minima(c, m: int) -> float:
    """El rho que debe superarse para que ninguna cadena con más o
    menos de m unos tenga más aptitud penalizada que el óptimo."""
    n = len(c)
    optimo = mdp_enumeracion(c, m)[1]
    return max((diversidad(s, c) - optimo) / abs(k - m)
               for k in range(n + 1) if k != m
               for s in combinations(range(n), k))


def enumerar(elementos: Sequence[str]) -> str:
    """a; a y b; a, b y c."""
    if len(elementos) < 2:
        return "".join(elementos)
    return ", ".join(elementos[:-1]) + " y " + elementos[-1]


def texto(x: Sequence[int], corte: int | None = None) -> str:
    """La cadena en letra de máquina, con una barra en el corte."""
    bits = "".join(map(str, x))
    if corte is not None:
        bits = bits[:corte] + "|" + bits[corte:]
    return rf"\texttt{{{bits}}}"


def tabla_poblacion(poblacion, nombres, aptitud) -> list[list]:
    """Filas de la población inicial."""
    return [[i, texto(x), ", ".join(nombres[v] for v in elegidos(x)),
             aptitud(x)] for i, x in enumerate(poblacion, start=1)]


def tabla_hijos(hijos, aptitud) -> list[list]:
    """Filas de los hijos de la primera generación."""
    filas = []
    for p1, p2, corte, antes, despues in hijos:
        cambian = [str(k + 1) for k in range(len(antes))
                   if antes[k] != despues[k]]
        filas.append([
            f"{p1 + 1} y {p2 + 1}",
            "sin cruce" if corte is None else corte,
            texto(antes, corte),
            enumerar(cambian) or "--",
            texto(despues), sum(despues), aptitud(despues)])
    return filas


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    n = len(c)
    conjunto, optimo = mdp_enumeracion(c, M)
    aptitud = aptitud_que_rechaza(c, M)
    # --- la corrida del Ejemplo 12.1 ---------------------------------
    poblacion = poblacion_al_azar(MU, n, M, crear_generador(SEMILLA))
    eventos: list = []
    correr(SEMILLA, "rechazar", c, generaciones=1, eventos=eventos)
    hijos = hijos_de(eventos)
    assert len(hijos) == MU - 1
    escribir_tabla_latex(
        carpeta_tablas(12) / "poblacion.tex",
        ["Individuo", "Cadena", "Ciudades elegidas", r"\(a(x)\)"],
        tabla_poblacion(poblacion, nombres, aptitud),
        alineacion="@{}cclr@{}", fuente=FUENTE)
    escribir_tabla_latex(
        carpeta_tablas(12) / "generacion.tex",
        ["Padres", "Corte", "Tras el cruce", "Mutan", "Hijo", "Unos",
         r"\(a(x)\)"],
        tabla_hijos(hijos, aptitud),
        alineacion="@{}cccccrr@{}", fuente=FUENTE)
    aptitudes = [aptitud(x) for x in poblacion]
    de_hijos = [aptitud(h[4]) for h in hijos]
    mejor_hijo = max(range(MU - 1), key=de_hijos.__getitem__)
    historia: list = []
    final, campeon = correr(SEMILLA, "rechazar", c, historia=historia)
    con_reparacion: list = []
    correr(SEMILLA, "reparar", c, historia=con_reparacion)
    # lo que el Ejemplo 12.1 afirma de esta corrida
    assert len({tuple(x) for x in poblacion}) == MU
    assert max(aptitudes) < de_hijos[mejor_hijo] == final < optimo
    assert de_hijos.count(0) == 2
    assert campeon == hijos[mejor_hijo][4]
    cifras: dict[str, object] = {
        "N": n, "M": M, "Mu": MU, "Pc": f"{PC:g}",
        "Semilla": SEMILLA,
        "Orden": enumerar(nombres),
        "FinalDistintos": historia[-1][2],
        "Cadenas": 2 ** n,
        "Factibles": comb(n, M),
        "Optimo": optimo,
        "OptimoCiudades": enumerar([nombres[v] for v in conjunto]),
        "TodasDiversidad": diversidad(range(n), c),
        "MejorInicial": max(aptitudes),
        "MejorInicialIndividuo": aptitudes.index(max(aptitudes)) + 1,
        "MejorHijo": de_hijos[mejor_hijo],
        "MejorHijoPadres": (f"{hijos[mejor_hijo][0] + 1} y "
                            f"{hijos[mejor_hijo][1] + 1}"),
        "MejorHijoCiudades": enumerar([
            nombres[v] for v in elegidos(hijos[mejor_hijo][4])]),
        "HijosRechazados": de_hijos.count(0),
        "Generaciones": GENERACIONES,
        "Evaluaciones": MU + GENERACIONES * (MU - 1),
        "Final": final,
        "ReparaGeneracion": 1 + [h[0] for h in con_reparacion
                                 ].index(optimo),
        "ReparaDistintos": con_reparacion[-1][2],
    }
    # --- cuánto rompen la restricción los operadores -----------------
    buenos, total = hijos_factibles(n, M)
    cifras |= {
        "HijosFactiblesPct": f"{100 * buenos / total:.0f}",
        "MutacionFactiblePct":
            f"{100 * mutacion_factible(n, M, 1 / n):.0f}",
    }
    # --- las tres maneras, con las semillas 1 a CORRIDAS -------------
    semillas = range(1, CORRIDAS + 1)
    for manera in MANERAS:
        llegan = sum(correr(s, manera, c)[0] == optimo for s in semillas)
        cifras[f"Llegan{manera.capitalize()}"] = llegan
    evaluaciones = MU + GENERACIONES * (MU - 1)
    cifras["LleganAzar"] = sum(
        al_azar(s, evaluaciones, c) == optimo for s in semillas)
    # con una penalización baja, el mejor individuo no es factible
    cifras |= {
        "Corridas": CORRIDAS, "Rho": RHO, "RhoBaja": RHO_BAJA,
        "RhoMinima": ceil(penalizacion_minima(c, M)),
        "TodasPenalizada": (diversidad(range(n), c)
                            - RHO_BAJA * (n - M)),
        "RhoBajaInfactibles": sum(
            sum(correr(s, "penalizar", c, rho=RHO_BAJA)[1]) != M
            for s in semillas),
        "RhoInfactibles": sum(
            sum(correr(s, "penalizar", c)[1]) != M for s in semillas),
    }
    # macros \cifraGenMdp...: el prefijo evita choques entre capítulos
    cifras = {f"GenMdp{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(12) / "mdp_cifras.tex", cifras,
                          fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
