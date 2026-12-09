"""La búsqueda armónica y la estrategia evolutiva que es (capítulo 14).

El módulo tiene dos versiones del mismo método:

* ``busqueda_armonica``, escrita con el vocabulario de la 2.ª edición
  (memoria de armonías, HMS, HMCR, PAR y ancho de banda), con los
  errores de su seudocódigo corregidos;
* ``ee_mu_mas_uno``, escrita con el vocabulario de las estrategias
  evolutivas (Algoritmo 14.3): una población de mu soluciones, un hijo
  por iteración con recombinación discreta global, mutación uniforme
  y reinicio de algunas coordenadas, y selección (mu + 1).

Con los mismos parámetros y la misma semilla, las dos devuelven
exactamente lo mismo (lo comprueba ``tests/test_cap14.py``): la
búsqueda armónica es una estrategia evolutiva (mu + 1) con otros
nombres (Weyland, 2010). Las dos minimizan f en una caja y usan un
``numpy.random.Generator``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from mh.trayectorias import Parada

Funcion = Callable[[np.ndarray], float]
Mejora = Callable[[np.ndarray], tuple[np.ndarray, float]]


def _caja(inferior: Sequence[float], superior: Sequence[float],
          fraccion: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cotas como arreglos y el ancho de cada coordenada: una
    fracción de su rango."""
    lo = np.asarray(inferior, dtype=float)
    hi = np.asarray(superior, dtype=float)
    return lo, hi, fraccion * (hi - lo)


# ---------------------------------------------------------------------
# Con el vocabulario de la búsqueda armónica
# ---------------------------------------------------------------------

def improvisar(memoria: np.ndarray, inferior: np.ndarray,
               superior: np.ndarray, hmcr: float, par: float,
               ancho: np.ndarray, rng: np.random.Generator
               ) -> np.ndarray:
    """Una armonía nueva: cada nota sale de la memoria (con
    probabilidad HMCR) y a veces se ajusta su tono (con probabilidad
    PAR), o se toca al azar. El índice de la memoria es un entero al
    azar, y la nota ajustada se devuelve al intervalo."""
    hms, d = memoria.shape
    nueva = np.empty(d)
    for j in range(d):
        if rng.random() < hmcr:  # considerar la memoria
            nueva[j] = memoria[rng.integers(hms), j]
            if rng.random() < par:  # ajustar el tono
                nueva[j] += ancho[j] * rng.uniform(-1.0, 1.0)
        else:  # una nota al azar
            nueva[j] = rng.uniform(inferior[j], superior[j])
    return np.clip(nueva, inferior, superior)


def busqueda_armonica(
    f: Funcion,
    inferior: Sequence[float],
    superior: Sequence[float],
    hms: int,
    hmcr: float,
    par: float,
    fraccion: float,
    parada: Parada,
    rng: np.random.Generator,
    mejorar: Mejora | None = None,
) -> tuple[np.ndarray, float]:
    """Búsqueda armónica: memoria de HMS armonías al azar; en cada
    iteración se improvisa una y, si es mejor que la peor de la
    memoria, la reemplaza. El ancho de banda es ``fraccion`` del
    rango de cada variable. Devuelve la mejor armonía y su valor."""
    lo, hi, ancho = _caja(inferior, superior, fraccion)

    def valorar(z: np.ndarray) -> tuple[np.ndarray, float]:
        return mejorar(z) if mejorar else (z, f(z))

    memoria = lo + rng.random((hms, len(lo))) * (hi - lo)
    valores = np.empty(hms)
    for i in range(hms):
        memoria[i], valores[i] = valorar(memoria[i])
    k = 0
    while not parada(k):
        k += 1
        nueva, valor = valorar(
            improvisar(memoria, lo, hi, hmcr, par, ancho, rng))
        peor = int(np.argmax(valores))
        if valor < valores[peor]:
            memoria[peor], valores[peor] = nueva, valor
    mejor = int(np.argmin(valores))
    return memoria[mejor].copy(), float(valores[mejor])


# ---------------------------------------------------------------------
# Con el vocabulario de las estrategias evolutivas (Algoritmo 14.3)
# ---------------------------------------------------------------------

# [hijo_ee_ini]
def hijo(poblacion: np.ndarray, inferior: np.ndarray,
         superior: np.ndarray, p_rec: float, p_mut: float,
         ancho: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Un hijo (líneas 3 a 9 del Algoritmo 14.3). Cada coordenada se
    hereda de un padre elegido al azar entre todos (recombinación
    discreta global) y a veces se le suma una perturbación uniforme
    (mutación), o se sortea en su intervalo (reinicio)."""
    mu, d = poblacion.shape
    y = np.empty(d)
    for j in range(d):  # línea 3
        if rng.random() < p_rec:  # línea 4
            y[j] = poblacion[rng.integers(mu), j]  # línea 5
            if rng.random() < p_mut:  # línea 6
                y[j] += ancho[j] * rng.uniform(-1.0, 1.0)
        else:  # líneas 7 y 8
            y[j] = rng.uniform(inferior[j], superior[j])
    return np.clip(y, inferior, superior)  # línea 9
# [hijo_ee_fin]


# [ee_ini]
def ee_mu_mas_uno(
    f: Funcion,
    inferior: Sequence[float],
    superior: Sequence[float],
    mu: int,
    p_rec: float,
    p_mut: float,
    fraccion: float,
    parada: Parada,
    rng: np.random.Generator,
    mejorar: Mejora | None = None,
) -> tuple[np.ndarray, float]:
    """Estrategia evolutiva (mu + 1) del Algoritmo 14.3: un hijo por
    iteración, que reemplaza a la peor solución de la población si es
    mejor que ella. La mutación suma a una coordenada un número
    uniforme en [-a_j, a_j], con a_j = ``fraccion`` de su rango."""
    lo, hi, ancho = _caja(inferior, superior, fraccion)

    def valorar(z: np.ndarray) -> tuple[np.ndarray, float]:
        return mejorar(z) if mejorar else (z, f(z))

    poblacion = lo + rng.random((mu, len(lo))) * (hi - lo)  # línea 1
    valores = np.empty(mu)
    for i in range(mu):
        poblacion[i], valores[i] = valorar(poblacion[i])
    k = 0
    while not parada(k):  # línea 2
        k += 1
        y, valor = valorar(hijo(poblacion, lo, hi, p_rec, p_mut, ancho,
                                rng))  # líneas 3 a 9
        peor = int(np.argmax(valores))
        if valor < valores[peor]:  # línea 10
            poblacion[peor], valores[peor] = y, valor
    mejor = int(np.argmin(valores))
    return poblacion[mejor].copy(), float(valores[mejor])  # línea 11
# [ee_fin]
