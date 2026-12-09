"""Ubicación de centros en el plano: el problema de Weber (capítulo 14).

Hay n clientes en los puntos a_1, ..., a_n del plano, con demandas
w_1, ..., w_n, y se buscan p centros y_1, ..., y_p. Cada cliente se
atiende desde el centro más cercano, y se minimiza

    f(y_1, ..., y_p) = sum_j w_j min_k ||a_j - y_k||    (ec. 14.5)

con la distancia euclidiana. Con p = 1 es el problema de Weber; con
p > 1, el problema de Weber con varias fuentes. Este módulo tiene:

* el costo y la asignación de cada cliente a su centro más cercano;
* el algoritmo de Weiszfeld, que ubica un centro con sus clientes;
* la heurística de Cooper, ubicar y asignar (Algoritmo 14.4);
* un generador de instancias con los clientes en grupos.

Los centros se guardan en un arreglo de p filas y dos columnas; los
métodos de población del capítulo los ven como un vector de 2p
coordenadas (``como_vector`` y ``como_centros``). Para comparar
métodos sin depender del equipo, ``registro.evaluaciones`` cuenta las
distancias cliente-centro calculadas: una evaluación de f cuesta n p
distancias, y un paso de Weiszfeld, tantas como clientes tiene el
centro.
"""

from __future__ import annotations

import numpy as np

from mh.busqueda_local import Registro

TOLERANCIA = 1e-3  # Weiszfeld se detiene si el centro se mueve menos
MAX_PASOS = 100  # pasos de Weiszfeld por centro, como máximo
MAX_RONDAS = 100  # rondas de ubicar y asignar, como máximo


def como_centros(z: np.ndarray, p: int) -> np.ndarray:
    """El vector (x_1, y_1, ..., x_p, y_p) como p filas (x_k, y_k)."""
    return np.asarray(z, dtype=float).reshape(p, 2)


def como_vector(centros: np.ndarray) -> np.ndarray:
    """Los p centros como un vector de 2p coordenadas."""
    return np.asarray(centros, dtype=float).ravel()


def distancias(puntos: np.ndarray, centros: np.ndarray,
               registro: Registro | None = None) -> np.ndarray:
    """Matriz n x p de distancias euclidianas entre clientes y
    centros."""
    dif = puntos[:, None, :] - centros[None, :, :]
    d = np.sqrt((dif ** 2).sum(axis=2))
    if registro is not None:
        registro.evaluaciones += d.size
    return d


# [costo_weber_ini]
def costo(centros: np.ndarray, puntos: np.ndarray, pesos: np.ndarray,
          registro: Registro | None = None) -> float:
    """f de la ecuación 14.5: cada cliente va a su centro más
    cercano."""
    d = distancias(puntos, np.atleast_2d(centros), registro)
    return float(pesos @ d.min(axis=1))
# [costo_weber_fin]


def asignar(centros: np.ndarray, puntos: np.ndarray, pesos: np.ndarray,
            registro: Registro | None = None
            ) -> tuple[np.ndarray, float]:
    """El centro más cercano de cada cliente (en un empate, el de
    menor índice) y el costo f."""
    d = distancias(puntos, centros, registro)
    cercano = d.argmin(axis=1)
    return cercano, float(pesos @ d[np.arange(len(puntos)), cercano])


# [weiszfeld_ini]
def paso_weiszfeld(y: np.ndarray, puntos: np.ndarray,
                   pesos: np.ndarray,
                   registro: Registro | None = None) -> np.ndarray:
    """Un paso de Weiszfeld para un centro y: el promedio de los
    clientes, cada uno con peso w_j / ||a_j - y|| (ec. 14.6). No está
    definido si y coincide con un cliente; en ese caso devuelve y."""
    d = distancias(puntos, np.atleast_2d(y), registro)[:, 0]
    if np.any(d < 1e-12):
        return np.asarray(y, dtype=float).copy()
    peso = pesos / d
    return peso @ puntos / peso.sum()


def weiszfeld(puntos: np.ndarray, pesos: np.ndarray,
              inicio: np.ndarray | None = None,
              registro: Registro | None = None,
              tolerancia: float = TOLERANCIA,
              max_pasos: int = MAX_PASOS) -> np.ndarray:
    """Mejor ubicación de un centro para estos clientes: repite el
    paso de Weiszfeld hasta que el centro se mueve menos que la
    tolerancia. Si el inicio falta o coincide con un cliente, parte
    del promedio de los clientes ponderado por la demanda."""
    centroide = pesos @ puntos / pesos.sum()
    y = centroide if inicio is None else np.asarray(inicio, float)
    if np.any(np.all(np.isclose(puntos, y, atol=1e-9), axis=1)):
        y = centroide
    for _ in range(max_pasos):
        nuevo = paso_weiszfeld(y, puntos, pesos, registro)
        movimiento = float(np.hypot(*(nuevo - y)))
        y = nuevo
        if movimiento < tolerancia:
            break
    return y
# [weiszfeld_fin]


def reubicar_vacio(centros: np.ndarray, puntos: np.ndarray,
                   pesos: np.ndarray, cercano: np.ndarray,
                   registro: Registro | None = None) -> None:
    """Si un centro se quedó sin clientes, lo lleva al cliente que más
    aporta a f (el de mayor w_j por su distancia), sin tomar el único
    cliente de otro centro. Así ningún centro queda sin uso (hace
    falta que haya más clientes que centros)."""
    p = len(centros)
    for k in range(p):
        if not np.any(cercano == k):
            d = np.hypot(*(puntos - centros[cercano]).T)
            if registro is not None:
                registro.evaluaciones += len(puntos)
            solos = np.bincount(cercano, minlength=p)[cercano] < 2
            j = int(np.argmax(np.where(solos, -1.0, pesos * d)))
            centros[k] = puntos[j]
            cercano[j] = k


# [cooper_ini]
def cooper(centros: np.ndarray, puntos: np.ndarray, pesos: np.ndarray,
           registro: Registro | None = None,
           tolerancia: float = TOLERANCIA,
           max_rondas: int = MAX_RONDAS) -> tuple[np.ndarray, float]:
    """Heurística de Cooper (Algoritmo 14.4): asigna cada cliente a su
    centro más cercano, ubica cada centro con Weiszfeld y repite hasta
    que la asignación no cambia. Devuelve los centros y su costo."""
    centros = np.array(centros, dtype=float)
    cercano, valor = asignar(centros, puntos, pesos, registro)  # l. 1
    for _ in range(max_rondas):  # línea 2
        reubicar_vacio(centros, puntos, pesos, cercano,
                       registro)  # línea 3
        for k in range(len(centros)):  # líneas 4 y 5
            suyos = cercano == k
            centros[k] = weiszfeld(puntos[suyos], pesos[suyos],
                                   centros[k], registro, tolerancia)
        nuevo, valor = asignar(centros, puntos, pesos, registro)  # l. 6
        if np.array_equal(nuevo, cercano):  # línea 7
            break
        cercano = nuevo
    return centros, valor  # línea 8
# [cooper_fin]


def clientes_en_grupos(
    n: int, grupos: int, rng: np.random.Generator, lado: float = 100.0,
    dispersion: float = 8.0, demanda_maxima: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Instancia generada: n clientes repartidos al azar entre
    ``grupos`` grupos. El centro de cada grupo se sortea en la parte
    central del cuadrado [0, lado]^2 (entre el 10 % y el 90 % del
    lado); cada cliente se aleja de él según una normal de desviación
    ``dispersion`` en cada eje, sin salir del cuadrado. Las demandas
    son enteros al azar entre 1 y ``demanda_maxima``. Devuelve los
    puntos (n x 2) y las demandas."""
    centros = rng.uniform(0.1 * lado, 0.9 * lado, size=(grupos, 2))
    grupo = rng.integers(0, grupos, size=n)
    puntos = centros[grupo] + rng.normal(0.0, dispersion, size=(n, 2))
    puntos = np.clip(puntos, 0.0, lado)
    pesos = rng.integers(1, demanda_maxima + 1, size=n).astype(float)
    return puntos, pesos
