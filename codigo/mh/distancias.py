"""Funciones de distancia de TSPLIB y matrices de distancias.

Las fórmulas siguen la documentación de TSPLIB 95 (Reinelt, 1991) y su
página de preguntas frecuentes. Las distancias EUC_2D, CEIL_2D, ATT y
GEO son enteras: para comparar con los óptimos publicados hay que usar
exactamente estas funciones, no la distancia euclidiana real.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

Punto = tuple[float, float]

PI_TSPLIB = 3.141592
RADIO_TIERRA = 6378.388


def nint(x: float) -> int:
    """Redondea al entero más cercano como TSPLIB: ``int(x + 0.5)``."""
    return int(x + 0.5)


def euclidiana(a: Punto, b: Punto) -> float:
    """Distancia euclidiana real, sin redondeo."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def euc_2d(a: Punto, b: Punto) -> int:
    """Distancia EUC_2D: euclidiana redondeada con ``nint``."""
    return nint(euclidiana(a, b))


def ceil_2d(a: Punto, b: Punto) -> int:
    """Distancia CEIL_2D: euclidiana redondeada hacia arriba."""
    return math.ceil(euclidiana(a, b))


def att(a: Punto, b: Punto) -> int:
    """Distancia pseudoeuclidiana ATT (instancias att48 y att532)."""
    r = math.sqrt(((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) / 10.0)
    t = nint(r)
    return t + 1 if t < r else t


def _a_radianes(coordenada: float) -> float:
    """Convierte el formato GGG.MM (grados.minutos) a radianes."""
    grados = int(coordenada)
    minutos = coordenada - grados
    return PI_TSPLIB * (grados + 5.0 * minutos / 3.0) / 180.0


def geo(a: Punto, b: Punto) -> int:
    """Distancia geográfica GEO, en kilómetros enteros.

    Cada punto es (latitud, longitud) en el formato GGG.MM de TSPLIB.
    """
    lat_a, lon_a = _a_radianes(a[0]), _a_radianes(a[1])
    lat_b, lon_b = _a_radianes(b[0]), _a_radianes(b[1])
    q1 = math.cos(lon_a - lon_b)
    q2 = math.cos(lat_a - lat_b)
    q3 = math.cos(lat_a + lat_b)
    coseno = 0.5 * ((1.0 + q1) * q2 - (1.0 - q1) * q3)
    coseno = min(1.0, max(-1.0, coseno))  # evita errores de redondeo
    return int(RADIO_TIERRA * math.acos(coseno) + 1.0)


RADIO_MEDIO_TIERRA = 6371.0  # km


def ortodromica(a: Punto, b: Punto) -> float:
    """Distancia en línea recta sobre la superficie terrestre, en km.

    Cada punto es (latitud, longitud) en grados decimales (sur y oeste
    negativos). Usa la fórmula del semiverseno (haversine) sobre una
    esfera de radio 6371 km, el radio medio de la Tierra. No es la
    función GEO de TSPLIB, que usa otro formato y otro radio.
    """
    lat_a, lon_a, lat_b, lon_b = map(math.radians, (*a, *b))
    h = (
        math.sin((lat_b - lat_a) / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b)
        * math.sin((lon_b - lon_a) / 2) ** 2
    )
    return 2 * RADIO_MEDIO_TIERRA * math.asin(math.sqrt(h))


FUNCIONES: dict[str, Callable[[Punto, Punto], float]] = {
    "EUC_2D": euc_2d,
    "CEIL_2D": ceil_2d,
    "ATT": att,
    "GEO": geo,
    "REAL": euclidiana,
}


def matriz_distancias(
    puntos: Sequence[Punto], tipo: str = "EUC_2D"
) -> np.ndarray:
    """Matriz simétrica de distancias entre todos los pares de puntos.

    ``tipo`` es EUC_2D, CEIL_2D, ATT, GEO o REAL (euclidiana sin
    redondeo). La diagonal es cero. Para tipos enteros la matriz es de
    enteros.
    """
    if tipo not in FUNCIONES:
        raise ValueError(f"tipo de distancia no admitido: {tipo}")
    funcion = FUNCIONES[tipo]
    n = len(puntos)
    matriz = np.zeros((n, n), dtype=float if tipo == "REAL" else int)
    for i in range(n):
        for j in range(i + 1, n):
            valor = funcion(puntos[i], puntos[j])
            matriz[i, j] = valor
            matriz[j, i] = valor
    return matriz
