"""Datos comunes de los ejemplos del capítulo 4.

- ``ciudades_ecuador``: las nueve ciudades de ``ecuador9.red`` con la
  matriz completa de distancias por carretera del cuadro del MTOP
  (``ecuador33_mtop.csv``) y sus coordenadas (solo para dibujar).
- ``ejemplos``: los datos de ``ejemplos_cap04.json``.
"""

from __future__ import annotations

import json
from typing import Any

from mh.grafos import leer_red
from mh.instancias import leer_distancias_csv
from mh.rutas import INSTANCIAS

LIBRO = INSTANCIAS / "libro"


def submatriz(
    nombres: list[str], matriz: list[list[int]], elegidos: list[str]
) -> list[list[int]]:
    """Filas y columnas de la matriz para las ciudades elegidas."""
    k = [nombres.index(nombre) for nombre in elegidos]
    return [[matriz[a][b] for b in k] for a in k]


def ciudades_ecuador() -> tuple[list[str], list[tuple], list[list]]:
    """Nombres, coordenadas (longitud, latitud) y distancias en km."""
    red = leer_red(LIBRO / "ecuador9.red")
    nombres33, km = leer_distancias_csv(LIBRO / "ecuador33_mtop.csv")
    nombres = list(red.nombres)
    coordenadas = [(lon, lat) for lat, lon in red.coordenadas]
    return nombres, coordenadas, submatriz(nombres33, km, nombres)


def distancias_mtop(elegidos: list[str]) -> list[list[int]]:
    """Distancias del cuadro del MTOP entre las ciudades elegidas."""
    nombres33, km = leer_distancias_csv(LIBRO / "ecuador33_mtop.csv")
    return submatriz(nombres33, km, elegidos)


def ejemplos() -> dict[str, Any]:
    """Datos de los ejemplos y ejercicios del capítulo."""
    ruta = LIBRO / "ejemplos_cap04.json"
    return json.loads(ruta.read_text(encoding="utf-8"))
