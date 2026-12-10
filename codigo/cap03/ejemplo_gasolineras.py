"""Sección 3.6: la ruta de abastecimiento a 8 gasolineras de Guayaquil.

Un camión sale de la Terminal Pascuales (punto 0), recorre las 8
gasolineras (puntos 1 a 8) para entregar un aditivo y vuelve a la
terminal. Las distancias son por calle, en metros
(instancias/libro/gasolineras_gye_distancias.csv), y no son simétricas.
Se resuelve con el algoritmo de Held y Karp (mh.tsp.held_karp) y se
comprueba con la enumeración de los 8! = 40320 ciclos que salen de la
terminal. Escribe:

- tablas/cap03/gasolineras.tex: las distancias, en km;
- tablas/cap03/gasolineras_cifras.tex: las cifras que cita el texto;
- figuras/cap03/gasolineras.pdf: el mapa con el recorrido óptimo y con
  el mismo recorrido en sentido contrario.

No hay aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap03.ejemplo_gasolineras
"""

from __future__ import annotations

import json
import math
from itertools import permutations

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import (
    crear_paneles,
    dibujar_mapa,
    dibujar_tramos,
    escala_km,
    estilo_libro,
    guardar_figura,
)
from mh.instancias import Lugar, leer_distancias_csv, leer_lugares_csv
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import held_karp, longitud_ciclo

LIBRO = INSTANCIAS / "libro"
FUENTE = "cap03/ejemplo_gasolineras.py (sin aleatoriedad)"
# Zona del mapa: oeste, sur, este, norte (grados).
LIMITES = (-79.9645, -2.1965, -79.8735, -2.0595)
# Las gasolineras 1 y 4 están a menos de 200 m: sus rótulos se separan
# (en puntos) y una línea fina los une con su ubicación.
DESPLAZAMIENTO = {1: (9, -7), 4: (-9, 6)}


def leer_datos() -> tuple[list[Lugar], list[list[int]], dict]:
    """Terminal (0) y gasolineras (1 a 8), distancias en metros y
    mapa. El número de cada punto es su posición en la matriz."""
    lugares = (leer_lugares_csv(LIBRO / "terminal_pascuales.csv")
               + leer_lugares_csv(LIBRO / "gasolineras_gye.csv"))
    assert [g.id for g in lugares] == list(range(len(lugares)))
    _, distancias = leer_distancias_csv(
        LIBRO / "gasolineras_gye_distancias.csv")
    mapa = json.loads((LIBRO / "gasolineras_gye_mapa.json").read_text(
        encoding="utf-8"))
    return lugares, distancias, mapa


def enumerar(distancias: list[list[int]]) -> list[tuple[int, tuple]]:
    """Longitud de cada ciclo que sale de 0, de menor a mayor. Como las
    distancias no son simétricas, se cuentan los (n - 1)! ciclos."""
    n = len(distancias)
    ciclos = [(longitud_ciclo((0, *resto), distancias), (0, *resto))
              for resto in permutations(range(1, n))]
    return sorted(ciclos)


def atajos(distancias: list[list[int]]) -> list[tuple[int, int, int]]:
    """Ternas (i, j, k) en las que ir de i a k pasando por j es más
    corto que ir directo: no se cumple la desigualdad triangular. Van
    de la mayor diferencia a la menor."""
    n = len(distancias)
    ternas = [(i, j, k) for i in range(n) for j in range(n)
              for k in range(n) if len({i, j, k}) == 3
              and distancias[i][j] + distancias[j][k] < distancias[i][k]]
    return sorted(ternas, key=lambda t: distancias[t[0]][t[1]]
                  + distancias[t[1]][t[2]] - distancias[t[0]][t[2]])


def texto_ciclo(ciclo: list[int]) -> str:
    """Ciclo con los números de los puntos: "0-8-...-6-0"."""
    return "-".join(str(c) for c in [*ciclo, ciclo[0]])


def km(metros: float) -> str:
    """Metros a kilómetros con un decimal, como en la tabla."""
    return f"{metros / 1000:.1f}"


def km_entero(metros: float) -> str:
    """Longitud de un ciclo en kilómetros enteros. La tabla redondea
    cada tramo a 0.1 km, así que su suma puede diferir en décimas de
    la longitud en metros; en kilómetros enteros coinciden."""
    return f"{metros / 1000:.0f}"


def escribir_matriz(distancias: list[list[int]]) -> None:
    """Tabla de distancias en km: fila i, columna j, de i hasta j."""
    n = len(distancias)
    filas = [[str(i), *("--" if i == j else km(distancias[i][j])
                        for j in range(n))] for i in range(n)]
    escribir_tabla_latex(
        carpeta_tablas(3) / "gasolineras.tex",
        [r"\(c_{ij}\)", *(str(j) for j in range(n))],
        filas, alineacion="c" + "r" * n, fuente=FUENTE)


def panel(ejes, lugares: list[Lugar], mapa: dict, ciclo: list[int],
          titulo: str) -> None:
    """Mapa con un recorrido y los puntos numerados: la terminal en un
    cuadrado y las gasolineras en círculos."""
    dibujar_mapa(ejes, mapa, LIMITES)
    tramos = mapa["tramos"]
    trazados = [tramos[f"{lugares[a].id}-{lugares[b].id}"]["trazado"]
                for a, b in zip(ciclo, [*ciclo[1:], ciclo[0]])]
    dibujar_tramos(ejes, trazados)
    for g in lugares:
        dx, dy = DESPLAZAMIENTO.get(g.id, (0, 0))
        guia = {"arrowstyle": "-", "linewidth": 0.5, "shrinkA": 0,
                "shrinkB": 0} if dx or dy else None
        forma = "square,pad=0.3" if g.id == 0 else "circle,pad=0.2"
        ejes.annotate(str(g.id), (g.lon, g.lat), xytext=(dx, dy),
                      textcoords="offset points", fontsize=6.5,
                      ha="center", va="center", zorder=5,
                      arrowprops=guia,
                      bbox={"boxstyle": forma,
                            "facecolor": "white", "edgecolor": "black",
                            "linewidth": 0.6})
        if guia:
            ejes.plot(g.lon, g.lat, "o", color="black", markersize=2,
                      zorder=5)
    escala_km(ejes, LIMITES[0] + 0.004, LIMITES[1] + 0.004)
    ejes.set_title(titulo, fontsize=8)


def dibujar(lugares: list[Lugar], mapa: dict, optimo: list[int],
            inverso: list[int], largos: tuple[int, int]) -> None:
    """Figura con el recorrido óptimo y su inverso."""
    estilo_libro()
    figura, (a, b) = crear_paneles(2, proporcion=0.98)
    panel(a, lugares, mapa, optimo,
          f"(a) Óptimo: {km_entero(largos[0])} km")
    panel(b, lugares, mapa, inverso,
          f"(b) Sentido contrario: {km_entero(largos[1])} km")
    figura.tight_layout(pad=0.3, w_pad=0.8)
    guardar_figura(figura, carpeta_figuras(3) / "gasolineras.pdf")


def main() -> None:
    lugares, distancias, mapa = leer_datos()
    n = len(lugares)
    tablas: dict = {}
    optimo, largo = held_karp(distancias, tablas)
    ciclos = enumerar(distancias)
    assert ciclos[0][0] == largo  # la enumeración confirma el óptimo
    assert len(ciclos) == math.factorial(n - 1)
    inverso = [optimo[0], *reversed(optimo[1:])]
    largo_inverso = longitud_ciclo(inverso, distancias)
    escribir_matriz(distancias)
    dibujar(lugares, mapa, optimo, inverso, (largo, largo_inverso))
    asimetricos = sum(distancias[i][j] != distancias[j][i]
                      for i in range(n) for j in range(i + 1, n))
    ternas = atajos(distancias)
    i, j, k = ternas[0]  # el atajo más grande
    cifras = {
        "GasN": n,
        "GasGasolineras": n - 1,
        "GasCiclos": len(ciclos),
        "GasEstados": len(tablas["H"]),
        "GasRecorrido": texto_ciclo(optimo),
        "GasKm": km_entero(largo),
        "GasInverso": texto_ciclo(inverso),
        "GasKmInverso": km_entero(largo_inverso),
        "GasExceso": f"{100 * (largo_inverso - largo) / largo:.0f}",
        "GasKmPeor": km_entero(ciclos[-1][0]),
        "GasParesAsimetricos": asimetricos,
        "GasPares": n * (n - 1) // 2,
        "GasAtajos": len(ternas),
        "GasAtajoDesde": i,
        "GasAtajoPor": j,
        "GasAtajoHasta": k,
        "GasAtajoDirecto": km(distancias[i][k]),
        "GasAtajoKm": km(distancias[i][j] + distancias[j][k]),
    }
    escribir_cifras_latex(carpeta_tablas(3) / "gasolineras_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
