"""Línea de tiempo de los métodos del libro (sección 1.4.1).

Escribe figuras/cap01/linea_tiempo.pdf: un eje de años, a escala, con
los periodos de la historia de las metaheurísticas como franjas de
fondo y un punto por cada método que cita la sección. Arriba del eje
van los métodos que mueven una sola solución; abajo, los que trabajan
con una población. Cada rótulo da el año y el capítulo del libro.

Los años y los periodos son los del texto de la sección. No usa
aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap01.figura_linea_tiempo
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras

INICIO, FIN = 1934, 2031  # años en los extremos del dibujo
HOY = 2026
# Periodos: nombre, primer año y último año (fronteras aproximadas)
PERIODOS = [
    ("Preteórico", INICIO, 1940),
    ("Temprano", 1940, 1980),
    ("Centrado en los métodos", 1980, 2000),
    ("Centrado en los marcos", 2000, HOY),
    ("Científico", HOY, FIN),
]
# Hitos: año, nombre, capítulo, altura del rótulo sobre el eje (en cm;
# negativa: debajo) y lado del rótulo respecto de su línea. Los
# rótulos de años vecinos se escalonan para que no se tapen.
HITOS: list[tuple[int, str, int, float, str]] = [
    (1953, "Muestreo de\nMetropolis", 10, 0.25, "right"),
    (1958, "2-opt", 7, 1.2, "right"),
    (1973, "Lin\u2013Kernighan", 7, 0.25, "right"),
    (1983, "Recocido simulado", 10, 1.2, "right"),
    (1986, "Búsqueda tabú", 11, 1.85, "right"),
    (1989, "GRASP", 8, 2.5, "right"),
    (1997, "Búsqueda de vecindad variable", 9, 2.5, "left"),
    (1998, "Búsqueda en vecindades grandes", 9, 1.85, "left"),
    (2006, "Búsqueda adaptativa\nen vecindades grandes", 9, 0.25,
     "left"),
    (1975, "Algoritmos genéticos", 12, -0.55, "right"),
    (1977, "Búsqueda dispersa", 13, -0.55, "left"),
    (1995, "Enjambre de partículas", 14, -1.5, "right"),
    (1996, "Colonias de\nhormigas", 14, -0.55, "left"),
    (2012, "Búsqueda genética\nhíbrida", 12, -1.5, "left"),
    (2024, "Modelos de\nlenguaje", 15, -0.55, "right"),
]
ALTO_ARRIBA, ALTO_ABAJO = 3.65, 2.5  # cm sobre el eje y debajo de él


def dibujar_periodos(ejes) -> None:
    """Franjas de fondo, alternadas, con el nombre de cada periodo."""
    for k, (nombre, desde, hasta) in enumerate(PERIODOS):
        ejes.axvspan(desde, hasta, zorder=0, linewidth=0,
                     facecolor="0.9" if k % 2 == 0 else "white")
        angosto = hasta - desde < 10
        ejes.text((desde + hasta) / 2,
                  ALTO_ARRIBA - (0.12 if angosto else 0.1), nombre,
                  rotation=90 if angosto else 0, fontsize=7,
                  color="0.25", ha="center", va="top")


def dibujar_eje(ejes) -> None:
    """El eje de años, con una marca por década."""
    ejes.annotate("", xy=(FIN - 0.5, 0), xytext=(INICIO + 0.5, 0),
                  zorder=2,
                  arrowprops={"arrowstyle": "-|>", "color": "black",
                              "linewidth": 0.9, "shrinkA": 0,
                              "shrinkB": 0, "mutation_scale": 8})
    for decada in range(1940, HOY, 10):
        ejes.plot([decada, decada], [-0.06, 0.06], color="black",
                  linewidth=0.7, zorder=2)
        ejes.text(decada, -0.12, str(decada), fontsize=6.5,
                  ha="center", va="top", color="0.25")


def dibujar_hito(ejes, anio: int, nombre: str, capitulo: int,
                 altura: float, lado: str) -> None:
    """Un punto en el eje, una línea hasta ``altura`` y el rótulo, que
    queda a la izquierda de la línea (``lado`` = "right": el texto
    termina en ella) o a la derecha ("left")."""
    arriba = altura > 0
    ejes.plot([anio, anio], [0, altura], color="0.35", linewidth=0.5,
              zorder=1)
    ejes.plot([anio], [0], "o", color="black", markersize=2.5,
              zorder=3)
    separacion = -0.4 if lado == "right" else 0.4  # años
    ejes.text(anio + separacion, altura,
              f"{nombre}\n{anio}, cap. {capitulo}", fontsize=7,
              ha=lado, va="bottom" if arriba else "top",
              linespacing=1.05)


def main() -> None:
    estilo_libro()
    ancho = ANCHO_TEXTO_CM
    alto = ALTO_ARRIBA + ALTO_ABAJO
    figura, ejes = plt.subplots(figsize=(ancho * CM, alto * CM))
    figura.subplots_adjust(left=0, right=1, bottom=0, top=1)
    dibujar_periodos(ejes)
    dibujar_eje(ejes)
    for hito in HITOS:
        dibujar_hito(ejes, *hito)
    for texto, y, alineacion in (
            ("Una solución", ALTO_ARRIBA - 0.55, "top"),
            ("Una población", -ALTO_ABAJO + 0.1, "bottom")):
        ejes.text(1941, y, texto, fontsize=8, ha="left",
                  va=alineacion)
    ejes.set_xlim(INICIO, FIN)
    ejes.set_ylim(-ALTO_ABAJO, ALTO_ARRIBA)
    ejes.set_axis_off()
    guardar_figura(figura, carpeta_figuras(1) / "linea_tiempo.pdf")
    print("figuras/cap01/linea_tiempo.pdf")


if __name__ == "__main__":
    main()
