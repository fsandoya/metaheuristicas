"""Esquema de los tres términos de la velocidad del PSO (sección
14.1.1, ecuación 14.1) para una partícula en el plano.

Escribe figuras/cap14/velocidad.pdf. Desde la posición x salen la
inercia y las dos atracciones, hacia b y hacia g; cada rectángulo
gris reúne los puntos a los que puede llevar una atracción por sí
sola, según el sorteo de U. La flecha gruesa es la suma de los tres
términos, la nueva velocidad, y termina en la nueva posición, que se
calcula con ``mh.enjambre.mover``.

La figura está a escala, con los valores de OMEGA y PHI de
``mh.enjambre``. Los datos (X, V, B, G, U1 y U2) son fijos: no usa
aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap14.figura_velocidad
"""

from __future__ import annotations

import numpy as np
from matplotlib.patches import Rectangle

from mh.enjambre import OMEGA, PHI, mover
from mh.graficos import crear_figura, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras

X = np.array([0.0, 0.0])  # posición de la partícula
V = np.array([-0.9, 1.3])  # velocidad anterior
B = np.array([1.2, 1.6])  # la mejor posición de la partícula
G = np.array([3.4, -0.7])  # la mejor de su vecindario
U1 = np.array([0.8, 0.45])  # sorteos de la atracción hacia B
U2 = np.array([0.55, 0.9])  # sorteos de la atracción hacia G
CAJA = (np.array([-10.0, -10.0]), np.array([10.0, 10.0]))


def terminos() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inercia y atracciones hacia B y hacia G (ecuación 14.1)."""
    return OMEGA * V, PHI * U1 * (B - X), PHI * U2 * (G - X)


def flecha(ejes, origen, destino, **estilo) -> None:
    """Flecha de ``origen`` a ``destino``."""
    opciones = {"arrowstyle": "-|>", "color": "black",
                "linewidth": 0.9, "shrinkA": 0, "shrinkB": 0,
                "mutation_scale": 8} | estilo
    ejes.annotate("", xy=tuple(destino), xytext=tuple(origen),
                  zorder=3, arrowprops=opciones)


def rotulo(ejes, punto, texto: str, dx: float, dy: float,
           **opciones) -> None:
    """Texto desplazado (dx, dy) puntos respecto de ``punto``."""
    ejes.annotate(texto, tuple(punto), xytext=(dx, dy),
                  textcoords="offset points", fontsize=8,
                  **({"ha": "center", "va": "center"} | opciones))


def main() -> None:
    inercia, hacia_b, hacia_g = terminos()
    nueva_x, nueva_v = mover(X, V, B, G, U1, U2, OMEGA, PHI, PHI, *CAJA)
    assert np.allclose(nueva_v, inercia + hacia_b + hacia_g)
    estilo_libro()
    figura, ejes = crear_figura(0.8, proporcion=0.62)
    # A dónde puede llevar cada atracción: de X a X + PHI (B - X)
    for meta in (B, G):
        ancho, alto = PHI * (meta - X)
        ejes.add_patch(Rectangle(tuple(X), ancho, alto, zorder=0,
                                 facecolor="0.9", edgecolor="0.55",
                                 linewidth=0.5, linestyle=":"))
    # La velocidad anterior y, sobre ella, la inercia
    flecha(ejes, X, X + V, color="0.6", linestyle="--")
    flecha(ejes, X, X + inercia)
    flecha(ejes, X, X + hacia_b)
    flecha(ejes, X, X + hacia_g)
    # La suma: los otros dos términos, trasladados uno tras otro
    for origen, termino in ((X + inercia, hacia_b),
                            (X + inercia + hacia_b, hacia_g)):
        flecha(ejes, origen, origen + termino, color="0.6",
               linewidth=0.7, linestyle=":")
    flecha(ejes, X, nueva_x, linewidth=1.8, mutation_scale=11)
    for punto in (X, B, G):
        ejes.plot(*punto, "o", color="black", markersize=3.5, zorder=4)
    ejes.plot(*nueva_x, "o", markersize=4, markerfacecolor="white",
              markeredgecolor="black", zorder=4)
    rotulo(ejes, X, r"$\mathbf{x}_i$", -6, -7)
    rotulo(ejes, B, r"$\mathbf{b}_i$", 8, 1)
    rotulo(ejes, G, r"$\mathbf{g}_i$", 8, 1)
    rotulo(ejes, X + V, r"$\mathbf{v}_i$", -4, 7)
    rotulo(ejes, X + inercia / 2, r"$\omega\,\mathbf{v}_i$", -12, -3)
    # Cada término de atracción rotula su rectángulo
    rotulo(ejes, (X[0], PHI * B[1]),
           r"$\varphi_1 \mathbf{U}_1 \odot"
           r" (\mathbf{b}_i - \mathbf{x}_i)$", 0, 7, ha="left")
    rotulo(ejes, (PHI * G[0], PHI * G[1]),
           r"$\varphi_2 \mathbf{U}_2 \odot"
           r" (\mathbf{g}_i - \mathbf{x}_i)$", 0, -8, ha="right")
    rotulo(ejes, nueva_x, "nueva posición", 6, 0, ha="left")
    rotulo(ejes, nueva_x * 0.6, "nueva velocidad", 3, -7,
           rotation=np.degrees(np.arctan2(nueva_v[1], nueva_v[0])))
    ejes.set_xlim(-1.3, 5.6)
    ejes.set_ylim(-1.5, 2.8)
    ejes.set_aspect("equal")
    ejes.set_axis_off()
    guardar_figura(figura, carpeta_figuras(14) / "velocidad.pdf")
    print("figuras/cap14/velocidad.pdf; nueva posición:",
          np.round(nueva_x, 3))


if __name__ == "__main__":
    main()
