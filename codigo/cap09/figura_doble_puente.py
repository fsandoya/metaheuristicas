"""Esquema del doble puente (sección 9.1).

Doce ciudades en una circunferencia, con el mismo estilo de los
esquemas del capítulo 7: (a) el ciclo, con las cuatro aristas que se
quitan en trazo discontinuo; (b) los tramos unidos en el orden
A D C B, con las cuatro aristas nuevas en negro. Escribe
figuras/cap09/doble_puente.pdf. No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap09.figura_doble_puente
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from cap07.figuras_movimientos import aristas, dibujar
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras
from mh.tsp import doble_puente

N = 12
CORTES = (0, 3, 6, 9)
ROTULOS = {1: "A", 4: "B", 7: "C", 10: "D"}  # ciudad central del tramo


def main() -> None:
    antes = list(range(N))
    despues = doble_puente(antes, CORTES)
    assert len(aristas(antes) - aristas(despues)) == 4
    estilo_libro()
    ancho = 0.62 * ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 2, figsize=(ancho, 0.5 * ancho))
    dibujar(ejes[0], N, antes, despues, ROTULOS, "(a) Antes", True)
    dibujar(ejes[1], N, antes, despues, ROTULOS, "(b) Después", False)
    figura.subplots_adjust(wspace=0.1)
    guardar_figura(figura, carpeta_figuras(9) / "doble_puente.pdf")
    print("figuras/cap09/doble_puente.pdf")


if __name__ == "__main__":
    main()
