"""Esquema de las clases P, NP, NP-completo y NP-duro (sección 3.3.2),
dibujado como se cree que son: con P distinto de NP.

Escribe figuras/cap03/clases.pdf. NP es la elipse de la izquierda, con
P en un extremo; los problemas NP-duros son la región de la derecha,
que sigue fuera del dibujo; lo que comparten las dos, en gris, son los
problemas NP-completos. En cada región van tres problemas del libro:
en P y en NP, en su versión de decisión; fuera de NP, en la de
optimización.

No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap03.figura_clases
"""

from __future__ import annotations

from matplotlib.patches import Ellipse

from mh.graficos import crear_figura, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras

# Centro, ancho y alto de cada elipse, en las unidades del dibujo
ELIPSE_NP = ((4.6, 0.0), 9.2, 3.7)
ELIPSE_P = ((1.95, 0.0), 3.3, 2.5)
ELIPSE_DURO = ((10.8, 0.0), 10.0, 3.7)  # se corta en el borde derecho
BORDE_DERECHO = 12.75
ROTULO_NP = (4.65, 0.0)  # entre P y la zona NP-completa
# Altura del nombre de la clase y de su primer problema, y cuánto
# baja cada problema respecto del anterior
Y_CLASE, Y_PROBLEMA, SEPARACION = 0.78, 0.22, 0.4
# Región: centro del texto, nombre de la clase y tres problemas
REGIONES = [
    (1.95, "P", ["camino mínimo", "árbol generador mínimo",
                 "asignación"]),
    (7.5, "NP-completo", ["ciclo hamiltoniano", "TSP de decisión",
                          "mochila de decisión"]),
    (10.95, "NP-duro", ["agente viajero", "ruteo de vehículos",
                        r"$\mathit{job\ shop}$"]),
]


def elipse(datos: tuple, **estilo) -> Ellipse:
    """Elipse con el centro, el ancho y el alto de ``datos``."""
    centro, ancho, alto = datos
    return Ellipse(centro, ancho, alto, **estilo)


def main() -> None:
    estilo_libro()
    figura, ejes = crear_figura(1.0, proporcion=0.3)
    figura.subplots_adjust(left=0, right=1, bottom=0, top=1)
    borde = {"facecolor": "none", "edgecolor": "black",
             "linewidth": 0.7}
    clase_np = ejes.add_patch(elipse(ELIPSE_NP, zorder=1, **borde))
    # NP-completo: la parte de la región NP-dura que está dentro de NP
    comun = ejes.add_patch(elipse(ELIPSE_DURO, zorder=0,
                                  facecolor="0.85", edgecolor="none"))
    comun.set_clip_path(clase_np)
    ejes.add_patch(elipse(ELIPSE_DURO, zorder=1, **borde))
    ejes.add_patch(elipse(ELIPSE_P, zorder=1, **borde))
    for x, clase, problemas in REGIONES:
        ejes.text(x, Y_CLASE, clase, fontsize=9, ha="center",
                  va="center")
        for k, problema in enumerate(problemas):
            ejes.text(x, Y_PROBLEMA - SEPARACION * k, problema,
                      fontsize=7, ha="center", va="center")
    ejes.text(*ROTULO_NP, "NP", fontsize=9, ha="center",
              va="center")
    ejes.set_xlim(-0.1, BORDE_DERECHO)
    ejes.set_ylim(-1.95, 1.95)
    ejes.set_aspect("equal")
    ejes.set_axis_off()
    guardar_figura(figura, carpeta_figuras(3) / "clases.pdf")
    print("figuras/cap03/clases.pdf")


if __name__ == "__main__":
    main()
