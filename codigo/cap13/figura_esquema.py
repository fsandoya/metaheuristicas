"""Esquema de la búsqueda dispersa (sección 13.1): cómo circulan las
soluciones entre los conjuntos P, R y C.

Escribe figuras/cap13/esquema.pdf. Los cinco métodos de la plantilla
son las cajas, numeradas como en la lista del texto, y los conjuntos
son los círculos. Debajo de cada caja van las líneas del algoritmo
de la búsqueda dispersa donde se usa el método.

No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap13.figura_esquema
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.rutas import carpeta_figuras

ALTO_CM = 4.3
ALTO_CAJA, RADIO = 0.8, 0.32
Y_ARRIBA, Y_MEDIO, Y_ABAJO = 3.4, 2.05, 0.65
# Método: centro, ancho, rótulo y líneas del algoritmo
CAJAS = {
    "generar": ((1.2, Y_ARRIBA), 2.3,
                "1. Generación de\nsoluciones diversas", "línea 5"),
    "mejorar_p": ((3.35, Y_ARRIBA), 1.3, "2. Mejora", "línea 5"),
    "actualizar": ((7.3, Y_MEDIO), 2.8,
                   "3. Actualización del\nconjunto de referencia",
                   "líneas 7 y 14"),
    "subconjuntos": ((10.44, Y_ABAJO), 2.2,
                     "4. Generación de\nsubconjuntos", "línea 11"),
    "combinar": ((7.99, Y_ABAJO), 2.0, "5. Combinación", "línea 12"),
    "mejorar_c": ((5.99, Y_ABAJO), 1.3, "2. Mejora", "línea 12"),
}
CONJUNTOS = {"P": (4.67, Y_ARRIBA), "R": (10.44, Y_MEDIO),
             "C": (4.67, Y_ABAJO)}
LINEA_RECONSTRUCCION = 3  # la que conserva las mejores de R
# Flujo en línea recta: de quién sale, por qué lado, y a quién llega
FLUJO = [
    ("generar", "der", "mejorar_p", "izq"),
    ("mejorar_p", "der", "P", "izq"),
    ("actualizar", "der", "R", "izq"),
    ("R", "abajo", "subconjuntos", "arriba"),
    ("subconjuntos", "izq", "combinar", "der"),
    ("combinar", "izq", "mejorar_c", "der"),
    ("mejorar_c", "izq", "C", "der"),
]
LADOS = {"izq": (-1, 0), "der": (1, 0), "arriba": (0, 1),
         "abajo": (0, -1)}
PUNTA = {"arrowstyle": "-|>", "color": "black", "linewidth": 0.7,
         "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7}
NOTA = {"fontsize": 6.5, "color": "0.25"}

Punto = tuple[float, float]


def ancla(nombre: str, lado: str) -> Punto:
    """Punto del borde de una caja o de un círculo, en el ``lado``."""
    dx, dy = LADOS[lado]
    if nombre in CONJUNTOS:
        (x, y), medio_ancho, medio_alto = CONJUNTOS[nombre], RADIO, RADIO
    else:
        (x, y), ancho = CAJAS[nombre][:2]
        medio_ancho, medio_alto = ancho / 2, ALTO_CAJA / 2
    return x + dx * medio_ancho, y + dy * medio_alto


def flecha(ejes, origen: Punto, destino: Punto) -> None:
    """Flecha recta de ``origen`` a ``destino``."""
    ejes.annotate("", xy=destino, xytext=origen, arrowprops=PUNTA)


def dibujar_nodos(ejes) -> None:
    """Las cajas de los métodos y los círculos de los conjuntos."""
    for (x, y), ancho, rotulo, lineas in CAJAS.values():
        ejes.add_patch(FancyBboxPatch(
            (x - ancho / 2, y - ALTO_CAJA / 2), ancho, ALTO_CAJA,
            boxstyle="round,pad=0,rounding_size=0.08",
            facecolor="white", edgecolor="black", linewidth=0.7))
        ejes.text(x, y, rotulo, fontsize=7, ha="center",
                  va="center", linespacing=1.1)
        ejes.text(x, y - ALTO_CAJA / 2 - 0.07, lineas, ha="center",
                  va="top", **NOTA)
    for letra, centro in CONJUNTOS.items():
        ejes.add_patch(Circle(centro, RADIO, facecolor="0.85",
                              edgecolor="black", linewidth=0.7))
        ejes.text(*centro, f"${letra}$", fontsize=9, ha="center",
                  va="center")


def dibujar_flujo(ejes) -> None:
    """Las flechas entre métodos y conjuntos, y las dos salidas de R:
    la reconstrucción, que vuelve a P, y el final."""
    for origen, lado_o, destino, lado_d in FLUJO:
        flecha(ejes, ancla(origen, lado_o), ancla(destino, lado_d))
    # P y C llegan en diagonal al método de actualización
    izquierda = ancla("actualizar", "izq")[0]
    paso = RADIO * 0.71  # el punto del círculo a 45 grados
    for letra, signo in (("P", -1), ("C", 1)):
        x, y = CONJUNTOS[letra]
        flecha(ejes, (x + paso, y + signo * paso),
               (izquierda, Y_MEDIO - signo * 0.2))
    # Reconstrucción: de R sube y vuelve a P
    x_r, y_r = ancla("R", "arriba")
    ejes.plot([x_r, x_r, x_r - 0.3], [y_r, Y_ARRIBA, Y_ARRIBA],
              color="black", linewidth=0.7, solid_capstyle="butt")
    flecha(ejes, (x_r - 0.3, Y_ARRIBA), ancla("P", "der"))
    # Final
    x_r, y_r = ancla("R", "der")
    flecha(ejes, (x_r, y_r), (x_r + 0.85, y_r))
    ejes.text(x_r + 0.95, y_r, "mejor\nsolución", fontsize=7,
              ha="left", va="center", linespacing=1.1)


def dibujar_notas(ejes) -> None:
    """Los tamaños de los conjuntos y las condiciones de cada rama."""
    x_p, x_r = CONJUNTOS["P"][0], CONJUNTOS["R"][0]
    ejes.text(x_p, Y_ARRIBA + RADIO + 0.08, r"$\mu$ soluciones",
              ha="center", va="bottom", **NOTA)
    ejes.text(x_r - RADIO, Y_MEDIO - RADIO - 0.05,
              r"$b = b_1 + b_2$", ha="right", va="top", **NOTA)
    ejes.text((x_p + x_r) / 2 + 0.2, Y_ARRIBA + 0.08,
              "reconstrucción: quedan las $b_1$ mejores "
              f"(línea {LINEA_RECONSTRUCCION})",
              ha="center", va="bottom", **NOTA)
    for y, texto in (
            ((Y_MEDIO + Y_ARRIBA) / 2 + 0.15, "sin soluciones\nnuevas"),
            ((Y_MEDIO + Y_ABAJO) / 2 - 0.02, "con soluciones\nnuevas")):
        ejes.text(x_r + 0.12, y, texto, ha="left", va="center",
                  linespacing=1.05, **NOTA)
    ejes.text(x_r + RADIO + 0.4, Y_MEDIO + 0.08, "parada",
              ha="center", va="bottom", **NOTA)


def main() -> None:
    estilo_libro()
    figura, ejes = plt.subplots(
        figsize=(ANCHO_TEXTO_CM * CM, ALTO_CM * CM))
    figura.subplots_adjust(left=0, right=1, bottom=0, top=1)
    dibujar_nodos(ejes)
    dibujar_flujo(ejes)
    dibujar_notas(ejes)
    ejes.set_xlim(0, ANCHO_TEXTO_CM)
    ejes.set_ylim(0, ALTO_CM)
    ejes.set_aspect("equal")
    ejes.set_axis_off()
    guardar_figura(figura, carpeta_figuras(13) / "esquema.pdf")
    print("figuras/cap13/esquema.pdf")


if __name__ == "__main__":
    main()
