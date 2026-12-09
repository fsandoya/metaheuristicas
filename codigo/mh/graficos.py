"""Estilo uniforme de las figuras del libro y gráficos frecuentes.

Las figuras se guardan en PDF vectorial, con rótulos en español y una
tipografía con serifa. Si hay una instalación de TeX con la fuente
Latin Modern, se usa la misma tipografía del libro.
"""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # sin ventanas: los scripts solo guardan archivos

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.collections import (  # noqa: E402
    LineCollection,
    PolyCollection,
)

from mh.distancias import Punto  # noqa: E402

CM = 1 / 2.54
ANCHO_TEXTO_CM = 17.0 - 2.3 - 1.9  # página menos márgenes = 12.8 cm


def _registrar_latin_modern() -> str | None:
    """Registra Latin Modern Roman si kpsewhich la encuentra."""
    kpsewhich = shutil.which("kpsewhich")
    if kpsewhich is None:
        return None
    try:
        salida = subprocess.run(
            [kpsewhich, "lmroman10-regular.otf"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    if not salida or not Path(salida).exists():
        return None
    font_manager.fontManager.addfont(salida)
    return font_manager.FontProperties(fname=salida).get_name()


def estilo_libro() -> None:
    """Configura matplotlib con el estilo común de todas las figuras."""
    # fontTools avisa de fechas antiguas en los archivos de Latin Modern
    # al incrustarlas en el PDF; el aviso es inofensivo.
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    latin_modern = _registrar_latin_modern()
    serifas = ["DejaVu Serif", "Times New Roman"]
    if latin_modern:
        serifas.insert(0, latin_modern)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": serifas,
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.formatter.use_locale": False,  # punto decimal
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def crear_figura(
    ancho_relativo: float = 1.0, proporcion: float = 0.62
) -> tuple[plt.Figure, plt.Axes]:
    """Crea una figura del ancho de la caja de texto (o una fracción)."""
    ancho = ANCHO_TEXTO_CM * ancho_relativo * CM
    figura, ejes = plt.subplots(figsize=(ancho, ancho * proporcion))
    return figura, ejes


def crear_paneles(
    num_columnas: int,
    ancho_relativo: float = 1.0,
    proporcion: float = 0.42,
) -> tuple[plt.Figure, list[plt.Axes]]:
    """Figura del ancho de la caja de texto con paneles en una fila."""
    ancho = ANCHO_TEXTO_CM * ancho_relativo * CM
    figura, ejes = plt.subplots(
        1, num_columnas, figsize=(ancho, ancho * proporcion),
        squeeze=False,
    )
    return figura, list(ejes[0])


def guardar_figura(figura: plt.Figure, ruta: str | Path) -> Path:
    """Guarda la figura en PDF vectorial y la cierra.

    Se omite la fecha de creación para que dos ejecuciones produzcan
    el mismo archivo.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(ruta, metadata={"CreationDate": None})
    plt.close(figura)
    return ruta


def dibujar_ciclo(
    ejes: plt.Axes,
    puntos: Sequence[Punto],
    ciclo: Sequence[int],
    etiquetas: bool = False,
) -> None:
    """Dibuja un ciclo del TSP sobre las ciudades."""
    orden = list(ciclo) + [ciclo[0]]
    xs = [puntos[c][0] for c in orden]
    ys = [puntos[c][1] for c in orden]
    ejes.plot(xs, ys, "-", color="0.35", linewidth=0.8, zorder=1)
    ejes.scatter(
        [p[0] for p in puntos], [p[1] for p in puntos],
        s=10, color="black", zorder=2,
    )
    if etiquetas:
        for k, (x, y) in enumerate(puntos):
            ejes.annotate(
                str(k), (x, y), xytext=(3, 3),
                textcoords="offset points", fontsize=7,
            )
    ejes.set_aspect("equal")


TRAZOS_RUTAS = ("-", "--", ":", "-.")


def dibujar_rutas(
    ejes: plt.Axes,
    puntos: Sequence[Punto],
    rutas: Sequence[Sequence[int]],
) -> None:
    """Dibuja las rutas de un CVRP; el depósito (0) es un cuadrado.

    Cada ruta lleva un tipo de trazo distinto (continuo, discontinuo,
    punteado...), para distinguirlas en una impresión en grises.
    """
    for k, ruta in enumerate(rutas):
        orden = [0, *ruta, 0]
        ejes.plot(
            [puntos[c][0] for c in orden],
            [puntos[c][1] for c in orden],
            TRAZOS_RUTAS[k % len(TRAZOS_RUTAS)], color="0.2",
            linewidth=0.9,
        )
    ejes.scatter(
        [p[0] for p in puntos[1:]], [p[1] for p in puntos[1:]],
        s=12, color="black", zorder=3,
    )
    ejes.scatter(
        [puntos[0][0]], [puntos[0][1]],
        marker="s", s=40, color="black", zorder=3,
    )
    ejes.set_aspect("equal")


def dibujar_red(
    ejes: plt.Axes,
    posiciones: Sequence[Punto],
    aristas: Sequence[Sequence[int]],
    rotulos: Sequence[str] | None = None,
    resaltadas: Sequence[Sequence[int]] = (),
    textos_aristas: dict[tuple[int, int], str] | None = None,
    dirigida: bool = False,
    forma: str = "circle",
    ubicacion_textos: dict[tuple[int, int], tuple] | None = None,
    rellenos: Sequence[str] | None = None,
) -> None:
    """Dibuja un grafo: vértices con rótulo y aristas como segmentos.

    Las aristas ``resaltadas`` van en trazo grueso negro y las demás en
    gris. ``textos_aristas`` asocia a (i, j) un texto, por ejemplo el
    costo, que se escribe en el punto medio. ``ubicacion_textos`` lo
    cambia para algunas aristas: (t, dx, dy) pone el texto en la
    fracción t del segmento de i a j, desplazado (dx, dy) puntos. Con
    ``dirigida`` cada arco lleva una flecha. ``forma`` es "circle"
    (rótulos cortos) o "round" (nombres). ``rellenos`` da el color de
    fondo de cada vértice (por omisión, blanco), por ejemplo un tono de
    gris por franja en una coloración.
    """
    marcadas = {tuple(sorted(a[:2])) for a in resaltadas}
    for arista in aristas:
        i, j = arista[0], arista[1]
        grueso = tuple(sorted((i, j))) in marcadas
        ejes.annotate(
            "", xy=posiciones[j], xytext=posiciones[i], zorder=1,
            arrowprops={
                "arrowstyle": "-|>" if dirigida else "-",
                "color": "black" if grueso else "0.6",
                "linewidth": 1.6 if grueso else 0.7,
                "shrinkA": 7, "shrinkB": 7, "mutation_scale": 8,
            },
        )
    for (i, j), texto in (textos_aristas or {}).items():
        t, dx, dy = (ubicacion_textos or {}).get((i, j), (0.5, 0, 0))
        x = posiciones[i][0] + t * (posiciones[j][0] - posiciones[i][0])
        y = posiciones[i][1] + t * (posiciones[j][1] - posiciones[i][1])
        ejes.annotate(texto, (x, y), xytext=(dx, dy),
                      textcoords="offset points", fontsize=6.5,
                      ha="center", va="center", zorder=2,
                      bbox={"boxstyle": "square,pad=0.1",
                            "facecolor": "white", "edgecolor": "none"})
    rotulos = rotulos or [str(k + 1) for k in range(len(posiciones))]
    rellenos = rellenos or ["white"] * len(posiciones)
    for (x, y), rotulo, fondo in zip(posiciones, rotulos, rellenos):
        ejes.text(x, y, rotulo, fontsize=7, ha="center", va="center",
                  zorder=3, bbox={"boxstyle": f"{forma},pad=0.25",
                                  "facecolor": fondo,
                                  "edgecolor": "black",
                                  "linewidth": 0.6})
    xs = [p[0] for p in posiciones]
    ys = [p[1] for p in posiciones]
    margen_x = 0.08 * (max(xs) - min(xs) or 1)
    margen_y = 0.08 * (max(ys) - min(ys) or 1)
    ejes.set_xlim(min(xs) - margen_x, max(xs) + margen_x)
    ejes.set_ylim(min(ys) - margen_y, max(ys) + margen_y)
    ejes.set_aspect("equal")
    ejes.set_axis_off()


def curva_convergencia(
    ejes: plt.Axes,
    valores: Sequence[float],
    etiqueta: str = "",
    eje_x: str = "Iteración",
    eje_y: str = "Mejor valor de la función objetivo",
) -> None:
    """Grafica la evolución del mejor valor encontrado."""
    ejes.plot(range(1, len(valores) + 1), valores, label=etiqueta)
    ejes.set_xlabel(eje_x)
    ejes.set_ylabel(eje_y)
    if etiqueta:
        ejes.legend(frameon=False)


def diagrama_cajas(
    ejes: plt.Axes,
    grupos: Sequence[Sequence[float]],
    rotulos: Sequence[str],
    eje_y: str = "",
) -> None:
    """Diagrama de cajas en grises, una caja por grupo de valores.

    La caja va del primer al tercer cuartil y la raya es la mediana;
    los bigotes llegan al dato más alejado que esté a menos de 1.5
    veces la altura de la caja, y los puntos sueltos son los datos
    más alejados. El rombo blanco marca el promedio.
    """
    linea = {"color": "black", "linewidth": 0.7}
    ejes.boxplot(
        [list(g) for g in grupos], widths=0.5, showmeans=True,
        boxprops=linea, whiskerprops=linea, capprops=linea,
        medianprops={"color": "black", "linewidth": 1.3},
        meanprops={"marker": "D", "markersize": 3.5,
                   "markerfacecolor": "white",
                   "markeredgecolor": "black"},
        flierprops={"marker": "o", "markersize": 2.5,
                    "markerfacecolor": "0.35",
                    "markeredgecolor": "none"},
    )
    ejes.set_xticks(range(1, len(grupos) + 1), list(rotulos))
    ejes.tick_params(axis="x", length=0)
    if eje_y:
        ejes.set_ylabel(eje_y)


TONOS_GANTT = ("0.95", "0.78", "0.62", "0.87", "0.70", "0.55")


def diagrama_gantt(
    ejes: plt.Axes,
    barras: Sequence[tuple[int, float, float, str]],
    rotulos_filas: Sequence[str],
    tonos: Sequence[int] | None = None,
) -> None:
    """Diagrama de Gantt con una fila por máquina, de arriba abajo.

    Cada barra es (fila, inicio, duración, texto); el texto, por
    ejemplo el número del trabajo, se escribe dentro de la barra.
    ``tonos[k]`` elige el gris de la barra k (por ejemplo, el mismo
    para todas las operaciones de un trabajo).
    """
    num_filas = len(rotulos_filas)
    for k, (fila, inicio, duracion, texto) in enumerate(barras):
        y = num_filas - 1 - fila
        tono = TONOS_GANTT[(tonos[k] if tonos else 0)
                           % len(TONOS_GANTT)]
        ejes.barh(y, duracion, left=inicio, height=0.62,
                  color=tono, edgecolor="black", linewidth=0.6)
        ejes.text(inicio + duracion / 2, y, texto, ha="center",
                  va="center", fontsize=7)
    ejes.set_yticks(range(num_filas))
    ejes.set_yticklabels(list(reversed(rotulos_filas)))
    ejes.set_ylim(-0.6, num_filas - 0.4)
    fin = max(inicio + duracion for _, inicio, duracion, _ in barras)
    ejes.set_xlim(0, fin * 1.02)
    ejes.set_xlabel("Tiempo")
    ejes.tick_params(axis="y", length=0)


def dibujar_mapa(
    ejes: plt.Axes,
    mapa: dict,
    limites: tuple[float, float, float, float],
) -> None:
    """Dibuja en grises las calles y el agua de un mapa.

    ``mapa`` tiene las listas de líneas "vias_locales" y
    "vias_principales" y la de polígonos "agua_poligonos", con puntos
    (longitud, latitud), como el que guarda cap03/datos_gasolineras.py.
    ``limites`` es (oeste, sur, este, norte). La escala vertical se
    corrige por la latitud para que el mapa no se deforme.
    """
    ejes.add_collection(PolyCollection(
        mapa["agua_poligonos"], facecolors="0.85", edgecolors="none",
        zorder=0))
    ejes.add_collection(LineCollection(
        mapa["vias_locales"], colors="0.78", linewidths=0.25, zorder=1))
    ejes.add_collection(LineCollection(
        mapa["vias_principales"], colors="0.6", linewidths=0.55,
        zorder=1))
    oeste, sur, este, norte = limites
    ejes.set_xlim(oeste, este)
    ejes.set_ylim(sur, norte)
    latitud = math.radians((sur + norte) / 2)
    ejes.set_aspect(1 / math.cos(latitud))
    ejes.set_xticks([])
    ejes.set_yticks([])
    for borde in ejes.spines.values():
        borde.set_visible(True)
        borde.set_linewidth(0.5)


def _mitad_del_trazado(
    trazado: Sequence[Sequence[float]],
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Punto en la mitad de la longitud de un trazado y un punto un
    poco anterior, que dan el sentido de la flecha."""
    pares = list(zip(trazado, trazado[1:]))
    largos = [math.dist(p, q) for p, q in pares]
    resto = sum(largos) / 2
    for (p, q), largo in zip(pares, largos):
        if 0 < largo and resto <= largo:
            ux, uy = (q[0] - p[0]) / largo, (q[1] - p[1]) / largo
            m = (p[0] + resto * ux, p[1] + resto * uy)
            return m, (m[0] - 1e-4 * ux, m[1] - 1e-4 * uy)
        resto -= largo
    return None


def dibujar_tramos(
    ejes: plt.Axes,
    trazados: Sequence[Sequence[Sequence[float]]],
) -> None:
    """Dibuja tramos de un recorrido, con una flecha en la mitad de
    cada uno que indica el sentido."""
    ejes.add_collection(LineCollection(
        trazados, colors="black", linewidths=1.0, zorder=2))
    for trazado in trazados:
        mitad = _mitad_del_trazado(trazado)
        if mitad is None:
            continue
        ejes.annotate(
            "", xy=mitad[0], xytext=mitad[1], zorder=3,
            arrowprops={"arrowstyle": "-|>", "color": "black",
                        "linewidth": 0.8, "mutation_scale": 9,
                        "shrinkA": 0, "shrinkB": 0},
        )


def escala_km(
    ejes: plt.Axes, oeste: float, sur: float, km: float = 1.0
) -> None:
    """Barra de escala de ``km`` kilómetros con su esquina izquierda
    inferior en (oeste, sur), en grados."""
    grados = km / (111.32 * math.cos(math.radians(sur)))
    ejes.plot([oeste, oeste + grados], [sur, sur], color="black",
              linewidth=1.5, solid_capstyle="butt", zorder=4)
    ejes.annotate(f"{km:g} km", (oeste + grados / 2, sur),
                  xytext=(0, 3), textcoords="offset points",
                  ha="center", va="bottom", fontsize=6.5, zorder=4)
