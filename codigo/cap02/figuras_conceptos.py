"""Figuras y tablas de las definiciones del capítulo 2.

Genera:

- figuras/cap02/digrafo_grafo.pdf: (a) el dígrafo de las rutas de
  reparto (reparto13.red); (b) el grafo de fronteras (fronteras12.red);
- figuras/cap02/arboles.pdf: un árbol, un bosque y el mismo árbol con
  una raíz;
- figuras/cap02/red4.pdf y tablas/cap02/red4_*.tex: las
  representaciones de la red dirigida red4_cap02.red;
- figuras/cap02/konigsberg.pdf: el multigrafo de los puentes;
- tablas/cap02/conceptos_cifras.tex: cifras que cita el texto.

No hay aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap02.figuras_conceptos
"""

from __future__ import annotations

from matplotlib.patches import FancyArrowPatch

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.grafos import (
    INFINITO,
    Red,
    aristas,
    crear_red,
    grado,
    grado_entrada,
    leer_red,
    matriz_costos,
    matriz_incidencia,
    num_aristas,
)
from mh.graficos import (
    crear_paneles,
    dibujar_red,
    estilo_libro,
    guardar_figura,
)
from mh.recorridos import componentes_conexas
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas

LIBRO = INSTANCIAS / "libro"
FUENTE = "cap02/figuras_conceptos.py (sin aleatoriedad)"
ESTILOS = ["-", "--", ":", "-."]  # un estilo de línea por camión

# Árbol de 8 vértices (numeración de Python) y sus posiciones.
ARBOL = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (5, 6), (5, 7)]
POS_ARBOL = [(1.0, 2.0), (0.0, 1.3), (2.0, 1.3), (-0.6, 0.4),
             (0.6, 0.4), (2.0, 0.4), (1.4, -0.5), (2.6, -0.5)]
RAIZ = 1  # el vértice 2 del texto
# Bosque de 9 vértices con tres componentes.
BOSQUE = [(0, 1), (1, 2), (1, 3), (4, 5), (5, 6), (7, 8)]
POS_BOSQUE = [(0.0, 2.0), (0.6, 1.2), (0.0, 0.4), (1.2, 0.4),
              (2.2, 2.0), (2.8, 1.2), (2.2, 0.4), (3.4, 2.0),
              (3.4, 0.4)]
# Puentes de Königsberg: A y B son las orillas, C la isla y D la zona
# del este. Cada par es un puente.
PUENTES = [(0, 2), (0, 2), (1, 2), (1, 2), (0, 3), (1, 3), (2, 3)]


def rutas_de_reparto(red: Red) -> list[list[int]]:
    """Separa los arcos del dígrafo en las rutas que salen del almacén."""
    rutas = []
    for primero in red.ady[0]:
        ruta = [0, primero]
        while ruta[-1] != 0:
            ruta.append(next(iter(red.ady[ruta[-1]])))
        rutas.append(ruta)
    return rutas


def posiciones_geograficas(red: Red) -> list[tuple[float, float]]:
    """(longitud, latitud) a partir de (latitud, longitud)."""
    return [(lon, lat) for lat, lon in red.coordenadas]


def alinear_titulos(ejes) -> None:
    """Ancla cada panel arriba: los títulos quedan a la misma altura
    aunque los paneles tengan alturas distintas."""
    for panel in ejes:
        panel.set_anchor("N")


def dibujar_digrafo_grafo() -> None:
    """(a) Rutas de cuatro camiones; (b) fronteras de América del Sur."""
    reparto = leer_red(LIBRO / "reparto13.red")
    fronteras = leer_red(LIBRO / "fronteras12.red")
    estilo_libro()
    figura, ejes = crear_paneles(2, proporcion=0.8)
    pos = reparto.coordenadas
    for estilo, ruta in zip(ESTILOS, rutas_de_reparto(reparto)):
        for i, j in zip(ruta, ruta[1:]):
            ejes[0].annotate(
                "", xy=pos[j], xytext=pos[i], zorder=1,
                arrowprops={"arrowstyle": "-|>", "linestyle": estilo,
                            "linewidth": 0.9, "shrinkA": 7,
                            "shrinkB": 7, "mutation_scale": 8,
                            "color": "black",
                            "connectionstyle": "arc3,rad=0.12"},
            )
    rotulos = [str(k) for k in range(reparto.n)]  # almacén = 0
    dibujar_red(ejes[0], pos, [], rotulos=rotulos)
    ejes[0].set_title("(a) Rutas de reparto", fontsize=8)
    dibujar_red(ejes[1], posiciones_geograficas(fronteras),
                aristas(fronteras), rotulos=fronteras.nombres,
                forma="round")
    ejes[1].set_title("(b) Fronteras terrestres", fontsize=8)
    alinear_titulos(ejes)
    guardar_figura(figura, carpeta_figuras(2) / "digrafo_grafo.pdf")


def dibujar_arboles() -> None:
    """Un árbol, un bosque y el mismo árbol con raíz en el vértice 2."""
    estilo_libro()
    figura, ejes = crear_paneles(3, proporcion=0.32)
    dibujar_red(ejes[0], POS_ARBOL, ARBOL)
    ejes[0].set_title("(a) Árbol", fontsize=8)
    dibujar_red(ejes[1], POS_BOSQUE, BOSQUE)
    ejes[1].set_title("(b) Bosque", fontsize=8)
    arcos, posiciones = arborescencia(ARBOL, len(POS_ARBOL), RAIZ)
    dibujar_red(ejes[2], posiciones, arcos, dirigida=True)
    ejes[2].set_title("(c) Árbol con raíz en 2", fontsize=8)
    alinear_titulos(ejes)
    guardar_figura(figura, carpeta_figuras(2) / "arboles.pdf")


def arborescencia(
    lista: list[tuple[int, int]], n: int, raiz: int
) -> tuple[list[tuple[int, int]], list[tuple[float, float]]]:
    """Orienta un árbol desde la raíz y lo dibuja por niveles."""
    red = crear_red(n, lista)
    arcos, nivel, orden = [], {raiz: 0}, [raiz]
    for i in orden:  # búsqueda en anchura sencilla
        for j in red.ady[i]:
            if j not in nivel:
                nivel[j] = nivel[i] + 1
                arcos.append((i, j))
                orden.append(j)
    por_nivel: dict[int, list[int]] = {}
    for v in orden:
        por_nivel.setdefault(nivel[v], []).append(v)
    posiciones = [(0.0, 0.0)] * n
    for k, vertices in por_nivel.items():
        for r, v in enumerate(vertices):
            posiciones[v] = (r - (len(vertices) - 1) / 2, -0.9 * k)
    return arcos, posiciones


def escribir_representaciones() -> Red:
    """Dibujo, matriz de costos, matriz de incidencia y listas de
    adyacencia de la red red4_cap02."""
    red = leer_red(LIBRO / "red4_cap02.red")
    estilo_libro()
    figura, (ejes,) = crear_paneles(1, ancho_relativo=0.38,
                                     proporcion=0.62)
    textos = {(i, j): str(c) for i, j, c in aristas(red)}
    dibujar_red(ejes, red.coordenadas, aristas(red), dirigida=True,
                textos_aristas=textos)
    guardar_figura(figura, carpeta_figuras(2) / "red4.pdf")
    numeros = [str(k + 1) for k in range(red.n)]
    c = matriz_costos(red)
    filas = [[numeros[i], *[celda_costo(c[i, j]) for j in range(red.n)]]
             for i in range(red.n)]
    escribir_tabla_latex(carpeta_tablas(2) / "red4_costos.tex",
                         ["", *numeros], filas,
                         alineacion="c|" + "c" * red.n, fuente=FUENTE)
    b = matriz_incidencia(red)
    columnas = [f"({i + 1},{j + 1})" for i, j, _ in aristas(red)]
    # En modo matemático, para que -1 lleve el signo menos y no un guion.
    filas = [[numeros[i], *(rf"\({int(v)}\)" for v in b[i])]
             for i in range(red.n)]
    escribir_tabla_latex(carpeta_tablas(2) / "red4_incidencia.tex",
                         ["", *columnas], filas,
                         alineacion="c|" + "r" * len(columnas),
                         fuente=FUENTE)
    filas = [[numeros[i], ", ".join(f"{j + 1} ({c})"
                                    for j, c in red.ady[i].items())
              or "--"] for i in range(red.n)]
    escribir_tabla_latex(carpeta_tablas(2) / "red4_listas.tex",
                         [r"\(i\)", r"Sucesores \(j\) (costo)"], filas,
                         alineacion="cl", fuente=FUENTE)
    return red


def celda_costo(valor: float) -> str:
    """Costo de la matriz: entero, o el símbolo de infinito."""
    return r"\(\infty\)" if valor == INFINITO else str(int(valor))


def dibujar_konigsberg() -> None:
    """Multigrafo de los siete puentes: cada arista es un puente."""
    estilo_libro()
    figura, (ejes,) = crear_paneles(1, ancho_relativo=0.42,
                                     proporcion=0.8)
    pos = [(0.0, 1.6), (0.0, -1.6), (0.0, 0.0), (2.4, 0.0)]
    vistos: dict[tuple[int, int], int] = {}
    for i, j in PUENTES:
        k = vistos.get((i, j), 0)
        vistos[(i, j)] = k + 1
        curva = 0.0 if PUENTES.count((i, j)) == 1 else (0.35, -0.35)[k]
        ejes.add_patch(FancyArrowPatch(
            pos[i], pos[j], arrowstyle="-", linewidth=0.9,
            connectionstyle=f"arc3,rad={curva}", shrinkA=8, shrinkB=8,
            color="black"))
    dibujar_red(ejes, pos, [], rotulos=["A", "B", "C", "D"])
    ejes.set_xlim(-1.0, 3.0)
    guardar_figura(figura, carpeta_figuras(2) / "konigsberg.pdf")


def main() -> None:
    dibujar_digrafo_grafo()
    dibujar_arboles()
    red4 = escribir_representaciones()
    dibujar_konigsberg()
    fronteras = leer_red(LIBRO / "fronteras12.red")
    reparto = leer_red(LIBRO / "reparto13.red")
    grados = [grado(fronteras, i) for i in range(fronteras.n)]
    brasil = fronteras.nombres.index("Brasil")
    grados_puentes = [sum(v in par for par in PUENTES) for v in range(4)]
    cifras = {
        "FronVertices": fronteras.n,
        "FronAristas": num_aristas(fronteras),
        "FronSumaGrados": sum(grados),
        "FronGradoBrasil": grados[brasil],
        "FronImpares": sum(g % 2 for g in grados),
        "RepArcos": num_aristas(reparto),
        "RepSalidaAlmacen": grado(reparto, 0),
        "RepEntradaAlmacen": grado_entrada(reparto, 0),
        "RedCuatroArcos": num_aristas(red4),
        "BosqueComponentes": len(componentes_conexas(
            crear_red(len(POS_BOSQUE), BOSQUE))),
        "PuentesGradoC": grados_puentes[2],
    }
    escribir_cifras_latex(carpeta_tablas(2) / "conceptos_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")
    print("Grados de los puentes (A, B, C, D):", grados_puentes)


if __name__ == "__main__":
    main()
