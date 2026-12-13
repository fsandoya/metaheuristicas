"""Experimento de la sección 2.6: el árbol generador mínimo y el TSP.

Si se quita una arista del ciclo hamiltoniano óptimo queda un árbol
generador; por eso el costo del árbol generador mínimo (AGM) es una
cota inferior del costo óptimo del TSP. Y si las distancias cumplen la
desigualdad triangular, recorrer el AGM en profundidad y saltar los
vértices ya visitados da un ciclo de costo menor o igual que el doble
del AGM (Cormen et al., 2022, sec. 35.2). Así:

    AGM <= óptimo <= ciclo del árbol <= 2 AGM.

El script calcula el AGM con el algoritmo de Prim (Algoritmo 2.4) en
las 10 instancias de TSPLIB del libro, arma el ciclo con el orden de
la búsqueda en profundidad desde la ciudad 1 (Algoritmo 2.2) y compara
con el óptimo publicado en bestSolutions.txt. No hay aleatoriedad.

Escribe tablas/cap02/arbol_tsp.tex (el libro no la muestra: el texto
da su resumen, y una prueba del capítulo 6 la compara con la tabla de
ese capítulo), tablas/cap02/arbol_tsp_cifras.tex y
figuras/cap02/arbol_tsp.pdf. Uso, desde la carpeta codigo/:
python -m cap02.experimento_arbol_tsp
"""

from __future__ import annotations

import statistics

import numpy as np

from mh.arboles import prim
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import crear_paneles, estilo_libro, guardar_figura
from mh.grafos import Red, costo_total, crear_red
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.recorridos import dfs
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import longitud_ciclo

TSPLIB = INSTANCIAS / "tsplib"
NOMBRES = ("bays29", "eil51", "eil76", "kroA100", "ch130", "kroA200",
           "pr226", "gil262", "a280", "lin318")
EJEMPLO = "eil51"  # instancia de la figura
FUENTE = "cap02/experimento_arbol_tsp.py (sin aleatoriedad)"


def red_completa(distancias: np.ndarray) -> Red:
    """Red no dirigida con una arista entre cada par de ciudades."""
    n = len(distancias)
    lista = [(i, j, int(distancias[i, j]))
             for i in range(n) for j in range(i + 1, n)]
    return crear_red(n, lista)


def ciclo_del_arbol(n: int, arbol: list) -> list[int]:
    """Ciclo que visita las ciudades en el orden de la búsqueda en
    profundidad del árbol desde la ciudad 0 (recorrido en preorden)."""
    orden, _ = dfs(crear_red(n, arbol), 0)
    return orden


def analizar(nombre: str, optimos: dict[str, int]) -> dict[str, object]:
    """AGM, ciclo del árbol y óptimo de una instancia."""
    instancia = leer_tsplib(TSPLIB / f"{nombre}.tsp")
    arbol = prim(red_completa(instancia.distancias))
    ciclo = ciclo_del_arbol(instancia.n, arbol)
    return {
        "instancia": instancia,
        "arbol": arbol,
        "ciclo": ciclo,
        "agm": costo_total(arbol),
        "largo_ciclo": int(longitud_ciclo(ciclo, instancia.distancias)),
        "optimo": optimos[nombre],
    }


def dibujar(resultado: dict[str, object]) -> None:
    """(a) AGM de eil51; (b) el ciclo que se obtiene de él."""
    instancia = resultado["instancia"]
    x, y = zip(*instancia.coordenadas)
    estilo_libro()
    figura, ejes = crear_paneles(2, proporcion=0.48)
    for i, j, _ in resultado["arbol"]:
        ejes[0].plot([x[i], x[j]], [y[i], y[j]], "-", color="black",
                     linewidth=0.8)
    ciclo = resultado["ciclo"] + resultado["ciclo"][:1]
    ejes[1].plot([x[v] for v in ciclo], [y[v] for v in ciclo], "-",
                 color="black", linewidth=0.8)
    titulos = (f"(a) AGM: {resultado['agm']}",
               f"(b) Ciclo del árbol: {resultado['largo_ciclo']}")
    for panel, titulo in zip(ejes, titulos):
        panel.plot(x, y, "o", color="black", markersize=2.5,
                   markerfacecolor="white")
        panel.plot(x[0], y[0], "s", color="black", markersize=4)
        panel.set_title(titulo, fontsize=8)
        panel.set_aspect("equal")
        panel.axis("off")
    guardar_figura(figura, carpeta_figuras(2) / "arbol_tsp.pdf")


def main() -> None:
    optimos = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")
    resultados = {nombre: analizar(nombre, optimos) for nombre in NOMBRES}
    filas, cociente_inferior, cociente_superior = [], [], []
    for nombre, r in resultados.items():
        inferior = 100 * r["agm"] / r["optimo"]
        superior = 100 * r["largo_ciclo"] / r["optimo"]
        cociente_inferior.append(inferior)
        cociente_superior.append(superior)
        filas.append([nombre, r["instancia"].n, r["agm"], r["optimo"],
                      r["largo_ciclo"], 2 * r["agm"], inferior,
                      superior])
        print(nombre, r["instancia"].n, r["agm"], r["optimo"],
              r["largo_ciclo"], f"{inferior:.1f} {superior:.1f}")
    escribir_tabla_latex(
        carpeta_tablas(2) / "arbol_tsp.tex",
        ["Instancia", r"\(n\)", "AGM", "Óptimo", "Ciclo", "2 AGM",
         r"AGM (\%)", r"Ciclo (\%)"],
        filas, alineacion="lrrrrrrr", decimales=1,
        fuente=f"{FUENTE}; óptimos de bestSolutions.txt (TSPLIB)",
    )
    dibujar(resultados[EJEMPLO])
    ejemplo = resultados[EJEMPLO]
    cifras = {
        "AgmTspMinInf": min(cociente_inferior),
        "AgmTspMaxInf": max(cociente_inferior),
        "AgmTspMediaInf": statistics.fmean(cociente_inferior),
        "AgmTspMinSup": min(cociente_superior),
        "AgmTspMaxSup": max(cociente_superior),
        "AgmTspMediaSup": statistics.fmean(cociente_superior),
        "AgmEil": ejemplo["agm"],
        "AgmEilCiclo": ejemplo["largo_ciclo"],
        "AgmEilOptimo": ejemplo["optimo"],
    }
    escribir_cifras_latex(carpeta_tablas(2) / "arbol_tsp_cifras.tex",
                          cifras, decimales=1, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
