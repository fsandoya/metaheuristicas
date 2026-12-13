"""Experimento del apéndice B: el modelo DFJ con HiGHS en las diez
instancias de TSPLIB del libro (sección B.2, Tabla B.1 y Figura B.1).

Para cada instancia (las del capítulo 2, de bays29 a lin318):

- ``tsp_dfj`` (Algoritmo B.1) con un límite de LIMITE segundos: el
  óptimo demostrado o, si no termina, la cota alcanzada; las rondas,
  las desigualdades de subciclos agregadas y los nodos del árbol de
  ramificación de todas las rondas;
- las cotas de las relajaciones lineales del DFJ (``cota_dfj``, con
  todas las desigualdades de subciclos que hacen falta) y del MTZ
  (``cota_mtz``).

Los gaps se miden contra el óptimo publicado (bestSolutions.txt de
TSPLIB). No hay aleatoriedad: con la misma versión, HiGHS da los
mismos resultados. Solo las instancias que llegan al límite de tiempo
dependen del equipo, porque su cota es la que se alcanza en ese tiempo.
Las rondas y los nodos no dependen del equipo cuando la instancia
termina.

Primero guarda los resultados en apB/resultados/experimento.csv y el
ciclo óptimo de kroA100 en apB/resultados/kroA100.txt; después
escribe tablas/apB/experimento.tex, experimento_cifras.tex y
figuras/apB/subciclos.pdf (la primera ronda y el óptimo en kroA100).

Uso, desde la carpeta codigo/:
python -m apB.experimento
Con --solo-tablas no corre nada. Los tiempos del libro se midieron con
el proceso fijado a un núcleo rápido del equipo.
"""

from __future__ import annotations

import math
import sys
import time

import networkx as nx
from matplotlib.collections import LineCollection

from apB import FIGURAS, RESULTADOS, TABLAS
from cap02.experimento_arbol_tsp import NOMBRES
from cap09.experimento import guardar, leer
from mh.exactos import (
    cota_dfj,
    cota_mtz,
    grafo_solucion,
    modelo_grados,
    tsp_dfj,
)
from mh.experimentos import (
    entero_latex,
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
)
from mh.graficos import crear_paneles, estilo_libro, guardar_figura
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.rutas import INSTANCIAS

TSPLIB = INSTANCIAS / "tsplib"
LIMITE = 600.0  # segundos por instancia para tsp_dfj
FIGURA = "kroA100"
CSV = RESULTADOS / "experimento.csv"
CICLO = RESULTADOS / f"{FIGURA}.txt"
FUENTE = "apB/experimento.py (sin aleatoriedad)"
COLUMNAS = ("instancia", "n", "publicado", "valor", "cota", "optimo",
            "rondas", "desigualdades", "nodos", "segundos", "cota_dfj",
            "rondas_dfj", "cota_mtz")


def correr(nombre: str, publicado: int) -> list:
    """Una fila del CSV para la instancia ``nombre``."""
    d = leer_tsplib(TSPLIB / f"{nombre}.tsp").distancias
    r = tsp_dfj(d, limite=LIMITE)
    if nombre == FIGURA and r.optimo:
        CICLO.write_text(" ".join(map(str, r.solucion)) + "\n",
                         encoding="utf-8")
    lp, rondas_lp = cota_dfj(d)
    return [nombre, len(d), publicado, r.valor if r.optimo else "",
            round(r.cota, 4), int(r.optimo), r.rondas, r.desigualdades,
            r.nodos, round(r.segundos, 2), round(lp, 4), rondas_lp,
            round(cota_mtz(d), 4)]


def correr_todo() -> None:
    """Corre las diez instancias y guarda el CSV."""
    publicados = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")
    RESULTADOS.mkdir(parents=True, exist_ok=True)
    filas = []
    for nombre in NOMBRES:
        inicio = time.perf_counter()
        filas.append(correr(nombre, publicados[nombre]))
        print(nombre, filas[-1][3:10],
              f"{time.perf_counter() - inicio:.0f} s", flush=True)
        guardar(CSV, COLUMNAS, filas)


def cota_entera(f: dict) -> int:
    """La cota de tsp_dfj redondeada hacia arriba: con distancias
    enteras, ningún ciclo cuesta menos."""
    return math.ceil(float(f["cota"]) - 1e-6)


def deficit(cota: str | float, f: dict) -> float:
    """Cuánto queda la cota por debajo del óptimo publicado (%)."""
    return -gap(float(cota), int(f["publicado"]))


def escribir_tabla(filas: list[dict]) -> None:
    """Tabla B.1: el DFJ por rondas y las dos cotas. La
    columna del óptimo da el valor que demostró tsp_dfj o, si no
    terminó, la cota alcanzada."""
    tabla = []
    for f in filas:
        if f["optimo"] == "1":
            valor = entero_latex(int(f["valor"]))
        else:
            valor = r"\(\ge\)\," + entero_latex(cota_entera(f))
        segundos = float(f["segundos"])
        tabla.append([
            f["instancia"], f["n"], valor, f["rondas"],
            f["desigualdades"], entero_latex(int(f["nodos"])),
            f"{segundos:.0f}" if segundos >= 1 else f"{segundos:.2f}",
            f"{deficit(f['cota_dfj'], f):.2f}",
            f"{deficit(f['cota_mtz'], f):.2f}"])
    escribir_tabla_latex(
        TABLAS / "experimento.tex",
        ["Instancia", r"\(n\)", "Óptimo", "Rondas", "Desig.", "Nodos",
         "Seg.", "DFJ", "MTZ"],
        tabla, alineacion="@{}lrrrrrrrr@{}", fuente=FUENTE,
        encabezado_superior=(
            r"& & \multicolumn{5}{c}{Algoritmo B.1}"
            r" & \multicolumn{2}{c@{}}{Relajación (\%)} \\"
            r" \cmidrule(lr){3-7} \cmidrule(l){8-9}"))


def escribir_cifras(filas: list[dict], subciclos: int) -> dict:
    """Cifras del texto."""
    hechas = [f for f in filas if f["optimo"] == "1"]
    lenta = max(hechas, key=lambda f: float(f["segundos"]))
    dfj = [deficit(f["cota_dfj"], f) for f in filas]
    mtz = [deficit(f["cota_mtz"], f) for f in filas]
    peor = max(filas, key=lambda f: deficit(f["cota_mtz"], f))
    rondas = [int(f["rondas"]) for f in filas]
    desig = [int(f["desigualdades"]) for f in filas]
    k = next(f for f in filas if f["instancia"] == FIGURA)
    cifras = {
        "HgExpLimite": round(LIMITE / 60),
        "HgExpDemostradas": len(hechas),
        "HgExpMasLenta": lenta["instancia"],
        "HgExpMasLentaSeg": round(float(lenta["segundos"])),
        "HgExpRondasMin": min(rondas),
        "HgExpRondasMax": max(rondas),
        "HgExpDesigMin": min(desig),
        "HgExpDesigMax": max(desig),
        "HgExpDfjMin": f"{min(dfj):.2f}",
        "HgExpDfjMax": f"{max(dfj):.2f}",
        "HgExpMtzMin": f"{min(mtz):.1f}",
        "HgExpMtzMax": f"{max(mtz):.1f}",
        "HgExpMtzPeor": peor["instancia"],
        "HgExpFigRondas": int(k["rondas"]),
        "HgExpFigDesig": int(k["desigualdades"]),
        "HgExpFigSeg": round(float(k["segundos"])),
        "HgExpFigSubciclos": subciclos,
    }
    escribir_cifras_latex(TABLAS / "experimento_cifras.tex", cifras,
                          fuente=FUENTE)
    return cifras

def segmentos(grafo, puntos) -> list:
    """Las aristas del grafo como segmentos para LineCollection."""
    return [[puntos[i], puntos[j]] for i, j in grafo.edges]


def figura_subciclos() -> int:
    """Figura B.1: la primera ronda del Algoritmo B.1 en kroA100 (solo
    las restricciones de grado) y el ciclo óptimo. Devuelve el número
    de subciclos de la primera ronda."""
    inst = leer_tsplib(TSPLIB / f"{FIGURA}.tsp")
    puntos = inst.coordenadas
    modelo, aristas = modelo_grados(inst.distancias)
    resp = modelo.resolver()
    primera = grafo_solucion(resp.x, aristas, range(inst.n))
    ciclo = [int(c) for c in CICLO.read_text(encoding="utf-8").split()]
    pares = [[puntos[a], puntos[b]]
             for a, b in zip(ciclo, [*ciclo[1:], ciclo[0]])]
    estilo_libro()
    figura, (izq, der) = crear_paneles(2, proporcion=0.5)
    for ejes, lineas, titulo in (
            (izq, segmentos(primera, puntos), "(a) Primera ronda"),
            (der, pares, "(b) Óptimo")):
        ejes.add_collection(LineCollection(
            lineas, colors="0.25", linewidths=0.7))
        ejes.scatter([p[0] for p in puntos], [p[1] for p in puntos],
                     s=4, color="black", zorder=2)
        ejes.set_aspect("equal")
        ejes.set_axis_off()
        ejes.set_title(titulo, fontsize=9)
    guardar_figura(figura, FIGURAS / "subciclos.pdf")
    return nx.number_connected_components(primera)


def main() -> None:
    if "--solo-tablas" not in sys.argv:
        correr_todo()
    filas = leer(CSV)
    escribir_tabla(filas)
    cifras = escribir_cifras(filas, figura_subciclos())
    for clave, valor in cifras.items():
        print(clave, valor)


if __name__ == "__main__":
    main()
