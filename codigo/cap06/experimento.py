"""Experimento 6.1: constructivas del TSP en TSPLIB (sección 6.9).

Compara en las diez instancias de TSPLIB del capítulo 2 (las de la
antigua Tabla 4 de la 2.ª edición):

- el vecino más cercano (VMC) desde cada una de las n ciudades;
- la inserción más cercana, más barata y más lejana desde la ciudad 1;
- la inserción aleatoria desde la ciudad 1, con las semillas 1 a 10;
- el doble árbol del capítulo 2 (cap02.experimento_arbol_tsp);
- la heurística de Christofides.

El gap se mide respecto del óptimo de bestSolutions.txt. Primero
guarda todas las longitudes en cap06/resultados/experimento.csv;
después, a partir de ese archivo, escribe:

- tablas/cap06/experimento.tex: el gap de cada método;
- tablas/cap06/experimento_cifras.tex: las cifras que cita el texto;
- figuras/cap06/experimento.pdf: cuatro ciclos de kroA100.

Uso, desde la carpeta codigo/ (tarda menos de un minuto):
python -m cap06.experimento
Con --solo-tablas no corre nada: rehace las tablas desde el CSV.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections.abc import Callable

import matplotlib.pyplot as plt

from cap02.experimento_arbol_tsp import NOMBRES, ciclo_del_arbol
from mh.aleatorio import crear_generador, semillas_corridas
from mh.arboles import prim
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
)
from mh.graficos import (
    ANCHO_TEXTO_CM,
    CM,
    estilo_libro,
    guardar_figura,
)
from mh.grafos import red_completa
from mh.instancias import (
    leer_optimos_tsplib,
    leer_tour_tsplib,
    leer_tsplib,
)
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import (
    christofides,
    insercion,
    longitud_ciclo,
    vecino_mas_cercano,
)

TSPLIB = INSTANCIAS / "tsplib"
SEMILLAS = semillas_corridas(10, semilla_base=1)
METODOS = ("vmc", "cercana", "barata", "lejana", "aleatoria", "arbol",
           "christofides")
ENCABEZADOS = ("VMC", "Cercana", "Barata", "Lejana", "Aleatoria",
               "Árbol", "Christofides")
FIGURA = "kroA100"  # instancia de la figura
FUENTE = (f"cap06/experimento.py, inserción aleatoria con semillas "
          f"{SEMILLAS[0]}-{SEMILLAS[-1]}")
CSV = CODIGO / "cap06" / "resultados" / "experimento.csv"
# longitudes[instancia][metodo] = lista; el VMC tiene una por ciudad
# inicial (en orden) y la inserción aleatoria, una por semilla
Longitudes = dict[str, dict[str, list[int]]]


def constructivas(d: list[list[int]]) -> dict[str, Callable]:
    """Cada método como una función sin argumentos que devuelve la
    lista de ciclos que construye."""
    n = len(d)
    return {
        "vmc": lambda: [vecino_mas_cercano(d, s) for s in range(n)],
        "cercana": lambda: [insercion(d, "cercana")],
        "barata": lambda: [insercion(d, "barata")],
        "lejana": lambda: [insercion(d, "lejana")],
        "aleatoria": lambda: [insercion(d, "aleatoria", 0,
                                        crear_generador(s))
                              for s in SEMILLAS],
        "arbol": lambda: [ciclo_del_arbol(n, prim(red_completa(d)))],
        "christofides": lambda: [christofides(d)],
    }


def correr() -> Longitudes:
    """Corre todos los métodos en todas las instancias."""
    resultado: Longitudes = {}
    for nombre in NOMBRES:
        d = leer_tsplib(TSPLIB / f"{nombre}.tsp").distancias.tolist()
        resultado[nombre] = {}
        for metodo, construir in constructivas(d).items():
            ciclos = construir()
            resultado[nombre][metodo] = [longitud_ciclo(ciclo, d)
                                         for ciclo in ciclos]
        print(nombre, {m: v[0] for m, v in resultado[nombre].items()})
    return resultado


def guardar_csv(longitudes: Longitudes) -> None:
    """Todas las longitudes; ``corrida`` es la ciudad inicial en el VMC
    y la semilla en la inserción aleatoria."""
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["instancia", "metodo", "corrida", "longitud"])
        for nombre, por_metodo in longitudes.items():
            for metodo, valores in por_metodo.items():
                corridas = (SEMILLAS if metodo == "aleatoria"
                            else range(len(valores)))
                for corrida, valor in zip(corridas, valores):
                    escritor.writerow([nombre, metodo, corrida, valor])


def leer_csv() -> Longitudes:
    """Lee las longitudes, en el orden en que se guardaron."""
    longitudes: Longitudes = {}
    with CSV.open(encoding="utf-8") as archivo:
        for fila in csv.DictReader(archivo):
            por_metodo = longitudes.setdefault(fila["instancia"], {})
            por_metodo.setdefault(fila["metodo"], []).append(
                int(fila["longitud"]))
    return longitudes


def gaps(longitudes: Longitudes, optimos: dict[str, int]):
    """Gap de cada método en cada instancia: el VMC desde la ciudad 1
    y el promedio de la inserción aleatoria."""
    tabla: dict[str, dict[str, float]] = {}
    for nombre, por_metodo in longitudes.items():
        opt = optimos[nombre]
        tabla[nombre] = {m: gap(v[0], opt) for m, v in por_metodo.items()}
        tabla[nombre]["aleatoria"] = statistics.fmean(
            gap(x, opt) for x in por_metodo["aleatoria"])
    return tabla


def escribir_tabla(tabla, longitudes: Longitudes) -> None:
    """Gap (%) de cada método y su promedio."""
    filas = []
    for nombre, fila in tabla.items():
        n = len(longitudes[nombre]["vmc"])
        filas.append([nombre, n, *[fila[m] for m in METODOS]])
    promedios = [statistics.fmean(t[m] for t in tabla.values())
                 for m in METODOS]
    filas.append([r"\midrule Promedio", "", *promedios])
    escribir_tabla_latex(
        carpeta_tablas(6) / "experimento.tex",
        ["Instancia", r"\(n\)", *ENCABEZADOS], filas,
        alineacion="@{}lr" + "r" * len(METODOS) + "@{}", decimales=1,
        fuente=f"{FUENTE}; óptimos de bestSolutions.txt (TSPLIB)",
        encabezado_superior=(
            r"&& \multicolumn{7}{c}{\emph{Gap} (\%) respecto del "
            r"óptimo} \\ \cmidrule(l){3-9}"))


def cifras(tabla, longitudes: Longitudes, optimos) -> dict:
    """Promedios y conteos que cita el texto."""
    def promedio(metodo: str) -> float:
        return statistics.fmean(t[metodo] for t in tabla.values())

    vmc_inicios, vmc_mejor, azar_mejor, azar_desv = [], [], [], []
    for nombre, por_metodo in longitudes.items():
        opt = optimos[nombre]
        todos = [gap(x, opt) for x in por_metodo["vmc"]]
        vmc_inicios.append(statistics.fmean(todos))
        vmc_mejor.append(min(todos))
        azar = [gap(x, opt) for x in por_metodo["aleatoria"]]
        azar_mejor.append(min(azar))
        azar_desv.append(statistics.stdev(azar))
    mejor_metodo = [min(METODOS, key=lambda m: t[m])
                    for t in tabla.values()]
    return {
        **{f"Exp{m.capitalize()}": promedio(m) for m in METODOS},
        "ExpVmcInicios": statistics.fmean(vmc_inicios),
        "ExpVmcMejorInicio": statistics.fmean(vmc_mejor),
        "ExpVmcMax": max(t["vmc"] for t in tabla.values()),
        "ExpAzarMejor": statistics.fmean(azar_mejor),
        "ExpAzarDesv": statistics.fmean(azar_desv),
        "ExpLejanaGana": sum(1 for m in mejor_metodo if m == "lejana"),
        "ExpAzarGana": sum(1 for m in mejor_metodo if m == "aleatoria"),
        "ExpChristofidesGana": sum(1 for m in mejor_metodo
                                   if m == "christofides"),
        "ExpChristofidesMax": max(t["christofides"]
                                  for t in tabla.values()),
        "ExpInstancias": len(tabla),
        "ExpSemillas": len(SEMILLAS),
    }


def dibujar() -> dict[str, int]:
    """Ciclos del VMC, la inserción más lejana, Christofides y el
    óptimo en la instancia FIGURA; devuelve sus longitudes."""
    inst = leer_tsplib(TSPLIB / f"{FIGURA}.tsp")
    d = inst.distancias.tolist()
    ciclos = {"vmc": vecino_mas_cercano(d), "lejana": insercion(d),
              "christofides": christofides(d),
              "optimo": leer_tour_tsplib(TSPLIB / f"{FIGURA}.opt.tour")}
    largos = {m: longitud_ciclo(c, d) for m, c in ciclos.items()}
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, rejilla = plt.subplots(2, 2, figsize=(ancho, 0.55 * ancho))
    ejes = rejilla.ravel()
    titulos = {"vmc": "(a) VMC", "lejana": "(b) Inserción más lejana",
               "christofides": "(c) Christofides",
               "optimo": "(d) Óptimo"}
    x, y = zip(*inst.coordenadas)
    for panel, (metodo, ciclo) in zip(ejes, ciclos.items()):
        orden = [*ciclo, ciclo[0]]
        panel.plot([x[v] for v in orden], [y[v] for v in orden], "-",
                   color="black", linewidth=0.7)
        panel.plot(x, y, "o", color="black", markersize=1.8)
        panel.set_title(f"{titulos[metodo]}: {largos[metodo]}",
                        fontsize=8)
        panel.set_aspect("equal")
        panel.set_axis_off()
    guardar_figura(figura, carpeta_figuras(6) / "experimento.pdf")
    return largos


def main() -> None:
    if "--solo-tablas" not in sys.argv:
        guardar_csv(correr())
    longitudes = leer_csv()
    optimos = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")
    tabla = gaps(longitudes, optimos)
    escribir_tabla(tabla, longitudes)
    valores = cifras(tabla, longitudes, optimos)
    largos = dibujar()
    assert largos["optimo"] == optimos[FIGURA]  # el .opt.tour es óptimo
    valores.update({
        "ExpFigVmc": largos["vmc"],
        "ExpFigLejana": largos["lejana"],
        "ExpFigChristofides": largos["christofides"],
        "ExpFigOptimo": optimos[FIGURA],
    })
    escribir_cifras_latex(carpeta_tablas(6) / "experimento_cifras.tex",
                          valores, decimales=1, fuente=FUENTE)
    for clave, valor in valores.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
