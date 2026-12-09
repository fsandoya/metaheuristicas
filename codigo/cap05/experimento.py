"""Experimento 5.1: ¿conviene reiniciar la búsqueda? (sección 5.5)

Compara dos variantes del Algoritmo 1.3 (cap01.busqueda):

- L = infinito: búsqueda local estocástica sin reinicios;
- L = 2 |N|: reinicia tras 2 |N| evaluaciones seguidas sin mejora,
  con |N| = n(n - 3)/2 vecinos.

Instancias: eil51, eil76, kroA100 y ch130 de TSPLIB, con los óptimos
de bestSolutions.txt. Presupuesto: B = 2000 n evaluaciones. Réplicas:
30 semillas pareadas, de 1 a 30 (mh.experimentos.replicas_pareadas):
con la misma semilla, las dos variantes parten del mismo ciclo.

Primero guarda los 240 valores finales en
cap05/resultados/experimento.csv; después, a partir de ese archivo,
escribe:

- tablas/cap05/experimento.tex: gaps y prueba de Wilcoxon;
- tablas/cap05/experimento_cifras.tex: cifras citadas en el texto,
  incluido el valor p con solo las ocho primeras semillas de eil76;
- figuras/cap05/cajas.pdf: diagrama de cajas de los gaps.

Uso, desde la carpeta codigo/ (tarda unos cinco minutos):
python -m cap05.experimento
Con --solo-tablas no corre nada: rehace las tablas desde el CSV.
"""

from __future__ import annotations

import csv
import random
import statistics
import sys
from collections.abc import Callable

from cap01.busqueda import busqueda_local_estocastica
from cap01.experimento import leer_mejores_conocidos
from mh.aleatorio import semillas_corridas
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    media_desviacion,
    replicas_pareadas,
    wilcoxon_pareado,
)
from mh.graficos import (
    crear_paneles,
    diagrama_cajas,
    estilo_libro,
    guardar_figura,
)
from mh.instancias import leer_tsplib
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import ciclo_aleatorio

INSTANCIAS_TSP = ("eil51", "eil76", "kroA100", "ch130")
SEMILLAS = semillas_corridas(30, semilla_base=1)
FACTOR_PRESUPUESTO = 2000  # B = 2000 n
VARIANTES = ("inf", "dos")  # L = infinito y L = 2 |N|
# Instancia y número de semillas del valor p con pocas réplicas
POCAS = ("eil76", 8)
# Claves de las macros \cifra... (solo letras)
CLAVE = {"eil51": "EilA", "eil76": "EilB", "kroA100": "Kro",
         "ch130": "Ch"}
L_TEXTO = {"inf": r"\(L = \infty\)",
           "dos": r"\(L = 2\,\lvert\vecindad\rvert\)"}
FUENTE = (f"cap05/experimento.py, semillas {SEMILLAS[0]}-"
          f"{SEMILLAS[-1]}, B = {FACTOR_PRESUPUESTO} n")
CSV = CODIGO / "cap05" / "resultados" / "experimento.csv"
Resultados = dict[str, dict[str, list[int]]]


def variante(
    distancias: list[list[int]], limite: int | None
) -> Callable[[random.Random], int]:
    """Una corrida: ciclo inicial al azar y búsqueda con límite L."""
    n = len(distancias)

    def correr(rng: random.Random) -> int:
        x0 = ciclo_aleatorio(n, rng)
        r = busqueda_local_estocastica(
            distancias, x0, FACTOR_PRESUPUESTO * n, limite, rng)
        return r.mejor_valor

    return correr


def correr_instancia(nombre: str) -> dict[str, list[int]]:
    """Las dos variantes con las mismas semillas en una instancia."""
    d = leer_tsplib(INSTANCIAS / "tsplib" / f"{nombre}.tsp")
    distancias = d.distancias.tolist()
    n = len(distancias)
    vecinos = n * (n - 3) // 2
    algoritmos = {
        "inf": variante(distancias, None),
        "dos": variante(distancias, 2 * vecinos),
    }
    return replicas_pareadas(algoritmos, SEMILLAS)


def guardar_csv(resultados: Resultados) -> None:
    """Valores finales de todas las corridas."""
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["instancia", "semilla", "variante", "valor"])
        for nombre, res in resultados.items():
            for v in VARIANTES:
                for semilla, valor in zip(SEMILLAS, res[v]):
                    escritor.writerow([nombre, semilla, v, valor])


def leer_csv() -> Resultados:
    """Lee los valores finales, en el orden de las semillas."""
    resultados: Resultados = {}
    with CSV.open(encoding="utf-8") as archivo:
        for fila in csv.DictReader(archivo):
            por_variante = resultados.setdefault(fila["instancia"], {})
            por_variante.setdefault(fila["variante"], []).append(
                int(fila["valor"]))
    return resultados


def texto_p(p: float) -> str:
    """Valor p con tres decimales, o "< 0.001"."""
    return r"\(<0.001\)" if p < 0.001 else f"{p:.3f}"


def p_en_texto(p: float) -> str:
    """Valor p para el texto: p = 0.125, o p < 0.001."""
    return r"\(p < 0.001\)" if p < 0.001 else rf"\(p = {p:.3f}\)"


def fila_tabla(nombre: str, optimo: int, res: dict) -> list[object]:
    """Gaps de las dos variantes, victorias y valor p."""
    gaps = {v: [gap(f, optimo) for f in res[v]] for v in res}
    d = [a - b for a, b in zip(res["inf"], res["dos"])]
    gana, empata = sum(x > 0 for x in d), sum(x == 0 for x in d)
    prueba = wilcoxon_pareado(res["inf"], res["dos"])
    return [nombre, optimo, media_desviacion(gaps["inf"]),
            media_desviacion(gaps["dos"]),
            f"{gana}--{empata}--{len(d) - gana - empata}",
            texto_p(prueba.valor_p)]


def cifras_pocas_semillas(res: dict) -> dict[str, object]:
    """Valor p con solo las primeras semillas: con pocas réplicas, la
    prueba no distingue las variantes aunque una gane casi siempre."""
    k = POCAS[1]
    a, b = res["inf"][:k], res["dos"][:k]
    prueba = wilcoxon_pareado(a, b)
    return {
        "PocasSemillas": k,
        "PocasN": prueba.num_pares,
        "PocasGana": sum(x > y for x, y in zip(a, b)),
        "PocasP": f"{prueba.valor_p:.3f}",
    }


def dibujar(gaps: dict[str, dict[str, list[float]]]) -> None:
    """Un panel por instancia con las cajas de las dos variantes."""
    estilo_libro()
    figura, paneles = crear_paneles(len(gaps), proporcion=0.38)
    rotulos = [r"$\infty$", r"$2|N|$"]
    for panel, (nombre, por_variante) in zip(paneles, gaps.items()):
        grupos = [por_variante[v] for v in VARIANTES]
        diagrama_cajas(panel, grupos, rotulos)
        panel.set_title(nombre)
        panel.set_xlabel("$L$")
    paneles[0].set_ylabel(r"$\mathit{Gap}$ (%)")
    figura.tight_layout(w_pad=0.8)
    guardar_figura(figura, carpeta_figuras(5) / "cajas.pdf")


def informar(resultados: Resultados) -> dict[str, object]:
    """Tablas, cifras y figura a partir de los valores finales."""
    optimos = leer_mejores_conocidos()
    filas, gaps, cifras = [], {}, {}
    for nombre in INSTANCIAS_TSP:
        res, optimo = resultados[nombre], optimos[nombre]
        filas.append(fila_tabla(nombre, optimo, res))
        gaps[nombre] = {v: [gap(f, optimo) for f in res[v]]
                        for v in VARIANTES}
        clave = CLAVE[nombre]
        prueba = wilcoxon_pareado(res["inf"], res["dos"])
        cifras[f"P{clave}"] = texto_p(prueba.valor_p)
        cifras[f"PTexto{clave}"] = p_en_texto(prueba.valor_p)
        for v in VARIANTES:
            cifras[f"Gap{clave}{v.capitalize()}"] = statistics.fmean(
                gaps[nombre][v])
    medias = {v: [statistics.fmean(gaps[i][v]) for i in gaps]
              for v in VARIANTES}
    entre = wilcoxon_pareado(medias["inf"], medias["dos"])
    cifras.update({
        "Replicas": len(SEMILLAS),
        "FactorB": FACTOR_PRESUPUESTO,
        "EntreN": entre.num_pares,
        "EntreP": f"{entre.valor_p:.3f}",
    })
    cifras.update(cifras_pocas_semillas(resultados[POCAS[0]]))
    escribir_tabla_latex(
        carpeta_tablas(5) / "experimento.tex",
        ["Instancia", "Óptimo", L_TEXTO["inf"], L_TEXTO["dos"],
         "V--E--D", r"Valor \(p\)"],
        filas, alineacion="@{}lrrrcr@{}", fuente=FUENTE,
        encabezado_superior=(r" & & \multicolumn{2}{c}{\emph{Gap} (\%)}"
                             r" & & \\ \cmidrule(lr){3-4}"))
    escribir_cifras_latex(carpeta_tablas(5) / "experimento_cifras.tex",
                          cifras, fuente=FUENTE)
    dibujar(gaps)
    return cifras


def main() -> None:
    print("Semillas:", SEMILLAS[0], "a", SEMILLAS[-1])
    if "--solo-tablas" not in sys.argv:
        guardar_csv({nombre: correr_instancia(nombre)
                     for nombre in INSTANCIAS_TSP})
    for clave, valor in informar(leer_csv()).items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
