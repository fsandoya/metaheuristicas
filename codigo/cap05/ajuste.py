"""Experimento 5.2: ajuste del límite L del Algoritmo 1.3 (sección 5.6).

Prueba L = c |N| con c en {0.5, 1, 2, 4, 8} y L = infinito en cuatro
instancias de entrenamiento, distintas de las de TSPLIB del
Experimento 5.1: 60, 80, 100 y 120 puntos uniformes en [0, 100]^2,
generados con las semillas 501 a 504 y distancias EUC_2D. Cada
configuración corre con las semillas 1 a 10 y el presupuesto
B = 2000 n del Experimento 5.1.

Como no se conocen los óptimos, el gap se mide respecto del mejor
valor encontrado en todas las corridas de la instancia. En cada
instancia se ordenan las configuraciones por su gap promedio y se
promedian los rangos. Gana el menor rango promedio; si hay empate,
el menor L.

Para mostrar el sobreajuste, repite el ajuste con c en {1, 2, 4} en
las cuatro instancias de TSPLIB del Experimento 5.1, que son las de
prueba: el ganador cambia con las instancias de entrenamiento.

Primero guarda los valores finales en cap05/resultados/ajuste.csv y
cap05/resultados/ajuste_tsplib.csv; después, desde esos archivos,
escribe tablas/cap05/ajuste_cifras.tex. Uso, desde la carpeta
codigo/ (tarda unos siete minutos):
python -m cap05.ajuste
Con --solo-tablas no corre nada: rehace las cifras desde los CSV.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

from cap05.experimento import INSTANCIAS_TSP, variante
from mh.aleatorio import semillas_corridas
from mh.distancias import matriz_distancias
from mh.experimentos import (
    escribir_cifras_latex,
    gap,
    rangos_promedio,
    replicas_pareadas,
)
from mh.instancias import generar_puntos, leer_tsplib
from mh.rutas import CODIGO, INSTANCIAS, carpeta_tablas

TAMANOS = (60, 80, 100, 120)
SEMILLAS_INSTANCIAS = (501, 502, 503, 504)
# L = c |N| para cada c; "inf" es L infinito
FACTORES = ("0.5", "1", "2", "4", "8", "inf")
FACTORES_TSPLIB = ("1", "2", "4")
SEMILLAS = semillas_corridas(10, semilla_base=1)
FUENTE = (f"cap05/ajuste.py, instancias con semillas "
          f"{SEMILLAS_INSTANCIAS[0]}-{SEMILLAS_INSTANCIAS[-1]}, "
          f"corridas con semillas {SEMILLAS[0]}-{SEMILLAS[-1]}")
CSV = CODIGO / "cap05" / "resultados" / "ajuste.csv"
CSV_TSPLIB = CODIGO / "cap05" / "resultados" / "ajuste_tsplib.csv"
Datos = dict[str, dict[str, list[int]]]


def rotulo(c: str) -> str:
    """Rótulo de la configuración para el texto."""
    if c == "inf":
        return r"\(\infty\)"
    return rf"\({c}\,\lvert\vecindad\rvert\)"


def correr_configuraciones(
    distancias: list[list[int]], factores: Sequence[str]
) -> dict[str, list[int]]:
    """Las configuraciones L = c |N|, con las mismas semillas."""
    n = len(distancias)
    vecinos = n * (n - 3) // 2
    algoritmos = {
        c: variante(distancias,
                    None if c == "inf" else round(float(c) * vecinos))
        for c in factores
    }
    return replicas_pareadas(algoritmos, SEMILLAS)


def instancias_entrenamiento() -> Iterator[tuple[str, list[list[int]]]]:
    """Las cuatro instancias de puntos uniformes del Experimento 5.2."""
    for n, semilla in zip(TAMANOS, SEMILLAS_INSTANCIAS):
        puntos = generar_puntos(n, semilla)
        yield f"azar{n}", matriz_distancias(puntos, "EUC_2D").tolist()


def instancias_tsplib() -> Iterator[tuple[str, list[list[int]]]]:
    """Las cuatro instancias de TSPLIB del Experimento 5.1."""
    for nombre in INSTANCIAS_TSP:
        inst = leer_tsplib(INSTANCIAS / "tsplib" / f"{nombre}.tsp")
        yield nombre, inst.distancias.tolist()


def correr_y_guardar(
    ruta: Path,
    instancias: Iterator[tuple[str, list[list[int]]]],
    factores: Sequence[str],
) -> None:
    """Corre todo y guarda una fila por corrida en el CSV."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(["instancia", "c", "semilla", "valor"])
        for nombre, distancias in instancias:
            res = correr_configuraciones(distancias, factores)
            for c in factores:
                for semilla, valor in zip(SEMILLAS, res[c]):
                    escritor.writerow([nombre, c, semilla, valor])
            print(f"{nombre} listo")


def leer_csv(ruta: Path = CSV) -> Datos:
    """Valores finales por instancia y configuración."""
    datos: Datos = {}
    with ruta.open(encoding="utf-8") as archivo:
        for fila in csv.DictReader(archivo):
            por_c = datos.setdefault(fila["instancia"], {})
            por_c.setdefault(fila["c"], []).append(int(fila["valor"]))
    return datos


def rangos_por_instancia(
    datos: Datos, factores: Sequence[str] = FACTORES
) -> tuple[dict[str, list[float]], list[float]]:
    """Gap promedio de cada configuración en cada instancia,
    respecto del mejor valor encontrado, y rango promedio."""
    medias: dict[str, list[float]] = {}
    rangos: list[list[float]] = []
    for nombre, por_c in datos.items():
        mejor = min(min(v) for v in por_c.values())
        medias[nombre] = [
            statistics.fmean(gap(f, mejor) for f in por_c[c])
            for c in factores
        ]
        rangos.append(rangos_promedio(medias[nombre]))
    promedio = [statistics.fmean(r[k] for r in rangos)
                for k in range(len(factores))]
    return medias, promedio


def ganadores(promedio: list[float], factores: Sequence[str]) -> str:
    """Las configuraciones con el menor rango promedio, para el texto."""
    menor = min(promedio)
    return " y ".join(rotulo(c) for c, r in zip(factores, promedio)
                      if r == menor)


def informar(datos: Datos, datos_tsplib: Datos) -> dict:
    """Cifras del texto a partir de los valores finales."""
    _, promedio = rangos_por_instancia(datos)
    _, promedio_tsplib = rangos_por_instancia(datos_tsplib,
                                              FACTORES_TSPLIB)
    cifras = {
        "AjusteEmpatados": ganadores(promedio, FACTORES),
        "AjusteRango": min(promedio),
        "AjusteInfinito": promedio[FACTORES.index("inf")],
        "AjusteCorridas": sum(len(v) for por_c in datos.values()
                              for v in por_c.values()),
        "AjusteTsplibElegido": ganadores(promedio_tsplib,
                                         FACTORES_TSPLIB),
    }
    escribir_cifras_latex(carpeta_tablas(5) / "ajuste_cifras.tex",
                          cifras, fuente=FUENTE)
    return cifras


def main() -> None:
    print("Semillas de las corridas:", SEMILLAS)
    if "--solo-tablas" not in sys.argv:
        correr_y_guardar(CSV, instancias_entrenamiento(), FACTORES)
        correr_y_guardar(CSV_TSPLIB, instancias_tsplib(),
                         FACTORES_TSPLIB)
    cifras = informar(leer_csv(CSV), leer_csv(CSV_TSPLIB))
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
