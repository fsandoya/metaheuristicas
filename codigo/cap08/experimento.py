"""Experimento 8.1: GRASP en el flow shop de Taillard (sección 8.7).

Instancias ta011 a ta020 (20 trabajos, 10 máquinas), con su makespan
óptimo de instancias/taillard/optimos.txt. Todas las corridas usan la
construcción por inserción (sección 8.4), el descenso por inserción
con primera mejora (capítulo 7), 100 iteraciones y las semillas 1 a
10. Tiene dos partes:

1. GRASP con α = 0, 0.2, 0.5 y 1, y GRASP reactivo con esos cuatro
   valores y período 10 (sección 8.6), en las diez instancias; como
   referencia, NEH y NEH seguido del descenso. El reactivo se corre
   también con exponente 10 ("R10"), que el libro no muestra: lo
   usa la solución del Ejercicio 8.8.
2. En ta011, GRASP con α = 0, 0.1, ..., 1: makespan medio de la
   construcción y del óptimo local, y mejor makespan de cada corrida.

Primero guarda los resultados en cap08/resultados/*.csv; después, a
partir de esos archivos, escribe:

- tablas/cap08/experimento.tex: gaps, óptimos y evaluaciones;
- tablas/cap08/experimento_cifras.tex: las cifras que cita el texto;
- figuras/cap08/alfa.pdf: el makespan en función de α en ta011.

Uso, desde la carpeta codigo/ (con varios procesos en paralelo tarda
unos minutos; los resultados no dependen del número de procesos):
python -m cap08.experimento
Con --parte N corre solo la parte N; con --solo-tablas no corre nada;
con --procesos P usa P procesos. En todos los casos rehace las salidas
desde los CSV.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt

from cap05.experimento import p_en_texto
from mh.aleatorio import crear_generador, semillas_corridas
from mh.busqueda_local import Registro, descenso
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.flowshop import (
    construir_insertando,
    makespan,
    neh,
    vecindad_insercion,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.grasp import grasp, grasp_reactivo
from mh.instancias import instancia_taillard, leer_optimos_taillard
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas

TAILLARD = INSTANCIAS / "taillard"
NOMBRES = [f"ta{k:03d}" for k in range(11, 21)]
SEMILLAS = semillas_corridas(10, semilla_base=1)
ITERACIONES = 100
ALFAS = (0.0, 0.2, 0.5, 1.0)  # parte 1 y conjunto del GRASP reactivo
PERIODO = 10  # iteraciones entre dos actualizaciones de p
REACTIVOS = {"R": 1.0, "R10": 10.0}  # configuración: exponente
CONFIGURACIONES = [f"{a:g}" for a in ALFAS] + list(REACTIVOS)
# filas de la tabla de la sección 8.7 (R10 solo va al CSV)
EN_TABLA = ["neh", "neh+ls", *(f"{a:g}" for a in ALFAS), "R"]
FIGURA = "ta011"  # instancia de la parte 2
ALFAS_FIGURA = [k / 10 for k in range(11)]
FUENTE = (f"cap08/experimento.py, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}"
          f", {ITERACIONES} iteraciones")
RESULTADOS = CODIGO / "cap08" / "resultados"
CSV_GRASP = RESULTADOS / "experimento.csv"
CSV_ALFAS = RESULTADOS / "alfas.csv"
COLUMNAS = ["instancia", "configuracion", "semilla", "mejor",
            "construccion_media", "construccion_desv", "mejorada_media",
            "evaluaciones", "iteracion_mejor", "distintas",
            "probabilidades"]


def tiempos_de(nombre: str) -> list[list[int]]:
    """Matriz de tiempos de una instancia de Taillard."""
    ruta = TAILLARD / "taillard1993.txt"
    return instancia_taillard(nombre, ruta).tiempos


def guardar(ruta: Path, encabezado: Sequence[str], filas) -> None:
    """Escribe un CSV con encabezado."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as archivo:
        escritor = csv.writer(archivo)
        escritor.writerow(encabezado)
        escritor.writerows(filas)


def leer(ruta: Path) -> list[dict[str, str]]:
    """Filas de un CSV como diccionarios."""
    with ruta.open(encoding="utf-8") as archivo:
        return list(csv.DictReader(archivo))


# ---------------------------------------------------------------------
# Una corrida
# ---------------------------------------------------------------------

def correr(tarea: tuple[str, str, int]) -> list:
    """Una corrida de GRASP: (instancia, configuración, semilla). La
    configuración es un valor de α, "R" o "R10" (reactivo). Devuelve la
    fila del CSV."""
    nombre, configuracion, semilla = tarea
    p = tiempos_de(nombre)
    vecindad = vecindad_insercion(p)
    registro = Registro()
    optimos_locales: set[tuple[int, ...]] = set()

    def construir(alfa, rng):
        return construir_insertando(p, alfa, rng)

    def evaluar(s):
        return makespan(s, p)

    def mejorar(s, valor):
        s, valor = descenso(s, valor, vecindad, "primera", registro)
        optimos_locales.add(tuple(s))
        return s, valor

    rng, historia = crear_generador(semilla), []
    probabilidades = ""
    if configuracion in REACTIVOS:
        mejor, valor, p_final = grasp_reactivo(
            construir, evaluar, mejorar, ALFAS, ITERACIONES, PERIODO,
            rng, exponente=REACTIVOS[configuracion], historia=historia)
        probabilidades = ";".join(f"{x:.4f}" for x in p_final)
        historia = [(c, m) for _, c, m in historia]
    else:
        mejor, valor = grasp(construir, evaluar, mejorar,
                             float(configuracion), ITERACIONES, rng,
                             historia)
    assert valor == makespan(mejor, p)
    construidas = [c for c, _ in historia]
    mejoradas = [m for _, m in historia]
    return [nombre, configuracion, semilla, valor,
            statistics.fmean(construidas), statistics.stdev(construidas),
            statistics.fmean(mejoradas), registro.evaluaciones,
            mejoradas.index(valor) + 1, len(optimos_locales),
            probabilidades]


def referencias(nombre: str) -> list[list]:
    """NEH y NEH seguido del descenso por inserción (filas del CSV)."""
    p = tiempos_de(nombre)
    s = neh(p)
    registro = Registro()
    _, valor = descenso(s, makespan(s, p), vecindad_insercion(p),
                        "primera", registro)
    return [[nombre, "neh", 0, makespan(s, p), "", "", "", 0, "", "", ""],
            [nombre, "neh+ls", 0, valor, "", "", "",
             registro.evaluaciones, "", "", ""]]


def en_paralelo(tareas: list, procesos: int | None) -> list[list]:
    """Corre las tareas en varios procesos; cada una tiene su propia
    semilla, así que el resultado no depende del orden."""
    filas = []
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        for k, fila in enumerate(grupo.map(correr, tareas), start=1):
            filas.append(fila)
            if k % 10 == 0:
                print(f"{k} de {len(tareas)} corridas", flush=True)
    return filas


def correr_grasp(procesos: int | None) -> None:
    """Parte 1: seis configuraciones en las diez instancias."""
    tareas = [(nombre, configuracion, s) for nombre in NOMBRES
              for configuracion in CONFIGURACIONES for s in SEMILLAS]
    filas = [f for nombre in NOMBRES for f in referencias(nombre)]
    filas += en_paralelo(tareas, procesos)
    guardar(CSV_GRASP, COLUMNAS, filas)


def correr_alfas(procesos: int | None) -> None:
    """Parte 2: once valores de α en ta011."""
    tareas = [(FIGURA, f"{a:g}", s) for a in ALFAS_FIGURA
              for s in SEMILLAS]
    guardar(CSV_ALFAS, COLUMNAS, en_paralelo(tareas, procesos))


# ---------------------------------------------------------------------
# Tablas, cifras y figura
# ---------------------------------------------------------------------

TITULOS = {"neh": "NEH", "neh+ls": "NEH y descenso",
           **{f"{a:g}": rf"GRASP, \(\alpha = {a:g}\)" for a in ALFAS},
           "R": "GRASP reactivo"}
CLAVES = {"neh": "Neh", "neh+ls": "NehLs", "0": "Cero", "0.2": "DosDec",
          "0.5": "Medio", "1": "Uno", "R": "Reac"}


def un_decimal(valores) -> str:
    """Promedio con un decimal, para el texto."""
    return f"{statistics.fmean(valores):.1f}"


def construccion_media(filas: list[dict[str, str]], nombre: str,
                       configuracion: str) -> float:
    """Makespan medio de las construcciones de una configuración en una
    instancia (promedio de las semillas)."""
    return statistics.fmean(
        float(f["construccion_media"]) for f in filas
        if f["instancia"] == nombre
        and f["configuracion"] == configuracion)


def tabla_grasp(optimos: dict[str, int]) -> dict:
    """Una fila por configuración: gaps del mejor de cada corrida
    (promedio, desviación y mínimo), corridas con el óptimo y
    evaluaciones por iteración. Devuelve las cifras del texto."""
    filas_csv = leer(CSV_GRASP)
    filas, cifras = [], {}
    for configuracion in EN_TABLA:
        sel = [f for f in filas_csv
               if f["configuracion"] == configuracion]
        gaps = [gap(int(f["mejor"]), optimos[f["instancia"]])
                for f in sel]
        assert min(gaps) >= 0  # nada por debajo del óptimo
        aciertos = sum(1 for g in gaps if g == 0)
        if configuracion.startswith("neh"):
            evaluaciones = statistics.fmean(int(f["evaluaciones"])
                                            for f in sel)
            fila = [TITULOS[configuracion], statistics.fmean(gaps), "--",
                    "--", f"{aciertos} de {len(sel)}",
                    round(evaluaciones) if evaluaciones else "--"]
        else:
            por_instancia = [
                statistics.stdev(g for f, g in zip(sel, gaps)
                                 if f["instancia"] == nombre)
                for nombre in NOMBRES]
            evaluaciones = statistics.fmean(
                int(f["evaluaciones"]) / ITERACIONES for f in sel)
            fila = [TITULOS[configuracion], statistics.fmean(gaps),
                    statistics.fmean(por_instancia), min(gaps),
                    f"{aciertos} de {len(sel)}", round(evaluaciones)]
            clave = CLAVES[configuracion]
            cifras |= {
                f"Exp{clave}Desv": statistics.fmean(por_instancia),
                f"Exp{clave}Construccion": statistics.fmean(
                    gap(float(f["construccion_media"]),
                        optimos[f["instancia"]]) for f in sel),
                f"Exp{clave}Local": statistics.fmean(
                    gap(float(f["mejorada_media"]),
                        optimos[f["instancia"]]) for f in sel),
                f"Exp{clave}Distintas": un_decimal(
                    int(f["distintas"]) for f in sel),
                f"Exp{clave}Iteracion": un_decimal(
                    int(f["iteracion_mejor"]) for f in sel),
            }
        filas.append(fila)
        clave = CLAVES[configuracion]
        cifras |= {f"Exp{clave}Gap": statistics.fmean(gaps),
                   f"Exp{clave}Aciertos": aciertos,
                   f"Exp{clave}Eval": round(evaluaciones)}
    cifras["ExpVorazMejor"] = sum(
        1 for nombre in NOMBRES
        if construccion_media(filas_csv, nombre, "0")
        < construccion_media(filas_csv, nombre, "1"))
    escribir_tabla_latex(
        carpeta_tablas(8) / "experimento.tex",
        ["Método", r"\emph{Gap} prom.", "Desv. est.", r"\emph{Gap} mín.",
         "Con el óptimo", "Eval./iter."], filas,
        alineacion="@{}lrrrrr@{}", decimales=2,
        fuente=f"{FUENTE}; óptimos de instancias/taillard/optimos.txt")
    return cifras


def cifras_reactivo() -> dict:
    """Probabilidades finales promedio del GRASP reactivo."""
    cifras = {}
    nombres = ("Cero", "DosDec", "Medio", "Uno")
    sel = [f for f in leer(CSV_GRASP) if f["configuracion"] == "R"]
    listas = [[float(x) for x in f["probabilidades"].split(";")]
              for f in sel]
    for k, nombre in enumerate(nombres):
        media = statistics.fmean(p[k] for p in listas)
        cifras[f"ProbReac{nombre}"] = f"{media:.3f}"
    return cifras


def cifras_pruebas() -> dict:
    """Pruebas de Wilcoxon, pareando las corridas por instancia y
    semilla: α = 0 frente al mejor de los otros α fijos; el peor de
    ellos frente al mejor, y el GRASP reactivo frente al mejor."""
    filas_csv = leer(CSV_GRASP)

    def valores(configuracion: str) -> list[int]:
        sel = sorted((f for f in filas_csv
                      if f["configuracion"] == configuracion),
                     key=lambda f: (f["instancia"], int(f["semilla"])))
        return [int(f["mejor"]) for f in sel]

    def victorias(a: str, b: str) -> tuple[int, int]:
        """Corridas en que b es mejor que a, y en que empatan."""
        pares = list(zip(valores(a), valores(b)))
        return (sum(1 for x, y in pares if y < x),
                sum(1 for x, y in pares if y == x))

    fijos = [f"{a:g}" for a in ALFAS if a > 0]
    mejor = min(fijos, key=lambda c: statistics.fmean(valores(c)))
    peor = max(fijos, key=lambda c: statistics.fmean(valores(c)))
    prueba = wilcoxon_pareado(valores("0"), valores(mejor))
    entre_fijos = wilcoxon_pareado(valores(peor), valores(mejor))
    reactivo = wilcoxon_pareado(valores("R"), valores(mejor))
    gana_cero, empata_cero = victorias("0", mejor)
    gana_peor, empata_peor = victorias(peor, mejor)
    # el texto dice que gana en todas las corridas menos una, y que
    # en esa empata
    assert empata_cero == 1
    assert gana_cero == len(valores(mejor)) - 1
    return {"PruebaMejorAlfa": mejor,
            "PruebaPeorAlfa": peor,
            "PruebaCorridas": len(valores(mejor)),
            "PruebaGanaCero": gana_cero,
            "PruebaEmpataCero": empata_cero,
            "PruebaGanaPeor": gana_peor,
            "PruebaEmpataPeor": empata_peor,
            "PruebaValorP": p_en_texto(prueba.valor_p),
            "PruebaFijosValorP": p_en_texto(entre_fijos.valor_p),
            "PruebaReacValorP": p_en_texto(reactivo.valor_p)}


def dibujar_alfas(optimo: int) -> dict:
    """Makespan medio de la construcción y del óptimo local, y el
    mejor de cada corrida, en función de α (promedio de las
    semillas)."""
    filas = leer(CSV_ALFAS)
    medias: dict[str, list[float]] = {"construccion_media": [],
                                      "mejorada_media": [], "mejor": []}
    for alfa in ALFAS_FIGURA:
        sel = [f for f in filas if float(f["configuracion"]) == alfa]
        for columna, lista in medias.items():
            lista.append(statistics.fmean(float(f[columna]) for f in sel))
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(figsize=(ancho, 0.5 * ancho))
    estilos = {"construccion_media": ("o-", "Construcción (media)"),
               "mejorada_media": ("s--", "Óptimo local (media)"),
               "mejor": ("^-", "Mejor de la corrida (media)")}
    for columna, (trazo, rotulo) in estilos.items():
        ejes.plot(ALFAS_FIGURA, medias[columna], trazo, color="black",
                  linewidth=0.9, markersize=3.5, label=rotulo,
                  markerfacecolor="white")
    ejes.axhline(optimo, color="gray", linestyle=":", linewidth=0.9,
                 label="Óptimo")
    ejes.set_xlabel(r"$\alpha$")
    ejes.set_ylabel(r"$\mathit{Makespan}$")
    ejes.set_xticks(ALFAS_FIGURA)
    ejes.legend(frameon=False, loc="lower center", ncol=2,
                bbox_to_anchor=(0.5, 1.0))
    guardar_figura(figura, carpeta_figuras(8) / "alfa.pdf")
    k_min = min(range(len(ALFAS_FIGURA)),
                key=lambda k: medias["mejor"][k])
    return {"FigAlfaMejor": f"{ALFAS_FIGURA[k_min]:g}",
            **{clave: f"{valor:.1f}" for clave, valor in [
                ("FigMejorMin", medias["mejor"][k_min]),
                ("FigConstruccionCero", medias["construccion_media"][0]),
                ("FigConstruccionUno", medias["construccion_media"][-1]),
                ("FigLocalCero", medias["mejorada_media"][0]),
                ("FigLocalUno", medias["mejorada_media"][-1])]}}


def main() -> None:
    """Sin opciones, corre todo; con --parte 2, solo esa parte; con
    --solo-tablas, nada. En los tres casos rehace las salidas."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--parte" in sys.argv:
        parte = sys.argv[sys.argv.index("--parte") + 1]
        {"1": correr_grasp, "2": correr_alfas}[parte](procesos)
    elif "--solo-tablas" not in sys.argv:
        correr_grasp(procesos)
        correr_alfas(procesos)
    optimos = leer_optimos_taillard(TAILLARD / "optimos.txt")
    cifras = tabla_grasp(optimos)
    cifras |= cifras_reactivo()
    cifras |= cifras_pruebas()
    cifras |= dibujar_alfas(optimos[FIGURA])
    cifras |= {"ExpIteraciones": ITERACIONES,
               "ExpSemillas": len(SEMILLAS), "ExpPeriodo": PERIODO,
               "ExpOptimoFigura": optimos[FIGURA]}
    # macros \cifraGr...: el prefijo evita choques con otros capítulos
    cifras = {f"Gr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(8) / "experimento_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
