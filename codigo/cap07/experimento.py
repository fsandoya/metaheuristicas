"""Experimento 7.1: búsqueda local en TSPLIB (secciones 7.4 y 7.7).

Tiene cuatro partes, todas con las semillas 1 a 10:

1. En las diez instancias de TSPLIB del capítulo 2, el descenso 2-opt
   y el VND (2-opt y Or-opt), los dos con primera mejora y listas de
   kappa = 10 candidatos, desde cuatro inicios: un ciclo al azar (una
   corrida por semilla), el VMC desde la ciudad 1, la inserción más
   lejana desde la ciudad 1 y Christofides.
2. En kroA100, primera mejora frente a mejor mejora con la vecindad
   2-opt completa, desde diez ciclos al azar y desde el VMC con las
   ciudades 1 a 10 como inicio, y el perfil de una corrida de cada
   tipo.
3. En kroA100, desde los diez ciclos al azar, cuatro versiones del
   descenso 2-opt con primera mejora: recalculando la longitud de cada
   vecino, con Δf incremental, con listas de candidatos y con listas y
   bits de no mirar. Los tiempos dependen del equipo; las
   evaluaciones, no.
4. En pr226, el descenso 2-opt desde los diez ciclos al azar con listas
   de 10, 20, 40 y n - 1 candidatos.

Primero guarda los resultados en cap07/resultados/*.csv; después, a
partir de esos archivos, escribe:

- tablas/cap07/experimento.tex: el gap de cada inicio y búsqueda;
- tablas/cap07/aceleraciones.tex: las cuatro versiones del 2-opt;
- tablas/cap07/experimento_cifras.tex: las cifras que cita el texto;
- figuras/cap07/perfil.pdf: el gap frente a las evaluaciones.

Uso, desde la carpeta codigo/ (tarda unos minutos):
python -m cap07.experimento
Con --parte N corre solo la parte N; con --solo-tablas no corre nada.
En todos los casos rehace las salidas desde los CSV.
"""

from __future__ import annotations

import csv
import statistics
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from cap02.experimento_arbol_tsp import NOMBRES
from mh.aleatorio import crear_generador, semillas_corridas
from mh.busqueda_local import Registro, Vecindad, descenso, vnd
from mh.experimentos import (
    cronometrar,
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import (
    christofides,
    ciclo_aleatorio,
    descenso_2opt_rapido,
    insercion,
    inversiones,
    invertir_tramo,
    listas_candidatos,
    longitud_ciclo,
    vecindad_2opt,
    vecindad_2opt_candidatos,
    vecindad_or_opt_candidatos,
    vecino_mas_cercano,
)

TSPLIB = INSTANCIAS / "tsplib"
SEMILLAS = semillas_corridas(10, semilla_base=1)
KAPPA = 10  # candidatos por ciudad (kappa en el texto)
INICIOS = ("aleatorio", "vmc", "lejana", "christofides")
TITULOS = {"aleatorio": "Aleatorio", "vmc": "VMC", "lejana": "Lejana",
           "christofides": "Christofides"}
BUSQUEDAS = ("2opt", "vnd")
FIGURA = "kroA100"  # instancia de las partes 2 y 3
VERSIONES = ("recalculando", "incremental", "candidatos", "bits")
FUENTE = (f"cap07/experimento.py, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}"
          f", kappa = {KAPPA}")
RESULTADOS = CODIGO / "cap07" / "resultados"
CSV_TSPLIB = RESULTADOS / "experimento.csv"
CSV_REGLAS = RESULTADOS / "reglas.csv"
CSV_PERFILES = RESULTADOS / "perfiles.csv"
CSV_VERSIONES = RESULTADOS / "aceleraciones.csv"
CSV_TAMANOS = RESULTADOS / "tamanos.csv"
ESTRUCTURADA = "pr226"  # instancia de la parte 4
TAMANOS = (10, 20, 40)  # además, n - 1: las listas completas
MARCAS_GAP = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)  # eje del perfil


def distancias_de(nombre: str) -> list[list[int]]:
    """Matriz de distancias de una instancia de TSPLIB."""
    return leer_tsplib(TSPLIB / f"{nombre}.tsp").distancias.tolist()


def inicios(c: list[list[int]]) -> list[tuple[str, int, list[int]]]:
    """(inicio, corrida, ciclo) para los cuatro inicios; la corrida es
    la semilla del ciclo al azar y 0 en los demás."""
    n = len(c)
    lista = [("aleatorio", s, ciclo_aleatorio(n, crear_generador(s)))
             for s in SEMILLAS]
    lista += [("vmc", 0, vecino_mas_cercano(c, 0)),
              ("lejana", 0, insercion(c, "lejana", 0)),
              ("christofides", 0, christofides(c))]
    return lista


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
# Parte 1: inicios y búsquedas en TSPLIB
# ---------------------------------------------------------------------

def correr_tsplib() -> None:
    """2-opt y VND desde los cuatro inicios en las diez instancias."""
    filas = []
    for nombre in NOMBRES:
        c = distancias_de(nombre)
        candidatos = listas_candidatos(c, KAPPA)
        dos_opt = vecindad_2opt_candidatos(c, candidatos)
        or_opt = vecindad_or_opt_candidatos(c, candidatos)
        for inicio, corrida, ciclo in inicios(c):
            inicial = longitud_ciclo(ciclo, c)
            for busqueda, vecindades in (("2opt", [dos_opt]),
                                         ("vnd", [dos_opt, or_opt])):
                registro = Registro()
                final, valor = vnd(ciclo, inicial, vecindades, "primera",
                                   registro)
                assert valor == longitud_ciclo(final, c)
                filas.append([nombre, inicio, corrida, busqueda, inicial,
                              valor, registro.evaluaciones,
                              len(registro.pasos)])
        print(nombre, "listo")
    guardar(CSV_TSPLIB, ["instancia", "inicio", "corrida", "busqueda",
                         "inicial", "final", "evaluaciones", "pasos"],
            filas)


def tabla_tsplib(optimos: dict[str, int]) -> dict:
    """Gap del 2-opt y del VND por inicio; el del inicio aleatorio es
    el promedio de las semillas. Devuelve las cifras del texto."""
    gaps: dict[tuple, list[float]] = {}
    evaluaciones: dict[tuple, list[int]] = {}
    iniciales: dict[str, list[float]] = {}
    for f in leer(CSV_TSPLIB):
        opt = optimos[f["instancia"]]
        clave = (f["instancia"], f["inicio"], f["busqueda"])
        gaps.setdefault(clave, []).append(gap(int(f["final"]), opt))
        evaluaciones.setdefault((f["inicio"], f["busqueda"]), []).append(
            int(f["evaluaciones"]))
        if f["busqueda"] == "2opt":
            iniciales.setdefault(f["inicio"], []).append(
                gap(int(f["inicial"]), opt))
    columnas = [(i, b) for i in INICIOS for b in BUSQUEDAS]
    filas, promedio = [], {col: [] for col in columnas}
    for nombre in NOMBRES:
        fila = [nombre, len(distancias_de(nombre))]
        for col in columnas:
            valor = statistics.fmean(gaps[(nombre, *col)])
            promedio[col].append(valor)
            fila.append(valor)
        filas.append(fila)
    medias = {col: statistics.fmean(v) for col, v in promedio.items()}
    filas.append([r"\midrule Promedio", "",
                  *[medias[col] for col in columnas]])
    grupos = " & ".join(rf"\multicolumn{{2}}{{c}}{{{TITULOS[i]}}}"
                        for i in INICIOS)
    reglas = "".join(rf"\cmidrule(l){{{3 + 2 * k}-{4 + 2 * k}}}"
                     for k in range(len(INICIOS)))
    escribir_tabla_latex(
        carpeta_tablas(7) / "experimento.tex",
        ["Instancia", r"\(n\)", *["2-opt", "VND"] * len(INICIOS)], filas,
        alineacion="@{}lr" + "r" * len(columnas) + "@{}", decimales=1,
        fuente=f"{FUENTE}; óptimos de bestSolutions.txt (TSPLIB)",
        encabezado_superior=rf"&& {grupos} \\ {reglas}")
    azar = [(f["instancia"], gap(int(f["final"]),
                                 optimos[f["instancia"]]))
            for f in leer(CSV_TSPLIB)
            if f["inicio"] == "aleatorio" and f["busqueda"] == "vnd"]
    desviaciones = [statistics.stdev(g for n, g in azar if n == nombre)
                    for nombre in NOMBRES]
    mejores = [min(g for n, g in azar if n == nombre)
               for nombre in NOMBRES]
    gana = [min(INICIOS, key=lambda i: statistics.fmean(
        gaps[(nombre, i, "vnd")])) for nombre in NOMBRES]
    return {
        **{f"Bl{TITULOS[i]}{'Dos' if b == '2opt' else 'Vnd'}":
           medias[(i, b)] for i, b in columnas},
        **{f"Bl{TITULOS[i]}Inicial": statistics.fmean(iniciales[i])
           for i in INICIOS},
        **{f"Bl{TITULOS[i]}{'Dos' if b == '2opt' else 'Vnd'}Eval":
           round(statistics.fmean(evaluaciones[(i, b)]))
           for i, b in columnas},
        "BlAzarVndDesv": statistics.fmean(desviaciones),
        "BlAzarVndMejor": statistics.fmean(mejores),
        **{f"Bl{TITULOS[i]}Gana": gana.count(i) for i in INICIOS},
        "BlInstancias": len(NOMBRES),
        "BlSemillas": len(SEMILLAS),
        "BlK": KAPPA,
    }


# ---------------------------------------------------------------------
# Parte 2: primera mejora frente a mejor mejora en kroA100
# ---------------------------------------------------------------------

def correr_reglas() -> None:
    """Las dos reglas con la vecindad 2-opt completa."""
    c = distancias_de(FIGURA)
    n = len(c)
    puntos = ([("aleatorio", s, ciclo_aleatorio(n, crear_generador(s)))
               for s in SEMILLAS]
              + [("vmc", s, vecino_mas_cercano(c, s - 1))
                 for s in SEMILLAS])
    filas, perfiles = [], []
    for inicio, corrida, ciclo in puntos:
        inicial = longitud_ciclo(ciclo, c)
        for regla in ("primera", "mejor"):
            registro = Registro()
            _, valor = descenso(ciclo, inicial, vecindad_2opt(c), regla,
                                registro)
            filas.append([inicio, corrida, regla, inicial, valor,
                          registro.evaluaciones, len(registro.pasos)])
            if corrida == SEMILLAS[0]:  # perfil de la primera corrida
                perfiles.append([inicio, regla, 0, inicial])
                perfiles += [[inicio, regla, p[4], p[3]]
                             for p in registro.pasos]
                perfiles.append([inicio, regla, registro.evaluaciones,
                                 valor])
        print(inicio, corrida, "listo")
    guardar(CSV_REGLAS, ["inicio", "corrida", "regla", "inicial",
                         "final", "evaluaciones", "pasos"], filas)
    guardar(CSV_PERFILES, ["inicio", "regla", "evaluaciones", "valor"],
            perfiles)


def cifras_reglas(optimo: int) -> dict:
    """Gap y evaluaciones promedio de cada inicio y regla."""
    cifras = {}
    filas = leer(CSV_REGLAS)
    for inicio, clave_i in (("aleatorio", "Azar"), ("vmc", "Vmc")):
        for regla in ("primera", "mejor"):
            clave_r = regla.capitalize()
            sel = [f for f in filas
                   if f["inicio"] == inicio and f["regla"] == regla]
            gaps = [gap(int(f["final"]), optimo) for f in sel]
            cifras |= {
                f"Reg{clave_i}{clave_r}Gap": statistics.fmean(gaps),
                f"Reg{clave_i}{clave_r}Desv": statistics.stdev(gaps),
                f"Reg{clave_i}{clave_r}Eval": round(statistics.fmean(
                    int(f["evaluaciones"]) for f in sel)),
                f"Reg{clave_i}{clave_r}Pasos": round(statistics.fmean(
                    int(f["pasos"]) for f in sel)),
            }
        primera, mejor = ([int(f["final"]) for f in filas
                           if f["inicio"] == inicio and f["regla"] == r]
                          for r in ("primera", "mejor"))
        prueba = wilcoxon_pareado(primera, mejor)  # pareadas por corrida
        # el valor p, con tres decimales: con uno, 0.002 saldría 0.0
        cifras[f"Reg{clave_i}ValorP"] = f"{prueba.valor_p:.3f}"
        cifras[f"Reg{clave_i}MejorGana"] = sum(
            1 for p, m in zip(primera, mejor) if m < p)
    # el texto dice que, desde el VMC, la mejor mejora hizo más
    # evaluaciones que la primera (al revés que en Hansen y Mladenović)
    assert cifras["RegVmcMejorEval"] > cifras["RegVmcPrimeraEval"]
    return cifras


def dibujar_perfil(optimo: int) -> None:
    """Gap frente a evaluaciones de la primera corrida de cada tipo."""
    filas = leer(CSV_PERFILES)
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 2, figsize=(ancho, 0.42 * ancho))
    titulos = {"aleatorio": "(a) Desde un ciclo al azar",
               "vmc": "(b) Desde el VMC"}
    trazos = {"primera": ("-", "Primera mejora"),
              "mejor": ("--", "Mejor mejora")}
    for panel, inicio in zip(ejes, titulos):
        for regla, (trazo, rotulo) in trazos.items():
            sel = [f for f in filas
                   if f["inicio"] == inicio and f["regla"] == regla]
            x = [max(1, int(f["evaluaciones"])) for f in sel]
            y = [gap(int(f["valor"]), optimo) for f in sel]
            panel.step(x, y, trazo, where="post", color="black",
                       linewidth=0.9, label=rotulo)
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.yaxis.set_major_locator(FixedLocator(MARCAS_GAP))
        panel.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}"))
        panel.yaxis.set_minor_formatter(NullFormatter())
        panel.set_xlabel("Evaluaciones")
        panel.set_title(titulos[inicio], fontsize=8)
    ejes[0].set_ylabel(r"$\it{Gap}$ (%)")
    ejes[0].legend(frameon=False)
    guardar_figura(figura, carpeta_figuras(7) / "perfil.pdf")


# ---------------------------------------------------------------------
# Parte 3: cuatro versiones del descenso 2-opt en kroA100
# ---------------------------------------------------------------------

def vecindad_2opt_recalculando(c: list[list[int]]) -> Vecindad:
    """La vecindad 2-opt sin evaluación incremental: la longitud de
    cada vecino se calcula desde cero, en O(n)."""
    actual: dict = {"ciclo": None, "valor": 0}

    def delta(ciclo, m) -> int:
        if actual["ciclo"] is not ciclo:  # f(x) se calcula una vez
            actual["ciclo"] = ciclo
            actual["valor"] = longitud_ciclo(ciclo, c)
        vecino = invertir_tramo(ciclo, m[0], m[1])
        return longitud_ciclo(vecino, c) - actual["valor"]

    return Vecindad("2-opt", lambda ciclo: inversiones(len(ciclo)),
                    delta, lambda ciclo, m: invertir_tramo(ciclo, *m))


def versiones(c: list[list[int]]) -> dict[str, Callable]:
    """Cada versión como función (ciclo, registro) -> valor final."""
    candidatos = listas_candidatos(c, KAPPA)

    def generico(vecindad: Vecindad) -> Callable:
        return lambda ciclo, registro: descenso(
            ciclo, longitud_ciclo(ciclo, c), vecindad, "primera",
            registro)[1]

    return {
        "recalculando": generico(vecindad_2opt_recalculando(c)),
        "incremental": generico(vecindad_2opt(c)),
        "candidatos": generico(vecindad_2opt_candidatos(c, candidatos)),
        "bits": lambda ciclo, registro: descenso_2opt_rapido(
            ciclo, c, candidatos, registro)[1],
    }


def correr_versiones() -> None:
    """Tiempo, evaluaciones y longitud final de cada versión."""
    c = distancias_de(FIGURA)
    filas = []
    for s in SEMILLAS:
        ciclo = ciclo_aleatorio(len(c), crear_generador(s))
        for nombre, funcion in versiones(c).items():
            registro = Registro()
            segundos, valor = cronometrar(
                lambda: funcion(ciclo, registro))
            filas.append([nombre, s, valor, registro.evaluaciones,
                          len(registro.pasos), segundos])
        print("versiones, semilla", s, "lista")
    guardar(CSV_VERSIONES, ["version", "semilla", "final",
                            "evaluaciones", "pasos", "segundos"], filas)


def tabla_versiones(optimo: int) -> dict:
    """Promedios de las diez corridas de cada versión."""
    filas_csv = leer(CSV_VERSIONES)
    rotulos = {
        "recalculando": "Vecindad completa, recalculando \\(f\\)",
        "incremental": "Vecindad completa, \\(\\Delta f\\) incremental",
        "candidatos": f"Listas de \\(\\kappa = {KAPPA}\\) candidatos",
        "bits": "Listas y bits de no mirar",
    }
    filas, medias = [], {}
    for version in VERSIONES:
        sel = [f for f in filas_csv if f["version"] == version]
        medias[version] = {
            "gap": statistics.fmean(gap(int(f["final"]), optimo)
                                    for f in sel),
            "eval": round(statistics.fmean(int(f["evaluaciones"])
                                           for f in sel)),
            "ms": 1000 * statistics.fmean(float(f["segundos"])
                                          for f in sel),
        }
        m = medias[version]
        filas.append([rotulos[version], m["gap"], m["eval"],
                      round(m["ms"], 1)])
    escribir_tabla_latex(
        carpeta_tablas(7) / "aceleraciones.tex",
        ["Versión del descenso 2-opt", r"\emph{Gap} (\%)",
         "Evaluaciones", "Tiempo (ms)"], filas,
        alineacion="@{}lrrr@{}", decimales=1,
        fuente=f"{FUENTE}; {FIGURA}, promedio de las semillas")
    base = medias["recalculando"]["ms"]
    # la tabla da los tiempos con un decimal, así que esta
    # razón solo tiene dos cifras seguras: va en centenas
    bits = int(round(base / medias["bits"]["ms"], -2))
    return {
        "AceRecalculaMs": base,
        "AceIncrementalVeces": round(base / medias["incremental"]["ms"]),
        "AceCandidatosVeces": round(base / medias["candidatos"]["ms"]),
        "AceBitsVeces": bits,
        "AceEvalCandidatos": medias["candidatos"]["eval"],
        "AceEvalCompleta": medias["incremental"]["eval"],
        "AceEvalBits": medias["bits"]["eval"],
    }


# ---------------------------------------------------------------------
# Parte 4: tamaño de las listas de candidatos en pr226
# ---------------------------------------------------------------------

def correr_tamanos() -> None:
    """2-opt desde los diez ciclos al azar con listas de varios
    tamaños; con n - 1 candidatos, el criterio de ganancia no pierde
    ningún movimiento que mejora y el resultado es un óptimo local del
    2-opt completo."""
    c = distancias_de(ESTRUCTURADA)
    n = len(c)
    filas = []
    for kappa in (*TAMANOS, n - 1):
        dos_opt = vecindad_2opt_candidatos(c, listas_candidatos(c, kappa))
        for s in SEMILLAS:
            ciclo = ciclo_aleatorio(n, crear_generador(s))
            registro = Registro()
            _, valor = descenso(ciclo, longitud_ciclo(ciclo, c), dos_opt,
                                "primera", registro)
            filas.append([kappa, s, valor, registro.evaluaciones])
        print("tamaño", kappa, "listo")
    guardar(CSV_TAMANOS, ["kappa", "corrida", "final", "evaluaciones"],
            filas)


def en_su_fila(coordenadas, candidatos, i: int) -> bool:
    """Todos los candidatos de i tienen su misma ordenada."""
    return all(coordenadas[j][1] == coordenadas[i][1]
               for j in candidatos[i])


def cifras_tamanos(optimo: int) -> dict:
    """Gap promedio por tamaño de lista y la fila más poblada."""
    instancia = leer_tsplib(TSPLIB / f"{ESTRUCTURADA}.tsp")
    xy = instancia.coordenadas
    c = instancia.distancias.tolist()
    n = len(c)
    filas_y = Counter(p[1] for p in xy)
    y_fila, en_fila = filas_y.most_common(1)[0]
    cifras = {"BlPrN": n, "BlPrFilas": len(filas_y), "BlPrFila": en_fila}
    # el texto dice que las encerradas con 10 candidatos son las de la
    # fila más poblada
    listas = listas_candidatos(c, TAMANOS[0])
    assert {i for i in range(n) if en_su_fila(xy, listas, i)} == {
        i for i in range(n) if xy[i][1] == y_fila}
    nombres = dict(zip((*TAMANOS, n - 1),
                       ("Diez", "Veinte", "Cuarenta", "Completa")))
    filas = leer(CSV_TAMANOS)
    for kappa, nombre in nombres.items():
        sel = [f for f in filas if int(f["kappa"]) == kappa]
        cifras[f"BlPr{nombre}"] = statistics.fmean(
            gap(int(f["final"]), optimo) for f in sel)
        cifras[f"BlPr{nombre}Eval"] = round(statistics.fmean(
            int(f["evaluaciones"]) for f in sel))
        listas = listas_candidatos(c, kappa)
        cifras[f"BlPr{nombre}Encerradas"] = sum(
            1 for i in range(n) if en_su_fila(xy, listas, i))
    return cifras


def main() -> None:
    """Sin opciones, corre todo; con --parte 4, solo esa parte; con
    --solo-tablas, nada. En los tres casos rehace las salidas."""
    if "--parte" in sys.argv:
        {"1": correr_tsplib, "2": correr_reglas, "3": correr_versiones,
         "4": correr_tamanos}[sys.argv[sys.argv.index("--parte") + 1]]()
    elif "--solo-tablas" not in sys.argv:
        correr_tsplib()
        correr_reglas()
        correr_versiones()
        correr_tamanos()
    optimos = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")
    cifras = tabla_tsplib(optimos)
    cifras |= cifras_reglas(optimos[FIGURA])
    cifras |= tabla_versiones(optimos[FIGURA])
    cifras |= cifras_tamanos(optimos[ESTRUCTURADA])
    dibujar_perfil(optimos[FIGURA])
    escribir_cifras_latex(carpeta_tablas(7) / "experimento_cifras.tex",
                          cifras, decimales=1, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
