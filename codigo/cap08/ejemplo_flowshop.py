"""Construcción aleatorizada en el flow shop (secciones 8.1, 8.3 y 8.4).

Con la instancia 5 × 5 de la 2.ª edición
(instancias/libro/fssp5x5_libro.txt) genera:

- tablas/cap08/traza.tex: la construcción de la 2.ª edición con
  α = 0.5 y la semilla SEMILLA_TRAZA, paso a paso;
- tablas/cap08/descenso.tex: el descenso por inserción (primera
  mejora) desde la secuencia de esa construcción, paso a paso;
- tablas/cap08/distribucion.tex: para varios α, cuántas secuencias
  puede dar esa construcción y con qué probabilidad la secuencia, o el
  descenso por inserción aplicado a ella, es óptima (probabilidades
  exactas: se recorren todas las ramas de la construcción).

Con ta011 a ta020 de Taillard calcula el gap promedio de la
construcción de la 2.ª edición con α = 0, de 100 secuencias al azar,
de la construcción por inserción con α = 0 y de NEH, y el tiempo
total medio de los primeros y de los últimos trabajos que inserta la
construcción por inserción. Escribe las cifras que cita el texto en
tablas/cap08/flowshop_cifras.tex.
Uso, desde la carpeta codigo/:  python -m cap08.ejemplo_flowshop
"""

from __future__ import annotations

import statistics
from itertools import permutations

from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
)
from mh.flowshop import (
    construir_al_final,
    construir_insertando,
    makespan,
    neh,
    piezas_al_final,
    reinsertar,
    vecindad_insercion,
)
from mh.grasp import distribucion_construccion, lrc_valor, umbral_lrc
from mh.instancias import (
    instancia_taillard,
    leer_flowshop_simple,
    leer_optimos_taillard,
)
from mh.rutas import INSTANCIAS, carpeta_tablas

SEMILLA_TRAZA = 1
ALFA_TRAZA = 0.5
ALFAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEMILLA_AZAR = 1
SECUENCIAS_AZAR = 100
ALFA_CASI_UNO = 0.999999  # para la sección 8.3
EXTREMOS = 5  # primeros y últimos trabajos insertados (sección 8.4)
NOMBRES = [f"ta{k:03d}" for k in range(11, 21)]
FUENTE = (f"cap08/ejemplo_flowshop.py (traza con la semilla "
          f"{SEMILLA_TRAZA}; {SECUENCIAS_AZAR} secuencias al azar con la "
          f"semilla {SEMILLA_AZAR})")


def texto(secuencia) -> str:
    """Secuencia con los trabajos numerados desde 1: 3-2-4-5-1."""
    return "-".join(str(j + 1) for j in secuencia)


def numero(valor: float) -> str:
    """Valor sin decimales si es entero: 23.5, 26."""
    return f"{valor:g}"


def tabla_traza(p) -> tuple[list[int], list]:
    """Construcción de la 2.ª edición con α = ALFA_TRAZA, paso a paso."""
    traza: list = []
    secuencia = construir_al_final(p, ALFA_TRAZA,
                                   crear_generador(SEMILLA_TRAZA), traza)
    filas, parcial = [], []
    for paso, (g, lista, u, elegido) in enumerate(traza, start=1):
        valores = ", ".join(f"{j + 1}: {g[j]}" for j in sorted(g))
        parcial.append(elegido)
        filas.append([paso, valores,
                      numero(umbral_lrc(g, ALFA_TRAZA)),
                      ", ".join(str(j + 1) for j in lista),
                      f"{u:.4f}", elegido + 1, texto(parcial)])
    escribir_tabla_latex(
        carpeta_tablas(8) / "traza.tex",
        ["Paso", r"\(j\): \(g(j, S)\)", r"\(g_{\alpha}\)", "LRC",
         r"\(u\)", "Elige", "Secuencia"], filas,
        alineacion="@{}clrlrcl@{}", fuente=FUENTE)
    return secuencia, traza


def tabla_descenso(p, secuencia) -> tuple[list[int], Registro]:
    """Descenso por inserción con primera mejora desde la secuencia de
    la traza: cada fila es un movimiento aceptado (posiciones desde 1)."""
    registro = Registro()
    final, _ = descenso(secuencia, makespan(secuencia, p),
                        vecindad_insercion(p), "primera", registro)
    actual = list(secuencia)
    filas = [[0, "", "", "", texto(actual), makespan(actual, p), 0]]
    for paso, (_, (i, k), _, valor, evaluaciones) in enumerate(
            registro.pasos, start=1):
        trabajo = actual[i] + 1
        actual = reinsertar(actual, i, k)
        filas.append([paso, trabajo, i + 1, k + 1, texto(actual), valor,
                      evaluaciones])
    assert actual == final
    escribir_tabla_latex(
        carpeta_tablas(8) / "descenso.tex",
        ["Paso", "Trabajo", "De", "A", "Secuencia", r"\(\Cmax\)",
         "Evaluaciones"], filas,
        alineacion="@{}cccclrr@{}", fuente=FUENTE)
    return final, registro


def tabla_distribucion(p, optimo: int) -> dict:
    """Probabilidades exactas de la construcción de la 2.ª edición y
    del descenso por inserción aplicado a lo que construye."""
    vecindad = vecindad_insercion(p)
    filas, cifras = [], {}
    nombres = ("Cero", "Cuarto", "Medio", "TresCuartos", "Uno")
    for alfa, nombre in zip(ALFAS, nombres):
        dist = distribucion_construccion(
            [], piezas_al_final(p), lambda g: lrc_valor(g, alfa))
        assert abs(sum(dist.values()) - 1) < 1e-9
        p_optima = float(sum(q for s, q in dist.items()
                             if makespan(s, p) == optimo))
        media = sum(q * makespan(s, p) for s, q in dist.items())
        p_local = sum(q for s, q in dist.items() if descenso(
            list(s), makespan(s, p), vecindad)[1] == optimo)
        filas.append([numero(alfa), len(dist), p_optima, media, p_local])
        cifras |= {f"Dist{nombre}Secuencias": len(dist),
                   f"Dist{nombre}Optima": p_optima,
                   f"Dist{nombre}Media": media,
                   f"Dist{nombre}Local": p_local}
    # Con cualquier α < 1 la construcción nunca da una secuencia
    # óptima (sección 8.3): la LRC crece con α, y con ALFA_CASI_UNO
    # solo deja fuera a los candidatos de mayor g, que es entero.
    casi_uno = distribucion_construccion(
        [], piezas_al_final(p), lambda g: lrc_valor(g, ALFA_CASI_UNO))
    assert all(makespan(s, p) > optimo for s in casi_uno)
    escribir_tabla_latex(
        carpeta_tablas(8) / "distribucion.tex",
        [r"\(\alpha\)", "Secuencias", r"\(P(\text{óptima})\)",
         r"\emph{Makespan} esperado", r"\(P(\text{óptima tras el "
         r"descenso})\)"], filas,
        alineacion="@{}rrrrr@{}", decimales=3, fuente=FUENTE)
    return cifras


def tabla_taillard() -> dict:
    """Voraz de la 2.ª edición frente al azar, la inserción y NEH."""
    ruta = INSTANCIAS / "taillard" / "taillard1993.txt"
    optimos = leer_optimos_taillard(ruta.with_name("optimos.txt"))
    rng = crear_generador(SEMILLA_AZAR)
    columnas: dict[str, list[float]] = {"voraz": [], "azar": [],
                                       "insercion": [], "neh": []}
    peor_que_azar = 0
    extremos: dict[str, list[float]] = {"primeros": [], "ultimos": [],
                                        "todos": []}
    for nombre in NOMBRES:
        p = instancia_taillard(nombre, ruta).tiempos
        n = len(p[0])
        azar = []
        for _ in range(SECUENCIAS_AZAR):
            secuencia = list(range(n))
            rng.shuffle(secuencia)
            azar.append(makespan(secuencia, p))
        # Con α = 0, el azar solo decide los empates en g; cada
        # construcción usa su propio generador, con la semilla 0.
        traza: list = []
        insercion = construir_insertando(p, 0, crear_generador(0), traza)
        # tiempo total de los trabajos en el orden en que se insertan
        totales = [sum(fila[e] for fila in p) for *_, e in traza]
        extremos["primeros"].append(statistics.fmean(totales[:EXTREMOS]))
        extremos["ultimos"].append(statistics.fmean(totales[-EXTREMOS:]))
        extremos["todos"].append(statistics.fmean(totales))
        valores = {
            "voraz": makespan(
                construir_al_final(p, 0, crear_generador(0)), p),
            "azar": statistics.fmean(azar),
            "insercion": makespan(insercion, p),
            "neh": makespan(neh(p), p),
        }
        peor_que_azar += valores["voraz"] > valores["azar"]
        for k, v in valores.items():
            columnas[k].append(gap(v, optimos[nombre]))
    medias = {k: statistics.fmean(v) for k, v in columnas.items()}
    # con un decimal
    cifras = {f"Tai{clave.capitalize()}": f"{valor:.1f}"
              for clave, valor in medias.items()}
    return {**cifras, "TaiPeorQueAzar": peor_que_azar,
            "TaiInstancias": len(NOMBRES),
            "TaiSecuencias": SECUENCIAS_AZAR,
            "TaiExtremos": EXTREMOS,
            **{f"TaiTotal{clave.capitalize()}": round(statistics.fmean(v))
               for clave, v in extremos.items()}}


def main() -> None:
    p = leer_flowshop_simple(
        INSTANCIAS / "libro" / "fssp5x5_libro.txt").tiempos
    n = len(p[0])
    todos = {s: makespan(s, p) for s in permutations(range(n))}
    optimo = min(todos.values())
    secuencia, traza = tabla_traza(p)
    final, registro = tabla_descenso(p, secuencia)
    assert makespan(final, p) == optimo  # la sección 8.3 lo afirma
    voraz = construir_al_final(p, 0, crear_generador(0))
    insercion = construir_insertando(p, 0, crear_generador(0))
    cifras = {
        "FsOptimo": optimo,
        "FsOptimas": sum(1 for v in todos.values() if v == optimo),
        "FsPermutaciones": len(todos),
        "FsVoraz": texto(voraz),
        "FsVorazMakespan": makespan(voraz, p),
        "FsInsercion": texto(insercion),
        "FsInsercionMakespan": makespan(insercion, p),
        "FsNeh": texto(neh(p)),
        "FsNehMakespan": makespan(neh(p), p),
        "FsTraza": texto(secuencia),
        "FsTrazaMakespan": makespan(secuencia, p),
        "FsTrazaLocal": texto(final),
        "FsTrazaPasos": len(registro.pasos),
        "FsTrazaEval": registro.evaluaciones,
        "FsAlfaTraza": numero(ALFA_TRAZA),
        "FsSemillaTraza": SEMILLA_TRAZA,
        "FsPrimerU": f"{traza[0][2]:.4f}",
    }
    cifras |= tabla_distribucion(p, optimo)
    cifras |= tabla_taillard()
    # macros \cifraGr...: el prefijo evita choques con otros capítulos
    cifras = {f"Gr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(8) / "flowshop_cifras.tex",
                          cifras, decimales=3, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
