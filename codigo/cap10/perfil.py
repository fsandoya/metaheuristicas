"""Perfiles de búsqueda del recocido en kroA100 (secciones 10.3 y 10.4).

Recocido con el vecino 2-opt al azar desde los mismos ciclos al azar
del capítulo 7 (semillas 1 a 10). Cada temperatura dura L = 4850
propuestas, el tamaño de la vecindad, y hay NIVELES temperaturas. La
receta fija T0 para aceptar la mitad de las subidas de un paseo al
azar y baja hasta el 0.2 % de T0. Configuraciones:

- caliente: la temperatura se queda en T0;
- fria: la temperatura se queda en la final de la receta;
- receta: enfriamiento geométrico de T0 a la temperatura final;
- corta y larga: la receta con L diez veces menor y diez veces mayor;
- franja: todo el presupuesto entre las temperaturas de FRANJA;
- media: la temperatura se queda en una intermedia, dentro de FRANJA.

Primero guarda los resultados en cap10/resultados/*.csv; después, a
partir de esos archivos, escribe:

- figuras/cap10/perfiles.pdf: el perfil de búsqueda y la tasa de
  aceptación de la corrida con la semilla 1 de las tres primeras;
- tablas/cap10/perfil_cifras.tex: las cifras que cita el texto.

Uso, desde la carpeta codigo/ (unos dos minutos con 8 procesos; los
resultados no dependen del número de procesos):
python -m cap10.perfil
Con --solo-tablas no corre nada; con --procesos P usa P procesos.
"""

from __future__ import annotations

import math
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from cap05.experimento import p_en_texto
from cap09.experimento import guardar, leer
from mh.aleatorio import crear_generador, semillas_corridas
from mh.experimentos import (
    escribir_cifras_latex,
    gap,
    wilcoxon_pareado,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.recocido import (
    factor_de_enfriamiento,
    recocido,
    temperatura_inicial,
)
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import (
    ciclo_aleatorio,
    longitud_ciclo,
    movimientos_inversion,
    vecino_2opt_al_azar,
)

TSPLIB = INSTANCIAS / "tsplib"
NOMBRE = "kroA100"
SEMILLAS = semillas_corridas(10, semilla_base=1)
NIVELES = 200
ACEPTACION = 0.5  # de las subidas, al empezar (receta)
FRACCION = 0.002  # temperatura final de la receta, como parte de T0
# Temperaturas leídas del perfil de la receta, no calculadas con ella:
# (T inicial, T final). La media es constante, dentro de la franja.
FIJAS = {"franja": (300.0, 30.0), "media": (60.0, 60.0)}
FRANJA = FIJAS["franja"]
POCAS = 3  # semillas de la comparación con pocas corridas
# clave: (T inicial / T0, T final / T0, L / tamaño de la vecindad)
CONFIGURACIONES = {
    "caliente": (1.0, 1.0, 1.0),
    "fria": (FRACCION, FRACCION, 1.0),
    "receta": (1.0, FRACCION, 1.0),
    "corta": (1.0, FRACCION, 0.1),
    "larga": (1.0, FRACCION, 10.0),
    "franja": (None, None, 1.0),
    "media": (None, None, 1.0),
}
PANELES = {"caliente": "(a) Temperatura alta",
           "fria": "(b) Temperatura baja",
           "receta": "(c) Con enfriamiento"}
CLAVES = {"caliente": "Caliente", "fria": "Fria", "receta": "Receta",
          "corta": "Corta", "larga": "Larga", "franja": "Franja",
          "media": "Media"}
FUENTE = (f"cap10/perfil.py, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}")
RESULTADOS = CODIGO / "cap10" / "resultados"
CSV_CORRIDAS = RESULTADOS / "perfil_corridas.csv"
CSV_NIVELES = RESULTADOS / "perfil_niveles.csv"
MARCAS_GAP = [0.1, 1, 10, 100, 1000]


def distancias() -> list[list[int]]:
    """Matriz de distancias de kroA100."""
    return leer_tsplib(TSPLIB / f"{NOMBRE}.tsp").distancias.tolist()


def correr(tarea: tuple[str, int]) -> tuple[list, list]:
    """Una corrida: (configuración, semilla). Devuelve su fila del CSV
    y su perfil, una fila por temperatura."""
    clave, semilla = tarea
    alta, baja, vueltas = CONFIGURACIONES[clave]
    c = distancias()
    n = len(c)
    vecino = vecino_2opt_al_azar(c)
    rng = crear_generador(semilla)
    x = ciclo_aleatorio(n, rng)
    valor = longitud_ciclo(x, c)
    if clave in FIJAS:
        t0, t_final = FIJAS[clave]
    else:
        receta = temperatura_inicial(x, valor, vecino, rng, ACEPTACION)
        t0, t_final = alta * receta, baja * receta
    beta = (1.0 if t0 == t_final
            else factor_de_enfriamiento(t0, t_final, NIVELES))
    largo = round(vueltas * len(movimientos_inversion(n)))
    perfil: list = []
    _, mejor = recocido(x, valor, vecino, t0, beta, largo, NIVELES, rng,
                        perfil=perfil)
    fila = [clave, semilla, f"{t0:.3f}", f"{t_final:.3f}", largo, mejor]
    return fila, [[clave, semilla, e, f"{t:.3f}", actual, hasta,
                   f"{tasa:.5f}"] for e, t, actual, hasta, tasa in perfil]


def correr_todo(procesos: int | None) -> None:
    """Todas las corridas, en paralelo; cada una tiene su semilla, así
    que el resultado no depende del orden. Solo se guardan los perfiles
    de la primera semilla."""
    tareas = [(clave, s) for clave in CONFIGURACIONES for s in SEMILLAS]
    filas, niveles = [], []
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        for k, (fila, perfil) in enumerate(grupo.map(correr, tareas),
                                           start=1):
            filas.append(fila)
            if fila[1] == SEMILLAS[0]:
                niveles += perfil
            if k % 10 == 0:
                print(f"{k} de {len(tareas)} corridas", flush=True)
    guardar(CSV_CORRIDAS, ["configuracion", "semilla", "t0", "t_final",
                           "largo", "mejor"], filas)
    guardar(CSV_NIVELES, ["configuracion", "semilla", "evaluaciones",
                          "temperatura", "actual", "mejor", "tasa"],
            niveles)


# ---------------------------------------------------------------------
# Cifras y figura
# ---------------------------------------------------------------------

def cifras_de_las_corridas(optimo: int) -> dict:
    """Gap medio, desviación, mejor y peor de cada configuración."""
    filas = leer(CSV_CORRIDAS)
    cifras: dict[str, object] = {}
    for clave, nombre in CLAVES.items():
        sel = [f for f in filas if f["configuracion"] == clave]
        gaps = [gap(int(f["mejor"]), optimo) for f in sel]
        decimales = 0 if min(gaps) > 100 else 2
        cifras |= {
            f"Kro{nombre}Gap": f"{statistics.fmean(gaps):.{decimales}f}",
            f"Kro{nombre}Desv": f"{statistics.stdev(gaps):.{decimales}f}",
            f"Kro{nombre}Mejor": f"{min(gaps):.{decimales}f}",
            f"Kro{nombre}Peor": f"{max(gaps):.{decimales}f}",
            f"Kro{nombre}Propuestas": NIVELES * int(sel[0]["largo"]),
        }
    receta = [f for f in filas if f["configuracion"] == "receta"]
    t0 = statistics.fmean(float(f["t0"]) for f in receta)
    cifras |= {
        "KroTCero": f"{t0:.0f}",
        "KroSubidaMedia": f"{-t0 * math.log(ACEPTACION):.0f}",
        "KroTFinal": f"{FRACCION * t0:.1f}",
        "KroBeta": f"{factor_de_enfriamiento(1, FRACCION, NIVELES):.3f}",
        "KroLargo": int(receta[0]["largo"]),
    }
    return cifras


def comparacion(optimo: int) -> dict:
    """La receta frente a la franja: con las POCAS primeras semillas
    y con todas (Wilcoxon pareado: parten de los mismos ciclos)."""
    filas = leer(CSV_CORRIDAS)
    receta, franja = ([gap(int(f["mejor"]), optimo) for f in filas
                       if f["configuracion"] == clave]
                      for clave in ("receta", "franja"))
    prueba = wilcoxon_pareado(receta, franja)
    return {
        "KroPocas": POCAS,
        "KroRecetaPocas": f"{statistics.fmean(receta[:POCAS]):.2f}",
        "KroFranjaPocas": f"{statistics.fmean(franja[:POCAS]):.2f}",
        "KroFranjaValorP": p_en_texto(prueba.valor_p),
        "KroFranjaGana": sum(1 for a, b in zip(receta, franja) if b < a),
        "KroMediaT": f"{FIJAS['media'][0]:.0f}",
    }


def cifras_del_perfil(optimo: int) -> dict:
    """Lo que el texto lee en el perfil de la receta (semilla 1)."""
    filas = [f for f in leer(CSV_NIVELES)
             if f["configuracion"] == "receta"]
    temperaturas = [float(f["temperatura"]) for f in filas]
    actuales = [gap(int(f["actual"]), optimo) for f in filas]
    mejores = [int(f["mejor"]) for f in filas]
    tasas = [float(f["tasa"]) for f in filas]
    entra = next(k for k, t in enumerate(temperaturas) if t <= FRANJA[0])
    sale = next(k for k, t in enumerate(temperaturas) if t <= FRANJA[1])
    ultima = max(k for k in range(1, NIVELES)
                 if mejores[k] < mejores[k - 1])
    caliente = [f for f in leer(CSV_NIVELES)
                if f["configuracion"] == "caliente"]
    tasa = statistics.fmean(float(f["tasa"]) for f in caliente)
    actual = statistics.fmean(gap(int(f["actual"]), optimo)
                              for f in caliente)
    c = distancias()
    azar = ciclo_aleatorio(len(c), crear_generador(SEMILLAS[0]))
    return {
        "KroInicialGap": f"{gap(longitud_ciclo(azar, c), optimo):.0f}",
        "KroCalienteTasa": f"{100 * tasa:.0f}",
        "KroCalienteActual": f"{actual:.0f}",
        "KroPerfilTCero": f"{temperaturas[0]:.0f}",
        "KroPerfilTasaInicial": f"{100 * tasas[0]:.0f}",
        "KroPerfilGapInicial": f"{actuales[0]:.0f}",
        "KroFranjaAlta": f"{FRANJA[0]:.0f}",
        "KroFranjaBaja": f"{FRANJA[1]:.0f}",
        "KroFranjaEntra": f"{100 * entra / NIVELES:.0f}",
        "KroFranjaSale": f"{100 * (sale + 1) / NIVELES:.0f}",
        "KroFranjaGapEntra": f"{actuales[entra]:.0f}",
        "KroFranjaGapSale": f"{actuales[sale]:.1f}",
        "KroFranjaTasaEntra": f"{100 * tasas[entra]:.0f}",
        "KroFranjaTasaSale": f"{100 * tasas[sale]:.1f}",
        "KroPerfilUltimaT": f"{temperaturas[ultima]:.0f}",
        "KroPerfilUltima": f"{100 * (ultima + 1) / NIVELES:.0f}",
        "KroPerfilGapFinal": f"{gap(mejores[-1], optimo):.2f}",
    }


def dibujar(optimo: int) -> None:
    """Arriba, el gap de la solución actual y el del mejor valor en
    cada temperatura; abajo, la tasa de aceptación."""
    filas = leer(CSV_NIVELES)
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(
        2, 3, figsize=(ancho, 0.58 * ancho), sharex=True, sharey="row",
        gridspec_kw={"height_ratios": [1.7, 1]})
    for columna, (clave, titulo) in enumerate(PANELES.items()):
        sel = [f for f in filas if f["configuracion"] == clave]
        miles = [int(f["evaluaciones"]) / 1000 for f in sel]
        arriba, abajo = ejes[0][columna], ejes[1][columna]
        arriba.plot(miles, [gap(int(f["actual"]), optimo) for f in sel],
                    "-", color="black", linewidth=0.6,
                    label="Actual")
        arriba.plot(miles, [gap(int(f["mejor"]), optimo) for f in sel],
                    "--", color="black", linewidth=0.9,
                    label="Mejor")
        arriba.set_yscale("log")
        arriba.yaxis.set_major_locator(FixedLocator(MARCAS_GAP))
        arriba.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}"))
        arriba.yaxis.set_minor_formatter(NullFormatter())
        arriba.set_title(titulo, fontsize=8)
        abajo.plot(miles, [float(f["tasa"]) for f in sel], "-",
                   color="black", linewidth=0.8)
        abajo.set_ylim(-0.03, 1)
        abajo.set_xlabel("Propuestas (miles)")
    ejes[0][0].set_ylim(0.1, 1000)
    ejes[0][0].set_ylabel(r"$\it{Gap}$ (%)")
    ejes[1][0].set_ylabel("Aceptación")
    ejes[0][1].legend(frameon=False, loc="upper right")
    figura.align_ylabels([ejes[0][0], ejes[1][0]])
    guardar_figura(figura, carpeta_figuras(10) / "perfiles.pdf")


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde los CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos)
    optimo = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")[NOMBRE]
    cifras = {"KroOptimo": optimo, "KroNiveles": NIVELES,
              "KroSemillas": len(SEMILLAS),
              "KroAceptacion": f"{ACEPTACION:g}",
              "KroFraccion": f"{100 * FRACCION:g}"}
    cifras |= cifras_de_las_corridas(optimo)
    cifras |= comparacion(optimo)
    cifras |= cifras_del_perfil(optimo)
    dibujar(optimo)
    # macros \cifraRec...: el prefijo evita choques con otros capítulos
    cifras = {f"Rec{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(10) / "perfil_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
