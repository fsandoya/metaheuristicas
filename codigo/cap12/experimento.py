"""Experimento 12.1: algoritmos genéticos y meméticos en kroA100
(sección 12.6).

Todas las corridas tienen el presupuesto del recocido simulado y de la
búsqueda tabú de los capítulos 10 y 11, y las semillas 1 a 10. Un
individuo es un ciclo, y su aptitud es su longitud con signo menos.
El cruce es el de orden (Algoritmo 12.2) y la mutación invierte un
tramo al azar. Configuraciones:

- generacional y presion: Algoritmo 12.1 con torneos de 2 y de 4;
- estable: Algoritmo 12.3 sin búsqueda local;
- multiarranque: descensos 2-opt rápidos (Algoritmo 7.2) desde ciclos
  al azar, sin población;
- memetico: Algoritmo 12.3 con ese descenso para cada hijo.

En las tres primeras, una evaluación es la longitud de un ciclo
completo (n distancias). En las otras dos se cuentan además los
cambios de longitud que calcula el descenso (4 distancias cada uno),
como en los capítulos 10 y 11.

Primero guarda los resultados en cap12/resultados/*.csv; después, a
partir de esos archivos y de los de los capítulos 10 y 11, escribe:

- tablas/cap12/experimento.tex y tablas/cap12/experimento_cifras.tex;
- figuras/cap12/convergencia.pdf: el mejor ciclo y el promedio de la
  población en la corrida con la semilla 1 de cuatro configuraciones.

Uso, desde la carpeta codigo/ (unos minutos con 8 procesos; los
resultados no dependen del número de procesos):
python -m cap12.experimento
Con --solo-tablas no corre nada; con --procesos P usa P procesos.
"""

from __future__ import annotations

import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

from cap05.experimento import p_en_texto
from cap09.experimento import guardar, leer
from cap10 import perfil as recocido_kro
from cap11 import experimento as tabu_kro
from mh.aleatorio import crear_generador, semillas_corridas
from mh.busqueda_local import Registro
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.genetico import (
    cruce_orden,
    genetico,
    genetico_estable,
    mutacion_por_inversion,
    torneo,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tabu import por_evaluaciones
from mh.trayectorias import por_iteraciones
from mh.tsp import (
    ciclo_aleatorio,
    descenso_2opt_rapido,
    listas_candidatos,
    longitud_ciclo,
)

TSPLIB = INSTANCIAS / "tsplib"
NOMBRE = "kroA100"
SEMILLAS = semillas_corridas(10, semilla_base=1)
K_CANDIDATOS = 10
PC = 0.9  # probabilidad de cruce del Algoritmo 12.1
# clave: (algoritmo, individuos, tamaño del torneo, prob. de mutación)
CONFIGURACIONES = {
    "generacional": ("generacional", 100, 2, 0.2),
    "presion": ("generacional", 100, 4, 0.2),
    "estable": ("estable", 100, 2, 0.2),
    "multiarranque": ("multiarranque", 1, 0, 0.0),
    "memetico": ("memetico", 10, 2, 0.0),
}
TITULOS = {
    "generacional": "Genético generacional, torneo de 2",
    "presion": "Genético generacional, torneo de 4",
    "estable": "Genético de estado estable",
    "multiarranque": "Multiarranque con 2-opt",
    "memetico": "Memético",
}
CLAVES = {"generacional": "Gen", "presion": "Pres", "estable": "Est",
          "multiarranque": "Multi", "memetico": "Mem"}
PANELES = {"izquierda": ("generacional", "presion"),
           "derecha": ("multiarranque", "memetico")}
PUNTOS = 400  # puntos de cada curva de la figura
FUENTE = f"cap12/experimento.py, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}"
RESULTADOS = CODIGO / "cap12" / "resultados"
CSV_CORRIDAS = RESULTADOS / "experimento.csv"
CSV_CURVAS = RESULTADOS / "curvas.csv"
MARCAS_GAP = [0, 0.1, 1, 10, 100, 1000]
UMBRAL = 0.1  # por debajo, el eje del gap es lineal y llega a 0


def distancias() -> list[list[int]]:
    """Matriz de distancias de kroA100."""
    return leer_tsplib(TSPLIB / f"{NOMBRE}.tsp").distancias.tolist()


def presupuesto(n: int, tope: int | None = None) -> int:
    """El de los capítulos 10 y 11, o ``tope`` si se da (lo usan los
    ejercicios con otra instancia)."""
    return tabu_kro.presupuesto(n) if tope is None else tope


def muestra(curva: list[tuple]) -> list[tuple]:
    """A lo sumo PUNTOS + 1 puntos de la curva, con el primero y el
    último."""
    paso = -(-len(curva) // PUNTOS)
    return [*curva[:-1:paso], curva[-1]]


def correr_generacional(semilla: int, mu: int, k: int, pm: float,
                        c, tope: int | None = None) -> tuple[list, list]:
    """Algoritmo 12.1 con un individuo de élite. Devuelve la fila del
    CSV y la curva (evaluaciones, mejor longitud, longitud promedio de
    la población)."""
    n = len(c)
    rng = crear_generador(semilla)
    poblacion = [ciclo_aleatorio(n, rng) for _ in range(mu)]
    generaciones = (presupuesto(n, tope) - mu) // (mu - 1)
    historia: list = []
    _, aptitud = genetico(
        poblacion, lambda x: -longitud_ciclo(x, c), torneo(k),
        cruce_orden, mutacion_por_inversion(pm), generaciones, rng,
        pc=PC, historia=historia)
    curva, mejor = [], None
    for g, (apt, media, _) in enumerate(historia, start=1):
        mejor = -apt if mejor is None else min(mejor, -apt)
        curva.append((mu + g * (mu - 1), mejor, -media))
    evaluaciones = mu + generaciones * (mu - 1)
    fila = [-aptitud, evaluaciones, generaciones * (mu - 1),
            historia[-1][2], f"{-historia[-1][1]:.1f}"]
    return fila, curva


def correr_estable(semilla: int, mu: int, k: int, pm: float,
                   c, tope: int | None = None) -> tuple[list, list]:
    """Algoritmo 12.3 sin búsqueda local: cada hijo cuesta una
    evaluación."""
    n = len(c)
    rng = crear_generador(semilla)
    poblacion = [ciclo_aleatorio(n, rng) for _ in range(mu)]
    hijos = presupuesto(n, tope) - mu
    historia: list = []
    _, aptitud = genetico_estable(
        poblacion, lambda x: -longitud_ciclo(x, c), torneo(k),
        cruce_orden, mutacion_por_inversion(pm), por_iteraciones(hijos),
        rng, historia=historia)
    curva = [(mu + hijo, -apt, -media) for hijo, apt, media in historia]
    fila = [-aptitud, mu + hijos, hijos, mu, f"{curva[-1][2]:.1f}"]
    return fila, curva


def correr_memetico(semilla: int, mu: int, k: int, pm: float,
                    c, tope: int | None = None) -> tuple[list, list]:
    """Algoritmo 12.3 con el descenso 2-opt rápido. La población
    inicial son mu óptimos locales. El registro cuenta los cambios de
    longitud que calcula el descenso y una evaluación más por hijo."""
    n = len(c)
    candidatos = listas_candidatos(c, K_CANDIDATOS)
    rng = crear_generador(semilla)
    registro = Registro()
    al_nacer: list[int] = []  # evaluaciones cuando nace cada hijo

    def mejorar(x: list[int]) -> list[int]:
        return descenso_2opt_rapido(x, c, candidatos, registro)[0]

    def aptitud(x: list[int]) -> int:
        registro.evaluaciones += 1
        al_nacer.append(registro.evaluaciones)
        return -longitud_ciclo(x, c)

    poblacion = [mejorar(ciclo_aleatorio(n, rng)) for _ in range(mu)]
    largos = [longitud_ciclo(x, c) for x in poblacion]
    historia: list = []
    _, apt = genetico_estable(
        poblacion, aptitud, torneo(k), cruce_orden,
        mutacion_por_inversion(pm),
        por_evaluaciones(registro, presupuesto(n, tope)), rng,
        ajustar=mejorar, historia=historia)
    curva = [(al_nacer[mu - 1], min(largos), statistics.fmean(largos))]
    curva += [(al_nacer[mu - 1 + hijo], -a, -media)
              for hijo, a, media in historia]
    fila = [-apt, registro.evaluaciones, len(al_nacer) - mu, mu,
            f"{curva[-1][2]:.1f}"]
    return fila, curva


def correr_multiarranque(semilla: int, c,
                         tope: int | None = None) -> tuple[list, list]:
    """Descensos 2-opt rápidos desde ciclos al azar hasta agotar el
    presupuesto."""
    n = len(c)
    candidatos = listas_candidatos(c, K_CANDIDATOS)
    rng = crear_generador(semilla)
    registro = Registro()
    curva, mejor, locales = [], None, []
    while registro.evaluaciones < presupuesto(n, tope):
        _, valor = descenso_2opt_rapido(
            ciclo_aleatorio(n, rng), c, candidatos, registro)
        locales.append(valor)
        if mejor is None or valor < mejor:
            mejor = valor
        curva.append((registro.evaluaciones, mejor,
                      statistics.fmean(locales)))
    fila = [mejor, registro.evaluaciones, len(locales), 1,
            f"{statistics.fmean(locales):.1f}"]
    return fila, curva


def al_optimo(curva: list[tuple], optimo: int) -> int | str:
    """Evaluaciones con las que la corrida llega al óptimo, o ''."""
    return next((ev for ev, mejor, _ in curva if mejor == optimo), "")


def correr(tarea: tuple[str, int, int]) -> tuple[list, list]:
    """Una corrida: (configuración, semilla, óptimo). Devuelve su fila
    del CSV y su curva."""
    clave, semilla, optimo = tarea
    algoritmo, mu, k, pm = CONFIGURACIONES[clave]
    c = distancias()
    if algoritmo == "generacional":
        fila, curva = correr_generacional(semilla, mu, k, pm, c)
    elif algoritmo == "estable":
        fila, curva = correr_estable(semilla, mu, k, pm, c)
    elif algoritmo == "memetico":
        fila, curva = correr_memetico(semilla, mu, k, pm, c)
    else:
        fila, curva = correr_multiarranque(semilla, c)
    fila = [clave, semilla, *fila, al_optimo(curva, optimo)]
    return fila, [[clave, semilla, *p] for p in muestra(curva)]


def correr_todo(procesos: int | None, optimo: int) -> None:
    """Todas las corridas, en paralelo; cada una tiene su semilla, así
    que el resultado no depende del orden. Solo se guardan las curvas
    de la primera semilla."""
    tareas = [(clave, s, optimo)
              for clave in CONFIGURACIONES for s in SEMILLAS]
    filas, curvas = [], []
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        for fila, curva in grupo.map(correr, tareas):
            filas.append(fila)
            if fila[1] == SEMILLAS[0]:
                curvas += curva
    guardar(CSV_CORRIDAS, ["configuracion", "semilla", "mejor",
                           "evaluaciones", "hijos", "distintos",
                           "media_final", "al_optimo"], filas)
    guardar(CSV_CURVAS, ["configuracion", "semilla", "evaluaciones",
                         "mejor", "media"], curvas)


# ---------------------------------------------------------------------
# Tabla, cifras y figura
# ---------------------------------------------------------------------

def gaps_de(clave: str, optimo: int) -> list[float]:
    """Gap de las corridas de una configuración, por semilla."""
    return [gap(int(f["mejor"]), optimo) for f in leer(CSV_CORRIDAS)
            if f["configuracion"] == clave]


def gaps_de_otros(optimo: int) -> dict[str, list[float]]:
    """Gap de las corridas del recocido (receta de la sección 10.4) y
    de la búsqueda tabú con las dos memorias (sección 11.5)."""
    return {
        "Recocido simulado": [
            gap(int(f["mejor"]), optimo)
            for f in leer(recocido_kro.CSV_CORRIDAS)
            if f["configuracion"] == "receta"],
        "Búsqueda tabú": tabu_kro.gaps_de("frecuencia", optimo),
    }


def fila_de(titulo: str, gaps: list[float]) -> list:
    """Una fila de la tabla."""
    return [titulo, statistics.fmean(gaps), statistics.stdev(gaps),
            min(gaps), max(gaps), sum(1 for g in gaps if g == 0)]


def escribir_tabla(optimo: int) -> None:
    """Una fila por configuración y dos de los capítulos 10 y 11."""
    filas = [fila_de(titulo, gaps_de(clave, optimo))
             for clave, titulo in TITULOS.items()]
    filas += [fila_de(f"{titulo} (capítulo {capitulo})", gaps)
              for capitulo, (titulo, gaps)
              in zip((10, 11), gaps_de_otros(optimo).items())]
    escribir_tabla_latex(
        carpeta_tablas(12) / "experimento.tex",
        ["Método", "Promedio", "Desv.", "Mejor", "Peor", "Óptimos"],
        filas, alineacion="@{}lrrrrc@{}", fuente=FUENTE,
        encabezado_superior=(
            r" & \multicolumn{4}{c}{\emph{Gap} (\%)} & \\"
            r" \cmidrule(lr){2-5}"))


def cifras_de_las_corridas(optimo: int) -> dict:
    """Lo que el texto cita de cada configuración."""
    corridas = leer(CSV_CORRIDAS)
    cifras: dict[str, object] = {}
    for clave, nombre in CLAVES.items():
        sel = [f for f in corridas if f["configuracion"] == clave]
        gaps = gaps_de(clave, optimo)
        medias = [gap(float(f["media_final"]), optimo) for f in sel]
        cifras |= {
            f"Kro{nombre}Gap": f"{statistics.fmean(gaps):.2f}",
            f"Kro{nombre}Desv": f"{statistics.stdev(gaps):.2f}",
            f"Kro{nombre}Mejor": f"{min(gaps):.2f}",
            f"Kro{nombre}Peor": f"{max(gaps):.2f}",
            f"Kro{nombre}Optimos": sum(1 for g in gaps if g == 0),
            f"Kro{nombre}Hijos": round(statistics.fmean(
                int(f["hijos"]) for f in sel)),
            f"Kro{nombre}Distintos": round(statistics.fmean(
                int(f["distintos"]) for f in sel)),
            f"Kro{nombre}GapMedia": f"{statistics.fmean(medias):.1f}",
        }
        llegadas = [int(f["al_optimo"]) for f in sel if f["al_optimo"]]
        if llegadas:
            cifras |= {
                f"Kro{nombre}LlegadaMedia": round(
                    statistics.fmean(llegadas) / 1000),
                f"Kro{nombre}LlegadaMax": round(max(llegadas) / 1000),
            }
    multi = [f for f in corridas if f["configuracion"] == "multiarranque"]
    cifras["KroMultiPorDescenso"] = round(
        sum(int(f["evaluaciones"]) for f in multi)
        / sum(int(f["hijos"]) for f in multi))
    return cifras


def comparaciones(optimo: int) -> dict:
    """Pruebas de Wilcoxon del memético contra los otros métodos."""
    memetico = gaps_de("memetico", optimo)
    otros = {"Multi": gaps_de("multiarranque", optimo),
             "Est": gaps_de("estable", optimo)}
    de_antes = gaps_de_otros(optimo)
    otros |= {"Recocido": de_antes["Recocido simulado"],
              "Tabu": de_antes["Búsqueda tabú"]}
    cifras: dict[str, object] = {}
    for nombre, gaps in otros.items():
        prueba = wilcoxon_pareado(memetico, gaps)
        cifras[f"KroMemValorP{nombre}"] = p_en_texto(prueba.valor_p)
    prueba = wilcoxon_pareado(otros["Multi"], otros["Tabu"])
    cifras |= {
        "KroMultiValorPTabu": p_en_texto(prueba.valor_p),
        "KroRecocidoGap": f"{statistics.fmean(otros['Recocido']):.2f}",
        "KroTabuGap": f"{statistics.fmean(otros['Tabu']):.2f}",
    }
    return cifras


def dibujar(optimo: int) -> None:
    """Gap del mejor ciclo (línea continua) y del promedio de la
    población (línea de puntos) en la corrida con la semilla 1. En el
    multiarranque, el promedio es el de los óptimos locales."""
    curvas = leer(CSV_CURVAS)
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 2, figsize=(ancho, 0.42 * ancho),
                                sharey=True)
    grises = ("0.55", "black")
    rotulos = ("(a) Genético generacional", "(b) Con búsqueda local")
    lugares = ("lower right", "upper right")
    for eje, claves, rotulo, lugar in zip(ejes, PANELES.values(),
                                          rotulos, lugares):
        for clave, color in zip(claves, grises):
            sel = [f for f in curvas if f["configuracion"] == clave]
            miles = [int(f["evaluaciones"]) / 1000 for f in sel]
            nombre = TITULOS[clave].split(", ")[-1].capitalize()
            eje.plot(miles, [gap(int(f["mejor"]), optimo) for f in sel],
                     "-", color=color, linewidth=1.0, label=nombre)
            eje.plot(miles, [gap(float(f["media"]), optimo) for f in sel],
                     ":", color=color, linewidth=1.0)
        eje.set_yscale("symlog", linthresh=UMBRAL)
        eje.yaxis.set_major_locator(FixedLocator(MARCAS_GAP))
        eje.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}"))
        eje.set_title(rotulo, fontsize=8)
        eje.set_xlabel("Evaluaciones (miles)")
        eje.legend(frameon=False, loc=lugar)
    ejes[0].set_ylim(-0.01, 1000)
    ejes[0].set_ylabel(r"$\it{Gap}$ (%)")
    guardar_figura(figura, carpeta_figuras(12) / "convergencia.pdf")


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde los CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    optimo = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")[NOMBRE]
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos, optimo)
    n = len(distancias())
    cifras: dict[str, object] = {
        "KroOptimo": optimo,
        "KroCiudades": n,
        "KroSemillas": len(SEMILLAS),
        "KroCandidatos": K_CANDIDATOS,
        "KroPresupuesto": presupuesto(n),
        "KroPc": f"{PC:g}",
    }
    for clave, nombre in CLAVES.items():
        _, mu, k, pm = CONFIGURACIONES[clave]
        cifras |= {f"Kro{nombre}Mu": mu, f"Kro{nombre}Torneo": k,
                   f"Kro{nombre}Pm": f"{pm:g}"}
    cifras["KroGenGeneraciones"] = (
        (presupuesto(n) - CONFIGURACIONES["generacional"][1])
        // (CONFIGURACIONES["generacional"][1] - 1))
    cifras |= cifras_de_las_corridas(optimo)
    cifras |= comparaciones(optimo)
    escribir_tabla(optimo)
    dibujar(optimo)
    # macros \cifraGen...: el prefijo evita choques entre capítulos
    cifras = {f"Gen{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(12) / "experimento_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
