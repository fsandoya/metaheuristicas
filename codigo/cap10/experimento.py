"""Experimento 10.1: el recocido en el torneo itinerante con cuatro
conjuntos de movimientos (sección 10.5).

Instancias NL6 y NL8 (instancias/robinx), con su óptimo publicado, y
las semillas 1 a 10. Cada corrida parte del calendario del método del
círculo, con los equipos repartidos al azar; un paseo al azar de 1000
pasos fija T0 para aceptar la mitad de las subidas, y la temperatura
baja con factor constante hasta el 0.2 % de T0 en NIVELES niveles.
Cada violación de las reglas cuesta el doble de la distancia media
entre sedes. Se comparan los conjuntos de movimientos de CONJUNTOS en
los casos de CASOS (instancia y número de propuestas); el presupuesto
no cuenta las 1000 evaluaciones del paseo.

Primero guarda los resultados en cap10/resultados/*.csv; después, a
partir de esos archivos, escribe:

- tablas/cap10/experimento.tex: gaps de cada conjunto en cada caso;
- tablas/cap10/experimento_cifras.tex: las cifras que cita el texto;
- figuras/cap10/perfiles_torneo.pdf: el perfil de búsqueda de la
  corrida con la semilla 1 de cada conjunto en el último caso.

Uso, desde la carpeta codigo/ (con 10 procesos tarda unos 10 minutos;
los resultados no dependen del número de procesos):
python -m cap10.experimento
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
from cap10.ejemplo_torneo import CONJUNTOS, NOMBRES, peso_de, rango
from mh.aleatorio import crear_generador, semillas_corridas
from mh.experimentos import (
    entero_latex,
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import leer_optimos_tsplib, leer_ttp_robinx
from mh.recocido import (
    factor_de_enfriamiento,
    recocido,
    temperatura_inicial,
)
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.torneo import (
    distancia_y_violaciones,
    fechas_gemelas,
    metodo_del_circulo,
    vecino_torneo,
)

ROBINX = INSTANCIAS / "robinx"
CASOS = (("NL6", 100_000), ("NL6", 1_000_000), ("NL8", 1_000_000))
SEMILLAS = semillas_corridas(10, semilla_base=1)
NIVELES = 200
ACEPTACION = 0.5  # de las subidas, al empezar
FRACCION = 0.002  # temperatura final, como parte de T0
CLAVES = {"localias": "Loc", "simples": "Sim", "parciales": "Par",
          "cinco": "Cin"}
LETRAS = ("A", "B", "C")  # un caso por letra, en las macros
FUENTE = (f"cap10/experimento.py, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}"
          "; óptimos de instancias/robinx/optimos.txt")
RESULTADOS = CODIGO / "cap10" / "resultados"
CSV_CORRIDAS = RESULTADOS / "experimento.csv"
CSV_NIVELES = RESULTADOS / "experimento_niveles.csv"
MARCAS_GAP = [0.3, 1, 3, 10, 30, 100]


def correr(tarea: tuple[str, int, str, int]) -> tuple[list, list]:
    """Una corrida: (instancia, propuestas, conjunto, semilla).
    Devuelve su fila del CSV y su perfil, una fila por temperatura."""
    nombre, propuestas, conjunto, semilla = tarea
    c = leer_ttp_robinx(ROBINX / f"{nombre}.xml").distancias
    peso = peso_de(c)
    vecino = vecino_torneo(c, CONJUNTOS[conjunto], peso)
    rng = crear_generador(semilla)
    x = metodo_del_circulo(len(c), rng)
    distancia, violaciones = distancia_y_violaciones(x, c)
    valor = distancia + peso * violaciones
    t0 = temperatura_inicial(x, valor, vecino, rng, ACEPTACION)
    beta = factor_de_enfriamiento(t0, FRACCION * t0, NIVELES)
    perfil: list = []
    calendario, mejor = recocido(
        x, valor, vecino, t0, beta, propuestas // NIVELES, NIVELES, rng,
        factible=lambda t: distancia_y_violaciones(t, c)[1] == 0,
        perfil=perfil)
    fila = [nombre, propuestas, conjunto, semilla, f"{t0:.1f}"]
    if calendario is None:  # ninguna solución factible
        fila += ["", ""]
    else:
        fila += [mejor, fechas_gemelas(calendario)]
    return fila, [[nombre, propuestas, conjunto, semilla, e, f"{t:.2f}",
                   actual, "" if hasta == math.inf else hasta,
                   f"{tasa:.5f}"] for e, t, actual, hasta, tasa in perfil]


def correr_todo(procesos: int | None) -> None:
    """Todas las corridas, en paralelo; cada una tiene su semilla, así
    que el resultado no depende del orden. Solo se guardan los perfiles
    de la primera semilla del último caso."""
    tareas = [(nombre, propuestas, conjunto, s)
              for nombre, propuestas in CASOS for conjunto in CONJUNTOS
              for s in SEMILLAS]
    filas, niveles = [], []
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        for k, (fila, perfil) in enumerate(grupo.map(correr, tareas),
                                           start=1):
            filas.append(fila)
            if tuple(fila[:2]) == CASOS[-1] and fila[3] == SEMILLAS[0]:
                niveles += perfil
            if k % 10 == 0:
                print(f"{k} de {len(tareas)} corridas", flush=True)
    guardar(CSV_CORRIDAS, ["instancia", "propuestas", "conjunto",
                           "semilla", "t0", "mejor", "gemelas"],
            filas)
    guardar(CSV_NIVELES, ["instancia", "propuestas", "conjunto",
                          "semilla", "evaluaciones", "temperatura",
                          "actual", "mejor", "tasa"], niveles)


# ---------------------------------------------------------------------
# Tabla, cifras y figura
# ---------------------------------------------------------------------

def valores(filas: list[dict[str, str]], caso: tuple[str, int],
            conjunto: str) -> list[int]:
    """Distancia del mejor calendario factible de cada corrida de un
    caso, ordenadas por semilla."""
    sel = sorted((f for f in filas
                  if (f["instancia"], int(f["propuestas"])) == caso
                  and f["conjunto"] == conjunto),
                 key=lambda f: int(f["semilla"]))
    assert all(f["mejor"] for f in sel)  # toda corrida da un factible
    return [int(f["mejor"]) for f in sel]


def tabla(optimos: dict[str, int]) -> dict:
    """Una fila por conjunto de movimientos y tres columnas por caso:
    gap promedio, desviación estándar y corridas con el óptimo."""
    filas_csv = leer(CSV_CORRIDAS)
    filas, cifras = [], {}
    for conjunto in CONJUNTOS:
        fila: list[object] = [NOMBRES[conjunto]]
        for letra, caso in zip(LETRAS, CASOS):
            mejores = valores(filas_csv, caso, conjunto)
            gaps = [gap(v, optimos[caso[0]]) for v in mejores]
            assert min(gaps) >= 0  # nada por debajo del óptimo
            aciertos = sum(1 for g in gaps if g == 0)
            fila += [statistics.fmean(gaps), statistics.stdev(gaps),
                     aciertos]
            clave = f"Exp{letra}{CLAVES[conjunto]}"
            cifras |= {f"{clave}Gap": statistics.fmean(gaps),
                       f"{clave}Desv": statistics.stdev(gaps),
                       f"{clave}Min": min(gaps),
                       f"{clave}Max": max(gaps),
                       f"{clave}Aciertos": aciertos,
                       f"{clave}MejorKm": min(mejores),
                       f"{clave}Distintos": len(set(mejores))}
        filas.append(fila)
    grupos = " & ".join(
        rf"\multicolumn{{3}}{{c}}{{{nombre}, {entero_latex(propuestas)}}}"
        for nombre, propuestas in CASOS)
    rayas = " ".join(rf"\cmidrule(lr){{{2 + 3 * k}-{4 + 3 * k}}}"
                     for k in range(len(CASOS)))
    escribir_tabla_latex(
        carpeta_tablas(10) / "experimento.tex",
        ["Movimientos", *[r"\emph{Gap}", "Desv.", "Ópt."] * len(CASOS)],
        filas, alineacion="@{}l" + "rrr" * len(CASOS) + "@{}",
        decimales=2, fuente=FUENTE,
        encabezado_superior=rf" & {grupos} \\ {rayas}")
    return cifras


def estructura(optimos: dict[str, int]) -> dict:
    """Parejas de fechas gemelas del mejor calendario de las corridas
    de cada conjunto, y de las corridas que dieron el óptimo."""
    filas = leer(CSV_CORRIDAS)
    cifras: dict[str, object] = {}
    for letra, caso in zip(LETRAS, CASOS):
        sel = [f for f in filas
               if (f["instancia"], int(f["propuestas"])) == caso]
        for conjunto in CONJUNTOS:
            cifras[f"Exp{letra}{CLAVES[conjunto]}Gemelas"] = rango(
                [int(f["gemelas"]) for f in sel
                 if f["conjunto"] == conjunto])
        optimas = [int(f["gemelas"]) for f in sel
                   if int(f["mejor"]) == optimos[caso[0]]]
        cifras[f"Exp{letra}Optimas"] = len(optimas)
        if optimas:
            cifras[f"Exp{letra}OptimasGemelas"] = rango(optimas)
    # semillas en que las localías dan lo mismo con los dos presupuestos
    corto, largo = (valores(filas, caso, "localias")
                    for caso in CASOS[:2])
    cifras["ExpLocIguales"] = sum(
        1 for a, b in zip(corto, largo) if a == b)
    return cifras


def pruebas() -> dict:
    """Wilcoxon pareado por semilla entre los tres primeros
    movimientos y los cinco, en cada caso."""
    filas = leer(CSV_CORRIDAS)
    cifras = {}
    for letra, caso in zip(LETRAS, CASOS):
        a = valores(filas, caso, "simples")
        b = valores(filas, caso, "cinco")
        prueba = wilcoxon_pareado(a, b)
        cifras |= {
            f"Prueba{letra}ValorP": p_en_texto(prueba.valor_p),
            f"Prueba{letra}GanaCinco": sum(
                1 for x, y in zip(a, b) if y < x),
            f"Prueba{letra}GanaSimples": sum(
                1 for x, y in zip(a, b) if x < y)}
    return cifras


def dibujar(optimo: int) -> None:
    """Perfil de búsqueda de una corrida por conjunto: gap del costo
    de la solución actual y del mejor calendario factible."""
    filas = leer(CSV_NIVELES)
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(2, 2, figsize=(ancho, 0.62 * ancho),
                                sharex=True, sharey=True,
                                gridspec_kw={"hspace": 0.32})
    letras = "abcd"
    for k, (panel, conjunto) in enumerate(zip(ejes.flat, CONJUNTOS)):
        sel = [f for f in filas if f["conjunto"] == conjunto]
        miles = [int(f["evaluaciones"]) / 1000 for f in sel]
        panel.plot(miles, [gap(int(f["actual"]), optimo) for f in sel],
                   "-", color="black", linewidth=0.6,
                   label="Solución actual")
        factibles = [(m, gap(int(f["mejor"]), optimo))
                     for m, f in zip(miles, sel) if f["mejor"]]
        panel.plot(*zip(*factibles), "--", color="black", linewidth=0.9,
                   label="Mejor factible")
        panel.set_yscale("log")
        panel.yaxis.set_major_locator(FixedLocator(MARCAS_GAP))
        panel.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}"))
        panel.yaxis.set_minor_formatter(NullFormatter())
        panel.set_title(f"({letras[k]}) {NOMBRES[conjunto]}", fontsize=8)
    for panel in ejes[1]:
        panel.set_xlabel("Propuestas (miles)")
    for panel in ejes[:, 0]:
        panel.set_ylabel(r"$\it{Gap}$ (%)")
    ejes[0][0].set_ylim(0.3, 150)
    ejes[0][1].legend(frameon=False, loc="upper right")
    guardar_figura(figura, carpeta_figuras(10) / "perfiles_torneo.pdf")


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde los CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos)
    optimos = leer_optimos_tsplib(ROBINX / "optimos.txt")
    cifras = tabla(optimos)
    cifras |= pruebas()
    cifras |= estructura(optimos)
    dibujar(optimos[CASOS[-1][0]])
    for nombre in sorted({nombre for nombre, _ in CASOS}):
        c = leer_ttp_robinx(ROBINX / f"{nombre}.xml").distancias
        cual = {"NL6": "Seis", "NL8": "Ocho"}[nombre]
        circulo = metodo_del_circulo(len(c))
        cifras |= {f"Exp{cual}Optimo": optimos[nombre],
                   f"Exp{cual}Peso": peso_de(c),
                   f"Exp{cual}Gemelas": fechas_gemelas(circulo)}
    cifras |= {"ExpSemillas": len(SEMILLAS), "ExpNiveles": NIVELES,
               "ExpCorto": CASOS[0][1], "ExpLargo": CASOS[-1][1],
               "ExpCorridas": len(CASOS) * len(CONJUNTOS) * len(SEMILLAS)}
    # macros \cifraRec...: el prefijo evita choques con otros capítulos
    cifras = {f"Rec{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(10) / "experimento_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
