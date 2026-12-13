"""Experimento 11.1: la búsqueda tabú en kroA100 (sección 11.5).

Búsqueda tabú con la vecindad 2-opt restringida por listas de
K_CANDIDATOS candidatos (sección 7.4). Es tabú volver a meter una
arista que salió del ciclo (``mh.tsp.atributos_2opt``). Las corridas
parten de los mismos ciclos al azar de los capítulos 7 y 10 (semillas
1 a 10) y tienen el presupuesto de la receta del recocido de la
sección 10.4: se detienen al terminar la iteración en la que llegan a
PRESUPUESTO evaluaciones. Configuraciones (tenencia, gamma):

- corta y larga: tenencia fija, sin memoria de largo plazo;
- azar: tenencia sorteada en un intervalo en cada movimiento;
- frecuencia: la tenencia corta y la penalización por frecuencia de
  los movimientos que no mejoran (sección 11.4).

Primero guarda los resultados en cap11/resultados/*.csv; después, a
partir de esos archivos y de los del recocido (cap10/resultados),
escribe:

- tablas/cap11/experimento.tex y tablas/cap11/experimento_cifras.tex;
- figuras/cap11/perfiles.pdf: el perfil de búsqueda de la corrida con
  la semilla 1 de las configuraciones corta y frecuencia, y las
  aristas distintas que han pasado por el ciclo.

Uso, desde la carpeta codigo/ (menos de un minuto con 8 procesos; los
resultados no dependen del número de procesos):
python -m cap11.experimento
Con --solo-tablas no corre nada; con --procesos P usa P procesos.
"""

from __future__ import annotations

import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from cap05.experimento import p_en_texto
from cap09.experimento import guardar, leer
from cap10 import perfil as recocido_kro
from mh.aleatorio import crear_generador, semillas_corridas
from mh.busqueda_local import Registro
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tabu import Memoria, por_evaluaciones, tabu
from mh.tsp import (
    aristas_2opt,
    atributos_2opt,
    ciclo_aleatorio,
    invertir_tramo,
    listas_candidatos,
    longitud_ciclo,
    movimientos_inversion,
    vecindad_2opt_candidatos,
)

TSPLIB = INSTANCIAS / "tsplib"
NOMBRE = "kroA100"
SEMILLAS = semillas_corridas(10, semilla_base=1)
K_CANDIDATOS = 10
# clave: (tenencia, gamma)
CONFIGURACIONES = {
    "corta": (10, 0.0),
    "larga": (40, 0.0),
    "azar": ((20, 60), 0.0),
    "frecuencia": (10, 20.0),
}
TITULOS = {
    "corta": r"\(\ell = 10\)",
    "larga": r"\(\ell = 40\)",
    "azar": r"\(\ell\) al azar, de 20 a 60",
    "frecuencia": r"\(\ell = 10\) y \(\gamma = 20\)",
}
CLAVES = {"corta": "Corta", "larga": "Larga", "azar": "Azar",
          "frecuencia": "Frec"}
PANELES = {"corta": "(a) Solo memoria de corto plazo",
           "frecuencia": "(b) Con memoria de largo plazo"}
PASO = 5  # el perfil guarda una de cada PASO iteraciones
FUENTE = f"cap11/experimento.py, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}"
RESULTADOS = CODIGO / "cap11" / "resultados"
CSV_CORRIDAS = RESULTADOS / "experimento.csv"
CSV_PERFIL = RESULTADOS / "perfiles.csv"
MARCAS_GAP = [0.1, 1, 10, 100, 1000]


def distancias() -> list[list[int]]:
    """Matriz de distancias de kroA100."""
    return leer_tsplib(TSPLIB / f"{NOMBRE}.tsp").distancias.tolist()


def presupuesto(n: int) -> int:
    """Las propuestas de la receta del recocido (sección 10.4)."""
    return recocido_kro.NIVELES * len(movimientos_inversion(n))


def recorrido(x: list[int], registro: Registro) -> list[tuple]:
    """Por iteración: (evaluaciones, longitud actual, mejor longitud,
    aristas distintas que han estado en algún ciclo)."""
    vistas = set()
    for k in range(len(x)):
        vistas.add((min(x[k - 1], x[k]), max(x[k - 1], x[k])))
    filas, mejor = [], None
    for _, m, _, valor, evaluaciones in registro.pasos:
        vistas.update(aristas_2opt(x, m)[1])
        x = invertir_tramo(x, *m)
        mejor = valor if mejor is None else min(mejor, valor)
        filas.append((evaluaciones, valor, mejor, len(vistas)))
    return filas


def periodo_final(registro: Registro, maximo: int = 1500) -> int:
    """Longitud del ciclo de soluciones que la búsqueda repite al
    final, o 0 si no repite ninguno: el menor p tal que los últimos 3p
    movimientos, con sus valores, se repiten cada p iteraciones."""
    pasos = [(paso[1], paso[3]) for paso in registro.pasos]
    for p in range(2, min(maximo, len(pasos) // 3) + 1):
        if pasos[-p:] == pasos[-2 * p:-p] == pasos[-3 * p:-2 * p]:
            return p
    return 0


def correr(tarea: tuple[str, int]) -> tuple[list, list]:
    """Una corrida: (configuración, semilla). Devuelve su fila del CSV
    y su perfil, una fila de cada PASO iteraciones."""
    clave, semilla = tarea
    tenencia, gamma = CONFIGURACIONES[clave]
    c = distancias()
    n = len(c)
    vecindad = vecindad_2opt_candidatos(
        c, listas_candidatos(c, K_CANDIDATOS))
    rng = crear_generador(semilla)
    x = ciclo_aleatorio(n, rng)
    registro, aspirados, memoria = Registro(), [], Memoria()
    _, mejor = tabu(
        x, longitud_ciclo(x, c), vecindad, atributos_2opt, tenencia,
        por_evaluaciones(registro, presupuesto(n)), rng=rng, gamma=gamma,
        memoria=memoria, registro=registro, aspirados=aspirados)
    pasos = recorrido(x, registro)
    subidas = [paso[2] for paso in registro.pasos if paso[2] > 0]
    fila = [clave, semilla, mejor, registro.evaluaciones,
            len(registro.pasos), len(aspirados), pasos[-1][3],
            f"{statistics.fmean(subidas):.2f}", periodo_final(registro)]
    return fila, [[clave, semilla, *paso] for paso in pasos[::PASO]]


def correr_todo(procesos: int | None) -> None:
    """Todas las corridas, en paralelo; cada una tiene su semilla, así
    que el resultado no depende del orden. Solo se guardan los perfiles
    de la primera semilla de las configuraciones de la figura."""
    tareas = [(clave, s) for clave in CONFIGURACIONES for s in SEMILLAS]
    filas, perfiles = [], []
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        for fila, perfil in grupo.map(correr, tareas):
            filas.append(fila)
            if fila[1] == SEMILLAS[0] and fila[0] in PANELES:
                perfiles += perfil
    guardar(CSV_CORRIDAS, ["configuracion", "semilla", "mejor",
                           "evaluaciones", "iteraciones", "aspiraciones",
                           "aristas", "subida_media", "periodo"], filas)
    guardar(CSV_PERFIL, ["configuracion", "semilla", "evaluaciones",
                         "actual", "mejor", "aristas"], perfiles)


# ---------------------------------------------------------------------
# Tabla, cifras y figura
# ---------------------------------------------------------------------

def gaps_de(clave: str, optimo: int) -> list[float]:
    """Gap de las corridas de una configuración, por semilla."""
    return [gap(int(f["mejor"]), optimo) for f in leer(CSV_CORRIDAS)
            if f["configuracion"] == clave]


def gaps_del_recocido(optimo: int) -> list[float]:
    """Gap de las corridas de la receta del recocido (capítulo 10)."""
    return [gap(int(f["mejor"]), optimo)
            for f in leer(recocido_kro.CSV_CORRIDAS)
            if f["configuracion"] == "receta"]


def fila_de(titulo: str, gaps: list[float], aristas: object) -> list:
    """Una fila de la tabla."""
    return [titulo, statistics.fmean(gaps), statistics.stdev(gaps),
            min(gaps), max(gaps), sum(1 for g in gaps if g == 0),
            aristas]


def escribir_tabla(optimo: int) -> None:
    """Una fila por configuración y una para el recocido."""
    corridas = leer(CSV_CORRIDAS)
    filas = []
    for clave, titulo in TITULOS.items():
        aristas = statistics.fmean(
            int(f["aristas"]) for f in corridas
            if f["configuracion"] == clave)
        filas.append(fila_de(titulo, gaps_de(clave, optimo),
                             round(aristas)))
    filas.append(fila_de("Recocido simulado",
                         gaps_del_recocido(optimo), "--"))
    escribir_tabla_latex(
        carpeta_tablas(11) / "experimento.tex",
        ["Búsqueda", "Promedio", "Desv.", "Mejor", "Peor", "Óptimos",
         "Aristas"],
        filas, alineacion="@{}lrrrrcr@{}", fuente=FUENTE,
        encabezado_superior=(
            r" & \multicolumn{4}{c}{\emph{Gap} (\%)} & & \\"
            r" \cmidrule(lr){2-5}"))


def cifras_de_las_corridas(optimo: int) -> dict:
    """Lo que el texto cita de cada configuración."""
    corridas = leer(CSV_CORRIDAS)
    cifras: dict[str, object] = {}
    for clave, nombre in CLAVES.items():
        sel = [f for f in corridas if f["configuracion"] == clave]
        gaps = gaps_de(clave, optimo)
        cifras |= {
            f"Kro{nombre}Gap": f"{statistics.fmean(gaps):.2f}",
            f"Kro{nombre}Desv": f"{statistics.stdev(gaps):.2f}",
            f"Kro{nombre}Mejor": f"{min(gaps):.2f}",
            f"Kro{nombre}Peor": f"{max(gaps):.2f}",
            f"Kro{nombre}Optimos": sum(1 for g in gaps if g == 0),
            f"Kro{nombre}Iteraciones": round(statistics.fmean(
                int(f["iteraciones"]) for f in sel)),
            f"Kro{nombre}Aristas": round(statistics.fmean(
                int(f["aristas"]) for f in sel)),
            f"Kro{nombre}Aspiraciones": round(statistics.fmean(
                int(f["aspiraciones"]) for f in sel)),
        }
        periodos = [int(f["periodo"]) for f in sel if int(f["periodo"])]
        cifras[f"Kro{nombre}Ciclan"] = len(periodos)
        if periodos:
            cifras[f"Kro{nombre}PeriodoMin"] = min(periodos)
            cifras[f"Kro{nombre}PeriodoMax"] = max(periodos)
    corta = [f for f in corridas if f["configuracion"] == "corta"]
    evaluaciones = [int(f["evaluaciones"]) for f in corridas]
    iteraciones = [int(f["iteraciones"]) for f in corridas]
    cifras |= {
        "KroSubidaMedia": round(statistics.fmean(
            float(f["subida_media"]) for f in corta)),
        "KroVecinos": round(sum(evaluaciones) / sum(iteraciones)),
        "KroExceso": max(evaluaciones) - min(evaluaciones),
        "KroEvaluacionesMax": max(evaluaciones),
    }
    return cifras


def comparaciones(optimo: int) -> dict:
    """Pruebas de Wilcoxon pareadas: todas las corridas con la misma
    semilla parten del mismo ciclo."""
    frecuencia = gaps_de("frecuencia", optimo)
    pares = {
        "Corta": gaps_de("corta", optimo),
        "Larga": gaps_de("larga", optimo),
        "Azar": gaps_de("azar", optimo),
        "Recocido": gaps_del_recocido(optimo),
    }
    cifras: dict[str, object] = {}
    for nombre, otros in pares.items():
        prueba = wilcoxon_pareado(frecuencia, otros)
        cifras |= {
            f"KroFrecGanaA{nombre}": sum(
                1 for a, b in zip(frecuencia, otros) if a < b),
            f"KroFrecValorP{nombre}": p_en_texto(prueba.valor_p),
        }
    prueba = wilcoxon_pareado(pares["Larga"], pares["Corta"])
    cifras["KroLargaValorPCorta"] = p_en_texto(prueba.valor_p)
    prueba = wilcoxon_pareado(pares["Azar"], pares["Larga"])
    cifras["KroAzarValorPLarga"] = p_en_texto(prueba.valor_p)
    recocido = pares["Recocido"]
    cifras |= {
        "KroRecocidoGap": f"{statistics.fmean(recocido):.2f}",
        "KroRecocidoDesv": f"{statistics.stdev(recocido):.2f}",
    }
    return cifras


def cifras_del_perfil(optimo: int) -> dict:
    """Lo que el texto lee en la figura (semilla 1)."""
    filas = leer(CSV_PERFIL)
    cifras: dict[str, object] = {}
    for clave in PANELES:
        nombre = CLAVES[clave]
        sel = [f for f in filas if f["configuracion"] == clave]
        mejores = [int(f["mejor"]) for f in sel]
        ultima = max(k for k in range(1, len(sel))
                     if mejores[k] < mejores[k - 1])
        mitad = sel[len(sel) // 2:]
        actuales = [gap(int(f["actual"]), optimo) for f in mitad]
        # el ciclo actual desde la última mejora (panel a del texto)
        desde = [gap(int(f["actual"]), optimo) for f in sel[ultima:]]
        cifras |= {
            f"Perfil{nombre}DesdeMin": f"{min(desde):.1f}",
            f"Perfil{nombre}DesdeMax": f"{max(desde):.1f}",
            f"Perfil{nombre}Gap": f"{gap(mejores[-1], optimo):.2f}",
            f"Perfil{nombre}UltimaMejora": round(
                int(sel[ultima]["evaluaciones"]) / 1000),
            f"Perfil{nombre}ActualMin": f"{min(actuales):.1f}",
            f"Perfil{nombre}ActualMax": f"{max(actuales):.1f}",
            f"Perfil{nombre}Aristas": int(sel[-1]["aristas"]),
            f"Perfil{nombre}AristasMitad": int(mitad[0]["aristas"]),
        }
    return cifras


def dibujar(optimo: int) -> None:
    """Arriba, el gap de la solución actual y el del mejor valor;
    abajo, las aristas distintas que han pasado por el ciclo."""
    filas = leer(CSV_PERFIL)
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(
        2, 2, figsize=(ancho, 0.62 * ancho), sharex=True, sharey="row",
        gridspec_kw={"height_ratios": [1.7, 1]})
    for columna, (clave, titulo) in enumerate(PANELES.items()):
        sel = [f for f in filas if f["configuracion"] == clave]
        miles = [int(f["evaluaciones"]) / 1000 for f in sel]
        arriba, abajo = ejes[0][columna], ejes[1][columna]
        arriba.plot(miles, [gap(int(f["actual"]), optimo) for f in sel],
                    "-", color="0.45", linewidth=0.4, label="Actual")
        arriba.plot(miles, [gap(int(f["mejor"]), optimo) for f in sel],
                    "-", color="black", linewidth=1.0, label="Mejor")
        arriba.set_yscale("log")
        arriba.yaxis.set_major_locator(FixedLocator(MARCAS_GAP))
        arriba.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:g}"))
        arriba.yaxis.set_minor_formatter(NullFormatter())
        arriba.set_title(titulo, fontsize=8)
        abajo.plot(miles, [int(f["aristas"]) for f in sel], "-",
                   color="black", linewidth=0.8)
        abajo.set_xlabel("Evaluaciones (miles)")
    ejes[0][0].set_ylim(0.1, 1000)
    ejes[0][0].set_ylabel(r"$\it{Gap}$ (%)")
    ejes[1][0].set_ylabel("Aristas distintas")
    ejes[1][0].set_ylim(0, None)
    ejes[0][1].legend(frameon=False, loc="upper right")
    figura.align_ylabels([ejes[0][0], ejes[1][0]])
    guardar_figura(figura, carpeta_figuras(11) / "perfiles.pdf")


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde los CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos)
    optimo = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")[NOMBRE]
    n = len(distancias())
    cifras: dict[str, object] = {
        "KroOptimo": optimo,
        "KroSemillas": len(SEMILLAS),
        "KroCandidatos": K_CANDIDATOS,
        "KroPresupuesto": presupuesto(n),
        "KroVecindadCompleta": len(movimientos_inversion(n)),
        "KroAristasTotal": n * (n - 1) // 2,
    }
    for clave, nombre in CLAVES.items():
        tenencia, gamma = CONFIGURACIONES[clave]
        if isinstance(tenencia, tuple):
            cifras[f"Kro{nombre}TenenciaMin"] = tenencia[0]
            cifras[f"Kro{nombre}TenenciaMax"] = tenencia[1]
        else:
            cifras[f"Kro{nombre}Tenencia"] = tenencia
        if gamma:
            cifras[f"Kro{nombre}Gamma"] = f"{gamma:g}"
    cifras |= cifras_de_las_corridas(optimo)
    cifras |= comparaciones(optimo)
    # el texto cita estas dos cuentas con una sola cifra
    assert cifras["KroFrecGanaALarga"] == cifras["KroFrecGanaAAzar"]
    cifras |= cifras_del_perfil(optimo)
    escribir_tabla(optimo)
    dibujar(optimo)
    # macros \cifraTab...: el prefijo evita choques entre capítulos
    cifras = {f"Tab{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(11) / "experimento_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
