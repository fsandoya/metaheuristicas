"""Experimento 15.1: el ALNS con y sin partición de conjuntos en el
conjunto A de CVRPLIB (sección 15.2).

Instancias: las diez mayores del conjunto A (Augerat et al., 1995)
entre las que traen su solución óptima (archivo .sol) en
instancias/cvrplib/A, por número de nodos y, en empate, de vehículos:
de A-n39-k6 a A-n65-k9. El gap se mide contra esos óptimos.

Cada corrida es el Algoritmo 15.1 (``alns_particion`` de
``mh.matheuristica``) con estos componentes:

- inicio: la solución de ahorros (sección 6.5);
- tres destrucciones (al azar, peores y relacionados), que quitan
  entre n/10 y n/4 clientes, al azar, y dos reparaciones (voraz y con
  arrepentimiento), como en la sección 9.4;
- aceptación como la del recocido, con la temperatura fija
  T = FRACCION f(x0), y segmentos de SEGMENTO iteraciones;
- ITERACIONES iteraciones, con cada uno de los PRESUPUESTOS;
- R' guarda todas las rutas que producen las reparaciones (umbral
  infinito) y la partición se resuelve una vez, al final, con HiGHS.

El ALNS no se entera de la partición: con la misma semilla, la
columna "ALNS" es exactamente la corrida del ALNS solo, y la columna
"ALNS + partición" agrega el paso final. Los tiempos dependen del
equipo; |R'| (columnas del modelo) no.

Primero guarda los resultados en cap15/resultados/experimento.csv;
después escribe tablas/cap15/experimento.tex, experimento_cifras.tex
y figuras/cap15/experimento.pdf (gap de cada corrida, con y sin
partición).

Uso, desde la carpeta codigo/ (los valores no dependen del número de
procesos, pero los tiempos sí):
python -m cap15.experimento
Con --solo-tablas no corre nada; con --procesos P usa P procesos. Los
tiempos del libro se midieron con --procesos 1 y el proceso fijado a
un núcleo rápido del equipo, sin otros programas pesados en marcha.
"""

from __future__ import annotations

import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt

from cap05.experimento import p_en_texto
from cap09.experimento import guardar, leer
from mh.aleatorio import crear_generador, semillas_corridas
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import leer_cvrplib, leer_solucion_cvrplib
from mh.matheuristica import alns_particion
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.trayectorias import aceptar_con_temperatura, por_iteraciones
from mh.vrp import (
    ahorros,
    costo_solucion,
    es_factible,
    insercion_arrepentimiento,
    insercion_voraz,
    quitar_al_azar,
    quitar_peores,
    quitar_relacionados,
)

CARPETA = INSTANCIAS / "cvrplib" / "A"
SEMILLAS = semillas_corridas(10, semilla_base=1)
PRESUPUESTOS = (1000, 5000)  # iteraciones del ALNS
SEGMENTO = 100
FRACCION = 0.002  # T = FRACCION f(x0)
LLEGA = 1e-6  # gap (%) por debajo del cual una corrida llega al óptimo
RESULTADOS = CODIGO / "cap15" / "resultados"
CSV_CORRIDAS = RESULTADOS / "experimento.csv"
ENCABEZADO = ["instancia", "semilla", "iteraciones", "optimo",
              "inicial", "alns", "particion", "rutas", "seg_alns",
              "seg_particion"]


def tamano(nombre: str) -> tuple[int, int]:
    """(nodos, vehículos) de un nombre como A-n39-k6."""
    _, n, k = nombre.split("-")
    return int(n[1:]), int(k[1:])


def nombres_instancias() -> list[str]:
    """Las diez mayores con archivo .sol, de menor a mayor."""
    con_solucion = [p.stem for p in CARPETA.glob("*.sol")]
    return sorted(con_solucion, key=tamano)[-10:]


NOMBRES = nombres_instancias()
FUENTE = (f"cap15/experimento.py, {NOMBRES[0]} a {NOMBRES[-1]}, "
          f"semillas {SEMILLAS[0]}-{SEMILLAS[-1]}")


def componentes(nombre: str) -> tuple:
    """Instancia, óptimo, destrucciones, reparaciones y solución
    inicial (ahorros) de una instancia; son los mismos con todas las
    semillas. También los usa el solucionario."""
    inst = leer_cvrplib(CARPETA / f"{nombre}.vrp")
    _, optimo = leer_solucion_cvrplib(CARPETA / f"{nombre}.sol")
    d = inst.distancias.tolist()
    n = inst.num_clientes

    def cuantos(rng):
        return rng.randint(max(3, n // 10), max(4, n // 4))

    destruir = [
        lambda x, rng: quitar_al_azar(x, cuantos(rng), rng),
        lambda x, rng: quitar_peores(x, cuantos(rng), d, rng),
        lambda x, rng: quitar_relacionados(x, cuantos(rng), d, rng),
    ]
    reparar = [lambda p, rng: insercion_voraz(*p, inst),
               lambda p, rng: insercion_arrepentimiento(*p, inst)]
    return inst, optimo, destruir, reparar, ahorros(inst)


def correr(tarea: tuple[str, int, int]) -> list:
    """Una corrida: (instancia, semilla, iteraciones). Devuelve su fila
    del CSV."""
    nombre, semilla, iteraciones = tarea
    inst, optimo, destruir, reparar, x0 = componentes(nombre)
    inicial = costo_solucion(x0, inst.distancias.tolist())
    r = alns_particion(
        inst, x0, destruir, reparar,
        aceptar_con_temperatura(FRACCION * inicial),
        por_iteraciones(iteraciones), crear_generador(semilla),
        segmento=SEGMENTO)
    assert es_factible(r.mejor, inst)
    assert r.valor <= r.valor_alns + 1e-9
    return [nombre, semilla, iteraciones, optimo, f"{inicial:.4f}",
            f"{r.valor_alns:.4f}", f"{r.valor:.4f}", r.rutas_guardadas,
            f"{r.segundos_alns:.3f}", f"{r.segundos_particion:.3f}"]


def correr_todo(procesos: int | None) -> None:
    """Todas las corridas; cada una tiene su semilla, así que el
    resultado no depende del orden. Con un proceso corren en este
    mismo, una tras otra; si no, en paralelo, las largas primero."""
    tareas = [(nombre, s, it) for it in reversed(PRESUPUESTOS)
              for nombre in reversed(NOMBRES) for s in SEMILLAS]
    if procesos == 1:
        filas = [correr(tarea) for tarea in tareas]
    else:
        with ProcessPoolExecutor(max_workers=procesos) as grupo:
            filas = list(grupo.map(correr, tareas))
    filas.sort(key=lambda f: (f[2], tamano(f[0]), f[1]))
    guardar(CSV_CORRIDAS, ENCABEZADO, filas)


# ---------------------------------------------------------------------
# Tabla, cifras y figura
# ---------------------------------------------------------------------

def gaps(iteraciones: int, columna: str) -> list[float]:
    """Gap (%) de cada corrida con un presupuesto, en el orden del
    CSV; columna es "alns", "particion" o "inicial"."""
    return [gap(float(f[columna]), float(f["optimo"]))
            for f in leer(CSV_CORRIDAS)
            if int(f["iteraciones"]) == iteraciones]


def numeros(iteraciones: int, columna: str) -> list[float]:
    """Una columna numérica del CSV, para un presupuesto."""
    return [float(f[columna]) for f in leer(CSV_CORRIDAS)
            if int(f["iteraciones"]) == iteraciones]


def fila(titulo: str, valores: list[float]) -> list:
    """Una fila de la tabla."""
    return [titulo, min(valores), statistics.fmean(valores),
            statistics.stdev(valores), max(valores),
            sum(1 for g in valores if g < LLEGA)]


def escribir_tabla() -> None:
    """Dos filas por presupuesto: sin y con la partición."""
    filas = []
    for it in PRESUPUESTOS:
        filas.append(fila(f"ALNS, {it} iteraciones", gaps(it, "alns")))
        filas.append(fila(r"\quad + partición de conjuntos",
                          gaps(it, "particion")))
    escribir_tabla_latex(
        carpeta_tablas(15) / "experimento.tex",
        ["Método", "Mejor", "Promedio", "Desv.", "Peor", "Llegan"],
        filas, alineacion="@{}lrrrrr@{}", decimales=3, fuente=FUENTE,
        encabezado_superior=(
            r" & \multicolumn{4}{c}{\emph{Gap} (\%)} & Corridas \\"
            r" \cmidrule(lr){2-5}"))


def cifras_de(it: int, clave: str) -> dict:
    """Lo que el texto cita de un presupuesto."""
    sin, con = gaps(it, "alns"), gaps(it, "particion")
    rutas = numeros(it, "rutas")
    seg_alns = numeros(it, "seg_alns")
    seg_part = numeros(it, "seg_particion")
    prueba = wilcoxon_pareado(sin, con)
    porcentaje = 100 * sum(seg_part) / sum(seg_alns)
    return {
        f"{clave}Gap": f"{statistics.fmean(sin):.3f}",
        f"{clave}GapPart": f"{statistics.fmean(con):.3f}",
        f"{clave}Mejoran": sum(1 for a, b in zip(sin, con)
                               if b < a - LLEGA),
        f"{clave}ValorP": p_en_texto(prueba.valor_p),
        f"{clave}RutasMedia": round(statistics.fmean(rutas)),
        f"{clave}RutasMax": int(max(rutas)),
        f"{clave}SegAlns": f"{statistics.fmean(seg_alns):.1f}",
        f"{clave}SegPart": f"{statistics.fmean(seg_part):.2f}",
        f"{clave}SegPartMax": f"{max(seg_part):.2f}",
        f"{clave}Porcentaje": f"{porcentaje:.1f}",
    }


def dibujar() -> None:
    """Gap de cada corrida sin la partición (eje x) y con ella (eje
    y), con cada presupuesto; los puntos bajo la diagonal mejoran."""
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 2, figsize=(ancho, 0.45 * ancho))
    tope = max(max(gaps(it, "alns")) for it in PRESUPUESTOS) * 1.05
    for eje, letra, it in zip(ejes, "ab", PRESUPUESTOS):
        sin, con = gaps(it, "alns"), gaps(it, "particion")
        eje.plot([0, tope], [0, tope], "-", color="0.7", linewidth=0.6)
        eje.scatter(sin, con, s=9, color="black", linewidths=0,
                    alpha=0.7)
        eje.set_xlim(-0.05 * tope, tope)
        eje.set_ylim(-0.05 * tope, tope)
        eje.set_aspect("equal")
        eje.set_title(f"({letra}) {it} iteraciones", fontsize=8)
        eje.set_xlabel(r"$\it{Gap}$ del ALNS (%)")
    ejes[0].set_ylabel(r"$\it{Gap}$ con la partición (%)")
    guardar_figura(figura, carpeta_figuras(15) / "experimento.pdf")


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde el CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos)
    corto, largo = PRESUPUESTOS
    cifras: dict[str, object] = {
        "Instancias": len(NOMBRES), "Semillas": len(SEMILLAS),
        "Corridas": len(NOMBRES) * len(SEMILLAS),
        "Primera": NOMBRES[0], "Ultima": NOMBRES[-1],
        # clientes: los nodos menos el depósito
        "ClientesMin": min(tamano(n)[0] for n in NOMBRES) - 1,
        "ClientesMax": max(tamano(n)[0] for n in NOMBRES) - 1,
        "Corto": corto, "Largo": largo, "Segmento": SEGMENTO,
        "Fraccion": f"{FRACCION:g}",
        "GapAhorros": f"{statistics.fmean(gaps(corto, 'inicial')):.2f}",
    }
    cifras |= cifras_de(corto, "Corto") | cifras_de(largo, "Largo")
    # el ALNS largo solo contra el corto con partición, corrida a
    # corrida (misma instancia y semilla)
    prueba = wilcoxon_pareado(gaps(largo, "alns"),
                              gaps(corto, "particion"))
    cifras["LargoContraCortoValorP"] = p_en_texto(prueba.valor_p)
    escribir_tabla()
    dibujar()
    # macros \cifraMatExp...: el prefijo evita choques entre capítulos
    cifras = {f"MatExp{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(15) / "experimento_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
