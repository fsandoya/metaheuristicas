"""Experimento 13.1: GRASP, GRASP con reencadenamiento de trayectorias
y búsqueda dispersa en la diversidad máxima (sección 13.5).

Diez instancias generadas con semilla: N elementos, distancias enteras
al azar entre 0 y 100 (``mh.mdp.mdp_al_azar`` con las semillas 1 a
10) y M elementos por elegir. Cada método corre con las semillas 1 a
10 en cada instancia y con el mismo presupuesto de evaluaciones. Una
evaluación es un candidato al que se le calcula el aporte g(v), en una
construcción o en una combinación, o un intercambio al que se le
calcula Δf, en un descenso o en un camino. Configuraciones:

- grasp: GRASP (Algoritmo 8.2) con la construcción de la sección 8.5 y
  el descenso por intercambio con mejor mejora;
- extremos: Algoritmo 13.3; de cada camino se mejora la mejor solución
  intermedia, esté donde esté;
- centro: Algoritmo 13.3; se mejora la mejor del tramo central, a un
  cuarto del camino de cada extremo, por lo menos;
- dispersa: Algoritmo 13.1 con el método de combinación de la sección
  13.2 y un conjunto de referencia con B1 soluciones elegidas por su
  calidad y B2 por su diversidad;
- calidad: lo mismo, con las B1 + B2 mejores y ninguna por diversidad.

No se conoce el óptimo de estas instancias. La referencia de cada una
es el mejor valor de todas las corridas y de una corrida diez veces
más larga de la configuración centro, con la semilla 0.

Primero guarda los resultados en cap13/resultados/*.csv; después, a
partir de esos archivos, escribe:

- tablas/cap13/experimento.tex y tablas/cap13/experimento_cifras.tex;
- figuras/cap13/experimento.pdf: (a) el perfil de dos caminos y (b) el
  gap promedio de cada método según las evaluaciones.

Además recorre los caminos entre LOCALES óptimos locales de la primera
instancia, en los dos sentidos, y anota dónde está la mejor solución
intermedia y adónde lleva mejorarla (cap13/resultados/caminos.csv).

Uso, desde la carpeta codigo/ (unos minutos con 8 procesos; los
resultados no dependen del número de procesos):
python -m cap13.experimento
Con --solo-tablas no corre nada; con --procesos P usa P procesos.
"""

from __future__ import annotations

import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from cap05.experimento import p_en_texto
from cap09.experimento import guardar, leer
from mh.aleatorio import crear_generador, semillas_corridas
from mh.busqueda_local import Registro
from mh.dispersa import (
    busqueda_dispersa,
    grasp_con_reencadenamiento,
    mejor_intermedia,
)
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.mdp import (
    camino_rapido,
    combinacion_rapida,
    construccion_rapida,
    descenso_rapido,
    distancia_conjuntos,
    diversidad_rapida,
    mdp_al_azar,
)
from mh.rutas import CODIGO, carpeta_figuras, carpeta_tablas
from mh.tabu import por_evaluaciones

N, M = 500, 50
INSTANCIAS = list(range(1, 11))  # semilla de cada instancia
SEMILLAS = semillas_corridas(10, semilla_base=1)
PRESUPUESTO = 500_000_000
ALFA = 0.1
TAM_ELITE = 10
MARGEN = 0.25
TAM_P, B1, B2 = 30, 5, 5
LARGA = 10  # la corrida de referencia tiene LARGA presupuestos
LOCALES = 20  # óptimos locales de la estadística de los caminos
# clave: (método, opciones)
CONFIGURACIONES = {
    "grasp": ("grasp", {}),
    "extremos": ("caminos", {"margen": 0.0}),
    "centro": ("caminos", {"margen": MARGEN}),
    "dispersa": ("dispersa", {"b1": B1, "b2": B2}),
    "calidad": ("dispersa", {"b1": B1 + B2, "b2": 0}),
}
TITULOS = {
    "grasp": "GRASP",
    "extremos": "Caminos, mejor intermedia",
    "centro": "Caminos, tramo central",
    "dispersa": "Búsqueda dispersa",
    "calidad": "Dispersa sin diversidad",
}
CLAVES = {"grasp": "Grasp", "extremos": "Ext", "centro": "Cen",
          "dispersa": "Bd", "calidad": "Cal"}
PUNTOS = 50  # puntos de cada curva
MARCAS_GAP = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]  # eje del gap, panel (b)
LIMITES_GAP = (0.03, 11)  # deja lugar para la leyenda
FUENTE = (f"cap13/experimento.py, instancias {INSTANCIAS[0]}-"
          f"{INSTANCIAS[-1]}, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}")
RESULTADOS = CODIGO / "cap13" / "resultados"
CSV_CORRIDAS = RESULTADOS / "experimento.csv"
CSV_LARGAS = RESULTADOS / "largas.csv"
CSV_PERFIL = RESULTADOS / "perfil.csv"
CSV_CAMINOS = RESULTADOS / "caminos.csv"


def instancia(k: int, n: int = N) -> np.ndarray:
    """Matriz de distancias de la instancia k."""
    return np.array(mdp_al_azar(n, crear_generador(k)))


# ---------------------------------------------------------------------
# Una corrida
# ---------------------------------------------------------------------

class Corrida:
    """Lo que comparten los métodos en una corrida: la instancia, el
    registro de las evaluaciones y ``mejoras``, que guarda
    (evaluaciones, mayor diversidad) cada vez que una búsqueda local
    supera a todas las anteriores."""

    def __init__(self, c: np.ndarray, m: int = M,
                 presupuesto: int = PRESUPUESTO) -> None:
        self.c, self.m = c, m
        self.registro = Registro()
        self.agotado = por_evaluaciones(self.registro, presupuesto)
        self.mejoras: list[tuple[int, int]] = []
        self.busquedas = 0

    def construir(self, alfa: float, rng: random.Random) -> list[int]:
        """Construcción aleatorizada de la sección 8.5."""
        return construccion_rapida(self.c, self.m, alfa, rng,
                                   self.registro)

    def evaluar(self, x: list[int]) -> int:
        """f(x) = -div(x): el libro minimiza."""
        return -diversidad_rapida(x, self.c)

    def mejorar(self, x: list[int], valor: int) -> tuple[list[int], int]:
        """Descenso por intercambio con mejor mejora."""
        x, valor = descenso_rapido(x, valor, self.c, self.registro)
        self.busquedas += 1
        if not self.mejoras or -valor > self.mejoras[-1][1]:
            self.mejoras.append((self.registro.evaluaciones, -valor))
        return x, valor

    def camino(self, inicial: list[int], valor: int,
               guia: list[int]) -> list[tuple[list[int], int]]:
        """Camino del Algoritmo 13.2."""
        return camino_rapido(inicial, valor, guia, self.c,
                             self.registro)

    def combinar(self, a: list[int], b: list[int]) -> list[int]:
        """Método de combinación de la sección 13.2."""
        return combinacion_rapida(a, b, self.c, self.registro)


def correr_grasp(corrida: Corrida, rng: random.Random,
                 alfa: float = ALFA) -> None:
    """GRASP (Algoritmo 8.2) hasta agotar el presupuesto."""
    while not corrida.agotado(0):
        x = corrida.construir(alfa, rng)
        corrida.mejorar(x, corrida.evaluar(x))


def correr_con_caminos(corrida: Corrida, rng: random.Random,
                       alfa: float = ALFA, **opciones) -> None:
    """GRASP con reencadenamiento de trayectorias (Algoritmo 13.3).
    Las opciones son las de ``grasp_con_reencadenamiento``."""
    opciones = {"tam_elite": TAM_ELITE, "margen": MARGEN} | opciones
    grasp_con_reencadenamiento(
        corrida.construir, corrida.evaluar, corrida.mejorar,
        corrida.camino, distancia_conjuntos, alfa, corrida.agotado,
        rng, **opciones)


def correr_dispersa(corrida: Corrida, rng: random.Random,
                    tam_p: int = TAM_P, b1: int = B1,
                    b2: int = B2, alfa: float = ALFA) -> None:
    """Búsqueda dispersa (Algoritmo 13.1). Las soluciones diversas
    salen de la construcción aleatorizada de GRASP."""
    busqueda_dispersa(
        lambda: corrida.construir(alfa, rng), corrida.evaluar,
        corrida.mejorar, corrida.combinar, distancia_conjuntos,
        tam_p, b1, b2, corrida.agotado)


def muestra(mejoras: list[tuple[int, int]], presupuesto: int) -> str:
    """Mayor diversidad al llegar a cada uno de los PUNTOS cortes del
    presupuesto, separadas por espacios."""
    valores, k, actual = [], 0, 0
    for punto in range(1, PUNTOS + 1):
        corte = presupuesto * punto // PUNTOS
        while k < len(mejoras) and mejoras[k][0] <= corte:
            actual = mejoras[k][1]
            k += 1
        valores.append(actual)
    return " ".join(map(str, valores))


def correr(tarea: tuple[str, int, int, int]) -> list:
    """Una corrida: (configuración, instancia, semilla, presupuesto).
    Devuelve su fila del CSV."""
    clave, k, semilla, presupuesto = tarea
    metodo, opciones = CONFIGURACIONES[clave]
    corrida = Corrida(instancia(k), M, presupuesto)
    rng = crear_generador(semilla)
    if metodo == "grasp":
        correr_grasp(corrida, rng)
    elif metodo == "caminos":
        correr_con_caminos(corrida, rng, **opciones)
    else:
        correr_dispersa(corrida, rng, **opciones)
    al_mejor, mejor = corrida.mejoras[-1]
    return [clave, k, semilla, mejor, corrida.registro.evaluaciones,
            corrida.busquedas, al_mejor,
            muestra(corrida.mejoras, presupuesto)]


ENCABEZADO = ["configuracion", "instancia", "semilla", "mejor",
              "evaluaciones", "busquedas", "al_mejor", "curva"]


def correr_todo(procesos: int | None) -> None:
    """Todas las corridas, en paralelo; cada una tiene su semilla, así
    que el resultado no depende del orden."""
    tareas = [(clave, k, s, PRESUPUESTO) for clave in CONFIGURACIONES
              for k in INSTANCIAS for s in SEMILLAS]
    largas = [("centro", k, 0, LARGA * PRESUPUESTO) for k in INSTANCIAS]
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        filas = list(grupo.map(correr, tareas, chunksize=4))
        guardar(CSV_CORRIDAS, ENCABEZADO, filas)
        guardar(CSV_LARGAS, ENCABEZADO, list(grupo.map(correr, largas)))


# ---------------------------------------------------------------------
# El perfil de dos caminos (panel (a) de la figura)
# ---------------------------------------------------------------------

def optimos_locales(corrida: Corrida, cuantos: int,
                    semilla: int = 1) -> list[tuple[list[int], int]]:
    """Los primeros óptimos locales distintos que da GRASP."""
    rng = crear_generador(semilla)
    locales: list[tuple[list[int], int]] = []
    while len(locales) < cuantos:
        x = corrida.construir(ALFA, rng)
        hallado = corrida.mejorar(x, corrida.evaluar(x))
        if hallado not in locales:
            locales.append(hallado)
    return locales


def perfil(k: int = 1) -> list[list]:
    """Diversidad a lo largo de los dos caminos, de ida y de vuelta,
    entre los dos primeros óptimos locales de la instancia k. De cada
    camino se marcan las dos soluciones que se pueden mejorar (la
    mejor intermedia y la mejor del tramo central), con la diversidad
    del óptimo local al que llevan."""
    corrida = Corrida(instancia(k))
    (a, valor_a), (b, valor_b) = optimos_locales(corrida, 2)
    filas = []
    for sentido, camino in (("ida", corrida.camino(a, valor_a, b)),
                            ("vuelta", corrida.camino(b, valor_b, a))):
        marcas = {}
        for nombre, margen in (("intermedia", 0.0), ("central", MARGEN)):
            x, valor = mejor_intermedia(camino, margen)
            marcas[tuple(x)] = (nombre, -corrida.mejorar(x, valor)[1])
        for paso, (x, valor) in enumerate(camino):
            filas.append([sentido, paso, -valor,
                          *marcas.get(tuple(x), ("", ""))])
    return filas


def estadistica_de_caminos(k: int = 1) -> list[list]:
    """Los caminos entre LOCALES óptimos locales de la instancia k,
    en los dos sentidos. De cada uno: sus pasos; el paso de la mejor
    solución intermedia, si al mejorarla se vuelve a un extremo y si
    el resultado supera a los dos extremos; y lo mismo con la mejor
    del tramo central."""
    corrida = Corrida(instancia(k))
    locales = optimos_locales(corrida, LOCALES)
    filas = []
    for i, (a, valor_a) in enumerate(locales):
        for j, (b, valor_b) in enumerate(locales):
            if i == j:
                continue
            camino = corrida.camino(a, valor_a, b)
            fila = [i, j, len(camino) - 1]
            for margen in (0.0, MARGEN):
                elegida = mejor_intermedia(camino, margen)
                x, valor = corrida.mejorar(*elegida)
                fila += [camino.index(elegida), int(x in (a, b)),
                         int(valor < min(valor_a, valor_b))]
            filas.append(fila)
    return filas


# ---------------------------------------------------------------------
# Tabla, cifras y figura
# ---------------------------------------------------------------------

def referencias() -> dict[int, int]:
    """Mejor valor conocido de cada instancia: el mayor de todas las
    corridas, incluida la larga."""
    mejores: dict[int, int] = {}
    for f in leer(CSV_CORRIDAS) + leer(CSV_LARGAS):
        k = int(f["instancia"])
        mejores[k] = max(mejores.get(k, 0), int(f["mejor"]))
    return mejores


def gaps_de(clave: str) -> dict[int, list[float]]:
    """Gap de las corridas de una configuración, por instancia."""
    ref = referencias()
    gaps: dict[int, list[float]] = {k: [] for k in INSTANCIAS}
    for f in leer(CSV_CORRIDAS):
        if f["configuracion"] == clave:
            k = int(f["instancia"])
            gaps[k].append(gap(int(f["mejor"]), ref[k], "max"))
    return gaps


def medias_de(clave: str) -> list[float]:
    """Gap promedio de una configuración en cada instancia."""
    return [statistics.fmean(g) for g in gaps_de(clave).values()]


def fila_de(clave: str) -> list:
    """Una fila de la tabla."""
    gaps = [g for lista in gaps_de(clave).values() for g in lista]
    busquedas = [int(f["busquedas"]) for f in leer(CSV_CORRIDAS)
                 if f["configuracion"] == clave]
    return [TITULOS[clave], statistics.fmean(gaps),
            statistics.stdev(gaps), max(gaps),
            sum(1 for g in gaps if g == 0),
            round(statistics.fmean(busquedas))]


def escribir_tabla() -> None:
    """Una fila por configuración."""
    escribir_tabla_latex(
        carpeta_tablas(13) / "experimento.tex",
        ["Método", "Promedio", "Desv.", "Peor", "Con el mejor",
         "Búsquedas"],
        [fila_de(clave) for clave in CONFIGURACIONES],
        alineacion="@{}lrrrrr@{}", decimales=3, fuente=FUENTE,
        encabezado_superior=(
            r" & \multicolumn{3}{c}{\emph{Gap} (\%)} & Corridas &"
            r" \\ \cmidrule(lr){2-4}"))


def cifras_de_las_corridas() -> dict:
    """Lo que el texto cita de cada configuración."""
    cifras: dict[str, object] = {}
    medias = {clave: medias_de(clave) for clave in CONFIGURACIONES}
    for clave, nombre in CLAVES.items():
        fila = fila_de(clave)
        otras = [m for otra, m in medias.items() if otra != clave]
        al_mejor = [int(f["al_mejor"]) for f in leer(CSV_CORRIDAS)
                    if f["configuracion"] == clave]
        cifras |= {
            # evaluaciones gastadas al encontrar la mejor solución de
            # la corrida, en millones
            f"{nombre}AlMejor": round(statistics.fmean(al_mejor) / 1e6),
            f"{nombre}Gap": f"{fila[1]:.3f}",
            f"{nombre}Desv": f"{fila[2]:.3f}",
            f"{nombre}Peor": f"{fila[3]:.3f}",
            f"{nombre}Mejores": fila[4],
            f"{nombre}Busquedas": fila[5],
            f"{nombre}GapMin": f"{min(medias[clave]):.3f}",
            f"{nombre}GapMax": f"{max(medias[clave]):.3f}",
            # instancias en las que su promedio no es peor que el de
            # ninguna otra configuración
            f"{nombre}Gana": sum(
                1 for i, propia in enumerate(medias[clave])
                if all(propia <= otra[i] for otra in otras)),
        }
    # pruebas de Wilcoxon con los promedios de las diez instancias
    for a, b in (("centro", "grasp"), ("centro", "extremos"),
                 ("centro", "dispersa"), ("extremos", "grasp"),
                 ("dispersa", "grasp"), ("dispersa", "calidad")):
        prueba = wilcoxon_pareado(medias[a], medias[b])
        cifras[f"{CLAVES[a]}ValorP{CLAVES[b]}"] = p_en_texto(
            prueba.valor_p)
    return cifras


def cifras_de_las_largas() -> dict:
    """Qué aporta la corrida diez veces más larga."""
    cortas: dict[int, int] = {}
    for f in leer(CSV_CORRIDAS):
        k = int(f["instancia"])
        cortas[k] = max(cortas.get(k, 0), int(f["mejor"]))
    largas = {int(f["instancia"]): int(f["mejor"])
              for f in leer(CSV_LARGAS)}
    ref = referencias()
    return {
        "LargaSupera": sum(1 for k in ref if largas[k] > cortas[k]),
        "LargaIguala": sum(1 for k in ref if largas[k] == cortas[k]),
        "RefMin": min(ref.values()),
        "RefMax": max(ref.values()),
        # las de las instancias de los ejercicios
        "RefUno": ref[1], "RefDos": ref[2], "RefTres": ref[3],
    }


def curva_media(clave: str) -> list[float]:
    """Gap promedio de las corridas de una configuración en cada uno
    de los PUNTOS cortes del presupuesto."""
    ref = referencias()
    curvas = [[gap(int(v), ref[int(f["instancia"])], "max")
               for v in f["curva"].split()]
              for f in leer(CSV_CORRIDAS) if f["configuracion"] == clave]
    return [statistics.fmean(columna) for columna in zip(*curvas)]


def dibujar() -> None:
    """(a) Diversidad a lo largo de los dos caminos entre dos óptimos
    locales, con la solución que se mejora; (b) gap promedio de las
    corridas de cada configuración."""
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, (izq, der) = plt.subplots(1, 2, figsize=(ancho, 0.42 * ancho))
    filas = leer(CSV_PERFIL)
    total = len(filas) // 2 - 1
    lejos = max(1, -(-total // 4))
    izq.axvspan(lejos, total - lejos, color="0.92", linewidth=0)
    marcas = {"intermedia": "s", "central": "o"}
    for sentido, color in (("ida", "black"), ("vuelta", "0.55")):
        sel = [f for f in filas if f["sentido"] == sentido]
        pasos = [int(f["paso"]) for f in sel]
        if sentido == "vuelta":  # el mismo eje para los dos caminos
            pasos = [total - p for p in pasos]
        izq.plot(pasos, [int(f["diversidad"]) for f in sel], "-",
                 color=color, linewidth=1.0,
                 label="De ida" if sentido == "ida" else "De vuelta")
        for f, p in zip(sel, pasos):
            if f["marca"]:  # la solución elegida y adónde lleva
                desde, hasta = int(f["diversidad"]), int(f["mejorada"])
                izq.plot([p, p], [desde, hasta], ":", color=color,
                         linewidth=0.8)
                izq.plot(p, desde, marcas[f["marca"]], color=color,
                         markersize=3.5)
                izq.plot(p, hasta, marcas[f["marca"]], color=color,
                         markersize=3.5, markerfacecolor="white")
    izq.set_title("(a) Dos caminos entre dos óptimos locales",
                  fontsize=8)
    izq.set_xlabel("Intercambios desde el primer óptimo local")
    izq.set_ylabel("Diversidad")
    # la leyenda va arriba, sobre el tramo central, que está vacío
    izq.legend(frameon=False, loc="upper center",
               bbox_to_anchor=(0.62, 1.0))
    millones = [PRESUPUESTO * p / PUNTOS / 1e6
                for p in range(1, PUNTOS + 1)]
    estilos = {"grasp": ("0.55", "-"), "extremos": ("0.55", ":"),
               "calidad": ("0.55", "--"), "dispersa": ("black", "--"),
               "centro": ("black", "-")}
    rotulos = {"grasp": "GRASP", "extremos": "Mejor intermedia",
               "calidad": "Dispersa sin diversidad",
               "dispersa": "Búsqueda dispersa",
               "centro": "Tramo central"}
    for clave, (color, trazo) in estilos.items():
        der.plot(millones, curva_media(clave), trazo, color=color,
                 linewidth=1.0, label=rotulos[clave])
    der.set_yscale("log")
    der.set_ylim(*LIMITES_GAP)
    der.yaxis.set_major_locator(FixedLocator(MARCAS_GAP))
    der.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    der.yaxis.set_minor_locator(NullLocator())
    der.set_title("(b) Promedio de las corridas", fontsize=8)
    der.set_xlabel("Evaluaciones (millones)")
    der.set_ylabel(r"$\it{Gap}$ (%)")
    der.legend(frameon=False, loc="upper right")
    guardar_figura(figura, carpeta_figuras(13) / "experimento.pdf")


def cifras_del_perfil() -> dict:
    """Lo que el texto cita del panel (a)."""
    filas = leer(CSV_PERFIL)
    ida = [f for f in filas if f["sentido"] == "ida"]
    vuelta = [f for f in filas if f["sentido"] == "vuelta"]
    cifras: dict[str, object] = {
        "PerfilPasos": len(ida) - 1,
        "PerfilInicial": int(ida[0]["diversidad"]),
        "PerfilGuia": int(ida[-1]["diversidad"]),
    }
    for nombre, sel in (("Ida", ida), ("Vuelta", vuelta)):
        cifras[f"Perfil{nombre}Minimo"] = min(
            int(f["diversidad"]) for f in sel)
        for f in sel:
            if f["marca"]:
                marca = f["marca"].capitalize()
                cifras |= {
                    f"Perfil{nombre}{marca}Paso": int(f["paso"]),
                    f"Perfil{nombre}{marca}": int(f["diversidad"]),
                    f"Perfil{nombre}{marca}Mejorada": int(
                        f["mejorada"]),
                }
    return cifras


def cifras_de_los_caminos() -> dict:
    """Lo que el texto cita de la estadística de los caminos."""
    filas = leer(CSV_CAMINOS)
    total = len(filas)
    pasos = [int(f["pasos"]) for f in filas]
    pegadas = sum(1 for f in filas
                  if int(f["paso_int"]) in (1, int(f["pasos"]) - 1))

    def cuenta(columna: str) -> int:
        return sum(int(f[columna]) for f in filas)

    def pct(cuantos: int) -> str:
        return f"{100 * cuantos / total:.0f}"

    return {
        "CamLocales": LOCALES, "CamTotal": total,
        "CamPasosMin": min(pasos), "CamPasosMax": max(pasos),
        "CamPasosMedia": f"{statistics.fmean(pasos):.0f}",
        "CamPegadas": pegadas, "CamPegadasPct": pct(pegadas),
        "CamIntVuelve": cuenta("vuelve_int"),
        "CamIntVuelvePct": pct(cuenta("vuelve_int")),
        "CamIntSupera": cuenta("supera_int"),
        "CamIntSuperaPct": pct(cuenta("supera_int")),
        "CamCenVuelve": cuenta("vuelve_cen"),
        "CamCenSupera": cuenta("supera_cen"),
        "CamCenSuperaPct": pct(cuenta("supera_cen")),
    }


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde los CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos)
        guardar(CSV_PERFIL, ["sentido", "paso", "diversidad", "marca",
                             "mejorada"], perfil())
        guardar(CSV_CAMINOS, ["desde", "hasta", "pasos", "paso_int",
                              "vuelve_int", "supera_int", "paso_cen",
                              "vuelve_cen", "supera_cen"],
                estadistica_de_caminos())
    cifras: dict[str, object] = {
        "N": N, "M": M, "Instancias": len(INSTANCIAS),
        "Semillas": len(SEMILLAS),
        "Corridas": len(INSTANCIAS) * len(SEMILLAS),
        "Millones": PRESUPUESTO // 1_000_000,
        "Alfa": f"{ALFA:g}", "Elite": TAM_ELITE,
        "TamP": TAM_P, "BUno": B1, "BDos": B2, "B": B1 + B2,
        "Larga": LARGA,
    }
    cifras |= cifras_de_las_corridas()
    cifras |= cifras_de_las_largas()
    cifras |= cifras_del_perfil()
    cifras |= cifras_de_los_caminos()
    escribir_tabla()
    dibujar()
    # macros \cifraDisExp...: el prefijo evita choques entre capítulos
    cifras = {f"DisExp{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(13) / "experimento_cifras.tex",
                          cifras, decimales=3, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
