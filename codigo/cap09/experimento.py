"""Experimento 9.1: cuatro métodos en el flow shop de Taillard (9.5).

Instancias ta011 a ta020 (20 trabajos, 10 máquinas), con su makespan
óptimo de instancias/taillard/optimos.txt, y las semillas 1 a 10. Los
cuatro métodos usan el descenso por inserción con primera mejora y el
mismo presupuesto de PRESUPUESTO evaluaciones del makespan:

- GRASP con la construcción por inserción y α = 0.5 (capítulo 8);
- ILS desde NEH: perturbación de dos inserciones al azar y aceptación
  con la temperatura constante de Ruiz y Stützle (tau = 0.4);
- voraz iterado desde NEH: destruir d = 4 trabajos y reconstruir, con
  la misma aceptación;
- VNS básica desde NEH: sacudida de k inserciones al azar, k = 1, 2, 3.

Cuentan como evaluaciones los Δf del descenso, los makespan parciales
de NEH, de la construcción y de la reconstrucción, y cada makespan
completo que calcula la ILS o la VNS. Una corrida se detiene al
terminar la primera iteración que alcanza el presupuesto.

Primero guarda los resultados en cap09/resultados/*.csv; después, a
partir de esos archivos, escribe:

- tablas/cap09/experimento.tex: gaps, óptimos y búsquedas locales;
- tablas/cap09/experimento_cifras.tex: las cifras que cita el texto;
- figuras/cap09/convergencia.pdf: el gap medio del mejor makespan en
  función de las evaluaciones.

Uso, desde la carpeta codigo/ (con 10 procesos tarda unos 10 minutos;
los resultados no dependen del número de procesos):
python -m cap09.experimento
Con --solo-tablas no corre nada; con --procesos P usa P procesos.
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
    inserciones_al_azar,
    makespan,
    neh,
    perturbacion_voraz,
    temperatura_ruiz,
    vecindad_insercion,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import instancia_taillard, leer_optimos_taillard
from mh.rutas import CODIGO, INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.trayectorias import aceptar_con_temperatura, ils, vns

TAILLARD = INSTANCIAS / "taillard"
NOMBRES = [f"ta{k:03d}" for k in range(11, 21)]
SEMILLAS = semillas_corridas(10, semilla_base=1)
PRESUPUESTO = 100_000
ALFA = 0.5  # GRASP
FUERZA = 2  # inserciones al azar de la perturbación de la ILS
D = 4  # trabajos que quita la destrucción del voraz iterado
TAU = 0.4  # factor de la temperatura (ILS y voraz iterado)
K_MAX = 3  # VNS
METODOS = ("grasp", "ils", "ig", "vns")
TITULOS = {"neh+ls": "NEH y descenso",
           "grasp": rf"GRASP, \(\alpha = {ALFA:g}\)",
           "ils": "Búsqueda local iterada", "ig": "Voraz iterado",
           "vns": "VNS básica"}
CLAVES = {"neh+ls": "NehLs", "grasp": "Grasp", "ils": "Ils",
          "ig": "Ig", "vns": "Vns"}
FUENTE = (f"cap09/experimento.py, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}"
          f", {PRESUPUESTO} evaluaciones")
RESULTADOS = CODIGO / "cap09" / "resultados"
CSV_CORRIDAS = RESULTADOS / "experimento.csv"
CSV_CONVERGENCIA = RESULTADOS / "convergencia.csv"
COLUMNAS = ["instancia", "metodo", "semilla", "mejor", "evaluaciones",
            "busquedas"]
# puntos de la figura: desde 5000, todas las corridas tienen un valor
PUNTOS = list(range(5_000, PRESUPUESTO + 1, 2_500))
LEYENDAS = {"grasp": rf"GRASP, $\alpha = {ALFA:g}$",
            "ils": "Búsqueda local iterada", "ig": "Voraz iterado",
            "vns": "VNS básica"}


def tiempos_de(nombre: str) -> list[list[int]]:
    """Matriz de tiempos de una instancia de Taillard."""
    return instancia_taillard(nombre,
                              TAILLARD / "taillard1993.txt").tiempos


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

class Corrida:
    """Presupuesto de una corrida: el registro del descenso cuenta todas
    las evaluaciones del makespan, y ``mejoras`` guarda (evaluaciones,
    mejor makespan) cada vez que la búsqueda local mejora el mejor."""

    def __init__(self, tiempos: list[list[int]]) -> None:
        self.p = tiempos
        self.n = len(tiempos[0])
        self.vecindad = vecindad_insercion(tiempos)
        self.registro = Registro()
        self.mejoras: list[tuple[int, int]] = []
        self.busquedas = 0

    def gastar(self, evaluaciones: int) -> None:
        """Suma evaluaciones hechas fuera del descenso."""
        self.registro.evaluaciones += evaluaciones

    def agotado(self, _: int = 0) -> bool:
        """Criterio de parada: se gastó el presupuesto."""
        return self.registro.evaluaciones >= PRESUPUESTO

    def evaluar(self, s: Sequence[int]) -> int:
        """Makespan completo de una secuencia (una evaluación)."""
        self.gastar(1)
        return makespan(s, self.p)

    def mejorar(self, s: list[int], valor: int) -> tuple[list[int], int]:
        """Descenso por inserción con primera mejora."""
        s, valor = descenso(s, valor, self.vecindad, "primera",
                            self.registro)
        self.busquedas += 1
        if not self.mejoras or valor < self.mejoras[-1][1]:
            self.mejoras.append((self.registro.evaluaciones, valor))
        return s, valor

    def inicio(self) -> list[int]:
        """Secuencia de NEH: inserta los trabajos 2 a n en 2, ..., n
        posiciones."""
        self.gastar(self.n * (self.n + 1) // 2 - 1)
        return neh(self.p)


def correr_grasp(c: Corrida, rng) -> int:
    """GRASP (Algoritmo 8.2) hasta agotar el presupuesto. La
    construcción por inserción evalúa n(n + 1)(n + 2)/6 makespan
    parciales."""
    n, mejor = c.n, None
    while not c.agotado():
        s = construir_insertando(c.p, ALFA, rng)
        c.gastar(n * (n + 1) * (n + 2) // 6)
        _, valor = c.mejorar(s, c.evaluar(s))
        mejor = valor if mejor is None else min(mejor, valor)
    return mejor


def correr_ig(c: Corrida, rng) -> int:
    """Voraz iterado: la ILS con la perturbación que destruye y
    reconstruye; la reconstrucción evalúa n - D + 1, ..., n
    posiciones."""
    destruir_y_reconstruir = perturbacion_voraz(c.p, D)
    por_reconstruccion = sum(range(c.n - D + 1, c.n + 1))

    def perturbar(s, rng):
        c.gastar(por_reconstruccion)
        return destruir_y_reconstruir(s, rng)

    aceptar = aceptar_con_temperatura(temperatura_ruiz(c.p, TAU))
    return ils(c.inicio(), c.evaluar, c.mejorar, perturbar, aceptar,
               c.agotado, rng)[1]


def correr_ils(c: Corrida, rng) -> int:
    """ILS con dos inserciones al azar como perturbación."""
    aceptar = aceptar_con_temperatura(temperatura_ruiz(c.p, TAU))
    return ils(c.inicio(), c.evaluar, c.mejorar,
               lambda s, rng: inserciones_al_azar(s, FUERZA, rng),
               aceptar, c.agotado, rng)[1]


def correr_vns(c: Corrida, rng) -> int:
    """VNS básica: la sacudida de N_k son k inserciones al azar."""
    return vns(c.inicio(), c.evaluar, c.mejorar, inserciones_al_azar,
               K_MAX, c.agotado, rng)[1]


CORRER = {"grasp": correr_grasp, "ils": correr_ils, "ig": correr_ig,
          "vns": correr_vns}


def correr(tarea: tuple[str, str, int]) -> tuple[list, list]:
    """Una corrida: (instancia, método, semilla). Devuelve su fila del
    CSV y sus filas de convergencia."""
    nombre, metodo, semilla = tarea
    c = Corrida(tiempos_de(nombre))
    valor = CORRER[metodo](c, crear_generador(semilla))
    assert valor == c.mejoras[-1][1]
    fila = [nombre, metodo, semilla, valor, c.registro.evaluaciones,
            c.busquedas]
    return fila, [[nombre, metodo, semilla, e, v] for e, v in c.mejoras]


def referencias() -> list[list]:
    """NEH seguido del descenso por inserción (filas del CSV)."""
    filas = []
    for nombre in NOMBRES:
        c = Corrida(tiempos_de(nombre))
        s = c.inicio()
        _, valor = c.mejorar(s, c.evaluar(s))
        filas.append([nombre, "neh+ls", 0, valor,
                      c.registro.evaluaciones, 1])
    return filas


def correr_todo(procesos: int | None) -> None:
    """Las 400 corridas, en paralelo; cada una tiene su semilla, así
    que el resultado no depende del orden."""
    tareas = [(nombre, metodo, s) for nombre in NOMBRES
              for metodo in METODOS for s in SEMILLAS]
    filas, convergencia = referencias(), []
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        for k, (fila, mejoras) in enumerate(grupo.map(correr, tareas),
                                            start=1):
            filas.append(fila)
            convergencia += mejoras
            if k % 20 == 0:
                print(f"{k} de {len(tareas)} corridas", flush=True)
    guardar(CSV_CORRIDAS, COLUMNAS, filas)
    guardar(CSV_CONVERGENCIA, ["instancia", "metodo", "semilla",
                               "evaluaciones", "mejor"], convergencia)


# ---------------------------------------------------------------------
# Tabla, cifras y figura
# ---------------------------------------------------------------------

def valores(filas: list[dict[str, str]], metodo: str) -> list[int]:
    """Mejor makespan de cada corrida, ordenado por instancia y
    semilla (para parear las pruebas)."""
    sel = sorted((f for f in filas if f["metodo"] == metodo),
                 key=lambda f: (f["instancia"], int(f["semilla"])))
    return [int(f["mejor"]) for f in sel]


def tabla(optimos: dict[str, int]) -> dict:
    """Una fila por método: gaps del mejor de cada corrida (promedio,
    desviación estándar entre semillas y mínimo), corridas con el
    óptimo y búsquedas locales por corrida."""
    filas_csv = leer(CSV_CORRIDAS)
    filas, cifras = [], {}
    for metodo in ("neh+ls", *METODOS):
        sel = [f for f in filas_csv if f["metodo"] == metodo]
        gaps = [gap(int(f["mejor"]), optimos[f["instancia"]])
                for f in sel]
        assert min(gaps) >= 0  # nada por debajo del óptimo
        aciertos = sum(1 for g in gaps if g == 0)
        busquedas = statistics.fmean(int(f["busquedas"]) for f in sel)
        evaluaciones = statistics.fmean(int(f["evaluaciones"])
                                        for f in sel)
        clave = CLAVES[metodo]
        if metodo == "neh+ls":
            fila = [TITULOS[metodo], statistics.fmean(gaps), "--", "--",
                    f"{aciertos} de {len(sel)}", 1]
        else:
            desviacion = statistics.fmean(
                statistics.stdev(g for f, g in zip(sel, gaps)
                                 if f["instancia"] == nombre)
                for nombre in NOMBRES)
            fila = [TITULOS[metodo], statistics.fmean(gaps), desviacion,
                    min(gaps), f"{aciertos} de {len(sel)}",
                    round(busquedas)]
            cifras |= {f"Exp{clave}Desv": desviacion,
                       f"Exp{clave}Min": min(gaps),
                       f"Exp{clave}Busquedas": round(busquedas)}
        filas.append(fila)
        cifras |= {f"Exp{clave}Gap": statistics.fmean(gaps),
                   f"Exp{clave}Aciertos": aciertos,
                   f"Exp{clave}Eval": round(evaluaciones)}
    escribir_tabla_latex(
        carpeta_tablas(9) / "experimento.tex",
        ["Método", r"\emph{Gap} prom.", "Desv. est.", r"\emph{Gap} mín.",
         "Con el óptimo", "Búsquedas"], filas,
        alineacion="@{}lrrrrr@{}", decimales=2,
        fuente=f"{FUENTE}; óptimos de instancias/taillard/optimos.txt")
    return cifras


def pruebas() -> dict:
    """Wilcoxon pareado (por instancia y semilla) entre el mejor método
    y cada uno de los otros tres, y cuántas veces gana el mejor."""
    filas = leer(CSV_CORRIDAS)
    mejor = min(METODOS,
                key=lambda m: statistics.fmean(valores(filas, m)))
    cifras = {"PruebaMejor": mejor,
              "PruebaCorridas": len(valores(filas, mejor))}
    for otro in METODOS:
        if otro == mejor:
            continue
        a, b = valores(filas, otro), valores(filas, mejor)
        prueba = wilcoxon_pareado(a, b)
        clave = CLAVES[otro]
        cifras |= {f"Prueba{clave}ValorP": p_en_texto(prueba.valor_p),
                   f"Prueba{clave}Gana": sum(1 for x, y in zip(a, b)
                                             if y < x),
                   f"Prueba{clave}Pierde": sum(1 for x, y in zip(a, b)
                                               if y > x)}
    # los tres valores p en el orden del texto: ILS, VNS y GRASP
    textos = [cifras[f"Prueba{CLAVES[m]}ValorP"]
              for m in ("ils", "vns", "grasp") if m != mejor]
    cifras["PruebaValoresP"] = (
        f"{textos[0]} en las tres comparaciones"
        if len(set(textos)) == 1
        else f"{', '.join(textos[:-1])} y {textos[-1]}, respectivamente")
    return cifras


def curva(filas: list[dict[str, str]], optimos: dict[str, int],
          metodo: str) -> list[float]:
    """Gap medio del mejor makespan en cada punto de PUNTOS (promedio
    de las 100 corridas del método)."""
    por_corrida: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for f in filas:
        if f["metodo"] == metodo:
            por_corrida.setdefault((f["instancia"], f["semilla"]),
                                   []).append((int(f["evaluaciones"]),
                                               int(f["mejor"])))
    medias = []
    for punto in PUNTOS:
        gaps = []
        for (nombre, _), mejoras in por_corrida.items():
            hasta = [v for e, v in mejoras if e <= punto]
            gaps.append(gap(hasta[-1], optimos[nombre]))
        medias.append(statistics.fmean(gaps))
    return medias


def dibujar(optimos: dict[str, int]) -> dict:
    """Figura de la sección 9.5: gap medio frente a evaluaciones."""
    filas = leer(CSV_CONVERGENCIA)
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(figsize=(ancho, 0.5 * ancho))
    trazos = {"grasp": ":", "ils": "--", "ig": "-", "vns": "-."}
    medias = {}
    for metodo in METODOS:
        medias[metodo] = curva(filas, optimos, metodo)
        ejes.plot([p / 1000 for p in PUNTOS], medias[metodo],
                  trazos[metodo], color="black", linewidth=1.0,
                  label=LEYENDAS[metodo])
    ejes.set_xlabel(r"Evaluaciones del $\mathit{makespan}$ (miles)")
    ejes.set_ylabel(r"$\mathit{Gap}$ medio (%)")
    ejes.set_xlim(0, PRESUPUESTO / 1000)
    ejes.set_ylim(bottom=0)
    ejes.legend(frameon=False)
    guardar_figura(figura, carpeta_figuras(9) / "convergencia.pdf")
    mitad = PUNTOS.index(PRESUPUESTO // 2)
    return {f"Fig{CLAVES[m]}Mitad": medias[m][mitad] for m in METODOS}


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde los CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos)
    optimos = leer_optimos_taillard(TAILLARD / "optimos.txt")
    cifras = tabla(optimos)
    cifras |= pruebas()
    cifras |= dibujar(optimos)
    cifras |= {"ExpPresupuesto": PRESUPUESTO,
               "ExpSemillas": len(SEMILLAS), "ExpFuerza": FUERZA,
               "ExpD": D, "ExpKMax": K_MAX, "ExpMitad": PRESUPUESTO // 2}
    # macros \cifraTr...: el prefijo evita choques con otros capítulos
    cifras = {f"Tr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(9) / "experimento_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
