"""Experimento 14.1: ubicar diez centros de distribución en el plano
(sección 14.5).

Diez instancias generadas con semilla (``clientes_en_grupos`` de
``mh.ubicacion`` con las semillas 1 a 10): N clientes en GRUPOS
grupos dentro de un cuadrado de LADO x LADO, con demandas enteras de
1 a 10. Se buscan P centros; una solución es el vector de sus 2P
coordenadas. Cada método corre con las semillas 1 a 10 en cada
instancia y con el mismo presupuesto: PRESUPUESTO distancias
cliente-centro calculadas, que no dependen del equipo (una
evaluación de f cuesta N P de ellas). Cada corrida se detiene al
terminar la iteración en que agota el presupuesto. Configuraciones:

- pso: Algoritmo 14.1, vecindario global, TAM partículas y la
  constricción de Clerc y Kennedy (omega = 0.7298, phi = 1.4962);
- armonica: búsqueda armónica (equivale al Algoritmo 14.3) con
  memoria HMS, HMCR, PAR y un ancho de banda de ANCHO del lado;
- cooper: multiarranque de la heurística de Cooper (Algoritmo 14.4);
  cada arranque toma P clientes al azar como centros;
- pso_cooper y armonica_cooper: lo mismo que pso y armonica, pero
  cada solución nueva se mejora con la heurística de Cooper.

No se conoce el óptimo de estas instancias. La referencia de cada una
es el mejor valor de todas las corridas y de una corrida LARGA veces
más larga de pso_cooper, con la semilla 0.

Primero guarda los resultados en cap14/resultados/*.csv; después, a
partir de esos archivos, escribe:

- tablas/cap14/experimento.tex y tablas/cap14/experimento_cifras.tex;
- figuras/cap14/experimento.pdf: (a) la mejor solución de la primera
  instancia y (b) el gap promedio de cada método según las distancias
  calculadas.

Uso, desde la carpeta codigo/ (unos 25 minutos con 6 procesos en el
equipo en que se preparó el libro; los resultados no dependen del
número de procesos):
python -m cap14.experimento
Con --solo-tablas no corre nada; con --procesos P usa P procesos.
"""

from __future__ import annotations

import statistics
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np

from cap05.experimento import p_en_texto
from cap09.experimento import guardar, leer
from mh.aleatorio import crear_generador_np, semillas_corridas
from mh.armonica import busqueda_armonica
from mh.busqueda_local import Registro
from mh.enjambre import OMEGA, PHI, pso
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    wilcoxon_pareado,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.rutas import CODIGO, carpeta_figuras, carpeta_tablas
from mh.tabu import por_evaluaciones
from mh.ubicacion import (
    asignar,
    clientes_en_grupos,
    como_centros,
    como_vector,
    cooper,
    costo,
)

N, GRUPOS, P, LADO = 200, 12, 10, 100.0
INSTANCIAS = list(range(1, 11))  # semilla de cada instancia
SEMILLAS = semillas_corridas(10, semilla_base=1)
PRESUPUESTO = 20_000_000  # distancias, unas 10 000 evaluaciones de f
TAM = 20
HMS, HMCR, PAR, ANCHO = 10, 0.9, 0.3, 0.01
LARGA = 10  # la corrida de referencia tiene LARGA presupuestos
LLEGA = 0.001  # gap (%) por debajo del cual una corrida "llega"
INFERIOR, SUPERIOR = [0.0] * (2 * P), [LADO] * (2 * P)
CONFIGURACIONES = ["pso", "armonica", "cooper", "pso_cooper",
                   "armonica_cooper"]
TITULOS = {
    "pso": "PSO",
    "armonica": "Búsqueda armónica",
    "cooper": "Multiarranque de Cooper",
    "pso_cooper": "PSO + Cooper",
    "armonica_cooper": "Búsqueda armónica + Cooper",
}
CLAVES = {"pso": "Pso", "armonica": "Arm", "cooper": "Coop",
          "pso_cooper": "PsoCoop", "armonica_cooper": "ArmCoop"}
PUNTOS = 50  # puntos de cada curva
FUENTE = (f"cap14/experimento.py, instancias {INSTANCIAS[0]}-"
          f"{INSTANCIAS[-1]}, semillas {SEMILLAS[0]}-{SEMILLAS[-1]}")
RESULTADOS = CODIGO / "cap14" / "resultados"
CSV_CORRIDAS = RESULTADOS / "experimento.csv"
CSV_LARGAS = RESULTADOS / "largas.csv"


def instancia(k: int) -> tuple[np.ndarray, np.ndarray]:
    """Puntos y demandas de la instancia k."""
    return clientes_en_grupos(N, GRUPOS, crear_generador_np(k), LADO)


# ---------------------------------------------------------------------
# Una corrida
# ---------------------------------------------------------------------

class Corrida:
    """Lo que comparten los métodos en una corrida: la instancia, el
    registro de las distancias calculadas y ``mejoras``, que guarda
    (distancias, menor f) cada vez que aparece una solución mejor que
    todas las anteriores."""

    def __init__(self, k: int, presupuesto: int = PRESUPUESTO) -> None:
        self.puntos, self.pesos = instancia(k)
        self.registro = Registro()
        self.agotado = por_evaluaciones(self.registro, presupuesto)
        self.mejoras: list[tuple[int, float]] = []
        self.busquedas = 0
        self.mejor: np.ndarray | None = None

    def anotar(self, z: np.ndarray, valor: float) -> None:
        """Guarda la solución si es la mejor de la corrida."""
        if not self.mejoras or valor < self.mejoras[-1][1]:
            self.mejoras.append((self.registro.evaluaciones, valor))
            self.mejor = np.array(z, dtype=float)

    def costo(self, z: np.ndarray) -> float:
        """f (ecuación 14.5) del vector de coordenadas z."""
        valor = costo(como_centros(z, P), self.puntos, self.pesos,
                      self.registro)
        self.anotar(z, valor)
        return valor

    def mejorar(self, z: np.ndarray) -> tuple[np.ndarray, float]:
        """La heurística de Cooper desde los centros de z."""
        centros, valor = cooper(como_centros(z, P), self.puntos,
                                self.pesos, self.registro)
        self.busquedas += 1
        z = como_vector(centros)
        self.anotar(z, valor)
        return z, valor


def correr_cooper(corrida: Corrida, rng: np.random.Generator) -> None:
    """Multiarranque: Cooper desde P clientes al azar, hasta agotar el
    presupuesto."""
    while not corrida.agotado(0):
        elegidos = rng.choice(N, size=P, replace=False)
        corrida.mejorar(como_vector(corrida.puntos[elegidos]))


def correr_metodo(clave: str, corrida: Corrida,
                  rng: np.random.Generator) -> None:
    """Corre una configuración hasta agotar el presupuesto."""
    mejorar = corrida.mejorar if clave.endswith("cooper") else None
    if clave == "cooper":
        correr_cooper(corrida, rng)
    elif clave.startswith("pso"):
        pso(corrida.costo, INFERIOR, SUPERIOR, TAM, corrida.agotado, rng,
            mejorar=mejorar)
    else:
        busqueda_armonica(corrida.costo, INFERIOR, SUPERIOR, HMS, HMCR,
                          PAR, ANCHO, corrida.agotado, rng,
                          mejorar=mejorar)


def muestra(mejoras: list[tuple[int, float]], presupuesto: int) -> str:
    """Menor f al llegar a cada uno de los PUNTOS cortes del
    presupuesto, separados por espacios."""
    valores, k, actual = [], 0, mejoras[0][1]
    for punto in range(1, PUNTOS + 1):
        corte = presupuesto * punto // PUNTOS
        while k < len(mejoras) and mejoras[k][0] <= corte:
            actual = mejoras[k][1]
            k += 1
        valores.append(f"{actual:.4f}")
    return " ".join(valores)


def correr(tarea: tuple[str, int, int, int]) -> list:
    """Una corrida: (configuración, instancia, semilla, presupuesto).
    Devuelve su fila del CSV."""
    clave, k, semilla, presupuesto = tarea
    corrida = Corrida(k, presupuesto)
    correr_metodo(clave, corrida, crear_generador_np(semilla))
    al_mejor, mejor = corrida.mejoras[-1]
    centros = " ".join(f"{v:.4f}" for v in corrida.mejor)
    return [clave, k, semilla, f"{mejor:.4f}",
            corrida.registro.evaluaciones, corrida.busquedas, al_mejor,
            muestra(corrida.mejoras, presupuesto), centros]


ENCABEZADO = ["configuracion", "instancia", "semilla", "mejor",
              "distancias", "busquedas", "al_mejor", "curva", "centros"]


def correr_todo(procesos: int | None) -> None:
    """Todas las corridas, en paralelo; cada una tiene su semilla, así
    que el resultado no depende del orden."""
    largas = [("pso_cooper", k, 0, LARGA * PRESUPUESTO)
              for k in INSTANCIAS]
    tareas = [(clave, k, s, PRESUPUESTO) for clave in CONFIGURACIONES
              for k in INSTANCIAS for s in SEMILLAS]
    with ProcessPoolExecutor(max_workers=procesos) as grupo:
        guardar(CSV_LARGAS, ENCABEZADO, list(grupo.map(correr, largas)))
        filas = list(grupo.map(correr, tareas, chunksize=2))
        guardar(CSV_CORRIDAS, ENCABEZADO, filas)


# ---------------------------------------------------------------------
# Tabla, cifras y figura
# ---------------------------------------------------------------------

def referencias() -> dict[int, float]:
    """Mejor valor conocido de cada instancia: el menor de todas las
    corridas, incluida la larga."""
    mejores: dict[int, float] = {}
    for f in leer(CSV_CORRIDAS) + leer(CSV_LARGAS):
        k = int(f["instancia"])
        mejores[k] = min(mejores.get(k, np.inf), float(f["mejor"]))
    return mejores


def gaps_de(clave: str) -> dict[int, list[float]]:
    """Gap de las corridas de una configuración, por instancia."""
    ref = referencias()
    gaps: dict[int, list[float]] = {k: [] for k in INSTANCIAS}
    for f in leer(CSV_CORRIDAS):
        if f["configuracion"] == clave:
            k = int(f["instancia"])
            gaps[k].append(gap(float(f["mejor"]), ref[k]))
    return gaps


def medias_de(clave: str) -> list[float]:
    """Gap promedio de una configuración en cada instancia."""
    return [statistics.fmean(g) for g in gaps_de(clave).values()]


def fila_de(clave: str) -> list:
    """Una fila de la tabla."""
    gaps = [g for lista in gaps_de(clave).values() for g in lista]
    return [TITULOS[clave], min(gaps), statistics.fmean(gaps),
            statistics.stdev(gaps), max(gaps),
            sum(1 for g in gaps if g < LLEGA)]


def escribir_tabla() -> None:
    """Una fila por configuración."""
    escribir_tabla_latex(
        carpeta_tablas(14) / "experimento.tex",
        ["Método", "Mejor", "Promedio", "Desv.", "Peor", "Llegan"],
        [fila_de(clave) for clave in CONFIGURACIONES],
        alineacion="@{}lrrrrr@{}", decimales=3, fuente=FUENTE,
        encabezado_superior=(
            r" & \multicolumn{4}{c}{\emph{Gap} (\%)} & Corridas \\"
            r" \cmidrule(lr){2-5}"))


def cifras_de_las_corridas() -> dict:
    """Lo que el texto cita de cada configuración."""
    cifras: dict[str, object] = {}
    medias = {clave: medias_de(clave) for clave in CONFIGURACIONES}
    filas = leer(CSV_CORRIDAS)
    for clave, nombre in CLAVES.items():
        fila = fila_de(clave)
        otras = [m for otra, m in medias.items() if otra != clave]
        propias = [f for f in filas if f["configuracion"] == clave]
        al_mejor = statistics.fmean(int(f["al_mejor"]) for f in propias)
        cifras |= {
            f"{nombre}Mejor": f"{fila[1]:.3f}",
            f"{nombre}Gap": f"{fila[2]:.3f}",
            f"{nombre}Desv": f"{fila[3]:.3f}",
            f"{nombre}Peor": f"{fila[4]:.3f}",
            f"{nombre}Llegan": fila[5],
            f"{nombre}GapMin": f"{min(medias[clave]):.3f}",
            f"{nombre}GapMax": f"{max(medias[clave]):.3f}",
            # búsquedas locales (Cooper) por corrida, en promedio
            f"{nombre}Busquedas": round(statistics.fmean(
                int(f["busquedas"]) for f in propias)),
            # millones de distancias gastadas al hallar la mejor
            f"{nombre}AlMejor": f"{al_mejor / 1e6:.1f}",
            # instancias en las que su promedio no es peor que el de
            # ninguna otra configuración
            f"{nombre}Gana": sum(
                1 for i, propia in enumerate(medias[clave])
                if all(propia <= otra[i] for otra in otras)),
        }
    # cuántas veces más búsquedas de Cooper hace PSO + Cooper que el
    # multiarranque, con el mismo presupuesto
    razon = cifras["PsoCoopBusquedas"] / cifras["CoopBusquedas"]
    cifras["BusquedasRazon"] = f"{razon:.1f}"
    for a, b in (("pso_cooper", "cooper"),
                 ("pso_cooper", "armonica_cooper"),
                 ("armonica_cooper", "cooper"),
                 ("armonica", "pso")):
        prueba = wilcoxon_pareado(medias[a], medias[b])
        cifras[f"{CLAVES[a]}ValorP{CLAVES[b]}"] = p_en_texto(
            prueba.valor_p)
    return cifras


def cifras_de_las_largas() -> dict:
    """Qué aporta la corrida diez veces más larga."""
    cortas: dict[int, float] = {}
    for f in leer(CSV_CORRIDAS):
        k = int(f["instancia"])
        cortas[k] = min(cortas.get(k, np.inf), float(f["mejor"]))
    largas = {int(f["instancia"]): float(f["mejor"])
              for f in leer(CSV_LARGAS)}
    ref = referencias()
    return {
        "LargaMejora": sum(1 for k in ref
                           if gap(cortas[k], largas[k]) >= LLEGA),
        "RefUno": f"{ref[1]:.1f}", "RefDos": f"{ref[2]:.1f}",
        "RefTres": f"{ref[3]:.1f}",
    }


def curva_media(clave: str) -> list[float]:
    """Gap promedio de las corridas de una configuración en cada uno
    de los PUNTOS cortes del presupuesto."""
    ref = referencias()
    curvas = [[gap(float(v), ref[int(f["instancia"])])
               for v in f["curva"].split()]
              for f in leer(CSV_CORRIDAS) if f["configuracion"] == clave]
    return [statistics.fmean(columna) for columna in zip(*curvas)]


def mejor_solucion(k: int = 1) -> np.ndarray:
    """Centros de la mejor solución conocida de la instancia k."""
    filas = [f for f in leer(CSV_CORRIDAS) + leer(CSV_LARGAS)
             if int(f["instancia"]) == k]
    fila = min(filas, key=lambda f: float(f["mejor"]))
    return como_centros(np.array(fila["centros"].split(), float), P)


def dibujar() -> None:
    """(a) La mejor solución conocida de la instancia 1; (b) gap
    promedio de las corridas de cada configuración."""
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, (izq, der) = plt.subplots(1, 2, figsize=(ancho, 0.47 * ancho))
    puntos, pesos = instancia(1)
    centros = mejor_solucion(1)
    cercano, _ = asignar(centros, puntos, pesos)
    for j, (x, y) in enumerate(puntos):
        cx, cy = centros[cercano[j]]
        izq.plot([x, cx], [y, cy], "-", color="0.75", linewidth=0.4)
    izq.scatter(puntos[:, 0], puntos[:, 1], s=2.0 * pesos, color="0.35",
                linewidths=0, zorder=2)
    izq.plot(centros[:, 0], centros[:, 1], "s", color="black",
             markersize=4, markerfacecolor="white", zorder=3)
    # un margen para que no se corten los clientes del borde
    izq.set_xlim(-2, LADO + 2)
    izq.set_ylim(-2, LADO + 2)
    izq.set_aspect("equal")
    izq.set_title("(a) Mejor solución conocida, instancia 1", fontsize=8)
    millones = [PRESUPUESTO * p / PUNTOS / 1e6
                for p in range(1, PUNTOS + 1)]
    estilos = {"pso": ("0.55", "-"), "armonica": ("0.55", "--"),
               "cooper": ("black", ":"), "pso_cooper": ("black", "-"),
               "armonica_cooper": ("black", "--")}
    for clave, (color, trazo) in estilos.items():
        der.plot(millones, curva_media(clave), trazo, color=color,
                 linewidth=1.0, label=TITULOS[clave])
    der.set_yscale("log")
    der.set_title("(b) Promedio de las corridas", fontsize=8)
    der.set_xlabel("Distancias calculadas (millones)")
    der.set_ylabel(r"$\it{Gap}$ (%)")
    # la leyenda va debajo de los dos paneles: dentro de (b) tapaba
    # las curvas
    figura.legend(*der.get_legend_handles_labels(), frameon=False,
                  loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3,
                  fontsize=7)
    guardar_figura(figura, carpeta_figuras(14) / "experimento.pdf")


def main() -> None:
    """Sin opciones, corre todo y rehace las salidas; con
    --solo-tablas, solo rehace las salidas desde los CSV."""
    procesos = None
    if "--procesos" in sys.argv:
        procesos = int(sys.argv[sys.argv.index("--procesos") + 1])
    if "--solo-tablas" not in sys.argv:
        correr_todo(procesos)
    cifras: dict[str, object] = {
        "N": N, "Grupos": GRUPOS, "P": P, "Lado": int(LADO),
        "Dimension": 2 * P, "Instancias": len(INSTANCIAS),
        "Semillas": len(SEMILLAS),
        "Corridas": len(INSTANCIAS) * len(SEMILLAS),
        "Millones": PRESUPUESTO // 1_000_000,
        "Evaluaciones": PRESUPUESTO // (N * P),
        "Tam": TAM, "Omega": f"{OMEGA:.4f}", "Phi": f"{PHI:.4f}",
        "Hms": HMS, "Hmcr": f"{HMCR:g}", "Par": f"{PAR:g}",
        "Ancho": f"{100 * ANCHO:g}", "Larga": LARGA,
        "Llega": f"{LLEGA:g}",
    }
    cifras |= cifras_de_las_corridas()
    cifras |= cifras_de_las_largas()
    escribir_tabla()
    dibujar()
    # macros \cifraPsoExp...: el prefijo evita choques entre capítulos
    cifras = {f"PsoExp{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(14) / "experimento_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
