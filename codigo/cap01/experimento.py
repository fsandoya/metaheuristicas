"""Experimento del capítulo 1: intensificación frente a diversificación.

Compara tres valores del límite L del Algoritmo 1.3 en dos instancias:

- L = 0: búsqueda aleatoria pura (solo diversifica);
- L = infinito: búsqueda local estocástica (solo intensifica);
- L = 2 |N|: reinicia tras 2 |N| evaluaciones seguidas sin mejora,
  donde |N| = n(n-3)/2 es el número de vecinos de un ciclo.

Instancias: "azar10", 10 puntos al azar en [0, 100]^2 con distancias
EUC_2D (óptimo calculado por enumeración), y eil51 de TSPLIB (óptimo
426, según bestSolutions.txt). Diez corridas por combinación, con las
semillas 1 a 10. Escribe tablas/cap01/experimento.tex,
tablas/cap01/experimento_cifras.tex (cifras citadas en el texto) y
figuras/cap01/convergencia.pdf.

Uso, desde la carpeta codigo/:  python -m cap01.experimento
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

from cap01.busqueda import busqueda_local_estocastica
from mh.aleatorio import crear_generador, semillas_corridas
from mh.distancias import matriz_distancias
from mh.experimentos import (
    entero_latex,
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    resumir,
)
from mh.graficos import crear_paneles, estilo_libro, guardar_figura
from mh.instancias import generar_puntos, leer_tsplib
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import ciclo_aleatorio, ciclo_optimo_enumeracion

SEMILLA_INSTANCIA = 10  # puntos de la instancia azar10
SEMILLAS = semillas_corridas(10, semilla_base=1)
# Claves de las macros \cifra... que cita el texto
CLAVE_CASO = {"azar10": "Azar", "eil51": "Eil"}
CLAVE_LIMITE = ("Cero", "Inf", "Dos")  # L = 0, infinito, 2 |N|


@dataclass
class Caso:
    """Una instancia del experimento con su óptimo y su presupuesto."""

    nombre: str
    distancias: list[list[int]]
    optimo: int
    presupuesto: int


def leer_mejores_conocidos() -> dict[str, int]:
    """Valores óptimos de TSPLIB ("nombre : valor" por línea)."""
    ruta = INSTANCIAS / "tsplib" / "bestSolutions.txt"
    valores = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if ":" in linea:
            nombre, valor = linea.split(":")
            valores[nombre.strip()] = int(valor.split()[0])
    return valores


def casos() -> list[Caso]:
    """Las dos instancias del experimento."""
    puntos = generar_puntos(10, SEMILLA_INSTANCIA)
    d10 = matriz_distancias(puntos, "EUC_2D").tolist()
    _, optimo10 = ciclo_optimo_enumeracion(d10)
    eil51 = leer_tsplib(INSTANCIAS / "tsplib" / "eil51.tsp")
    return [
        Caso("azar10", d10, optimo10, 3_000),
        Caso("eil51", eil51.distancias.tolist(),
             leer_mejores_conocidos()["eil51"], 200_000),
    ]


def limites(n: int) -> list[tuple[str, int | None]]:
    """Los tres valores de L, con su rótulo para la tabla."""
    vecinos = n * (n - 3) // 2
    return [
        ("0", 0),
        (r"\(\infty\)", None),
        (entero_latex(2 * vecinos), 2 * vecinos),
    ]


def correr(caso: Caso, limite: int | None) -> list[list[int]]:
    """Diez corridas; devuelve la historia de cada una."""
    historias = []
    for semilla in SEMILLAS:
        rng = crear_generador(semilla)
        x0 = ciclo_aleatorio(len(caso.distancias), rng)
        resultado = busqueda_local_estocastica(
            caso.distancias, x0, caso.presupuesto, limite, rng)
        historias.append(resultado.historia)
    return historias


def evaluacion_del_mejor(historia: list[int]) -> int:
    """Número de la evaluación en que apareció el mejor valor final."""
    return historia.index(historia[-1]) + 1


def fila_resumen(caso: Caso, rotulo: str, historias) -> list[object]:
    """Fila de la tabla de resultados."""
    finales = [h[-1] for h in historias]
    r = resumir(finales, caso.optimo)
    exitos = sum(f == caso.optimo for f in finales)
    evals = statistics.fmean(evaluacion_del_mejor(h) for h in historias)
    return [caso.nombre, rotulo, int(r.mejor), r.promedio, r.desviacion,
            r.gap_mejor, r.gap_promedio, f"{exitos}/10",
            round(evals)]


def dibujar(curvas: dict) -> None:
    """Gap promedio del mejor valor frente a las evaluaciones."""
    estilo_libro()
    figura, paneles = crear_paneles(2)
    estilos = {"0": ":", r"\(\infty\)": "--"}
    etiquetas = {"0": "$L = 0$", r"\(\infty\)": r"$L = \infty$"}
    for panel, (nombre, series) in zip(paneles, curvas.items()):
        for rotulo, (xs, ys) in series.items():
            etiqueta = etiquetas.get(rotulo, r"$L = 2\,|N|$")
            panel.plot(xs, ys, estilos.get(rotulo, "-"), color="black",
                       linewidth=0.9, label=etiqueta)
        panel.set_xscale("log")
        panel.set_yscale("log")
        panel.set_title(nombre)
        panel.set_xlabel("Evaluaciones de $f$")
    paneles[0].set_ylabel(r"$\mathit{Gap}$ promedio (%)")
    paneles[0].legend(frameon=False)
    guardar_figura(figura, carpeta_figuras(1) / "convergencia.pdf")


def curva_promedio(caso: Caso, historias) -> tuple[list, list]:
    """Gap promedio en puntos espaciados en escala logarítmica."""
    puntos = sorted({min(caso.presupuesto, round(1.2**k))
                     for k in range(200)})
    ys = [
        statistics.fmean(gap(h[e - 1], caso.optimo) for h in historias)
        for e in puntos
    ]
    # El gap 0 no cabe en escala logarítmica: se corta la curva.
    validos = [(e, y) for e, y in zip(puntos, ys) if y > 0]
    return [e for e, _ in validos], [y for _, y in validos]


def encabezado(arriba: str, abajo: str) -> str:
    """Encabezado de tabla en dos líneas, alineado a la derecha."""
    return rf"\shortstack[r]{{{arriba}\\{abajo}}}"


def cifras_del_caso(caso: Caso, filas_caso: list[list]) -> dict:
    """Cifras de un caso que el texto cita con macros \\cifra..."""
    clave = CLAVE_CASO[caso.nombre]
    cifras: dict[str, object] = {
        f"Optimo{clave}": caso.optimo,
        f"Presupuesto{clave}": caso.presupuesto,
        f"Limite{clave}": filas_caso[-1][1],
    }
    for sufijo, fila in zip(CLAVE_LIMITE, filas_caso):
        prefijo = clave + sufijo
        cifras[prefijo + "Mejor"] = fila[2]
        cifras[prefijo + "GapProm"] = fila[6]
        cifras[prefijo + "Optimos"] = fila[7].split("/")[0]
        cifras[prefijo + "Eval"] = fila[8]
    return cifras


def main() -> None:
    print("Semillas de las corridas:", SEMILLAS)
    print("Semilla de la instancia azar10:", SEMILLA_INSTANCIA)
    filas, curvas, cifras = [], {}, {}
    for caso in casos():
        print(f"{caso.nombre}: óptimo {caso.optimo}, "
              f"presupuesto {caso.presupuesto}")
        curvas[caso.nombre] = {}
        filas_caso = []
        for rotulo, limite in limites(len(caso.distancias)):
            historias = correr(caso, limite)
            filas_caso.append(fila_resumen(caso, rotulo, historias))
            curvas[caso.nombre][rotulo] = curva_promedio(caso, historias)
            print("  ", filas_caso[-1])
        filas += filas_caso
        cifras.update(cifras_del_caso(caso, filas_caso))
    escribir_tabla_latex(
        carpeta_tablas(1) / "experimento.tex",
        ["Instancia", r"\(L\)", "Mejor", "Promedio",
         encabezado("Desv.", "est."),
         encabezado(r"\emph{Gap}", r"mejor (\%)"),
         encabezado(r"\emph{Gap}", r"prom. (\%)"), "Óptimos",
         encabezado("Eval. del", "mejor")],
        filas,
        alineacion="lrrrrrrrr",
        fuente=f"cap01/experimento.py, semillas {SEMILLAS[0]}-"
               f"{SEMILLAS[-1]}, instancia azar10 con semilla "
               f"{SEMILLA_INSTANCIA}",
    )
    escribir_cifras_latex(
        carpeta_tablas(1) / "experimento_cifras.tex",
        cifras,
        fuente=f"cap01/experimento.py, semillas {SEMILLAS[0]}-"
               f"{SEMILLAS[-1]}",
    )
    dibujar(curvas)


if __name__ == "__main__":
    main()
