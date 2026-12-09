"""matplotlib: la figura de un descenso 2-opt (sección A.2, Figura A.1).

Corre el descenso con primera mejora del capítulo 7 en eil51, desde un
ciclo al azar (semilla 1), y dibuja la longitud del ciclo frente al
número de evaluaciones de Δf, con el óptimo como referencia.

Uso, desde la carpeta codigo/:  python -m apA.figura_descenso
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from apA import FIGURAS, TABLAS
from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso
from mh.experimentos import escribir_cifras_latex, gap
from mh.graficos import CM, estilo_libro
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.rutas import INSTANCIAS
from mh.tsp import ciclo_aleatorio, longitud_ciclo, vecindad_2opt

SEMILLA = 1


def trayectoria(semilla: int) -> tuple[list[int], list[int], int]:
    """Evaluaciones y longitudes después de cada movimiento del
    descenso, empezando por el ciclo al azar, y el óptimo de eil51."""
    carpeta = INSTANCIAS / "tsplib"
    d = leer_tsplib(carpeta / "eil51.tsp").distancias
    optimo = leer_optimos_tsplib(carpeta / "bestSolutions.txt")["eil51"]
    ciclo = ciclo_aleatorio(len(d), crear_generador(semilla))
    valor = longitud_ciclo(ciclo, d)
    registro = Registro()
    descenso(ciclo, valor, vecindad_2opt(d), "primera", registro)
    evaluaciones = [0] + [paso[4] for paso in registro.pasos]
    longitudes = [valor] + [paso[3] for paso in registro.pasos]
    return evaluaciones, longitudes, optimo


# [figura_ini]
def dibujar(evaluaciones: list[int], longitudes: list[int],
            optimo: int, ruta: Path) -> None:
    """Longitud del ciclo frente a las evaluaciones de Δf."""
    estilo_libro()  # tipografía con serifa y tamaños del libro
    figura, ejes = plt.subplots(figsize=(12.8 * CM, 5.2 * CM))
    ejes.step(evaluaciones, longitudes, where="post", color="black",
              label="descenso 2-opt")
    ejes.axhline(optimo, color="0.55", linestyle="--", label="óptimo")
    ejes.set_xlabel(r"Evaluaciones de $\Delta f$")
    ejes.set_ylabel("Longitud del ciclo")
    ejes.legend(frameon=False)
    figura.savefig(ruta, metadata={"CreationDate": None})  # PDF
    plt.close(figura)
# [figura_fin]


def main() -> None:
    evaluaciones, longitudes, optimo = trayectoria(SEMILLA)
    FIGURAS.mkdir(parents=True, exist_ok=True)
    dibujar(evaluaciones, longitudes, optimo,
            FIGURAS / "descenso_eil51.pdf")
    escribir_cifras_latex(
        TABLAS / "descenso_cifras.tex",
        {
            "ApDescensoInicial": longitudes[0],
            "ApDescensoFinal": longitudes[-1],
            "ApDescensoMovimientos": len(longitudes) - 1,
            "ApDescensoEvaluaciones": evaluaciones[-1],
            "ApDescensoGap": gap(longitudes[-1], optimo),
            "ApDescensoOptimo": optimo,
        },
        decimales=1,
        fuente=f"apA/figura_descenso.py (semilla {SEMILLA})",
    )
    print(f"{longitudes[0]} -> {longitudes[-1]} (óptimo {optimo}) en "
          f"{len(longitudes) - 1} movimientos y {evaluaciones[-1]} "
          "evaluaciones")


if __name__ == "__main__":
    main()
