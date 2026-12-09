"""Probabilidad de éxito del multiarranque (sección 8.2).

En las nueve ciudades del capítulo 4, el descenso 2-opt con primera
mejora (capítulo 7) parte de un ciclo al azar que empieza en Quito.
El script cuenta, entre los 8! ciclos posibles, la proporción p de los
que llevan al óptimo; con ella, I arranques independientes llegan al
óptimo con probabilidad 1 - (1 - p)^I. Escribe las cifras del texto
en tablas/cap08/multiarranque_cifras.tex. No usa aleatoriedad: la
comprobación por simulación es el Ejercicio 8.13, cuya solución
reutiliza piezas_multiarranque y probabilidad_exito.
Uso, desde la carpeta codigo/:  python -m cap08.ejemplo_multiarranque
"""

from __future__ import annotations

import math
from itertools import permutations

from cap04.datos import ciudades_ecuador
from mh.busqueda_local import descenso
from mh.experimentos import escribir_cifras_latex
from mh.rutas import carpeta_tablas
from mh.tsp import held_karp, longitud_ciclo, vecindad_2opt

EPSILON = 0.01  # probabilidad de fallar que se acepta
INICIO = 0  # Quito, como en el capítulo 7
FUENTE = "cap08/ejemplo_multiarranque.py (sin aleatoriedad)"


def piezas_multiarranque() -> tuple:
    """Óptimo, evaluación, descenso 2-opt con primera mejora y generador
    de ciclos al azar que empiezan en Quito, en las nueve ciudades."""
    _, _, c = ciudades_ecuador()
    n = len(c)
    _, optimo = held_karp(c)
    vecindad = vecindad_2opt(c)

    def mejorar(ciclo, valor):
        return descenso(ciclo, valor, vecindad, "primera")

    def evaluar(ciclo):
        return longitud_ciclo(ciclo, c)

    def generar(rng):
        resto = list(range(1, n))
        rng.shuffle(resto)
        return [INICIO, *resto]

    return optimo, evaluar, mejorar, generar, n


def probabilidad_exito() -> tuple[int, int]:
    """Ciclos desde los que el descenso llega al óptimo, y total."""
    optimo, evaluar, mejorar, _, n = piezas_multiarranque()
    ciclos = [[INICIO, *resto] for resto in permutations(range(1, n))]
    exitos = sum(1 for ciclo in ciclos
                 if mejorar(ciclo, evaluar(ciclo))[1] == optimo)
    return exitos, len(ciclos)


def main() -> None:
    optimo = piezas_multiarranque()[0]
    exitos, total = probabilidad_exito()
    p = exitos / total
    cifras = {
        "MaCiclos": total,
        "MaExitos": exitos,
        "MaP": p,
        "MaEsperados": 1 / p,
        "MaEpsilon": f"{EPSILON:g}",
        "MaNecesarios": math.ceil(math.log(EPSILON) / math.log(1 - p)),
        "MaOptimo": optimo,
    }
    # macros \cifraGr...: el prefijo evita choques con otros capítulos
    cifras = {f"Gr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(8) / "multiarranque_cifras.tex",
                          cifras, decimales=3, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
