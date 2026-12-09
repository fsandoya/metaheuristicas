"""Datos del ejercicio de secuenciación en una máquina (sección 10.7).

Seis trabajos con tiempo de proceso, fecha de entrega, peso y tiempos
de preparación que dependen del trabajo anterior. Se minimiza la
tardanza ponderada. Son los datos de la sección 4.4.6 de la 2.ª
edición (la diagonal de la matriz de preparación no se usa).

Genera tablas/cap10/ej_maquina.tex y tablas/cap10/maquina_cifras.tex.
Uso, desde la carpeta codigo/:  python -m cap10.ejercicio_maquina
"""

from __future__ import annotations

from collections.abc import Sequence

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas

PROCESO = [5, 8, 2, 6, 10, 3]
ENTREGA = [9, 10, 16, 7, 20, 23]
PESO = [1, 1.5, 1, 1, 3, 1.2]
# PREPARACION[i][j]: tiempo de preparar la máquina para el trabajo
# j + 1 cuando el anterior fue el i + 1
PREPARACION = [
    [0, 1, 1, 0, 0, 0],
    [3, 0, 1, 2, 1, 0],
    [1, 1, 0, 1, 0, 0],
    [0, 1, 3, 0, 1, 4],
    [2, 1, 0, 0, 0, 1],
    [1, 0, 0, 1, 1, 0],
]
REFERENCIA = (2, 1, 3, 6, 5, 4)  # secuencia para comprobar la función
FUENTE = "cap10/ejercicio_maquina.py"


def tardanza_ponderada(secuencia: Sequence[int]) -> float:
    """Suma de peso por tardanza de los trabajos (numerados desde 1)
    en el orden dado. El primero no tiene tiempo de preparación."""
    reloj, total, anterior = 0, 0.0, None
    for trabajo in secuencia:
        j = trabajo - 1
        if anterior is not None:
            reloj += PREPARACION[anterior][j]
        reloj += PROCESO[j]
        total += PESO[j] * max(0, reloj - ENTREGA[j])
        anterior = j
    return total


def main() -> None:
    n = len(PROCESO)
    filas = [[j + 1, PROCESO[j], ENTREGA[j], f"{PESO[j]:g}",
              *["--" if i == j else PREPARACION[j][i] for i in range(n)]]
             for j in range(n)]
    escribir_tabla_latex(
        carpeta_tablas(10) / "ej_maquina.tex",
        ["Trabajo", r"\(p_j\)", r"\(d_j\)", r"\(w_j\)",
         *[str(i + 1) for i in range(n)]],
        filas, alineacion="@{}cccc@{\\qquad}" + "c" * n + "@{}",
        fuente=FUENTE,
        encabezado_superior=(
            rf" & & & & \multicolumn{{{n}}}{{c}}{{Preparación antes"
            rf" del trabajo}} \\ \cmidrule(l){{5-{4 + n}}}"))
    cifras = {
        "RecMaquinaReferencia": ", ".join(map(str, REFERENCIA)),
        "RecMaquinaValor": f"{tardanza_ponderada(REFERENCIA):g}",
        "RecMaquinaTrabajos": n,
    }
    escribir_cifras_latex(carpeta_tablas(10) / "maquina_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
