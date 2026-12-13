"""La heurística NEH en los cinco trabajos del capítulo 4 (sección 6.7).

Usa la instancia de cinco trabajos y cinco máquinas del capítulo 4
(instancias/libro/fssp5x5_libro.txt) y genera:

- tablas/cap06/traza_neh.tex: cada inserción, con el makespan parcial
  de cada posición;
- tablas/cap06/neh_cifras.tex: las cifras que cita el texto.

Los trabajos se numeran desde 1 en el texto. No hay aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap06.ejemplo_neh
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.flowshop import makespan, neh
from mh.instancias import leer_flowshop_simple
from mh.rutas import INSTANCIAS, carpeta_tablas

FUENTE = "cap06/ejemplo_neh.py (sin aleatoriedad)"
RUTA = INSTANCIAS / "libro" / "fssp5x5_libro.txt"


def secuencia_texto(secuencia: Sequence[int]) -> str:
    """[2, 1, 0] -> 3-2-1 (trabajos numerados desde 1)."""
    return "-".join(str(j + 1) for j in secuencia)


def main() -> None:
    p = leer_flowshop_simple(RUTA).tiempos
    m, n = len(p), len(p[0])
    total = [sum(p[i][j] for i in range(m)) for j in range(n)]
    orden = sorted(range(n), key=lambda j: (-total[j], j))
    traza: list = []
    secuencia = neh(p, traza)
    parcial = [orden[0]]
    filas = []
    for paso, (j, valores, k) in enumerate(traza, start=2):
        parcial = parcial[:k] + [j] + parcial[k:]
        valores_texto = ", ".join(
            rf"\textbf{{{v}}}" if pos == k else str(v)
            for pos, v in enumerate(valores))
        filas.append([paso, j + 1, valores_texto,
                      secuencia_texto(parcial), valores[k]])
    assert parcial == secuencia
    escribir_tabla_latex(
        carpeta_tablas(6) / "traza_neh.tex",
        ["Paso", "Trabajo", r"\emph{Makespan} en cada posición",
         "Secuencia parcial", r"\(\Cmax\)"], filas,
        alineacion="@{}cclcr@{}", fuente=FUENTE)
    todos = [makespan(s, p) for s in permutations(range(n))]
    evaluaciones = sum(len(valores) for _, valores, _ in traza)
    cifras = {
        "NehTotales": ", ".join(str(t) for t in total),
        "NehOrden": secuencia_texto(orden),
        "NehPrimero": orden[0] + 1,
        "NehSegundo": orden[1] + 1,
        "NehSecuencia": secuencia_texto(secuencia),
        "NehCmax": makespan(secuencia, p),
        "NehOptimo": min(todos),
        "NehSecuencias": len(todos),
        "NehEvaluaciones": evaluaciones,
        "NehPeor": max(todos),
    }
    escribir_cifras_latex(carpeta_tablas(6) / "neh_cifras.tex", cifras,
                          fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
