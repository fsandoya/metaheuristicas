"""Ejemplos de las secciones 3.2, 3.3 y 3.6 con el TSP.

- sección 3.2: verificación de certificados del TSP de decisión;
- Algoritmo 3.1: reducción del ciclo hamiltoniano al TSP de decisión
  (la usan las pruebas; el texto no muestra el código);
- Algoritmo 3.4: la tabla de Held y Karp del TSP de cinco ciudades y
  el número de valores H(S, j) con 30 ciudades.

Escribe en tablas/cap03/ los archivos held_karp_tsp5.tex y
decision_cifras.tex. No hay aleatoriedad. Uso, desde la carpeta
codigo/:  python -m cap03.decision
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

from cap01.explosion import numero_latex
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.grafos import Red
from mh.instancias import leer_tsplib
from mh.rutas import INSTANCIAS, carpeta_tablas
from mh.tsp import (
    ciclo_canonico,
    enumerar_ciclos,
    held_karp,
    longitud_ciclo,
)

Numero = int | float
Matriz = Sequence[Sequence[Numero]]
FUENTE = "cap03/decision.py (sin aleatoriedad)"
RUTA_TSP5 = INSTANCIAS / "libro" / "tsp5_cap01.tsp"
CIUDADES_MEMORIA = 30  # la frase sobre la memoria de Held-Karp


def decidir_tsp(distancias: Matriz, umbral: Numero) -> bool:
    """TSP de decisión por enumeración: ¿hay un ciclo <= umbral?

    Es exponencial: solo sirve para instancias muy pequeñas.
    """
    return any(longitud_ciclo(ciclo, distancias) <= umbral
               for ciclo in enumerar_ciclos(len(distancias)))


# [verificador_ini]
def verificar_tsp(
    distancias: Matriz, umbral: Numero, certificado: Sequence[int]
) -> bool:
    """Verifica un certificado del TSP de decisión (sección 3.2).

    El certificado es una sucesión de ciudades. Responde True si es un
    ciclo hamiltoniano de longitud <= umbral. Tiempo O(n).
    """
    n = len(distancias)
    if len(certificado) != n:  # debe tener las n ciudades
        return False
    visitada = [False] * n
    for ciudad in certificado:  # cada ciudad, una sola vez
        if not 0 <= ciudad < n or visitada[ciudad]:
            return False
        visitada[ciudad] = True
    return longitud_ciclo(certificado, distancias) <= umbral
# [verificador_fin]


def reducir_hamilton_a_tsp(
    red: Red, costo_sin_arista: Numero = 2
) -> tuple[list[list[Numero]], int]:
    """Reduce el ciclo hamiltoniano al TSP de decisión (Algoritmo 3.1).

    Devuelve la matriz c y el umbral n. Con costo_sin_arista = 2,
    la red tiene un ciclo hamiltoniano si y solo si hay un ciclo de
    longitud <= n. Tiempo O(n^2).
    """
    n = red.n
    c = [[0] * n for _ in range(n)]
    for i in range(n):  # línea 1: cada par i != j
        for j in range(n):
            if i != j:
                c[i][j] = 1 if j in red.ady[i] else costo_sin_arista  # 2
    return c, n  # líneas 3 y 4


def letras(ciclo: Sequence[int]) -> str:
    """Ciclo con las letras del capítulo 1: [0, 3, 1] -> "A-D-B-A"."""
    nombres = [chr(ord("A") + c) for c in ciclo]
    return "-".join(nombres + nombres[:1])


def datos_tsp5() -> dict[str, object]:
    """Distancias, óptimo y ciclo óptimo del TSP de cinco ciudades."""
    distancias = leer_tsplib(RUTA_TSP5).distancias.tolist()
    ciclo, valor = held_karp(distancias)
    assert valor == min(longitud_ciclo(c, distancias)
                        for c in enumerar_ciclos(len(distancias)))
    return {"distancias": distancias, "optimo": valor,
            "ciclo": ciclo_canonico(ciclo)}  # como en el capítulo 1


def celda_held_karp(valor: Numero, anterior: int) -> str:
    """Celda H(S, j) con la ciudad anterior a j como subíndice."""
    return rf"\({valor}_{{\mathrm{{{chr(ord('A') + anterior)}}}}}\)"


def tabla_held_karp(distancias: Matriz) -> dict[str, object]:
    """La tabla H(S, j) del Algoritmo 3.4 en el TSP de cinco ciudades.

    Una fila por conjunto S de {B, C, D, E}, de menor a mayor tamaño, y
    una columna por ciudad final j. La última fila suma el regreso a A.
    """
    tablas: dict = {}
    ciclo, valor = held_karp(distancias, tablas)
    H, pred, n = tablas["H"], tablas["pred"], len(distancias)
    filas = []
    for tamano in range(1, n):
        for S in combinations(range(1, n), tamano):
            mascara = sum(1 << k for k in S)
            filas.append([
                r"\{" + ", ".join(chr(ord("A") + k) for k in S) + r"\}",
                *[celda_held_karp(H[(mascara, j)], pred[(mascara, j)])
                  if j in S else "--" for j in range(1, n)]])
    todas = (1 << n) - 2
    cierre = [H[(todas, j)] + distancias[j][0] for j in range(1, n)]
    filas.append([r"\(+\,c_{j\mathrm{A}}\)", *cierre])
    escribir_tabla_latex(
        carpeta_tablas(3) / "held_karp_tsp5.tex",
        [r"\(S\)", *[rf"\(j = \mathrm{{{chr(ord('A') + j)}}}\)"
                    for j in range(1, n)]],
        filas, alineacion="@{}l" + "r" * (n - 1) + "@{}",
        fuente=FUENTE)
    return {"estados": sum(len(f) - 1 - f.count("--")
                           for f in filas[:-1]),
            "ultima": chr(ord("A") + ciclo[-1]), "valor": valor}


def estados_held_karp(n: int) -> int:
    """Pares (S, j) con j en S de la tabla H con n ciudades:
    (n - 1) 2^(n - 2)."""
    return (n - 1) * 2 ** (n - 2)


def main() -> None:
    datos = datos_tsp5()
    held_karp_tsp5 = tabla_held_karp(datos["distancias"])
    cifras = {
        "BinOptimo": datos["optimo"],
        "BinCiclo": letras(datos["ciclo"]),
        "HkEstados": held_karp_tsp5["estados"],
        "HkUltima": held_karp_tsp5["ultima"],
        "HkEstadosTreinta": numero_latex(
            estados_held_karp(CIUDADES_MEMORIA)),
    }
    escribir_cifras_latex(carpeta_tablas(3) / "decision_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
