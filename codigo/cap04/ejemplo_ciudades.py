"""Tres problemas sobre las nueve ciudades de Ecuador (capítulo 4).

Con las distancias por carretera del cuadro del MTOP entre las nueve
ciudades de ``ecuador9.red`` genera:

- tablas/cap04/matriz_ciudades.tex: la matriz completa, en km, con
  las distancias de a lo sumo RADIO km en negrita (sección 4.2);
- tablas/cap04/ciudades_cifras.tex: las cifras que cita el texto
  sobre el recubrimiento (4.2), la diversidad máxima (4.5) y el
  agente viajero (4.6);
- figuras/cap04/ciudades.pdf: las tres soluciones óptimas.

Todo se resuelve por enumeración o con el algoritmo de Held y Karp.
Las ciudades se numeran desde 1 en el texto. No hay aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap04.ejemplo_ciudades
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations
from math import comb, factorial

from cap04.datos import ciudades_ecuador
from mh.conjuntos import (
    es_particion,
    es_recubrimiento,
    matriz_cobertura,
    optimo_enumeracion,
)
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.grafos import leer_red
from mh.graficos import (
    crear_paneles,
    dibujar_red,
    estilo_libro,
    guardar_figura,
)
from mh.mdp import dispersion, diversidad, mdp_enumeracion
from mh.recorridos import ciclos_hamiltonianos
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import held_karp, longitud_ciclo

FUENTE = "cap04/ejemplo_ciudades.py (sin aleatoriedad)"
RADIO = 200  # km: distancia máxima a un centro (sección 4.2)
RADIO_MAYOR = 250  # km: para comparar
M_DIVERSIDAD = 4  # ciudades que se eligen en el MDP (sección 4.5)


def conjunto_texto(elegidas: Sequence[int], nombres: list[str]) -> str:
    """{Riobamba, Guayaquil, Loja} para LaTeX."""
    return r"\{" + ", ".join(nombres[k] for k in elegidas) + r"\}"


def ciclo_texto(ciclo: Sequence[int], nombres: list[str]) -> str:
    """Quito-Riobamba-...-Quito."""
    return "-".join(nombres[k] for k in [*ciclo, ciclo[0]])


def escribir_matriz(nombres: list[str], c: list[list[int]]) -> None:
    """Matriz de distancias; en negrita las de a lo sumo RADIO km."""
    filas = []
    for i, nombre in enumerate(nombres):
        celdas = [rf"\textbf{{{cij}}}" if 0 < cij <= RADIO else cij
                  for cij in c[i]]
        filas.append([f"{i + 1} {nombre}", *celdas])
    escribir_tabla_latex(
        carpeta_tablas(4) / "matriz_ciudades.tex",
        ["", *[str(k + 1) for k in range(len(nombres))]], filas,
        alineacion="@{}l" + "r" * len(nombres) + "@{}", fuente=FUENTE)


def recubrimiento(c: list[list[int]], radio: int) -> tuple:
    """Mínimo número de centros a lo sumo a ``radio`` km de cada
    ciudad: recubrimiento con costo 1 por centro."""
    a = matriz_cobertura(c, radio)
    optimos, valor = optimo_enumeracion(a, [1] * len(c),
                                        es_recubrimiento)
    elegidos = [[j for j, xj in enumerate(x) if xj] for x in optimos]
    particiones = sum(1 for x in optimos if es_particion(x, a))
    return elegidos, int(valor), particiones


def suma_al_centro(centros: Sequence[int], c: list[list[int]]) -> int:
    """Suma de la distancia de cada ciudad a su centro más cercano:
    desempata las soluciones con el mismo número de centros."""
    return sum(min(c[i][j] for j in centros) for i in range(len(c)))


def mejor_ciclo_red() -> int:
    """Longitud del ciclo hamiltoniano más corto de la red de fibra
    del capítulo 2 (solo usa sus 15 enlaces)."""
    red = leer_red(INSTANCIAS / "libro" / "ecuador9.red")
    return min(sum(red.ady[a][b] for a, b in zip(ciclo,
                                                 [*ciclo[1:], ciclo[0]]))
               for ciclo in ciclos_hamiltonianos(red))


def marcar_centros(ejes, posiciones, centros: Sequence[int]) -> None:
    """Recuadro grueso sobre los vértices elegidos como centros."""
    for k in centros:
        x, y = posiciones[k]
        ejes.text(x, y, str(k + 1), fontsize=7, ha="center",
                  va="center", zorder=4,
                  bbox={"boxstyle": "square,pad=0.5",
                        "facecolor": "0.85", "edgecolor": "black",
                        "linewidth": 1.2})


def dibujar(posiciones, c, centros, diverso, ciclo) -> None:
    """(a) recubrimiento; (b) diversidad máxima; (c) agente viajero."""
    estilo_libro()
    figura, ejes = crear_paneles(3, proporcion=0.72)
    cercano = [min(centros, key=lambda j: c[i][j])
               for i in range(len(c))]
    asignadas = [(i, cercano[i]) for i in range(len(c))
                 if i != cercano[i]]
    pares = list(combinations(diverso, 2))
    tramos = list(zip(ciclo, [*ciclo[1:], ciclo[0]]))
    for panel, aristas, titulo in (
        (ejes[0], asignadas, f"(a) Recubrimiento, {RADIO} km"),
        (ejes[1], pares, f"(b) Diversidad, $m = {M_DIVERSIDAD}$"),
        (ejes[2], tramos, "(c) Agente viajero"),
    ):
        dibujar_red(panel, posiciones, aristas, resaltadas=aristas)
        panel.set_title(titulo, fontsize=8)
    marcar_centros(ejes[0], posiciones, centros)
    marcar_centros(ejes[1], posiciones, diverso)
    guardar_figura(figura, carpeta_figuras(4) / "ciudades.pdf")


def main() -> None:
    nombres, posiciones, c = ciudades_ecuador()
    escribir_matriz(nombres, c)
    simetrica = all(c[i][j] == c[j][i] for i, j
                    in combinations(range(len(c)), 2))
    assert simetrica
    centros, num_centros, particiones = recubrimiento(c, RADIO)
    centros_mayor, num_mayor, _ = recubrimiento(c, RADIO_MAYOR)
    diverso, valor_div = mdp_enumeracion(c, M_DIVERSIDAD)
    disperso, valor_disp = mdp_enumeracion(c, M_DIVERSIDAD,
                                           dispersion)
    ciclo, km = held_karp(c)
    assert km == longitud_ciclo(ciclo, c)
    figura_centros = min(centros, key=lambda s: suma_al_centro(s, c))
    dibujar(posiciones, c, figura_centros, diverso, ciclo)
    n = len(c)
    cifras = {
        "CiuN": n,
        "CiuRadio": RADIO,
        "CiuSubconjuntos": 2 ** n,
        "CiuCentros": num_centros,
        "CiuSolucionesCentros": len(centros),
        "CiuCentrosFigura": conjunto_texto(figura_centros, nombres),
        "CiuCentrosSuma": suma_al_centro(figura_centros, c),
        "CiuParticiones": particiones,
        "CiuRadioMayor": RADIO_MAYOR,
        "CiuCentrosMayor": num_mayor,
        "CiuSolucionesMayor": len(centros_mayor),
        "CiuCentrosMayorTexto": conjunto_texto(centros_mayor[0],
                                               nombres),
        "CiuM": M_DIVERSIDAD,
        "CiuCombinaciones": comb(n, M_DIVERSIDAD),
        "CiuDiversas": conjunto_texto(diverso, nombres),
        "CiuDiversidad": valor_div,
        "CiuDiversasMin": dispersion(diverso, c),
        "CiuDispersas": conjunto_texto(disperso, nombres),
        "CiuDispersion": valor_disp,
        "CiuDispersasSuma": diversidad(disperso, c),
        "CiuCiclos": factorial(n - 1) // 2,
        "CiuCiclo": ciclo_texto(ciclo, nombres),
        "CiuKm": km,
        "CiuKmRed": mejor_ciclo_red(),
        "CiuEstados": (n - 1) * 2 ** (n - 2),
    }
    escribir_cifras_latex(carpeta_tablas(4) / "ciudades_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")
    print("centros óptimos:", [conjunto_texto(x, nombres)
                               for x in centros])


if __name__ == "__main__":
    main()
