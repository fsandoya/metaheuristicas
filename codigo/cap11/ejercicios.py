"""Datos de los ejercicios del capítulo 11 (sección 11.7).

- Una máquina con cuatro trabajos, sin tiempos de preparación, para el
  ejercicio de traza manual. Los datos se eligieron para que el descenso
  se detenga en un óptimo local que no es el óptimo y la búsqueda tabú
  con tenencia 2 llegue al óptimo en cinco iteraciones, sin empates.
- El caso de 10 ciudades de la 2.ª edición
  (instancias/libro/tsp10_tabu_libro.tsp).

Genera tablas/cap11/ej_maquina.tex y tablas/cap11/ejercicios_cifras.tex.
No usa números al azar.
Uso, desde la carpeta codigo/:  python -m cap11.ejercicios
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations

from mh.busqueda_local import Registro, descenso
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.instancias import leer_tsplib
from mh.maquina import tardanza_ponderada, vecindad_intercambio
from mh.rutas import INSTANCIAS, carpeta_tablas
from mh.tabu import pareja_intercambiada, tabu
from mh.trayectorias import por_iteraciones
from mh.tsp import held_karp, longitud_ciclo

PROCESO = [9, 9, 7, 7]
ENTREGA = [20, 17, 6, 14]
PESO = [1, 2, 1, 3]
TENENCIA = 2
ITERACIONES = 5
FUENTE = "cap11/ejercicios.py"


def evaluar(secuencia: Sequence[int]) -> int:
    """Tardanza ponderada, con los trabajos numerados desde 0."""
    return tardanza_ponderada(secuencia, PROCESO, ENTREGA, PESO)


def texto(secuencia: Sequence[int]) -> str:
    """La secuencia con los trabajos numerados desde 1."""
    return ", ".join(str(j + 1) for j in secuencia)


def distancias_diez() -> list[list[float]]:
    """Las distancias del caso de 10 ciudades de la 2.ª edición."""
    ruta = INSTANCIAS / "libro" / "tsp10_tabu_libro.tsp"
    return leer_tsplib(ruta).distancias.tolist()


def cifras_maquina() -> dict:
    """Comprueba lo que promete el enunciado y da sus cifras."""
    n = len(PROCESO)
    x = list(range(n))
    todas = {s: evaluar(s) for s in permutations(range(n))}
    optimo = min(todas.values())
    vecindad = vecindad_intercambio(evaluar)
    _, local = descenso(x, evaluar(x), vecindad, "mejor")
    registro = Registro()
    _, mejor = tabu(x, evaluar(x), vecindad, pareja_intercambiada,
                    TENENCIA, por_iteraciones(ITERACIONES),
                    registro=registro)
    valores = [paso[3] for paso in registro.pasos]
    assert local > optimo == mejor == valores[-1]
    assert len(set(valores)) == len(valores)
    return {
        "Trabajos": n,
        "Inicial": texto(x),
        "InicialValor": evaluar(x),
        "Tenencia": TENENCIA,
        "Iteraciones": ITERACIONES,
    }


def cifras_diez() -> dict:
    """Longitud del ciclo inicial y del óptimo del caso de 10 ciudades."""
    c = distancias_diez()
    inicial = list(range(len(c)))
    return {
        "DiezCiudades": len(c),
        "DiezInicial": f"{longitud_ciclo(inicial, c):.2f}",
        "DiezOptimo": f"{held_karp(c)[1]:.2f}",
    }


def main() -> None:
    n = len(PROCESO)
    filas = [[j + 1, PROCESO[j], ENTREGA[j], PESO[j]] for j in range(n)]
    escribir_tabla_latex(
        carpeta_tablas(11) / "ej_maquina.tex",
        ["Trabajo", r"\(p_j\)", r"\(d_j\)", r"\(w_j\)"], filas,
        alineacion="@{}cccc@{}", fuente=FUENTE)
    cifras = cifras_maquina() | cifras_diez()
    # macros \cifraTabEj...: el prefijo evita choques entre capítulos
    cifras = {f"TabEj{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(11) / "ejercicios_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
