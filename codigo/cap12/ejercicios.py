"""Datos de los ejercicios del capítulo 12 (sección 12.8).

- Tres cruces de un punto en la población del Ejemplo 12.1, para el
  ejercicio de traza manual de la diversidad máxima. Se eligieron para
  que un hijo mejore a sus dos padres, otro tenga dos ciudades y la
  reparación lo lleve al óptimo, y otro tenga seis.
- Dos secuencias de ocho trabajos para el cruce de orden. Ninguno de
  los dos hijos es una copia de un padre.
- Dos vectores de claves aleatorias para las nueve ciudades. El hijo
  elige una ciudad que no eligió ninguno de sus padres.

Genera tablas/cap12/ejercicios_cifras.tex. No usa números al azar,
aparte de la población del Ejemplo 12.1.
Uso, desde la carpeta codigo/:  python -m cap12.ejercicios
"""

from __future__ import annotations

from collections.abc import Sequence

from cap04.datos import ciudades_ecuador
from cap12 import ejemplo_mdp as em
from mh.aleatorio import crear_generador
from mh.experimentos import escribir_cifras_latex
from mh.genetico import hijo_orden, hijo_un_punto
from mh.mdp import aporte, diversidad, mdp_enumeracion
from mh.rutas import carpeta_tablas

# (primer padre, segundo padre, corte), con los individuos numerados
# como en la Tabla 12.2
CASOS = ((2, 1, 6), (3, 5, 4), (5, 4, 3))
OX_P1 = [3, 7, 1, 8, 2, 5, 4, 6]
OX_P2 = [5, 1, 6, 3, 8, 4, 2, 7]
OX_TRAMO = (3, 5)  # posiciones i y j del Algoritmo 12.2
OX_CORTE = 4  # corte del cruce de un punto que falla
CLAVES_X = [0.62, 0.15, 0.88, 0.40, 0.07, 0.93, 0.31, 0.55, 0.74]
CLAVES_Y = [0.10, 0.66, 0.24, 0.90, 0.72, 0.02, 0.85, 0.33, 0.95]
FUENTE = "cap12/ejercicios.py"


def poblacion() -> list[list[int]]:
    """La población inicial del Ejemplo 12.1 (Tabla 12.2)."""
    _, _, c = ciudades_ecuador()
    return em.poblacion_al_azar(em.MU, len(c), em.M,
                                crear_generador(em.SEMILLA))


def hijo_del_caso(caso: tuple[int, int, int]) -> list[int]:
    """El hijo del cruce de un punto de uno de los CASOS."""
    p1, p2, corte = caso
    pob = poblacion()
    return hijo_un_punto(pob[p1 - 1], pob[p2 - 1], corte)


def pasos_de_reparar(x: Sequence[int], c, m: int) -> list[tuple]:
    """La reparación del Código 12.1, paso a paso: (ciudad que sale o
    que entra, aportes de las candidatas). Falla si hay un empate, para
    que la traza a mano tenga una sola respuesta."""
    conjunto, pasos = em.elegidos(x), []
    while len(conjunto) != m:
        sobran = len(conjunto) > m
        candidatas = (list(conjunto) if sobran else
                      [v for v in range(len(x)) if v not in conjunto])
        aportes = {v: aporte(v, conjunto, c) for v in candidatas}
        extremo = (min if sobran else max)(aportes.values())
        elegidas = [v for v, g in aportes.items() if g == extremo]
        assert len(elegidas) == 1
        if sobran:
            conjunto.remove(elegidas[0])
        else:
            conjunto.append(elegidas[0])
        pasos.append((elegidas[0], aportes))
    assert em.cadena(conjunto, len(x)) == em.reparar(x, c, m)
    return pasos


def elegir_por_claves(claves: Sequence[float], m: int) -> list[int]:
    """Decodificador de la diversidad máxima: las m posiciones de
    mayor clave, en orden creciente."""
    orden = sorted(range(len(claves)), key=lambda v: -claves[v])
    return sorted(orden[:m])


def cifras_generacion() -> dict:
    """Comprueba lo que promete el enunciado del primer ejercicio de
    traza y da sus cifras."""
    _, _, c = ciudades_ecuador()
    pob = poblacion()
    aptitud = em.aptitud_que_rechaza(c, em.M)
    optimo = mdp_enumeracion(c, em.M)[1]
    hijos = [hijo_del_caso(caso) for caso in CASOS]
    (a, b, _), mejora = CASOS[0], hijos[0]
    assert aptitud(mejora) > max(aptitud(pob[a - 1]),
                                 aptitud(pob[b - 1]))
    assert sum(hijos[1]) < em.M < sum(hijos[2])
    reparado = em.reparar(hijos[1], c, em.M)
    assert diversidad(em.elegidos(reparado), c) == optimo
    for hijo in hijos[1:]:
        pasos_de_reparar(hijo, c, em.M)  # sin empates
    cifras: dict[str, object] = {}
    for nombre, (p1, p2, corte) in zip(("Uno", "Dos", "Tres"), CASOS):
        cifras |= {f"Caso{nombre}Padres": f"{p1} y {p2}",
                   f"Caso{nombre}Corte": corte}
    return cifras


def cifras_orden() -> dict:
    """Las dos secuencias del ejercicio del cruce de orden."""
    n = len(OX_P1)
    assert sorted(OX_P1) == sorted(OX_P2) == list(range(1, n + 1))
    i, j = OX_TRAMO
    for a, b in ((OX_P1, OX_P2), (OX_P2, OX_P1)):
        hijo = hijo_orden(a, b, i - 1, j)
        assert sorted(hijo) == sorted(a) and hijo not in (a, b)
    roto = hijo_un_punto(OX_P1, OX_P2, OX_CORTE)
    assert len(set(roto)) < n  # el cruce de un punto repite trabajos
    return {
        "OxTrabajos": n,
        "OxPadreUno": ", ".join(map(str, OX_P1)),
        "OxPadreDos": ", ".join(map(str, OX_P2)),
        "OxDesde": i, "OxHasta": j, "OxCorte": OX_CORTE,
    }


def hijo_de_claves(x: Sequence[float],
                   y: Sequence[float]) -> list[float]:
    """El hijo recibe de x las posiciones impares (1, 3, ...) y de y
    las pares."""
    return [x[k] if k % 2 == 0 else y[k] for k in range(len(x))]


def cifras_claves() -> dict:
    """Los dos vectores de claves, sin claves repetidas."""
    _, _, c = ciudades_ecuador()
    for claves in (CLAVES_X, CLAVES_Y):
        assert len(claves) == len(set(claves)) == len(c)
    hijo = hijo_de_claves(CLAVES_X, CLAVES_Y)
    assert len(set(hijo)) == len(c)
    de_padres = (set(elegir_por_claves(CLAVES_X, em.M))
                 | set(elegir_por_claves(CLAVES_Y, em.M)))
    # una ciudad del hijo no está en el conjunto de ningún padre
    assert len(set(elegir_por_claves(hijo, em.M)) - de_padres) == 1
    return {
        "ClavesX": ", ".join(f"{v:.2f}" for v in CLAVES_X),
        "ClavesY": ", ".join(f"{v:.2f}" for v in CLAVES_Y),
    }


def main() -> None:
    cifras = cifras_generacion() | cifras_orden() | cifras_claves()
    # macros \cifraGenEj...: el prefijo evita choques entre capítulos
    cifras = {f"GenEj{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(12) / "ejercicios_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
