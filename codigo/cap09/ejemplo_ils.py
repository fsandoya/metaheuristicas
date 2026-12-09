"""Búsqueda local iterada en las nueve ciudades (sección 9.1).

Parte del ciclo de la inserción más cercana desde Quito, de 1854 km,
que es un óptimo local del 2-opt (capítulo 7), escrito en el sentido
Quito, Quevedo, ... Genera:

- tablas/cap09/traza_ils.tex: una iteración de la ILS a mano: el
  doble puente con los cortes CORTES y el descenso 2-opt con primera
  mejora que le sigue;
- tablas/cap09/ils_cifras.tex: las cifras que cita el texto: a qué
  óptimo local lleva cada uno de los C(9, 4) = 126 dobles puentes, y
  en qué iteración llega al óptimo una ILS con la semilla SEMILLA.

Uso, desde la carpeta codigo/:  python -m cap09.ejemplo_ils
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations

from cap04.datos import ciudades_ecuador
from cap07.ejemplo_ciudades import filas_traza, texto_aristas
from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso, es_optimo_local
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas
from mh.trayectorias import aceptar_mejor, ils, por_iteraciones
from mh.tsp import (
    doble_puente,
    doble_puente_aleatorio,
    held_karp,
    insercion,
    longitud_ciclo,
    vecindad_2opt,
)

CORTES = (0, 2, 4, 6)  # tramos de 2, 2, 2 y 3 ciudades
SEMILLA = 1
ITERACIONES = 10
FUENTE = f"cap09/ejemplo_ils.py (ILS con la semilla {SEMILLA})"


def ciclo_inicial(c) -> list[int]:
    """Ciclo de la inserción más cercana desde Quito, en el sentido
    Quito, Quevedo, ... (el mismo ciclo del capítulo 7)."""
    t = insercion(c, "cercana", 0)
    return [t[0], *t[:0:-1]]


def texto_ciclo(t, nombres) -> str:
    """Quito-Quevedo-...-Quito, como en el capítulo 6."""
    return "-".join(nombres[i] for i in [*t, t[0]])


def aristas_en_orden(t) -> list[tuple[int, int]]:
    """Aristas del ciclo en el orden en que se recorren."""
    return [(t[k], t[(k + 1) % len(t)]) for k in range(len(t))]


def aristas_cambiadas(antes, despues) -> tuple[list, list]:
    """Aristas que salen y que entran, en el orden del ciclo."""
    viejas = {frozenset(a) for a in aristas_en_orden(antes)}
    nuevas = {frozenset(a) for a in aristas_en_orden(despues)}
    salen = [a for a in aristas_en_orden(antes)
             if frozenset(a) not in nuevas]
    entran = [a for a in aristas_en_orden(despues)
              if frozenset(a) not in viejas]
    return salen, entran


def traza(t, c, nombres) -> dict[str, object]:
    """Doble puente con CORTES y descenso 2-opt; escribe la tabla."""
    y = doble_puente(t, CORTES)
    salen, entran = aristas_cambiadas(t, y)
    largo_t, largo_y = longitud_ciclo(t, c), longitud_ciclo(y, c)
    registro = Registro()
    z, largo_z = descenso(y, largo_y, vecindad_2opt(c), "primera",
                          registro)
    filas = [["DP", texto_aristas(salen, nombres),
              texto_aristas(entran, nombres),
              rf"\({largo_y - largo_t}\)", largo_y, "--"]]
    filas += filas_traza(y, registro, nombres)
    columna = r">{\raggedright\arraybackslash}p{2.85cm}"
    escribir_tabla_latex(
        carpeta_tablas(9) / "traza_ils.tex",
        ["Paso", "Salen", "Entran", r"\(\Delta f\)", "Longitud",
         "Evaluaciones"], filas,
        alineacion=f"@{{}}c{columna}{columna}rrr@{{}}",
        fuente=FUENTE)
    a, b, c_, d = CORTES
    tramos = {"A": t[a:b], "B": t[b:c_], "C": t[c_:d], "D": t[d:] + t[:a]}
    posiciones = [str(k + 1) for k in CORTES]
    return {
        "IlCortes": ", ".join(posiciones[:-1]) + " y " + posiciones[-1],
        **{f"IlTramo{letra}": "--".join(nombres[i] for i in tramo)
           for letra, tramo in tramos.items()},
        "IlPerturbado": texto_ciclo(y, nombres),
        "IlPerturbadoKm": largo_y,
        "IlPasos": len(registro.pasos),
        "IlEvaluaciones": registro.evaluaciones,
        "IlFinal": texto_ciclo(z, nombres),
        "IlFinalKm": largo_z,
    }


def todos_los_dobles_puentes(t, c) -> tuple[Counter, Counter]:
    """Óptimo local al que llega el descenso tras cada doble puente,
    y cuántas aristas cambia cada doble puente."""
    vecindad = vecindad_2opt(c)
    destinos, cambios = Counter(), Counter()
    for cortes in combinations(range(len(t)), 4):
        y = doble_puente(t, cortes)
        salen, _ = aristas_cambiadas(t, y)
        cambios[len(salen)] += 1
        destinos[descenso(y, longitud_ciclo(y, c), vecindad)[1]] += 1
    return destinos, cambios


def corrida_ils(t, c) -> list[tuple]:
    """ILS que acepta si no empeora; devuelve su historia."""
    vecindad = vecindad_2opt(c)
    historia: list = []
    ils(t, lambda x: longitud_ciclo(x, c),
        lambda x, f: descenso(x, f, vecindad),
        doble_puente_aleatorio, aceptar_mejor,
        por_iteraciones(ITERACIONES), crear_generador(SEMILLA), historia)
    return historia


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    _, optimo = held_karp(c)
    t = ciclo_inicial(c)
    assert es_optimo_local(t, vecindad_2opt(c))
    cifras: dict[str, object] = {
        "IlInicial": texto_ciclo(t, nombres),
        "IlInicialKm": longitud_ciclo(t, c),
        "IlOptimo": optimo,
    }
    cifras.update(traza(t, c, nombres))
    destinos, cambios = todos_los_dobles_puentes(t, c)
    otros = sorted(v for v in destinos if v != optimo)
    total = sum(destinos.values())
    cifras.update({
        "IlDobles": total,
        "IlCuatro": cambios[4],
        "IlAlOptimo": destinos[optimo],
        "IlSegundo": otros[0],
        "IlAlSegundo": destinos[otros[0]],
        "IlAlInicial": destinos[longitud_ciclo(t, c)],
        "IlP": destinos[optimo] / total,
    })
    historia = corrida_ils(t, c)
    llegada = next(k for k, (nuevo, _) in enumerate(historia, start=1)
                   if nuevo == optimo)
    cifras.update({"IlSemilla": SEMILLA, "IlLlegada": llegada,
                   "IlHistoria": ", ".join(str(h[0]) for h in historia)})
    # macros \cifraTr...: el prefijo evita choques con otros capítulos
    cifras = {f"Tr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(9) / "ils_cifras.tex", cifras,
                          decimales=3, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
