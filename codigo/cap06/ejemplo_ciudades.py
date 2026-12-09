"""Constructivas del TSP en las nueve ciudades (secciones 6.2 a 6.4).

Con las distancias por carretera del cuadro del MTOP entre las nueve
ciudades del capítulo 4 (cap04.datos.ciudades_ecuador) genera:

- tablas/cap06/traza_vmc.tex: el vecino más cercano desde Quito;
- tablas/cap06/traza_insercion.tex: la inserción más lejana desde
  Quito;
- tablas/cap06/ciudades_cifras.tex: las cifras que cita el texto
  (las otras reglas de inserción, los demás inicios y los pasos de
  Christofides);
- figuras/cap06/ciudades_vmc.pdf: el vecino más cercano y el óptimo;
- figuras/cap06/christofides.pdf: los pasos de Christofides.

Las ciudades se numeran desde 1 en el texto. La inserción aleatoria
usa las semillas 1 a 10; lo demás no usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap06.ejemplo_ciudades
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from itertools import combinations

from cap04.datos import ciudades_ecuador
from mh.aleatorio import crear_generador, semillas_corridas
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
)
from mh.graficos import (
    crear_paneles,
    dibujar_red,
    estilo_libro,
    guardar_figura,
)
from mh.rutas import carpeta_figuras, carpeta_tablas
from mh.tsp import (
    christofides,
    held_karp,
    insercion,
    longitud_ciclo,
    vecino_mas_cercano,
)

SEMILLAS = semillas_corridas(10, semilla_base=1)
FUENTE = (f"cap06/ejemplo_ciudades.py (inserción aleatoria: semillas "
          f"{SEMILLAS[0]}-{SEMILLAS[-1]})")
INICIO = 0  # Quito


def ciclo_texto(ciclo: Sequence[int], nombres: list[str]) -> str:
    """Quito-Riobamba-...-Quito."""
    return "-".join(nombres[k] for k in [*ciclo, ciclo[0]])


def tramos(ciclo: Sequence[int]) -> list[tuple[int, int]]:
    """Aristas del ciclo, incluida la de regreso."""
    return list(zip(ciclo, [*ciclo[1:], ciclo[0]]))


def tabla_vmc(nombres: list[str], c: list[list[int]]) -> list[int]:
    """Traza del vecino más cercano desde Quito, con el regreso."""
    traza: list = []
    ciclo = vecino_mas_cercano(c, INICIO, traza)
    filas, total = [], 0
    for paso, (actual, siguiente, km) in enumerate(traza, start=1):
        total += km
        filas.append([paso, nombres[actual], nombres[siguiente], km,
                      total])
    regreso = c[ciclo[-1]][INICIO]
    filas.append(["", nombres[ciclo[-1]],
                  f"{nombres[INICIO]} (regreso)", regreso,
                  total + regreso])
    escribir_tabla_latex(
        carpeta_tablas(6) / "traza_vmc.tex",
        ["Paso", "Ciudad actual", "Más cercana sin visitar", "km",
         "Acumulado"], filas, alineacion="cllrr", fuente=FUENTE)
    return ciclo


def tabla_insercion(nombres: list[str], c: list[list[int]]) -> list[int]:
    """Traza de la inserción más lejana desde Quito."""
    traza: list = []
    ciclo = insercion(c, "lejana", INICIO, traza=traza)
    filas, largo = [], 0
    for paso, (v, a, b, aumento) in enumerate(traza, start=1):
        largo += aumento
        entre = (f"{nombres[a]}" if a == b
                 else f"{nombres[a]} y {nombres[b]}")
        filas.append([paso, nombres[v], entre,
                      f"\\({aumento}\\)", largo])
    escribir_tabla_latex(
        carpeta_tablas(6) / "traza_insercion.tex",
        ["Paso", "Ciudad", "Se inserta entre", "Incremento",
         "Longitud"], filas, alineacion="cllrr", fuente=FUENTE)
    return ciclo


def emparejamientos(
    impares: Sequence[int],
) -> list[list[tuple[int, int]]]:
    """Todos los emparejamientos perfectos de una lista par de
    vértices (solo para listas cortas)."""
    if not impares:
        return [[]]
    primero, resto = impares[0], list(impares[1:])
    todos = []
    for k, pareja in enumerate(resto):
        for otros in emparejamientos(resto[:k] + resto[k + 1:]):
            todos.append([(primero, pareja), *otros])
    return todos


def pares_texto(pares: Sequence[tuple[int, int]],
                nombres: list[str]) -> str:
    """Quito--Riobamba y Puyo--Zamora."""
    return " y ".join(f"{nombres[a]}--{nombres[b]}" for a, b in pares)


def suma_pares(pares: Sequence[tuple[int, int]],
               c: list[list[int]]) -> int:
    """Costo de un emparejamiento."""
    return sum(c[a][b] for a, b in pares)


def dibujar_vmc(posiciones, vmc, optimo, km_vmc, km_opt) -> None:
    """(a) vecino más cercano desde Quito; (b) ciclo óptimo."""
    estilo_libro()
    figura, ejes = crear_paneles(2, proporcion=0.62)
    for panel, ciclo, titulo in (
        (ejes[0], vmc, f"(a) Vecino más cercano: {km_vmc} km"),
        (ejes[1], optimo, f"(b) Óptimo: {km_opt} km"),
    ):
        aristas = tramos(ciclo)
        dibujar_red(panel, posiciones, aristas, resaltadas=aristas)
        panel.set_title(titulo, fontsize=8)
    guardar_figura(figura, carpeta_figuras(6) / "ciudades_vmc.pdf")


def dibujar_christofides(posiciones, pasos, ciclo, km) -> None:
    """(a) AGM con los vértices impares; (b) más el emparejamiento;
    (c) el ciclo después de los atajos."""
    estilo_libro()
    figura, ejes = crear_paneles(3, proporcion=0.72)
    arbol = [(i, j) for i, j, _ in pasos["arbol"]]
    rellenos = ["0.75" if v in pasos["impares"] else "white"
                for v in range(len(posiciones))]
    for panel in ejes[:2]:
        dibujar_red(panel, posiciones, arbol, resaltadas=arbol,
                    rellenos=rellenos)
    en_arbol = {tuple(sorted(par)) for par in arbol}
    for a, b in pasos["emparejamiento"]:  # trazo discontinuo, curvo si
        curva = 0.3 if (a, b) in en_arbol else 0.0  # repite una arista
        ejes[1].annotate(
            "", xy=posiciones[b], xytext=posiciones[a], zorder=1,
            arrowprops={"arrowstyle": "-", "linestyle": "--",
                        "color": "black", "linewidth": 1.2,
                        "shrinkA": 7, "shrinkB": 7,
                        "connectionstyle": f"arc3,rad={curva}"})
    aristas = tramos(ciclo)
    dibujar_red(ejes[2], posiciones, aristas, resaltadas=aristas)
    titulos = ("(a) AGM e impares", "(b) Con el emparejamiento",
               f"(c) Ciclo: {km} km")
    for panel, titulo in zip(ejes, titulos):
        panel.set_title(titulo, fontsize=8)
    guardar_figura(figura, carpeta_figuras(6) / "christofides.pdf")


def main() -> None:
    nombres, posiciones, c = ciudades_ecuador()
    n = len(c)
    optimo, km_opt = held_karp(c)
    vmc = tabla_vmc(nombres, c)
    km_vmc = longitud_ciclo(vmc, c)
    por_inicio = [longitud_ciclo(vecino_mas_cercano(c, s), c)
                  for s in range(n)]
    lejana = tabla_insercion(nombres, c)
    km_lejana = longitud_ciclo(lejana, c)
    km_regla = {regla: longitud_ciclo(insercion(c, regla, INICIO), c)
                for regla in ("cercana", "barata")}
    km_azar = [longitud_ciclo(insercion(c, "aleatoria", INICIO,
                                        crear_generador(s)), c)
               for s in SEMILLAS]
    pasos: dict = {}
    ciclo_chr = christofides(c, pasos)
    km_chr = longitud_ciclo(ciclo_chr, c)
    todos = sorted(emparejamientos(pasos["impares"]),
                   key=lambda p: suma_pares(p, c))
    assert todos[0] == pasos["emparejamiento"]
    agm = sum(costo for _, _, costo in pasos["arbol"])
    violaciones = sum(1 for i, j in combinations(range(n), 2)
                      if any(c[i][j] > c[i][k] + c[k][j]
                             for k in range(n) if k not in (i, j)))
    dibujar_vmc(posiciones, vmc, optimo, km_vmc, km_opt)
    dibujar_christofides(posiciones, pasos, ciclo_chr, km_chr)
    regreso = c[vmc[-1]][INICIO]
    cifras = {
        "ConsOptimo": km_opt,
        "ConsVmc": km_vmc,
        "ConsVmcGap": gap(km_vmc, km_opt),
        "ConsVmcCiclo": ciclo_texto(vmc, nombres),
        "ConsVmcUltima": nombres[vmc[-1]],
        "ConsVmcRegreso": regreso,
        "ConsVmcRegresoPct": 100 * regreso / km_vmc,
        "ConsVmcOptimos": sum(1 for x in por_inicio if x == km_opt),
        "ConsVmcInicioOptimo": " y ".join(
            nombres[s] for s in range(n) if por_inicio[s] == km_opt),
        "ConsVmcPeor": max(por_inicio),
        "ConsVmcPeorGap": gap(max(por_inicio), km_opt),
        "ConsVmcPromedio": statistics.fmean(por_inicio),
        "ConsLejana": km_lejana,
        "ConsLejanaCiclo": ciclo_texto(lejana, nombres),
        "ConsCercana": km_regla["cercana"],
        "ConsCercanaGap": gap(km_regla["cercana"], km_opt),
        "ConsBarata": km_regla["barata"],
        "ConsBarataGap": gap(km_regla["barata"], km_opt),
        "ConsAzarMejor": min(km_azar),
        "ConsAzarPeor": max(km_azar),
        "ConsAzarPromedio": statistics.fmean(km_azar),
        "ConsAzarOptimos": sum(1 for x in km_azar if x == km_opt),
        "ConsAgm": agm,
        "ConsImpares": ", ".join(nombres[v] for v in pasos["impares"]),
        "ConsNumImpares": len(pasos["impares"]),
        "ConsParejasUno": pares_texto(todos[0], nombres),
        "ConsParejasUnoKm": suma_pares(todos[0], c),
        "ConsParejasDos": pares_texto(todos[1], nombres),
        "ConsParejasDosKm": suma_pares(todos[1], c),
        "ConsParejasTres": pares_texto(todos[2], nombres),
        "ConsParejasTresKm": suma_pares(todos[2], c),
        "ConsCircuitoKm": agm + suma_pares(todos[0], c),
        "ConsCircuito": "-".join(nombres[v]
                                 for v in pasos["circuito"]),
        "ConsChristofides": km_chr,
        "ConsChristofidesGap": gap(km_chr, km_opt),
        "ConsChristofidesCiclo": ciclo_texto(ciclo_chr, nombres),
        "ConsParesTriangulo": violaciones,
    }
    escribir_cifras_latex(carpeta_tablas(6) / "ciudades_cifras.tex",
                          cifras, decimales=1, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")
    print("VMC por inicio:", dict(zip(nombres, por_inicio)))
    print("inserción aleatoria:", km_azar)


if __name__ == "__main__":
    main()
