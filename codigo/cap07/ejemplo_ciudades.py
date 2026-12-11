"""Búsqueda local en las nueve ciudades (secciones 7.1, 7.3 y 7.6).

Con las distancias por carretera del cuadro del MTOP entre las nueve
ciudades del capítulo 4 (cap04.datos.ciudades_ecuador) genera:

- tablas/cap07/traza_descenso.tex: el descenso 2-opt desde el ciclo
  del vecino más cercano, con primera y con mejor mejora;
- tablas/cap07/ciudades_cifras.tex: las cifras que cita el texto
  (los óptimos locales, el Or-opt desde la inserción más cercana y los
  descensos desde 1000 ciclos al azar).

Los 1000 ciclos al azar salen de un generador con la semilla 1; lo
demás no usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap07.ejemplo_ciudades
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from cap04.datos import ciudades_ecuador
from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso, es_optimo_local, vnd
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas
from mh.tsp import (
    delta_2opt,
    enumerar_ciclos,
    held_karp,
    insercion,
    inversiones,
    invertir_tramo,
    longitud_ciclo,
    vecindad_2opt,
    vecindad_or_opt,
    vecino_mas_cercano,
)

SEMILLA = 1
CORRIDAS = 1000
FUENTE = (f"cap07/ejemplo_ciudades.py ({CORRIDAS} ciclos al azar con "
          f"la semilla {SEMILLA})")
INICIO = 0  # Quito


def aristas_2opt(
    ciclo: Sequence[int], i: int, j: int
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Aristas que salen y que entran al invertir el tramo i..j."""
    n = len(ciclo)
    a, b = ciclo[i - 1], ciclo[i]
    d, e = ciclo[j], ciclo[(j + 1) % n]
    return [(a, b), (d, e)], [(a, d), (b, e)]


def texto_aristas(aristas, nombres: list[str]) -> str:
    """Quito--Riobamba, Puyo--Quevedo."""
    return ", ".join(f"{nombres[a]}--{nombres[b]}" for a, b in aristas)


def celda_aristas(aristas, nombres: list[str]) -> str:
    """Una arista por renglón, para que no se corte en el guion."""
    renglones = r" \\ ".join(f"{nombres[a]}--{nombres[b]}"
                             for a, b in aristas)
    return (rf"\begin{{tabular}}[t]{{@{{}}l@{{}}}}{renglones}"
            r"\end{tabular}")


def filas_traza(inicial, registro: Registro, nombres,
                celda=texto_aristas) -> list[list]:
    """Una fila por movimiento aplicado: aristas, Δf, longitud y
    evaluaciones acumuladas hasta ese momento. ``celda`` escribe las
    aristas que salen y las que entran."""
    filas, ciclo = [], list(inicial)
    for paso, (_, (i, j), delta, valor, evals) in enumerate(
            registro.pasos, start=1):
        salen, entran = aristas_2opt(ciclo, i, j)
        filas.append([paso, celda(salen, nombres),
                      celda(entran, nombres),
                      rf"\({delta}\)", valor, evals])
        ciclo = invertir_tramo(ciclo, i, j)
    return filas


def traza_descenso(vmc, c, nombres) -> dict[str, Registro]:
    """Descenso 2-opt desde el VMC con las dos reglas; escribe la
    tabla con las dos trazas."""
    registros, filas = {}, []
    titulos = {"primera": "Primera mejora", "mejor": "Mejor mejora"}
    for regla, titulo in titulos.items():
        registro = Registro()
        descenso(vmc, longitud_ciclo(vmc, c), vecindad_2opt(c), regla,
                 registro)
        registros[regla] = registro
        regla_sup = r"\midrule " if filas else ""
        filas.append([regla_sup + rf"\multicolumn{{6}}{{@{{}}l}}"
                      rf"{{\emph{{{titulo}}}}}"])
        filas += filas_traza(vmc, registro, nombres, celda_aristas)
    escribir_tabla_latex(
        carpeta_tablas(7) / "traza_descenso.tex",
        ["Paso", "Salen", "Entran", r"\(\Delta f\)", "Longitud",
         "Evaluaciones"], filas,
        alineacion="@{}cllrrr@{}",
        fuente=FUENTE)
    return registros


def optimos_locales(c, vecindades) -> Counter:
    """Longitud de cada ciclo que es óptimo local de todas las
    vecindades (enumeración completa, solo para n pequeño)."""
    return Counter(
        longitud_ciclo(ciclo, c) for ciclo in enumerar_ciclos(len(c))
        if all(es_optimo_local(ciclo, v) for v in vecindades))


def desde_ciclos_al_azar(c, vecindades) -> Counter:
    """Longitud final del descenso (o del VND, si hay varias
    vecindades) desde CORRIDAS ciclos al azar, siempre los mismos."""
    rng = crear_generador(SEMILLA)
    n = len(c)
    finales: Counter = Counter()
    for _ in range(CORRIDAS):
        resto = list(range(1, n))
        rng.shuffle(resto)
        ciclo = [INICIO, *resto]
        _, valor = vnd(ciclo, longitud_ciclo(ciclo, c), vecindades)
        finales[valor] += 1
    return finales


def porcentaje(conteo: Counter, valor: int) -> float:
    """Porcentaje de las corridas que terminan con ese valor."""
    return 100 * conteo[valor] / CORRIDAS


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    n = len(c)
    _, optimo = held_karp(c)
    vmc = vecino_mas_cercano(c, INICIO)
    registros = traza_descenso(vmc, c, nombres)
    assert registros["primera"].pasos[-1][3] == optimo
    assert registros["mejor"].pasos[-1][3] == optimo
    mejoran = sum(1 for i, j in inversiones(n)
                  if delta_2opt(vmc, i, j, c) < 0)
    dos_opt, or_opt = vecindad_2opt(c), vecindad_or_opt(c)
    locales = optimos_locales(c, [dos_opt])
    locales_vnd = optimos_locales(c, [dos_opt, or_opt])
    # la sección 7.6 dice que solo sobreviven los dos primeros valores
    assert set(locales_vnd) == set(sorted(locales)[:2])
    assert all(locales_vnd[v] == locales[v] for v in locales_vnd)
    cercana = insercion(c, "cercana", INICIO)
    assert es_optimo_local(cercana, dos_opt)
    registro_or = Registro()
    _, km_or = descenso(cercana, longitud_ciclo(cercana, c), or_opt,
                        "primera", registro_or)
    assert len(registro_or.pasos) == 1
    i, largo, p, invertido = registro_or.pasos[0][1]
    assert largo == 1 and not invertido
    azar_2opt = desde_ciclos_al_azar(c, [dos_opt])
    azar_vnd = desde_ciclos_al_azar(c, [dos_opt, or_opt])
    valores = sorted(locales)
    assert valores == sorted(azar_2opt) and len(valores) == 3
    assert azar_vnd[valores[2]] == 0  # el VND nunca termina en el peor
    primera, mejor = registros["primera"], registros["mejor"]
    cifras = {
        "LocOptimo": optimo,
        "LocVmc": longitud_ciclo(vmc, c),
        "LocVecinos": n * (n - 3) // 2,
        "LocMejoran": mejoran,
        "LocPrimeraPasos": len(primera.pasos),
        "LocPrimeraEval": primera.evaluaciones,
        "LocMejorPasos": len(mejor.pasos),
        "LocMejorEval": mejor.evaluaciones,
        "LocMejorDelta": mejor.pasos[0][2],
        "LocCiclos": sum(1 for _ in enumerar_ciclos(n)),
        "LocOptimosLocales": sum(locales.values()),
        "LocValorDos": valores[1],
        "LocValorTres": valores[2],
        "LocCuantosUno": locales[valores[0]],
        "LocCuantosDos": locales[valores[1]],
        "LocCuantosTres": locales[valores[2]],
        "LocOptimosLocalesVnd": sum(locales_vnd.values()),
        "LocCercana": longitud_ciclo(cercana, c),
        "LocOrOpt": km_or,
        "LocOrOptDelta": registro_or.pasos[0][2],
        "LocOrOptCiudad": nombres[cercana[i]],
        "LocOrOptEntre": (f"{nombres[cercana[p]]} y "
                          f"{nombres[cercana[(p + 1) % n]]}"),
        "LocOrOptMovimientos": sum(1 for _ in or_opt.movimientos(vmc)),
        "LocOrOptEval": registro_or.evaluaciones,
        "LocCorridas": CORRIDAS,
        "LocAzarUno": porcentaje(azar_2opt, valores[0]),
        "LocAzarDos": porcentaje(azar_2opt, valores[1]),
        "LocAzarTres": porcentaje(azar_2opt, valores[2]),
        "LocVndUno": porcentaje(azar_vnd, valores[0]),
        "LocVndDos": porcentaje(azar_vnd, valores[1]),
        "LocVndTres": porcentaje(azar_vnd, valores[2]),
    }
    escribir_cifras_latex(carpeta_tablas(7) / "ciudades_cifras.tex",
                          cifras, decimales=1, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
