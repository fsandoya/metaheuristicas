"""Destrucción y reparación en el CVRP de diez clientes (sección 9.4).

Parte del óptimo local del VND del capítulo 7 (Ejemplo 7.4), que se
obtiene desde la solución del barrido. Genera:

- tablas/cap09/traza_lns.tex: la reparación voraz y la reparación con
  arrepentimiento después de quitar los clientes QUITADOS;
- tablas/cap09/ejercicio_reparacion.tex: los aumentos del costo que
  usa el Ejercicio 9.8, después de quitar los clientes EJERCICIO;
- tablas/cap09/lns_cifras.tex: las cifras que cita el texto: los
  arrepentimientos del segundo paso, qué dan las 120 destrucciones de
  tres clientes con cada reparación, desde el óptimo local y desde la
  solución mejorada, y cuántas de las SEMILLAS corridas de la LNS y del
  ALNS llegan al óptimo.

Uso, desde la carpeta codigo/:  python -m cap09.ejemplo_lns
"""

from __future__ import annotations

import statistics
from itertools import combinations

from cap07.ejemplo_vecindades import rutas_texto
from mh.aleatorio import crear_generador, semillas_corridas
from mh.busqueda_local import vnd
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.instancias import leer_cvrplib
from mh.rutas import INSTANCIAS, carpeta_tablas
from mh.trayectorias import aceptar_mejor, alns, por_iteraciones
from mh.vrp import (
    barrido,
    carga_ruta,
    costo_solucion,
    cvrp_exacto,
    es_factible,
    insercion_arrepentimiento,
    insercion_voraz,
    opciones,
    quitar_al_azar,
    quitar_clientes,
    quitar_peores,
    quitar_relacionados,
    vecindades_cvrp,
)

QUITADOS = (3, 7, 10)  # los clientes de la tercera ruta
EJERCICIO = (6, 8)  # Ejercicio 9.8: aquí la voraz gana
D = 3  # clientes que quita cada destrucción (d en el texto)
ITERACIONES = 200
SEGMENTO = 50
SEMILLAS = semillas_corridas(20, semilla_base=1)
FUENTE = (f"cap09/ejemplo_lns.py (LNS y ALNS con las semillas "
          f"{SEMILLAS[0]}-{SEMILLAS[-1]})")


def instancia():
    """CVRP de diez clientes, con distancias reales."""
    return leer_cvrplib(INSTANCIAS / "libro" / "vrp10_libro.vrp",
                        tipo_distancia="REAL")


def optimo_local_vnd(inst) -> list[list[int]]:
    """Óptimo local del VND desde el barrido (Ejemplo 7.4)."""
    dist = inst.distancias.tolist()
    inicial = barrido(inst)
    final, _ = vnd(inicial, costo_solucion(inicial, dist),
                   vecindades_cvrp(inst))
    return final


def filas_traza(rutas, inst) -> tuple[list[list], dict, list]:
    """Una fila por inserción: cliente, ruta que resulta y aumento del
    costo, para las dos reparaciones. Devuelve también las rutas de la
    reparación con arrepentimiento."""
    dist = inst.distancias.tolist()
    parcial, quitados = quitar_clientes(rutas, QUITADOS)
    resultados = {}
    for clave, reparar in (("Voraz", insercion_voraz),
                           ("Arrep", insercion_arrepentimiento)):
        traza: list = []
        nuevas = reparar(parcial, quitados, inst, traza)
        assert es_factible(nuevas, inst)
        pasos, actuales = [], [list(r) for r in parcial]
        for v, a, k, aumento in traza:
            if a == len(actuales):
                actuales.append([v])
                donde = f"0-{v}-0 (nueva)"
            else:
                actuales[a].insert(k, v)
                donde = "-".join(map(str, [0, *actuales[a], 0]))
            pasos.append([v, donde, aumento])
        resultados[clave] = (pasos, nuevas)
    filas = [[k + 1, *resultados["Voraz"][0][k],
              *resultados["Arrep"][0][k]] for k in range(len(QUITADOS))]
    costos = {clave: costo_solucion(nuevas, dist)
              for clave, (_, nuevas) in resultados.items()}
    filas.append(["Costo", "", "", costos["Voraz"], "", "",
                  costos["Arrep"]])
    cifras = {"LnParcial": rutas_texto(parcial),
              "LnParcialCosto": costo_solucion(parcial, dist),
              "LnVoraz": costos["Voraz"],
              "LnArrep": costos["Arrep"],
              "LnArrepRutas": rutas_texto(resultados["Arrep"][1])}
    return filas, cifras, resultados["Arrep"][1]


def segundo_paso(rutas, inst) -> dict:
    """Después de insertar el 3 al final de la primera ruta (el primer
    paso de las dos reparaciones): la carga de la segunda ruta y el
    arrepentimiento (segunda opción menos la mejor) del 7 y del 10."""
    dist = inst.distancias.tolist()
    parcial, _ = quitar_clientes(rutas, QUITADOS)
    parcial[0].append(3)
    lamento = {}
    for v, nombre in ((7, "Siete"), (10, "Diez")):
        lista = opciones(parcial, v, inst, dist)
        # solo caben en la primera ruta o en una ruta nueva
        assert [a for _, a, _ in lista] == [0, len(parcial)]
        lamento[f"LnLamento{nombre}"] = lista[1][0] - lista[0][0]
    assert carga_ruta(parcial[1], inst.demandas) == inst.capacidad
    assert lamento["LnLamentoSiete"] > lamento["LnLamentoDiez"]
    return lamento | {"LnCapacidad": inst.capacidad}


def fila_opciones(rutas, v, inst) -> list:
    """Menor aumento del costo al insertar v en cada ruta (-- si no
    cabe) y en una ruta nueva."""
    dist = inst.distancias.tolist()
    por_ruta = {a: costo for costo, a, _ in opciones(rutas, v, inst,
                                                      dist)}
    return [por_ruta.get(a, "--") for a in range(len(rutas) + 1)]


def tabla_ejercicio(rutas, inst) -> dict:
    """Tabla del Ejercicio 9.8: sin los clientes EJERCICIO, el menor
    aumento de cada uno en cada ruta, antes de insertar el otro y
    después de insertarlo en su mejor posición."""
    dist = inst.distancias.tolist()
    parcial, libres = quitar_clientes(rutas, EJERCICIO)
    filas = [["Antes de insertar", v, *fila_opciones(parcial, v, inst)]
             for v in libres]
    for v, otro in (libres, libres[::-1]):
        con = [list(r) for r in parcial]
        _, a, k = opciones(con, v, inst, dist)[0]
        if a == len(con):
            con.append([v])
        else:
            con[a].insert(k, v)
        assert len(con) == len(parcial)  # el primero no abre ruta
        filas.append([f"Con el {v} insertado", otro,
                      *fila_opciones(con, otro, inst)])
    escribir_tabla_latex(
        carpeta_tablas(9) / "ejercicio_reparacion.tex",
        ["", "Cliente", "Ruta 1", "Ruta 2", "Ruta 3", "Ruta nueva"],
        filas, alineacion="@{}lcrrrr@{}", decimales=1, fuente=FUENTE)
    voraz = costo_solucion(insercion_voraz(parcial, libres, inst), dist)
    arrep = costo_solucion(insercion_arrepentimiento(parcial, libres,
                                                     inst), dist)
    assert round(arrep, 1) > round(voraz, 1)  # aquí gana la voraz
    return {"LnEjQuitados": " y ".join(map(str, EJERCICIO)),
            "LnEjParcial": rutas_texto(parcial),
            "LnEjParcialCosto": costo_solucion(parcial, dist)}


def destrucciones(rutas, inst, d: int) -> dict[str, list[float]]:
    """Costo que da cada reparación después de cada una de las C(n, d)
    formas de quitar d clientes."""
    dist = inst.distancias.tolist()
    clientes = sorted(v for r in rutas for v in r)
    costos: dict[str, list[float]] = {"Voraz": [], "Arrep": []}
    for quitados in combinations(clientes, d):
        parcial, libres = quitar_clientes(rutas, quitados)
        for clave, reparar in (("Voraz", insercion_voraz),
                               ("Arrep", insercion_arrepentimiento)):
            costos[clave].append(round(costo_solucion(
                reparar(parcial, libres, inst), dist), 1))
    return costos


def corridas(rutas, inst, optimo: float) -> dict:
    """LNS (al azar y voraz), ALNS (tres destrucciones y dos
    reparaciones) y los mismos seis pares sin adaptación (r = 0: cada
    operador con la misma probabilidad), todos aceptando si no
    empeoran: cuántas corridas llegan al óptimo y en qué iteración, en
    promedio."""
    dist = inst.distancias.tolist()
    seis = ([lambda x, r: quitar_al_azar(x, D, r),
             lambda x, r: quitar_peores(x, D, dist, r),
             lambda x, r: quitar_relacionados(x, D, dist, r)],
            [lambda p, r: insercion_voraz(*p, inst),
             lambda p, r: insercion_arrepentimiento(*p, inst)])
    todas = {  # clave: (destrucciones, reparaciones, reacción r)
        "Lns": ([lambda x, r: quitar_al_azar(x, D, r)],
                [lambda p, r: insercion_voraz(*p, inst)], 0.1),
        "Alns": (*seis, 0.1),
        "Fijos": (*seis, 0.0),
    }
    cifras = {}
    for clave, (destruir, reparar, reaccion) in todas.items():
        llegadas = []
        for semilla in SEMILLAS:
            historia: list = []
            _, valor, _ = alns(rutas, lambda x: costo_solucion(x, dist),
                               destruir, reparar, aceptar_mejor,
                               por_iteraciones(ITERACIONES),
                               crear_generador(semilla),
                               segmento=SEGMENTO, reaccion=reaccion,
                               historia=historia)
            if valor < optimo + 1e-9:
                llegadas.append(next(
                    k for k, (*_, nuevo, _) in enumerate(historia, 1)
                    if nuevo < optimo + 1e-9))
        cifras |= {f"Ln{clave}Llegan": len(llegadas),
                   f"Ln{clave}Iteracion": (
                       f"{statistics.fmean(llegadas):.1f}"
                       if llegadas else "--"),
                   f"Ln{clave}Despues": sum(1 for k in llegadas
                                            if k > SEGMENTO)}
    cifras["LnSegmento"] = SEGMENTO
    return cifras


def main() -> None:
    inst = instancia()
    dist = inst.distancias.tolist()
    _, optimo, _ = cvrp_exacto(inst)
    rutas = optimo_local_vnd(inst)
    costo = costo_solucion(rutas, dist)
    assert sorted(QUITADOS) in [sorted(r) for r in rutas]
    filas, cifras, mejoradas = filas_traza(rutas, inst)
    escribir_tabla_latex(
        carpeta_tablas(9) / "traza_lns.tex",
        ["Paso", "Cliente", "Ruta", "Aumento", "Cliente", "Ruta",
         "Aumento"], filas, alineacion="@{}lclrclr@{}", decimales=1,
        encabezado_superior=(
            r"& \multicolumn{3}{c}{Reparación voraz} & "
            r"\multicolumn{3}{c}{Con arrepentimiento} \\ "
            r"\cmidrule(lr){2-4} \cmidrule(l){5-7}"),
        fuente=FUENTE)
    cifras |= segundo_paso(rutas, inst)
    cifras |= tabla_ejercicio(rutas, inst)
    cifras |= {"LnInicial": costo, "LnInicialRutas": rutas_texto(rutas),
               "LnOptimo": optimo, "LnD": D,
               "LnQuitados": ", ".join(map(str, QUITADOS[:-1]))
               + f" y {QUITADOS[-1]}"}
    # todas las destrucciones de D clientes, desde el óptimo local y
    # desde la solución que dio la reparación con arrepentimiento
    primera = destrucciones(rutas, inst, D)
    segunda = destrucciones(mejoradas, inst, D)
    cifras["LnDestrucciones"] = len(primera["Voraz"])
    for clave in ("Voraz", "Arrep"):
        cifras |= {
            f"LnMejoran{clave}": sum(1 for c in primera[clave]
                                     if c < round(costo, 1)),
            f"LnOptimo{clave}": sum(1 for c in segunda[clave]
                                    if c == round(optimo, 1)),
        }
    # las que mejoran llegan todas a la solución del arrepentimiento
    mejoran = {c for clave in ("Voraz", "Arrep") for c in primera[clave]
               if c < round(costo, 1)}
    assert mejoran == {round(cifras["LnArrep"], 1)}
    cifras |= corridas(rutas, inst, optimo)
    # el texto dice que las tres llegan al óptimo con todas las semillas
    assert all(cifras[f"Ln{clave}Llegan"] == len(SEMILLAS)
               for clave in ("Lns", "Alns", "Fijos"))
    cifras |= {"LnIteraciones": ITERACIONES, "LnSemillas": len(SEMILLAS)}
    # macros \cifraTr...: el prefijo evita choques con otros capítulos
    cifras = {f"Tr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(9) / "lns_cifras.tex", cifras,
                          decimales=1, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
