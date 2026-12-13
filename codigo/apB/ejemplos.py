"""Ejemplos B.1 a B.5 del apéndice B: modelos exactos con HiGHS.

- Ejemplo B.1: el recubrimiento de las nueve ciudades (sección 4.2,
  radio de 200 km) con el Código B.1, contra la enumeración; y el de
  las 33 ciudades del cuadro del MTOP, que ya no se puede enumerar.
- Ejemplo B.2: el Algoritmo B.1 en las nueve ciudades, ronda por
  ronda, y las cotas de las relajaciones lineales del DFJ y del MTZ.
- Ejemplo B.3: el modelo MTZ en las gasolineras de Guayaquil
  (sección 3.6.2).
- Ejemplo B.4: el modelo de dos índices en los diez clientes (4.7) y
  en A-n32-k5 de CVRPLIB, con K = 5 y un límite de LIMITE_CVRP
  segundos.
- Ejemplo B.5: el modelo posicional en el flow shop 5 x 5 (4.8) y en
  ta001 y ta011 de Taillard; ta011, con un límite de LIMITE_FS
  segundos.

No hay aleatoriedad. Las corridas largas (ta001, ta011 y A-n32-k5) se
guardan en apB/resultados/ejemplos.csv; con --solo-tablas se leen de
ahí y no se corren. Sus tiempos dependen del equipo: los del libro se
midieron con el proceso fijado a un núcleo rápido.

Escribe tablas/apB/ejemplos_cifras.tex.
Uso, desde la carpeta codigo/:  python -m apB.ejemplos
"""

from __future__ import annotations

import math
import sys

from apB import RESULTADOS, TABLAS
from apB.recubrimiento import recubrimiento_highs
from cap03.ejemplo_gasolineras import km_entero, leer_datos
from cap04.datos import ciudades_ecuador
from cap04.ejemplo_ciudades import RADIO
from cap09.experimento import CSV_CORRIDAS, guardar, leer
from mh.conjuntos import (
    es_recubrimiento,
    matriz_cobertura,
    optimo_enumeracion,
)
from mh.exactos import (
    cota_dfj,
    cota_mtz,
    cvrp_dos_indices,
    flow_shop_posicional,
    tsp_dfj,
    tsp_mtz,
)
from mh.experimentos import escribir_cifras_latex, gap
from mh.instancias import (
    instancia_taillard,
    leer_cvrplib,
    leer_distancias_csv,
    leer_flowshop_simple,
    leer_optimos_taillard,
    leer_solucion_cvrplib,
)
from mh.rutas import INSTANCIAS
from mh.tsp import held_karp
from mh.vrp import cvrp_exacto

FUENTE = "apB/ejemplos.py (sin aleatoriedad)"
LIBRO = INSTANCIAS / "libro"
TAILLARD = INSTANCIAS / "taillard"
CVRP_GRANDE = "A-n32-k5"
LIMITE_CVRP = 600.0  # segundos
LIMITE_FS = 300.0  # segundos para ta011
CSV = RESULTADOS / "ejemplos.csv"
COLUMNAS = ("instancia", "valor", "cota", "optimo", "rondas",
            "desigualdades", "nodos", "segundos")


def lista(nombres: list[str]) -> str:
    """Nombres separados por comas, con "y" antes del último."""
    return ", ".join(nombres[:-1]) + " y " + nombres[-1]


def recorrido(ciclo: list[int], nombres: list[str] | None = None,
              base: int = 0) -> str:
    """Ciclo que vuelve al inicio, con guiones: 0-8-7-...-0."""
    puntos = [*ciclo, ciclo[0]]
    if nombres is None:
        return "-".join(str(c + base) for c in puntos)
    return "-".join(nombres[c] for c in puntos)


def recubrimientos() -> dict:
    """Ejemplo B.1."""
    nombres, _, km = ciudades_ecuador()
    a = matriz_cobertura(km, RADIO)
    elegidos, valor = recubrimiento_highs(a, [1] * len(km))
    optimos, optimo = optimo_enumeracion(a, [1] * len(km),
                                         es_recubrimiento)
    assert valor == optimo
    assert [int(j in elegidos) for j in range(len(km))] in optimos
    nombres33, km33 = leer_distancias_csv(LIBRO / "ecuador33_mtop.csv")
    elegidos33, valor33 = recubrimiento_highs(
        matriz_cobertura(km33, RADIO), [1] * len(km33))
    return {
        "HgRadio": RADIO,
        "HgCiudades": len(km),
        "HgCentros": round(valor),
        "HgCentrosTexto": lista([nombres[j] for j in elegidos]),
        "HgSoluciones": len(optimos),
        "HgMtopN": len(km33),
        "HgMtopVectores": 2 ** len(km33),
        "HgMtopCentros": round(valor33),
        "HgMtopTexto": lista([nombres33[j] for j in elegidos33]),
    }


def gira_ciudades() -> dict:
    """Ejemplo B.2: las rondas, el ciclo y las dos cotas."""
    nombres, _, km = ciudades_ecuador()
    r = tsp_dfj(km)
    ciclo_hk, optimo = held_karp(km)
    assert r.optimo and r.valor == optimo
    ciclo = r.solucion  # en el sentido de Held y Karp, como en 4.6
    if ciclo[1] != ciclo_hk[1]:
        ciclo = [ciclo[0], *reversed(ciclo[1:])]
    primeras = [r"\{" + ", ".join(nombres[c] for c in S) + r"\}"
                for S in r.traza[0][1]]
    intermedios = [str(round(v)) for v, _ in r.traza[1:-1]]
    cota_lp, rondas_lp = cota_dfj(km)
    return {
        "HgGiraRondas": r.rondas,
        "HgGiraDesig": r.desigualdades,
        "HgGiraNodos": r.nodos,
        "HgGiraPrimera": round(r.traza[0][0]),
        "HgGiraSubciclos": len(r.traza[0][1]),
        "HgGiraPartes": lista(primeras),
        "HgGiraIntermedios": lista(intermedios),
        "HgGiraKm": round(r.valor),
        "HgGiraCiclo": recorrido(ciclo, nombres),
        "HgGiraCotaDfj": f"{cota_lp:.1f}",
        "HgGiraCotaRondas": rondas_lp,
        "HgGiraCotaMtz": f"{cota_mtz(km):.1f}",
    }


def gasolineras() -> dict:
    """Ejemplo B.3."""
    _, metros, _ = leer_datos()
    r = tsp_mtz(metros)
    _, optimo = held_karp(metros)
    assert r.optimo and r.valor == optimo
    n = len(metros)
    return {
        "HgGasN": n,
        "HgGasVariables": n * (n - 1) + n - 1,
        "HgGasRestricciones": 2 * n + (n - 1) * (n - 2),
        "HgGasRecorrido": recorrido(r.solucion),
        "HgGasKm": km_entero(r.valor),  # como en la sección 3.6.2
        "HgGasNodos": r.nodos,
        "HgGasCotaMtz": f"{cota_mtz(metros) / 1000:.1f}",
    }


def diez_clientes() -> dict:
    """Ejemplo B.4, la parte rápida: los diez clientes."""
    inst = leer_cvrplib(LIBRO / "vrp10_libro.vrp", tipo_distancia="REAL")
    r = cvrp_dos_indices(inst)
    _, optimo, _ = cvrp_exacto(inst)
    assert r.optimo and abs(r.valor - optimo) < 1e-9
    return {
        "HgVrpN": len(inst.demandas) - 1,
        "HgVrpAristas": len(inst.demandas) * (len(inst.demandas) - 1)
        // 2,
        "HgVrpCosto": f"{r.valor:.2f}",
        "HgVrpRondas": r.rondas,
        "HgVrpDesig": r.desigualdades,
        "HgVrpNodos": r.nodos,
        "HgVrpRutas": lista([recorrido([0, *ruta])
                              for ruta in sorted(r.solucion)]),
    }


def flow_shop_pequeno() -> dict:
    """Ejemplo B.5, la parte rápida: el flow shop 5 x 5."""
    inst = leer_flowshop_simple(LIBRO / "fssp5x5_libro.txt")
    r = flow_shop_posicional(inst.tiempos)
    m, n = len(inst.tiempos), len(inst.tiempos[0])
    return {
        "HgFsMakespan": r.valor,
        "HgFsSecuencia": "-".join(str(j + 1) for j in r.solucion),
        "HgFsBinarias": n * n,
        "HgFsContinuas": m * n,
        "HgFsNodos": r.nodos,
    }


def corridas_largas() -> None:
    """ta001, ta011 y A-n32-k5; guarda el CSV."""
    filas = []
    for nombre, limite in (("ta001", None), ("ta011", LIMITE_FS)):
        inst = instancia_taillard(nombre, TAILLARD / "taillard1993.txt")
        r = flow_shop_posicional(inst.tiempos, limite=limite)
        filas.append([nombre, r.valor, round(r.cota, 4), int(r.optimo),
                      1, 0, r.nodos, round(r.segundos, 1)])
        print(filas[-1], flush=True)
    inst = leer_cvrplib(INSTANCIAS / "cvrplib" / "A" /
                        f"{CVRP_GRANDE}.vrp")
    r = cvrp_dos_indices(inst, max_vehiculos=inst.num_vehiculos,
                         limite=LIMITE_CVRP)
    filas.append([CVRP_GRANDE, r.valor or "", round(r.cota, 4),
                  int(r.optimo), r.rondas, r.desigualdades, r.nodos,
                  round(r.segundos, 1)])
    print(filas[-1], flush=True)
    guardar(CSV, COLUMNAS, filas)


def comparacion_ta011(valor: int) -> dict:
    """La secuencia de HiGHS en ta011 frente a las del Experimento del
    capítulo 9 (cap09/resultados/experimento.csv): la de NEH con el
    descenso y la peor de las corridas de las metaheurísticas."""
    filas = [f for f in leer(CSV_CORRIDAS) if f["instancia"] == "ta011"]
    neh = next(int(f["mejor"]) for f in filas if f["metodo"] == "neh+ls")
    otras = [int(f["mejor"]) for f in filas if f["metodo"] != "neh+ls"]
    assert neh < valor and max(otras) < valor
    return {"HgTaOnceNeh": neh, "HgTaOnceCorridas": len(otras),
            "HgTaOncePeorMeta": max(otras)}


def cifras_largas() -> dict:
    """Cifras de las corridas largas, leídas del CSV."""
    filas = {f["instancia"]: f for f in leer(CSV)}
    optimos = leer_optimos_taillard(TAILLARD / "optimos.txt")
    _, publicado = leer_solucion_cvrplib(
        INSTANCIAS / "cvrplib" / "A" / f"{CVRP_GRANDE}.sol")
    t1, t11, v = filas["ta001"], filas["ta011"], filas[CVRP_GRANDE]
    assert t1["optimo"] == "1"
    assert int(t1["valor"]) == optimos["ta001"]
    ta001 = instancia_taillard("ta001", TAILLARD / "taillard1993.txt")
    return {
        "HgTaUnoMakespan": t1["valor"],
        "HgTaUnoBinarias": len(ta001.tiempos[0]) ** 2,
        "HgTaUnoSeg": round(float(t1["segundos"])),
        "HgTaUnoNodos": int(t1["nodos"]),
        "HgTaOnceTermina": "sí" if t11["optimo"] == "1" else "no",
        "HgTaOnceLimite": round(LIMITE_FS / 60),
        "HgTaOnceValor": t11["valor"],
        "HgTaOnceCota": math.ceil(float(t11["cota"]) - 1e-6),
        "HgTaOnceOptimo": optimos["ta011"],
        "HgTaOnceGap": f"{gap(int(t11['valor']), optimos['ta011']):.2f}",
        "HgTaOnceNodos": int(t11["nodos"]),
        **comparacion_ta011(int(t11["valor"])),
        "HgCvrpNombre": CVRP_GRANDE,
        "HgCvrpTermina": "sí" if v["optimo"] == "1" else "no",
        "HgCvrpLimite": round(LIMITE_CVRP / 60),
        "HgCvrpRondas": v["rondas"],
        "HgCvrpDesig": v["desigualdades"],
        "HgCvrpCota": f"{float(v['cota']):.1f}",
        "HgCvrpOptimo": round(publicado),
    }


def main() -> None:
    if "--solo-tablas" not in sys.argv:
        corridas_largas()
    cifras = {}
    for parte in (recubrimientos, gira_ciudades, gasolineras,
                  diez_clientes, flow_shop_pequeno, cifras_largas):
        cifras.update(parte())
    escribir_cifras_latex(TABLAS / "ejemplos_cifras.tex", cifras,
                          fuente=FUENTE)
    for clave, valor in cifras.items():
        print(clave, valor)


if __name__ == "__main__":
    main()
