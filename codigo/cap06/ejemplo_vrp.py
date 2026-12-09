"""Ahorros y barrido en los diez clientes (secciones 6.5 y 6.6).

Usa los diez clientes del capítulo 4 (instancias/libro/vrp10_libro.vrp),
con distancias euclidianas sin redondeo, como en el capítulo 4, y
genera:

- tablas/cap06/traza_ahorros.tex: los pares en orden de ahorro, hasta
  la última unión, con la decisión de la heurística;
- tablas/cap06/barrido.tex: el ángulo y la demanda de cada cliente y
  su ruta en dos barridos;
- tablas/cap06/vrp_cifras.tex: las cifras que cita el texto;
- figuras/cap06/barrido.pdf: los dos barridos.

No hay aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap06.ejemplo_vrp
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import (
    crear_paneles,
    dibujar_rutas,
    estilo_libro,
    guardar_figura,
)
from mh.instancias import InstanciaCVRP, leer_cvrplib
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.vrp import (
    ahorros,
    angulos,
    barrido,
    barrido_rotaciones,
    carga_ruta,
    costo_ruta,
    costo_solucion,
    cvrp_exacto,
    es_factible,
)

FUENTE = "cap06/ejemplo_vrp.py (sin aleatoriedad)"
RUTA = INSTANCIAS / "libro" / "vrp10_libro.vrp"
DECISIONES = {"unir": "se unen", "misma ruta": "ya en la misma ruta",
              "no es extremo": "uno no es extremo",
              "capacidad": "excede la capacidad"}


def ruta_texto(ruta: Sequence[int]) -> str:
    """[5, 6, 8] -> 0-5-6-8-0."""
    return "-".join(str(k) for k in [0, *ruta, 0])


def rutas_texto(rutas: Sequence[Sequence[int]],
                inst: InstanciaCVRP) -> str:
    """Rutas con su carga y su costo, separadas por punto y coma."""
    textos = [f"{ruta_texto(r)} (carga {carga_ruta(r, inst.demandas)}"
              f", {costo_ruta(r, inst.distancias):.2f})" for r in rutas]
    return "; ".join(textos[:-1]) + " y " + textos[-1]


def tabla_ahorros(inst: InstanciaCVRP) -> tuple[list, list]:
    """Traza de los ahorros hasta la última unión."""
    traza: list = []
    rutas = ahorros(inst, traza=traza)
    ultima = max(k for k, t in enumerate(traza) if t[3] == "unir")
    clientes = range(1, inst.num_clientes + 1)
    filas, actuales = [], {i: [i] for i in clientes}
    for s, i, j, decision in traza[:ultima + 1]:
        formada = ""
        if decision == "unir":
            a = next(r for r in actuales.values() if i in r)
            b = next(r for r in actuales.values() if j in r)
            a = a if a[-1] == i else a[::-1]
            b = b if b[0] == j else b[::-1]
            union = a + b
            for k in union:
                actuales[k] = union
            formada = ruta_texto(union)
        filas.append([f"({i}, {j})", s, DECISIONES[decision], formada])
    escribir_tabla_latex(
        carpeta_tablas(6) / "traza_ahorros.tex",
        ["Par", r"\(s_{ij}\)", "Decisión", "Ruta formada"], filas,
        alineacion="@{}crll@{}", fuente=FUENTE)
    return rutas, traza


def grupo_de(rutas: Sequence[Sequence[int]]) -> dict[int, int]:
    """Número (desde 1) de la ruta de cada cliente."""
    return {c: k for k, r in enumerate(rutas, start=1) for c in r}


def tabla_barrido(inst: InstanciaCVRP, primera, mejor,
                  inicio: int) -> list[int]:
    """Clientes en orden angular, con su ruta en los dos barridos; los
    ángulos van en grados, con el signo menos de LaTeX."""
    theta = angulos(inst)
    orden = sorted(theta, key=lambda i: (theta[i], i))
    g1, g2 = grupo_de(primera), grupo_de(mejor)
    filas = [[i, f"\\({math.degrees(theta[i]):.1f}\\)",
              inst.demandas[i], g1[i], g2[i]] for i in orden]
    escribir_tabla_latex(
        carpeta_tablas(6) / "barrido.tex",
        ["Cliente", r"\(\theta_i\) (grados)", r"\(q_i\)",
         f"Desde el {orden[0]}", f"Desde el {orden[inicio]}"], filas,
        alineacion="@{}crrcc@{}", fuente=FUENTE)
    return orden


def cortes(orden: list[int], rutas, theta: dict[int, float]) -> list:
    """Ángulos de los rayos que separan las rutas del barrido: la
    bisectriz entre dos clientes seguidos de rutas distintas."""
    grupo = grupo_de(rutas)
    resultado = []
    for a, b in zip(orden, [*orden[1:], orden[0]]):
        if grupo[a] != grupo[b]:
            fin = theta[b] if theta[b] >= theta[a] else (theta[b]
                                                         + 2 * math.pi)
            resultado.append((theta[a] + fin) / 2)
    return resultado


def dibujar(inst: InstanciaCVRP, soluciones, ordenes, titulos) -> None:
    """Las rutas de dos barridos, con los rayos que las separan."""
    estilo_libro()
    figura, ejes = crear_paneles(2, proporcion=0.5)
    x0, y0 = inst.coordenadas[0]
    theta = angulos(inst)
    largo = 1.1 * max(math.dist((x0, y0), p) for p in inst.coordenadas)
    for panel, rutas, orden, titulo in zip(ejes, soluciones, ordenes,
                                           titulos):
        dibujar_rutas(panel, inst.coordenadas, rutas)
        for alfa in cortes(orden, rutas, theta):
            panel.plot([x0, x0 + largo * math.cos(alfa)],
                       [y0, y0 + largo * math.sin(alfa)], ":",
                       color="0.55", linewidth=0.8, zorder=0)
        for k, (x, y) in enumerate(inst.coordenadas):
            panel.annotate(str(k), (x, y), xytext=(4, 3),
                           textcoords="offset points", fontsize=7)
        panel.set_title(titulo, fontsize=8)
        panel.set_axis_off()
    guardar_figura(figura, carpeta_figuras(6) / "barrido.pdf")


def main() -> None:
    inst = leer_cvrplib(RUTA, tipo_distancia="REAL")
    _, optimo, _ = cvrp_exacto(inst)
    rutas_ahorros, traza = tabla_ahorros(inst)
    assert es_factible(rutas_ahorros, inst)
    costo_ahorros = costo_solucion(rutas_ahorros, inst.distancias)
    primera = barrido(inst)
    mejor, inicio = barrido_rotaciones(inst)
    for rutas in (primera, mejor):
        assert es_factible(rutas, inst)
    orden = tabla_barrido(inst, primera, mejor, inicio)
    costo_primera = costo_solucion(primera, inst.distancias)
    costo_mejor = costo_solucion(mejor, inst.distancias)
    dibujar(inst, (primera, mejor),
            (orden, orden[inicio:] + orden[:inicio]),
            (f"(a) Desde el cliente {orden[0]}: {costo_primera:.2f}",
             f"(b) Desde el cliente {orden[inicio]}: "
             f"{costo_mejor:.2f}"))
    uniones = sum(1 for t in traza if t[3] == "unir")
    s12 = next(t[0] for t in traza if t[1:3] == (1, 2))
    cifras = {
        "AhoPares": inst.num_clientes * (inst.num_clientes - 1) // 2,
        "AhoUniones": uniones,
        "AhoFilas": max(k for k, t in enumerate(traza)
                        if t[3] == "unir") + 1,
        "AhoSUnoDos": s12,
        "AhoCosto": float(costo_ahorros),
        "AhoRutas": len(rutas_ahorros),
        "AhoRutasTexto": rutas_texto(rutas_ahorros, inst),
        "AhoOptimo": float(optimo),
        "BarPrimero": orden[0],
        "BarPrimeraCosto": float(costo_primera),
        "BarPrimeraRutas": rutas_texto(primera, inst),
        "BarMejorInicio": orden[inicio],
        "BarMejorCosto": float(costo_mejor),
        "BarMejorRutas": rutas_texto(mejor, inst),
        "BarMejorGap": 100 * (costo_mejor - optimo) / optimo,
        "BarPrimeraGap": 100 * (costo_primera - optimo) / optimo,
    }
    escribir_cifras_latex(carpeta_tablas(6) / "vrp_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
