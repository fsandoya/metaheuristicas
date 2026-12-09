"""El CVRP de diez clientes resuelto al óptimo (sección 4.7).

A partir de ``instancias/libro/vrp10_libro.vrp`` genera:

- tablas/cap04/vrp10.tex: coordenadas y demandas de los clientes;
- tablas/cap04/vrp_cifras.tex: las cifras que cita el texto;
- figuras/cap04/vrp10.pdf: las rutas óptimas.

El óptimo se obtiene con ``mh.vrp.cvrp_exacto`` (partición de
conjuntos). Las distancias son euclidianas sin redondeo, como en la
2.ª edición. No hay aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap04.ejemplo_vrp
"""

from __future__ import annotations

from collections.abc import Sequence

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import (
    crear_figura,
    dibujar_rutas,
    estilo_libro,
    guardar_figura,
)
from mh.instancias import InstanciaCVRP, leer_cvrplib
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.vrp import carga_ruta, costo_ruta, cvrp_exacto, es_factible

FUENTE = "cap04/ejemplo_vrp.py (sin aleatoriedad)"
RUTA = INSTANCIAS / "libro" / "vrp10_libro.vrp"


def ruta_texto(ruta: Sequence[int]) -> str:
    """[5, 6, 8] -> 0-5-6-8-0."""
    return "-".join(str(k) for k in [0, *ruta, 0])


def numero_bell(n: int) -> int:
    """Número de particiones de un conjunto de n elementos (triángulo
    de Bell): cuántas formas hay de repartir n clientes en rutas si
    no hubiera capacidad."""
    fila = [1]
    for _ in range(n - 1):
        nueva = [fila[-1]]
        for valor in fila:
            nueva.append(nueva[-1] + valor)
        fila = nueva
    return fila[-1]


def escribir_datos(inst: InstanciaCVRP) -> None:
    """Coordenadas y demanda del depósito y de cada cliente."""
    x0, y0 = inst.coordenadas[0]
    filas = [["0 (depósito)", x0, y0, "--"]]
    for k, (x, y) in enumerate(inst.coordenadas[1:], start=1):
        filas.append([k, x, y, inst.demandas[k]])
    escribir_tabla_latex(
        carpeta_tablas(4) / "vrp10.tex",
        ["Nodo", r"\(x\)", r"\(y\)", r"Demanda \(q_i\)"], filas,
        alineacion="@{}lrrr@{}", decimales=0, fuente=FUENTE)


def dibujar(inst: InstanciaCVRP, rutas: list[list[int]]) -> None:
    """Rutas óptimas; el depósito es el cuadrado."""
    estilo_libro()
    figura, ejes = crear_figura(ancho_relativo=0.55, proporcion=1.0)
    dibujar_rutas(ejes, inst.coordenadas, rutas)
    for k, (x, y) in enumerate(inst.coordenadas):
        ejes.annotate(str(k), (x, y), xytext=(4, 3),
                      textcoords="offset points", fontsize=7)
    ejes.set_axis_off()
    guardar_figura(figura, carpeta_figuras(4) / "vrp10.pdf")


def main() -> None:
    inst = leer_cvrplib(RUTA, tipo_distancia="REAL")
    escribir_datos(inst)
    rutas, costo, subconjuntos = cvrp_exacto(inst)
    assert es_factible(rutas, inst)
    rutas.sort(key=lambda r: -carga_ruta(r, inst.demandas))
    dibujar(inst, rutas)
    total = sum(inst.demandas)
    minimo = -(-total // inst.capacidad)
    textos = [f"{ruta_texto(r)} (carga {carga_ruta(r, inst.demandas)}"
              f", {costo_ruta(r, inst.distancias):.2f})" for r in rutas]
    cifras = {
        "VrpN": inst.num_clientes,
        "VrpQ": inst.capacidad,
        "VrpDemanda": total,
        "VrpMinimo": minimo,
        "VrpParticiones": numero_bell(inst.num_clientes),
        "VrpSubconjuntos": subconjuntos,
        "VrpCosto": float(costo),
        "VrpRutas": len(rutas),
        "VrpRutasTexto": "; ".join(textos[:-1]) + " y " + textos[-1],
    }
    escribir_cifras_latex(carpeta_tablas(4) / "vrp_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
