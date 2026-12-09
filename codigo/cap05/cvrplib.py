"""Las instancias de CVRPLIB del libro (secciones 5.1 y 5.2).

1. Resume los conjuntos A, B y X incluidos en instancias/cvrplib/
   (tablas/cap05/cvrplib.tex).
2. Verifica cada solución publicada (.sol): que sea factible y que su
   costo, recalculado con distancias EUC_2D, sea el declarado.
3. Dibuja A-n32-k5 y B-n31-k5 con sus rutas óptimas
   (figuras/cap05/ayb.pdf).

Las cifras citadas en el texto van a tablas/cap05/cvrplib_cifras.tex.
No hay aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap05.cvrplib
"""

from __future__ import annotations

from pathlib import Path

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import (
    crear_paneles,
    dibujar_rutas,
    estilo_libro,
    guardar_figura,
)
from mh.instancias import leer_cvrplib, leer_solucion_cvrplib
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.vrp import costo_solucion, es_factible

CARPETA = INSTANCIAS / "cvrplib"
CONJUNTOS = ("A", "B", "X")
FUENTE = "cap05/cvrplib.py (sin aleatoriedad)"


# [verificar_ini]
def verificar_solucion(
    ruta_vrp: Path, ruta_sol: Path
) -> tuple[bool, float | None, float]:
    """Comprueba una solución publicada en CVRPLIB.

    Devuelve si es factible (cada cliente una vez y ninguna ruta por
    encima de la capacidad), el costo que declara el archivo .sol y
    el costo recalculado con las distancias de la instancia.
    """
    instancia = leer_cvrplib(ruta_vrp)
    rutas, declarado = leer_solucion_cvrplib(ruta_sol)
    factible = es_factible(rutas, instancia)
    calculado = costo_solucion(rutas, instancia.distancias)
    return factible, declarado, calculado
# [verificar_fin]


def rango(valores: list[int]) -> str:
    """'31--79', o un solo número si todos son iguales."""
    a, b = min(valores), max(valores)
    return str(a) if a == b else f"{a}--{b}"


def resumir_conjunto(conjunto: str) -> tuple[list[object], int]:
    """Fila de la tabla y número de soluciones verificadas."""
    archivos = sorted((CARPETA / conjunto).glob("*.vrp"))
    clientes, capacidades, demandas = [], [], []
    verificadas = 0
    for ruta in archivos:
        inst = leer_cvrplib(ruta)
        clientes.append(inst.num_clientes)
        capacidades.append(inst.capacidad)
        demandas += inst.demandas[1:]
        sol = ruta.with_suffix(".sol")
        if sol.exists():
            factible, declarado, calculado = verificar_solucion(ruta, sol)
            if not factible or declarado != calculado:
                raise ValueError(f"{sol.name}: solución no verificada")
            verificadas += 1
    fila = [conjunto, len(archivos), rango(clientes), rango(capacidades),
            rango(demandas), verificadas]
    return fila, verificadas


def dibujar() -> dict[str, object]:
    """A-n32-k5 y B-n31-k5 con sus rutas óptimas."""
    estilo_libro()
    figura, paneles = crear_paneles(2, proporcion=0.5)
    cifras: dict[str, object] = {}
    for panel, nombre in zip(paneles, ("A-n32-k5", "B-n31-k5")):
        ruta = CARPETA / nombre[0] / f"{nombre}.vrp"
        inst = leer_cvrplib(ruta)
        rutas, costo = leer_solucion_cvrplib(ruta.with_suffix(".sol"))
        dibujar_rutas(panel, inst.coordenadas, rutas)
        panel.set_title(f"{nombre}, costo {costo}")
        panel.set_axis_off()
        clave = nombre[0]
        cifras[f"Costo{clave}"] = costo
        cifras[f"Rutas{clave}"] = len(rutas)
        cifras[f"Clientes{clave}"] = inst.num_clientes
        if clave == "A":
            real = leer_cvrplib(ruta, tipo_distancia="REAL")
            cifras["CostoRealA"] = float(
                costo_solucion(rutas, real.distancias))
    guardar_figura(figura, carpeta_figuras(5) / "ayb.pdf")
    return cifras


def main() -> None:
    filas, total = [], 0
    for conjunto in CONJUNTOS:
        fila, verificadas = resumir_conjunto(conjunto)
        filas.append(fila)
        total += verificadas
        print(fila)
    escribir_tabla_latex(
        carpeta_tablas(5) / "cvrplib.tex",
        ["Conjunto", "Instancias", r"Clientes \(n\)",
         r"Capacidad \(Q\)", r"Demandas \(q_i\)", "Con solución"],
        filas, alineacion="@{}lrrrrr@{}", fuente=FUENTE)
    cifras = {"SolucionesVerificadas": total, **dibujar()}
    escribir_cifras_latex(carpeta_tablas(5) / "cvrplib_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
