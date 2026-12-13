"""Las instancias de CVRPLIB del libro (secciones 5.1 y 5.2).

1. Cuenta las instancias de los conjuntos A, B y X incluidos en
   instancias/cvrplib/.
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

from mh.experimentos import escribir_cifras_latex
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


def resumir_conjunto(conjunto: str) -> dict[str, int]:
    """Número de instancias de un conjunto, su menor y su mayor número
    de clientes y cuántas soluciones publicadas se verificaron."""
    archivos = sorted((CARPETA / conjunto).glob("*.vrp"))
    clientes = []
    verificadas = 0
    for ruta in archivos:
        clientes.append(leer_cvrplib(ruta).num_clientes)
        sol = ruta.with_suffix(".sol")
        if sol.exists():
            factible, declarado, calculado = verificar_solucion(ruta, sol)
            if not factible or declarado != calculado:
                raise ValueError(f"{sol.name}: solución no verificada")
            verificadas += 1
    return {"instancias": len(archivos), "minimo": min(clientes),
            "maximo": max(clientes), "verificadas": verificadas}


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
    cifras: dict[str, object] = {"SolucionesVerificadas": 0}
    for conjunto in CONJUNTOS:
        resumen = resumir_conjunto(conjunto)
        print(conjunto, resumen)
        cifras[f"CvrConjunto{conjunto}"] = resumen["instancias"]
        cifras["SolucionesVerificadas"] += resumen["verificadas"]
    # resumen es ahora el del conjunto X, el último
    cifras["CvrMinX"] = resumen["minimo"]
    cifras["CvrMaxX"] = resumen["maximo"]
    cifras.update(dibujar())
    escribir_cifras_latex(carpeta_tablas(5) / "cvrplib_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
