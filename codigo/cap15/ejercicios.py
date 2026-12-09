"""Datos de los ejercicios de traza manual del capítulo 15.

- Ejercicio de la partición: dos soluciones, P y Q, de la lista de
  ``soluciones_lns`` de cap15/ejemplo_particion.py (las de las
  posiciones PAR_P y PAR_Q), con el costo de cada ruta.
- Ejercicio del empaquetamiento en línea: la primera semilla s >= 1
  para la que N_OBJETOS pesos de Weibull (escala 45, forma 3, W = 100)
  dan menos contenedores con c06 que con el mejor ajuste, y este,
  menos que el primer ajuste o los mismos.

Escribe tablas/cap15/ejercicios_cifras.tex.

Uso, desde la carpeta codigo/:  python -m cap15.ejercicios
"""

from __future__ import annotations

from cap15 import empaquetamiento as em
from cap15.ejemplo_particion import instancia, particiones, soluciones_lns
from mh.aleatorio import crear_generador
from mh.contenedores import (
    empacar_en_linea,
    num_contenedores,
    pesos_weibull,
    prioridad_mejor_ajuste,
    prioridad_primer_ajuste,
)
from mh.experimentos import escribir_cifras_latex
from mh.matheuristica import ConjuntoRutas, guardar_rutas
from mh.rutas import carpeta_tablas
from mh.vrp import costo_ruta, costo_solucion, cvrp_exacto

PAR_P, PAR_Q = 3, 20
N_OBJETOS = 8
FUENTE = "cap15/ejercicios.py"


def rutas_con_costo(rutas, d) -> str:
    """0-2-1-9-0 (56.35); ... y ... para el enunciado."""
    textos = ["-".join(map(str, [0, *r, 0]))
              + f" ({costo_ruta(r, d):.2f})" for r in rutas]
    return "; ".join(textos[:-1]) + " y " + textos[-1]


def cifras_particion() -> dict:
    """Las dos soluciones del ejercicio y lo que da la partición."""
    inst = instancia()
    d = inst.distancias.tolist()
    _, optimo, _ = cvrp_exacto(inst)
    soluciones = soluciones_lns(inst, optimo)
    p, q = soluciones[PAR_P], soluciones[PAR_Q]
    conjunto: ConjuntoRutas = {}
    for x in (p, q):
        guardar_rutas(conjunto, x, d)
    todas = particiones(conjunto, inst.num_clientes)
    return {"ParP": rutas_con_costo(p, d),
            "ParQ": rutas_con_costo(q, d),
            "ParCostoP": f"{costo_solucion(p, d):.2f}",
            "ParCostoQ": f"{costo_solucion(q, d):.2f}",
            "ParConjuntos": len(conjunto),
            "ParParticiones": len(todas),
            "ParMejor": f"{todas[0][0]:.2f}"}


def semilla_en_linea() -> tuple[int, list[int]]:
    """Primera semilla en que c06 usa menos contenedores que el mejor
    ajuste y este no usa más que el primer ajuste."""
    c06 = em.candidatas()["c06_casi_exacto"]
    semilla = 1
    while True:
        pesos = pesos_weibull(N_OBJETOS, crear_generador(semilla))
        cuenta = [num_contenedores(empacar_en_linea(pesos, 100, f))
                  for f in (prioridad_primer_ajuste,
                            prioridad_mejor_ajuste, c06)]
        if cuenta[2] < cuenta[1] <= cuenta[0]:
            return semilla, pesos
        semilla += 1


def cifras_en_linea() -> dict:
    """Los pesos del ejercicio y el número de contenedores de cada
    regla."""
    semilla, pesos = semilla_en_linea()
    c06 = em.candidatas()["c06_casi_exacto"]
    cifras = {"LinSemilla": semilla, "LinN": N_OBJETOS,
              "LinPesos": ", ".join(map(str, pesos[:-1]))
              + f" y {pesos[-1]}"}
    for clave, f in (("Primer", prioridad_primer_ajuste),
                     ("Mejor", prioridad_mejor_ajuste), ("CSeis", c06)):
        cifras[f"Lin{clave}"] = num_contenedores(
            empacar_en_linea(pesos, 100, f))
    return cifras


def main() -> None:
    cifras = cifras_particion() | cifras_en_linea()
    # macros \cifraMatEj...: el prefijo evita choques entre capítulos
    cifras = {f"MatEj{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(15) / "ejercicios_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
