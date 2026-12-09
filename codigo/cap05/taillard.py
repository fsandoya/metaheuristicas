"""La instancia ta001 de Taillard (secciones 5.1 y 5.3).

1. Genera ta001 con su semilla publicada y comprueba que es idéntica
   al archivo original (instancias/taillard/referencia_ta001.txt).
2. Calcula la cota inferior de Taillard y los gaps de la secuencia
   1, 2, ..., 20 respecto de las dos cotas publicadas en 1993.

Las cifras citadas en el texto van a tablas/cap05/taillard_cifras.tex.
La única semilla es la de la instancia. Uso, desde la carpeta codigo/:
python -m cap05.taillard
"""

from __future__ import annotations

from mh.experimentos import (
    entero_latex,
    escribir_cifras_latex,
    gap,
)
from mh.flowshop import cota_inferior_taillard, makespan
from mh.instancias import instancia_taillard, leer_taillard
from mh.rutas import INSTANCIAS, carpeta_tablas

CARPETA = INSTANCIAS / "taillard"
SEMILLA_TA001 = 873_654_221  # columna 4 de taillard1993.txt
FUENTE = f"cap05/taillard.py, semilla de ta001 = {SEMILLA_TA001}"


def main() -> None:
    inst = instancia_taillard("ta001", CARPETA / "taillard1993.txt")
    original = leer_taillard(CARPETA / "referencia_ta001.txt")[0]
    if inst.tiempos != original.tiempos:
        raise ValueError("ta001 generada no coincide con el original")
    m, n = inst.num_maquinas, inst.num_trabajos
    cota = cota_inferior_taillard(inst.tiempos)
    if cota != inst.cota_inferior:
        raise ValueError("la cota inferior no coincide con la publicada")
    valor = makespan(list(range(n)), inst.tiempos)
    cifras = {
        "TaSemilla": entero_latex(SEMILLA_TA001),
        "TaN": n,
        "TaM": m,
        "TaSuperior": inst.cota_superior,
        "TaInferior": cota,
        "TaIdentidad": valor,
        "TaGapSup": gap(valor, inst.cota_superior),
        "TaGapInf": gap(valor, cota),
        "TaGapCotas": gap(inst.cota_superior, cota),
    }
    escribir_cifras_latex(carpeta_tablas(5) / "taillard_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, cifra in cifras.items():
        print(f"{clave}: {cifra}")


if __name__ == "__main__":
    main()
