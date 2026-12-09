"""Ejemplos a mano de la mochila: el furgón con cuatro envíos.

A partir de ``instancias/libro/mochila4_cap03.txt`` genera:

- tablas/cap03/objetos_mochila.tex: los datos de los cuatro envíos;
- tablas/cap03/tabla_dp.tex: la tabla F del Algoritmo 3.2, con las
  celdas de la reconstrucción en negrita (sección 3.4);
- tablas/cap03/voraz_mochila.tex: el voraz por razón valor/peso del
  Algoritmo 3.3 (sección 3.5);
- tablas/cap03/mochila_cifras.tex: las cifras que cita el texto, entre
  ellas las de la enumeración de los 2^4 vectores (sección 3.1).

Los objetos se numeran desde 1, como en el texto. No hay aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap03.ejemplo_mochila
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.instancias import leer_mochila
from mh.mochila import (
    InstanciaMochila,
    mochila_dp,
    mochila_enumeracion,
    peso_total,
    valor_total,
    voraz_modificado,
    voraz_razon,
)
from mh.rutas import INSTANCIAS, carpeta_tablas

RUTA = INSTANCIAS / "libro" / "mochila4_cap03.txt"
FUENTE = "cap03/ejemplo_mochila.py (sin aleatoriedad)"


def objetos(x: Sequence[int]) -> str:
    """Objetos elegidos, desde 1: [0, 1, 1, 0] -> "{2, 3}"."""
    elegidos = [str(j + 1) for j, xj in enumerate(x) if xj]
    return r"\(\{" + ", ".join(elegidos) + r"\}\)" if elegidos \
        else r"\(\emptyset\)"


def escribir_objetos(inst: InstanciaMochila) -> None:
    """Datos del ejemplo: ingreso y peso de cada envío."""
    filas = [[j + 1, v, w] for j, (v, w)
             in enumerate(zip(inst.valores, inst.pesos))]
    escribir_tabla_latex(
        carpeta_tablas(3) / "objetos_mochila.tex",
        [r"Envío \(j\)", r"Ingreso \(v_j\)", r"Peso \(w_j\)"],
        filas, alineacion="@{}ccc@{}", fuente=FUENTE)


def traza_enumeracion(inst: InstanciaMochila) -> list[list]:
    """Enumeración (sección 3.1): cada vector, su peso, su valor, si
    cabe y el mejor valor factible hasta ese momento (el incumbente)."""
    filas, mejor = [], 0
    for x in product((0, 1), repeat=inst.n):
        peso, valor = peso_total(x, inst), valor_total(x, inst)
        factible = peso <= inst.capacidad
        if factible and valor > mejor:
            mejor = valor
        filas.append(["".join(map(str, x)), peso, valor, factible,
                      mejor])
    return filas


def celdas_reconstruccion(inst: InstanciaMochila, F) -> set:
    """Celdas (j, c) que visita la reconstrucción del Algoritmo 3.2."""
    celdas, c = set(), int(inst.capacidad)
    for j in range(inst.n, 0, -1):
        celdas.add((j, c))
        if F[j][c] != F[j - 1][c]:
            c -= int(inst.pesos[j - 1])
    celdas.add((0, c))
    return celdas


def escribir_tabla_dp(inst: InstanciaMochila) -> tuple[list, list]:
    """Tabla F del Algoritmo 3.2, con la reconstrucción en negrita."""
    x, valor, F = mochila_dp(inst)
    marcadas = celdas_reconstruccion(inst, F)
    filas = []
    for j, fila in enumerate(F):
        datos = [j, None, None]  # la fila j = 0 no tiene objeto
        if j > 0:
            datos = [j, inst.valores[j - 1], inst.pesos[j - 1]]
        celdas = [rf"\textbf{{{f}}}" if (j, c) in marcadas else f
                  for c, f in enumerate(fila)]
        filas.append([*datos, *celdas])
    escribir_tabla_latex(
        carpeta_tablas(3) / "tabla_dp.tex",
        [r"\(j\)", r"\(v_j\)", r"\(w_j\)",
         *[rf"\(c={c}\)" for c in range(len(F[0]))]],
        filas,
        alineacion="@{}ccc" + "r" * len(F[0]) + "@{}", fuente=FUENTE)
    return x, F


def escribir_voraz(inst: InstanciaMochila) -> list[int]:
    """Voraz por razón valor/peso: orden, razón y decisión."""
    orden = sorted(range(inst.n),
                   key=lambda j: -inst.valores[j] / inst.pesos[j])
    filas, carga = [], 0
    for k, j in enumerate(orden, start=1):
        cabe = carga + inst.pesos[j] <= inst.capacidad
        carga += inst.pesos[j] if cabe else 0
        filas.append([k, j + 1, inst.valores[j], inst.pesos[j],
                      f"{inst.valores[j] / inst.pesos[j]:.2f}",
                      "se toma" if cabe else "no cabe", carga])
    escribir_tabla_latex(
        carpeta_tablas(3) / "voraz_mochila.tex",
        ["Paso", r"Objeto \(j\)", r"\(v_j\)", r"\(w_j\)",
         r"\(v_j / w_j\)", "Decisión", "Carga"],
        filas, alineacion="@{}rrrrrlr@{}", fuente=FUENTE)
    return voraz_razon(inst)


def main() -> None:
    inst = leer_mochila(RUTA)
    escribir_objetos(inst)
    filas = traza_enumeracion(inst)
    x_dp, F = escribir_tabla_dp(inst)
    x_enum, valor_enum = mochila_enumeracion(inst)
    assert x_enum == x_dp and valor_enum == F[-1][-1]
    x_voraz = escribir_voraz(inst)
    x_mod = voraz_modificado(inst)
    cifras = {
        "MochN": inst.n,
        "MochCapacidad": inst.capacidad,
        "MochVectores": len(filas),
        "MochFactibles": sum(1 for f in filas if f[3]),
        "MochCambios": len({f[-1] for f in filas} - {0}),
        "MochOptimo": valor_enum,
        "MochOptimoObjetos": objetos(x_enum),
        "MochOptimoPeso": peso_total(x_enum, inst),
        "MochCeldas": len(F) * len(F[0]),
        "MochVoraz": valor_total(x_voraz, inst),
        "MochVorazObjetos": objetos(x_voraz),
        "MochMasValioso": max(inst.valores),
        "MochModificado": valor_total(x_mod, inst),
        "MochGapVoraz": 100 * (valor_enum - valor_total(x_voraz, inst))
        / valor_enum,
    }
    escribir_cifras_latex(carpeta_tablas(3) / "mochila_cifras.tex",
                          cifras, decimales=1, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
