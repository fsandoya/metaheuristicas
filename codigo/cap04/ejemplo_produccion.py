"""Programación de la producción: una máquina y flow shop.

Genera (sección 4.8):

- tablas/cap04/camiones.tex y tablas/cap04/reglas_maquina.tex: los
  cinco camiones del taller y lo que logra cada regla de prioridad;
- tablas/cap04/fssp5x5.tex y tablas/cap04/terminaciones_pfsp.tex:
  los tiempos del flow shop y los C_ik de la secuencia del ejemplo;
- tablas/cap04/produccion_cifras.tex: las cifras que cita el texto;
- figuras/cap04/gantt_pfsp.pdf: diagrama de Gantt del flow shop.

Todo se resuelve por enumeración. Trabajos y máquinas se numeran
desde 1 en el texto. No hay aleatoriedad. Uso, desde codigo/:
python -m cap04.ejemplo_produccion
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations

from cap04.datos import ejemplos
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.flowshop import cota_inferior_taillard, makespan
from mh.flowshop import tiempos_terminacion
from mh.graficos import (
    crear_paneles,
    diagrama_gantt,
    estilo_libro,
    guardar_figura,
)
from mh.instancias import leer_flowshop_simple
from mh.maquina import (
    regla_edd,
    regla_spt,
    regla_wspt,
    retraso_maximo,
    suma_terminaciones,
    tardanza_total,
)
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas

FUENTE = "cap04/ejemplo_produccion.py (sin aleatoriedad)"
SECUENCIA_PFSP = [1, 0, 3, 2, 4]  # 2-1-4-3-5 en el texto (2.ª ed.)


def secuencia_texto(secuencia: Sequence[int]) -> str:
    """[1, 0, 3] -> 2-1-4."""
    return "-".join(str(j + 1) for j in secuencia)


def una_maquina(datos: dict) -> dict:
    """Tabla de datos, tabla de reglas y cifras de una máquina."""
    p, d, w = datos["p"], datos["d"], datos["w"]
    n = len(p)
    escribir_tabla_latex(
        carpeta_tablas(4) / "camiones.tex",
        [r"Camión \(j\)", r"\(p_j\) (h)", r"\(d_j\) (h)", r"\(w_j\)"],
        [[j + 1, p[j], d[j], w[j]] for j in range(n)],
        alineacion="@{}cccc@{}", fuente=FUENTE)
    todas = list(permutations(range(n)))
    optima_t = min(todas, key=lambda s: tardanza_total(s, p, d))
    optima_wt = min(todas, key=lambda s: tardanza_total(s, p, d, w))
    filas = []
    for nombre, s in (("SPT", regla_spt(p)), ("EDD", regla_edd(d)),
                      ("WSPT", regla_wspt(p, w)),
                      (r"Óptima para \(\sum T_j\)", optima_t),
                      (r"Óptima para \(\sum w_j T_j\)", optima_wt)):
        filas.append([nombre, secuencia_texto(s),
                      suma_terminaciones(s, p),
                      suma_terminaciones(s, p, w),
                      retraso_maximo(s, p, d), tardanza_total(s, p, d),
                      tardanza_total(s, p, d, w)])
    escribir_tabla_latex(
        carpeta_tablas(4) / "reglas_maquina.tex",
        ["Regla", "Secuencia", r"\(\sum C_j\)", r"\(\sum w_j C_j\)",
         r"\(L_{\max}\)", r"\(\sum T_j\)", r"\(\sum w_j T_j\)"],
        filas, alineacion="@{}llrrrrr@{}", fuente=FUENTE)
    minimos = {
        "C": min(suma_terminaciones(s, p) for s in todas),
        "wC": min(suma_terminaciones(s, p, w) for s in todas),
        "L": min(retraso_maximo(s, p, d) for s in todas),
    }
    assert suma_terminaciones(regla_spt(p), p) == minimos["C"]
    assert suma_terminaciones(regla_wspt(p, w), p, w) == minimos["wC"]
    assert retraso_maximo(regla_edd(d), p, d) == minimos["L"]
    optimas_t = [s for s in todas if tardanza_total(s, p, d)
                 == tardanza_total(optima_t, p, d)]
    return {
        "MaqN": n,
        "MaqSecuencias": len(todas),
        "MaqTotal": sum(p),
        "MaqSpt": secuencia_texto(regla_spt(p)),
        "MaqEdd": secuencia_texto(regla_edd(d)),
        "MaqEddT": tardanza_total(regla_edd(d), p, d),
        "MaqEddL": retraso_maximo(regla_edd(d), p, d),
        "MaqSptT": tardanza_total(regla_spt(p), p, d),
        "MaqOptimaT": secuencia_texto(optima_t),
        "MaqT": tardanza_total(optima_t, p, d),
        "MaqOptimasT": len(optimas_t),
        "MaqOptimaTL": retraso_maximo(optima_t, p, d),
    }


def flow_shop(barras: list) -> dict:
    """Tablas y cifras del flow shop 5 x 5 de la 2.ª edición."""
    ruta = INSTANCIAS / "libro" / "fssp5x5_libro.txt"
    inst = leer_flowshop_simple(ruta)
    p = inst.tiempos
    m, n = inst.num_maquinas, inst.num_trabajos
    escribir_tabla_latex(
        carpeta_tablas(4) / "fssp5x5.tex",
        [r"Máquina \(i\)", *[f"{j + 1}" for j in range(n)]],
        [[i + 1, *p[i]] for i in range(m)],
        alineacion="@{}c" + "r" * n + "@{}", fuente=FUENTE)
    C = tiempos_terminacion(SECUENCIA_PFSP, p)
    escribir_tabla_latex(
        carpeta_tablas(4) / "terminaciones_pfsp.tex",
        [r"Máquina \(i\)",
         *[f"{k + 1} ({j + 1})" for k, j in enumerate(SECUENCIA_PFSP)]],
        [[i + 1, *C[i]] for i in range(m)],
        alineacion="@{}c" + "r" * n + "@{}", fuente=FUENTE,
        encabezado_superior=(
            rf"& \multicolumn{{{n}}}{{c@{{}}}}{{Posición \(k\) "
            r"(trabajo \(\pi_k\))} \\ \cmidrule(l){2-" + f"{n + 1}}}"))
    for k, j in enumerate(SECUENCIA_PFSP):
        for i in range(m):
            barras.append((i, C[i][k] - p[i][j], p[i][j], str(j + 1)))
    valores = {s: makespan(list(s), p) for s in permutations(range(n))}
    optimo = min(valores.values())
    return {
        "FsCmax": makespan(SECUENCIA_PFSP, p),
        "FsSecuencia": secuencia_texto(SECUENCIA_PFSP),
        "FsSecuencias": len(valores),
        "FsOptimo": optimo,
        "FsOptimas": sum(1 for v in valores.values() if v == optimo),
        "FsPeor": max(valores.values()),
        "FsCota": cota_inferior_taillard(p),
        "FsCdos": C[1][1],
        "FsCunoDos": C[0][1],
        "FsCdosUno": C[1][0],
        "FsPdosUno": p[1][SECUENCIA_PFSP[1]],
    }


def dibujar(barras: list, filas: list, archivo: str) -> None:
    """Diagrama de Gantt; el gris de cada barra depende del trabajo."""
    estilo_libro()
    figura, ejes = crear_paneles(1, proporcion=0.06 * len(filas) + 0.1)
    tonos = [int(b[3]) - 1 for b in barras]
    diagrama_gantt(ejes[0], barras, filas, tonos)
    guardar_figura(figura, carpeta_figuras(4) / archivo)


def main() -> None:
    datos = ejemplos()
    cifras = una_maquina(datos["taller_camiones"])
    barras_fs: list = []
    cifras |= flow_shop(barras_fs)
    dibujar(barras_fs, [f"M{i + 1}" for i in range(5)],
            "gantt_pfsp.pdf")
    escribir_cifras_latex(carpeta_tablas(4) / "produccion_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
