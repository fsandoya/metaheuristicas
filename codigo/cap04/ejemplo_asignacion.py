"""Asignación generalizada: las órdenes de los técnicos.

Genera (sección 4.4):

- tablas/cap04/tecnicos.tex: costos, horas y horas disponibles;
- tablas/cap04/asignacion_cifras.tex: las cifras que cita el texto.

El ejemplo se resuelve por enumeración. Los técnicos y las órdenes
se numeran desde 1 en el texto. No hay aleatoriedad. Uso, desde la
carpeta codigo/:  python -m cap04.ejemplo_asignacion
"""

from __future__ import annotations

from collections.abc import Sequence

from cap04.datos import ejemplos
from mh.asignacion import (
    cargas_gap,
    costo_gap,
    es_factible_gap,
    gap_enumeracion,
)
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas

FUENTE = "cap04/ejemplo_asignacion.py (sin aleatoriedad)"


def escribir_tecnicos(datos: dict) -> None:
    """Costos c_ij y horas a_ij por técnico i y orden j; horas b_i."""
    costos, horas = datos["costos"], datos["horas"]
    b = datos["disponibles"]
    n = len(costos[0])
    columnas = n + 2

    def titulo(texto: str) -> list[str]:
        return [rf"\multicolumn{{{columnas}}}{{@{{}}l}}{{{texto}}}"]

    filas = [titulo(r"\emph{Costo} \(c_{ij}\) (dólares)")]
    filas += [[i + 1, *fila, ""] for i, fila in enumerate(costos)]
    filas.append(titulo(r"\emph{Horas} \(a_{ij}\)"))
    filas += [[i + 1, *fila, b[i]] for i, fila in enumerate(horas)]
    escribir_tabla_latex(
        carpeta_tablas(4) / "tecnicos.tex",
        [r"Técnico \(i\)", *[str(j + 1) for j in range(n)],
         r"\(b_i\)"],
        filas, alineacion="@{}c" + "r" * n + "r@{}", fuente=FUENTE)


def ordenes_texto(asignacion: Sequence[int], m: int) -> str:
    """Técnico 1: órdenes {3, 4}; técnico 2: ... (desde 1)."""
    partes = []
    for i in range(m):
        tareas = [str(j + 1) for j, a in enumerate(asignacion) if a == i]
        partes.append(rf"técnico {i + 1}, \{{{', '.join(tareas)}\}}")
    return "; ".join(partes)


def main() -> None:
    datos = ejemplos()
    tec = datos["tecnicos"]
    escribir_tecnicos(tec)
    costos, horas, b = tec["costos"], tec["horas"], tec["disponibles"]
    m = len(costos)
    asignacion, costo, factibles = gap_enumeracion(costos, horas, b)
    barata = [min(range(m), key=lambda i: costos[i][j])
              for j in range(len(costos[0]))]
    carga_barata = cargas_gap(barata, horas)
    excedido = max(range(m), key=lambda i: carga_barata[i] - b[i])
    assert not es_factible_gap(barata, horas, b)
    cifras = {
        "GapM": m,
        "GapN": len(costos[0]),
        "GapAsignaciones": m ** len(costos[0]),
        "GapFactibles": factibles,
        "GapOptimo": costo,
        "GapOrdenes": ordenes_texto(asignacion, m),
        "GapHoras": ", ".join(str(h) for h
                              in cargas_gap(asignacion, horas)),
        "GapBarata": costo_gap(barata, costos),
        "GapBarataTecnico": excedido + 1,
        "GapBarataHoras": carga_barata[excedido],
        "GapBarataDisponibles": b[excedido],
    }
    escribir_cifras_latex(carpeta_tablas(4) / "asignacion_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor_cifra in cifras.items():
        print(f"{clave}: {valor_cifra}")


if __name__ == "__main__":
    main()
