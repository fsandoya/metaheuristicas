"""Empaquetamiento en contenedores: los bultos en pallets.

Genera tablas/cap04/carga_cifras.tex, con las cifras que cita el
texto sobre el empaquetamiento en contenedores (sección 4.3). No hay
aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap04.ejemplo_carga
"""

from __future__ import annotations

from collections.abc import Sequence

from cap04.datos import ejemplos
from mh.contenedores import (
    cargas,
    contenedores_exacto,
    cota_l1,
    es_factible,
)
from mh.experimentos import escribir_cifras_latex
from mh.rutas import carpeta_tablas

FUENTE = "cap04/ejemplo_carga.py (sin aleatoriedad)"


def contenido_texto(
    asignacion: Sequence[int], pesos: Sequence[int]
) -> str:
    """Pesos de cada contenedor: {7, 3}, {6, 4}, ... y {5}."""
    grupos: dict[int, list[int]] = {}
    for j, k in enumerate(asignacion):
        grupos.setdefault(k, []).append(pesos[j])
    partes = [r"\{" + ", ".join(map(str, g)) + r"\}"
              for g in grupos.values()]
    return ", ".join(partes[:-1]) + " y " + partes[-1]


def main() -> None:
    datos = ejemplos()
    cont = datos["contenedores"]
    pesos, W = cont["pesos"], cont["capacidad"]
    asignacion, num = contenedores_exacto(pesos, W)
    assert es_factible(asignacion, pesos, W)
    cifras = {
        "BppN": len(pesos),
        "BppW": W,
        "BppPesos": ", ".join(map(str, pesos)),
        "BppSuma": sum(pesos),
        "BppCota": cota_l1(pesos, W),
        "BppOptimo": num,
        "BppContenido": contenido_texto(asignacion, pesos),
        "BppCargas": ", ".join(map(str, cargas(asignacion, pesos))),
    }
    escribir_cifras_latex(carpeta_tablas(4) / "carga_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
