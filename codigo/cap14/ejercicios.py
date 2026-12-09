"""Datos de los ejercicios de traza del capítulo 14 (sección 14.7).

- La tercera iteración del Ejemplo 14.1: los números al azar que
  sortea la misma semilla después de las dos primeras.
- La segunda iteración del Ejemplo 14.2: los números u que sortean
  las dos hormigas después de la primera.
- Los vectores del ejercicio de la regla del menor valor de posición.

Comprueba lo que prometen los enunciados y genera
tablas/cap14/ejercicios_cifras.tex.
Uso, desde la carpeta codigo/:  python -m cap14.ejercicios
"""

from __future__ import annotations

import numpy as np

from cap14 import ejemplos as ej
from mh.enjambre import menor_valor_de_posicion, pso
from mh.experimentos import escribir_cifras_latex
from mh.rutas import carpeta_tablas
from mh.trayectorias import por_iteraciones
from mh.ubicacion import costo

# --- regla del menor valor de posición -------------------------------
POSICION = [0.5, -1.2, 0.3, 2.0, -0.4, 0.9]
VELOCIDAD = [0.1, 0.4, -0.5, -1.0, 0.0, -0.2]

FUENTE = (f"cap14/ejercicios.py, semillas {ej.SEMILLA_PSO} (PSO) y "
          f"{ej.SEMILLA_ACO} (hormigas)")


def traza_pso(iteraciones: int) -> list[dict]:
    """La traza del Ejemplo 14.1 con más iteraciones."""
    km, puntos, pesos = ej.datos_pso()
    inicial = np.array([km[c] for c in ej.INICIALES], dtype=float)
    rng = np.random.default_rng(ej.SEMILLA_PSO)
    traza: list[dict] = []
    pso(lambda z: costo(z, puntos, pesos), ej.INFERIOR, ej.SUPERIOR,
        len(ej.INICIALES), por_iteraciones(iteraciones), rng,
        omega=ej.OMEGA, phi1=ej.PHI, phi2=ej.PHI, inicial=inicial,
        sortear=lambda forma: np.round(rng.random(forma), 2),
        traza=traza)
    return traza


def cifras_pso() -> dict:
    """Los números al azar de la tercera iteración."""
    traza = traza_pso(3)
    assert np.array_equal(traza[1]["x"], ej.traza_pso()[0][1]["x"])
    tercera = traza[2]
    cifras = {}
    for i in range(len(ej.INICIALES)):
        nombre = ["Uno", "Dos", "Tres"][i]
        for clave, sufijo in (("u1", "UUno"), ("u2", "UDos")):
            a, b = tercera[clave][i]
            # sin delimitadores: el texto lo pone en modo matemático
            cifras[f"Pso{nombre}{sufijo}"] = rf"{a:.2f},\ {b:.2f}"
    return cifras


def cifras_hormigas() -> dict:
    """Los números u de la segunda iteración, en orden."""
    traza = ej.traza_hormigas(2)
    assert traza[0]["ciclos"] == ej.traza_hormigas()[0]["ciclos"]
    cifras = {}
    for h, propios in enumerate(traza[1]["pasos"], start=1):
        valores = ", ".join(f"{paso[3]:.3f}" for paso in propios)
        cifras[f"Aco{['Uno', 'Dos'][h - 1]}U"] = valores
    return cifras


def cifras_spv() -> dict:
    """Los vectores del ejercicio, escritos para el texto."""
    nueva = [x + v for x, v in zip(POSICION, VELOCIDAD)]
    # un movimiento grande que no cambia la secuencia, y sin empates
    assert menor_valor_de_posicion(nueva) == menor_valor_de_posicion(
        POSICION)
    assert len(set(nueva)) == len(nueva)
    return {
        "SpvX": ", ".join(f"{x:.1f}" for x in POSICION),
        "SpvV": ", ".join(f"{v:.1f}" for v in VELOCIDAD),
        "SpvN": len(POSICION),
    }


def main() -> None:
    """Escribe las cifras de los enunciados."""
    cifras = cifras_pso() | cifras_hormigas() | cifras_spv()
    cifras = {f"PsoEjer{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(14) / "ejercicios_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
