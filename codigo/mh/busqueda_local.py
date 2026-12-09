"""Búsqueda local: descenso y descenso por vecindades variables (cap. 7).

Una vecindad se describe con tres funciones, reunidas en ``Vecindad``:
los movimientos posibles desde una solución, el cambio Δf que produce
cada uno (evaluación incremental) y su aplicación. Así, el mismo
descenso sirve para el TSP, el flow shop, el MDP y el VRP; cada módulo
del problema define sus vecindades.

Convención: f se minimiza. Un movimiento mejora si su Δf es menor que
-TOLERANCIA; la tolerancia evita que los errores de redondeo de las
distancias reales hagan ciclar la búsqueda.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

Numero = int | float
TOLERANCIA = 1e-9
REGLAS = ("primera", "mejor")


@dataclass(frozen=True)
class Vecindad:
    """Una vecindad: movimientos, su Δf y cómo se aplican."""

    nombre: str
    movimientos: Callable[[Any], Iterable[Any]]
    delta: Callable[[Any, Any], Numero]
    aplicar: Callable[[Any, Any], Any]


@dataclass
class Registro:
    """Esfuerzo y trayectoria de una búsqueda local.

    ``evaluaciones`` cuenta los Δf calculados. Cada entrada de ``pasos``
    es (vecindad, movimiento, Δf, f después del paso, evaluaciones
    hasta ese momento): sirve para las trazas y los perfiles.
    """

    evaluaciones: int = 0
    pasos: list[tuple] = field(default_factory=list)

    def anotar(self, nombre: str, movimiento: Any, delta: Numero,
               valor: Numero) -> None:
        """Guarda un movimiento aplicado."""
        self.pasos.append((nombre, movimiento, delta, valor,
                           self.evaluaciones))


# [descenso_ini]
def elegir_movimiento(
    x: Any, vecindad: Vecindad, regla: str, registro: Registro
) -> tuple[Numero, Any] | None:
    """Movimiento que mejora a x según la regla, o None si x es un
    óptimo local (líneas 3 a 8 del Algoritmo 7.1)."""
    elegido, mejor_delta = None, -TOLERANCIA  # línea 3
    for m in vecindad.movimientos(x):  # línea 4
        delta = vecindad.delta(x, m)  # línea 5: evaluación incremental
        registro.evaluaciones += 1
        if delta < mejor_delta:  # línea 6
            elegido, mejor_delta = (delta, m), delta  # línea 7
            if regla == "primera":  # línea 8
                break
    return elegido


def descenso(
    x: Any, valor: Numero, vecindad: Vecindad, regla: str = "primera",
    registro: Registro | None = None,
) -> tuple[Any, Numero]:
    """Descenso con primera o mejor mejora (Algoritmo 7.1).

    ``valor`` es f(x), evaluada antes (línea 1); se actualiza con los
    Δf, sin evaluar f de nuevo.
    Devuelve el óptimo local y su valor.
    """
    if regla not in REGLAS:
        raise ValueError(f"regla desconocida: {regla}")
    registro = registro if registro is not None else Registro()
    while True:  # líneas 2 y 11
        elegido = elegir_movimiento(x, vecindad, regla, registro)
        if elegido is None:  # líneas 9, 11 y 12: ningún vecino mejora
            return x, valor
        delta, m = elegido
        x = vecindad.aplicar(x, m)  # línea 10
        valor += delta
        registro.anotar(vecindad.nombre, m, delta, valor)
# [descenso_fin]


# [vnd_ini]
def vnd(
    x: Any, valor: Numero, vecindades: Sequence[Vecindad],
    regla: str = "primera", registro: Registro | None = None,
) -> tuple[Any, Numero]:
    """Descenso por vecindades variables (Algoritmo 7.3).

    Busca un movimiento que mejore en la vecindad k; si lo hay, lo
    aplica y vuelve a la primera vecindad; si no, pasa a la siguiente.
    Termina en un óptimo local de todas las vecindades.
    """
    registro = registro if registro is not None else Registro()
    k = 0  # línea 1 (Python numera las vecindades desde 0)
    while k < len(vecindades):  # línea 2
        vecindad = vecindades[k]  # línea 3: se busca en la vecindad k
        elegido = elegir_movimiento(x, vecindad, regla, registro)
        if elegido is None:  # línea 4
            k += 1  # línea 5
            continue
        delta, m = elegido
        x = vecindad.aplicar(x, m)  # línea 7
        valor += delta
        registro.anotar(vecindad.nombre, m, delta, valor)
        k = 0  # línea 8
    return x, valor  # línea 9
# [vnd_fin]


def es_optimo_local(x: Any, vecindad: Vecindad) -> bool:
    """Ningún movimiento de la vecindad mejora a x."""
    return elegir_movimiento(x, vecindad, "primera", Registro()) is None
