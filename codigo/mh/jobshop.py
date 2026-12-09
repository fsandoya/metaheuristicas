"""Decodificación de soluciones del job shop (JSSP).

Se usa la representación por operaciones: una lista de trabajos en la
que el trabajo j aparece tantas veces como operaciones tiene. La
k-ésima aparición de j se refiere a la k-ésima operación de su ruta
tecnológica. La decodificación construye un programa semiactivo: cada
operación empieza en cuanto su trabajo y su máquina están libres.
"""

from __future__ import annotations

from collections.abc import Sequence

from mh.instancias import InstanciaJobShop


def es_secuencia_valida(
    secuencia: Sequence[int], instancia: InstanciaJobShop
) -> bool:
    """Cada trabajo aparece tantas veces como operaciones tiene."""
    for j, ruta in enumerate(instancia.operaciones):
        if secuencia.count(j) != len(ruta):
            return False
    return len(secuencia) == sum(len(r) for r in instancia.operaciones)


# [semiactivo_ini]
def programa_semiactivo(
    secuencia: Sequence[int], instancia: InstanciaJobShop
) -> tuple[int, dict[tuple[int, int], int]]:
    """Decodifica la secuencia y devuelve (makespan, inicios).

    ``inicios[(j, k)]`` es el instante de inicio de la operación k del
    trabajo j.
    """
    if not es_secuencia_valida(secuencia, instancia):
        raise ValueError("la secuencia no corresponde a la instancia")
    siguiente = [0] * instancia.num_trabajos  # línea 1
    fin_trabajo = [0] * instancia.num_trabajos
    fin_maquina = [0] * instancia.num_maquinas
    inicios: dict[tuple[int, int], int] = {}
    for j in secuencia:  # línea 2
        k = siguiente[j]
        maquina, duracion = instancia.operaciones[j][k]  # línea 3
        inicio = max(fin_trabajo[j], fin_maquina[maquina])  # línea 4
        inicios[(j, k)] = inicio
        fin = inicio + duracion  # línea 5
        fin_trabajo[j] = fin_maquina[maquina] = fin
        siguiente[j] += 1  # línea 6
    return max(fin_trabajo), inicios  # línea 7
# [semiactivo_fin]
