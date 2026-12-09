"""El torneo itinerante con cuatro equipos (sección 4.9).

Los equipos tienen sede en Quito, Guayaquil, Cuenca y Loja, y las
distancias son las del cuadro del MTOP. Genera:

- tablas/cap04/torneo.tex: el calendario óptimo, un equipo por fila;
- tablas/cap04/torneo_cifras.tex: las cifras que cita el texto.

Se revisan todos los calendarios de doble round robin por búsqueda
con retroceso: fecha a fecha, se elige uno de los emparejamientos
posibles y quién es local en cada partido. No hay aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap04.ejemplo_torneo
"""

from __future__ import annotations

from collections.abc import Iterator

from cap04.datos import distancias_mtop, ejemplos
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas
from mh.torneo import (
    Partido,
    distancia_equipo,
    distancia_total,
    es_doble_round_robin,
    es_factible,
    rachas_excedidas,
    repeticiones,
)

FUENTE = "cap04/ejemplo_torneo.py (sin aleatoriedad)"


def emparejamientos(equipos: list[int]) -> Iterator[list[Partido]]:
    """Todas las formas de dividir los equipos en pares (local,
    visitante), con las dos orientaciones de cada par."""
    if not equipos:
        yield []
        return
    a, resto = equipos[0], equipos[1:]
    for b in resto:
        otros = [e for e in resto if e != b]
        for siguiente in emparejamientos(otros):
            yield [(a, b), *siguiente]
            yield [(b, a), *siguiente]


def calendarios(n: int) -> Iterator[list[list[Partido]]]:
    """Todos los calendarios de doble round robin con n equipos."""
    fechas = list(emparejamientos(list(range(n))))
    usados: set[Partido] = set()
    actual: list[list[Partido]] = []

    def extender() -> Iterator[list[list[Partido]]]:
        if len(actual) == 2 * (n - 1):
            yield [list(f) for f in actual]
            return
        for fecha in fechas:
            if usados.isdisjoint(fecha):
                usados.update(fecha)
                actual.append(fecha)
                yield from extender()
                actual.pop()
                usados.difference_update(fecha)

    yield from extender()


def fila_equipo(calendario, equipo: int, siglas: list[str]) -> list:
    """Rival de cada fecha; con @ si el equipo juega de visitante."""
    rivales = []
    for fecha in calendario:
        for local, visitante in fecha:
            if equipo == local:
                rivales.append(siglas[visitante])
            elif equipo == visitante:
                rivales.append("@" + siglas[local])
    return rivales


def main() -> None:
    datos = ejemplos()["torneo"]
    sedes, maximo = datos["sedes"], datos["maximo"]
    c = distancias_mtop(sedes)
    n = len(sedes)
    todos = list(calendarios(n))
    assert all(es_doble_round_robin(cal, n) for cal in todos)
    factibles = [cal for cal in todos if es_factible(cal, n, maximo)]
    distancias = [distancia_total(cal, c) for cal in factibles]
    optimo = min(distancias)
    mejor = factibles[distancias.index(optimo)]
    siglas = [nombre[0] for nombre in sedes]
    filas = [[sedes[e], *fila_equipo(mejor, e, siglas),
              distancia_equipo(mejor, e, c)] for e in range(n)]
    escribir_tabla_latex(
        carpeta_tablas(4) / "torneo.tex",
        ["Equipo", *[str(k + 1) for k in range(2 * (n - 1))], "km"],
        filas, alineacion="@{}l" + "c" * 2 * (n - 1) + "r@{}",
        fuente=FUENTE)
    sin_reglas = min(distancia_total(cal, c) for cal in todos)
    cifras = {
        "TtpN": n,
        "TtpFechas": 2 * (n - 1),
        "TtpPartidos": n * (n - 1),
        "TtpMaximo": maximo,
        "TtpCalendarios": len(todos),
        "TtpConRachas": sum(1 for cal in todos
                            if rachas_excedidas(cal, n, maximo)),
        "TtpConRepeticiones": sum(1 for cal in todos
                                  if repeticiones(cal)),
        "TtpFactibles": len(factibles),
        "TtpOptimo": optimo,
        "TtpOptimos": distancias.count(optimo),
        "TtpPeor": max(distancias),
        "TtpSinReglas": sin_reglas,
        "TtpRachaDos": min(distancia_total(cal, c) for cal in factibles
                           if es_factible(cal, n, 2)),
        "TtpQuitoLoja": c[0][3],
    }
    escribir_cifras_latex(carpeta_tablas(4) / "torneo_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
