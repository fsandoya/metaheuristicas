"""Primer contacto con el paquete mh (sección 1.7).

Lee la instancia eil51 de TSPLIB, comprueba su recorrido óptimo
publicado y lo compara con un ciclo elegido al azar. La salida se
imprime y se guarda en tablas/cap01/primer_contacto.txt, que el libro
reproduce tal cual.

Uso, desde la carpeta codigo/:  python -m cap01.primer_contacto
"""

from __future__ import annotations

from mh.aleatorio import crear_generador
from mh.experimentos import gap
from mh.instancias import leer_tour_tsplib, leer_tsplib
from mh.rutas import INSTANCIAS, carpeta_tablas
from mh.tsp import ciclo_aleatorio, es_ciclo_valido, longitud_ciclo

SEMILLA = 1


# [primer_contacto_ini]
def informe() -> list[str]:
    """Líneas de texto con los resultados."""
    carpeta = INSTANCIAS / "tsplib"
    instancia = leer_tsplib(carpeta / "eil51.tsp")
    d = instancia.distancias
    optimo = leer_tour_tsplib(carpeta / "eil51.opt.tour")
    f_optimo = longitud_ciclo(optimo, d)
    rng = crear_generador(SEMILLA)
    azar = ciclo_aleatorio(instancia.n, rng)
    f_azar = longitud_ciclo(azar, d)
    return [
        f"Instancia {instancia.nombre}: {instancia.n} ciudades, "
        f"distancias {instancia.tipo_distancia}",
        f"Distancia entre las ciudades 1 y 2: {d[0][1]}",
        f"¿Es un ciclo válido el recorrido publicado? "
        f"{es_ciclo_valido(optimo, instancia.n)}",
        f"Longitud del recorrido óptimo: {f_optimo}",
        f"Ciclo al azar (semilla {SEMILLA}): longitud {f_azar}, "
        f"gap {gap(f_azar, f_optimo):.2f} %",
    ]
# [primer_contacto_fin]


def main() -> None:
    lineas = informe()
    print("\n".join(lineas))
    ruta = carpeta_tablas(1) / "primer_contacto.txt"
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
