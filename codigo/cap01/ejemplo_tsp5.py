"""Ejemplos 1.1 a 1.3: el TSP de cinco ciudades del capítulo 1.

Genera, a partir de la instancia ``instancias/libro/tsp5_cap01.tsp``:

- tablas/cap01/tsp5_matriz.tex: los tiempos de viaje (Ejemplo 1.1);
- tablas/cap01/tsp5_ciclos.tex: los 12 ciclos, su longitud y cuántos
  vecinos por inversión mejoran a cada uno (Ejemplos 1.1 y 1.2);
- figuras/cap01/paisaje_tsp5.pdf: el paisaje de búsqueda (Ejemplo 1.2);
- tablas/cap01/traza_ble_tsp5.tex: la traza del Algoritmo 1.3 sin
  reinicios desde el ciclo A-B-C-D-E con semilla 2 (Ejemplo 1.3).

Las ciudades se rotulan con letras, como en el texto: A = 0, B = 1, ...
Uso, desde la carpeta codigo/:  python -m cap01.ejemplo_tsp5
"""

from __future__ import annotations

from collections.abc import Sequence

from cap01.busqueda import busqueda_local_estocastica
from mh.aleatorio import crear_generador
from mh.experimentos import escribir_tabla_latex
from mh.graficos import crear_figura, estilo_libro, guardar_figura
from mh.instancias import leer_tsplib
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.tsp import (
    ciclo_canonico,
    enumerar_ciclos,
    invertir_tramo,
    longitud_ciclo,
    movimientos_inversion,
)

RUTA_INSTANCIA = INSTANCIAS / "libro" / "tsp5_cap01.tsp"
CICLO_INICIAL = [0, 1, 2, 3, 4]  # A-B-C-D-E
SEMILLA_TRAZA = 2
PRESUPUESTO_TRAZA = 9  # la evaluación inicial y 8 candidatas


def letras(ciclo: Sequence[int]) -> str:
    """Ciclo en la notación del texto: [0, 3, 1] -> "A-D-B-A"."""
    nombres = [chr(ord("A") + c) for c in ciclo]
    return "-".join(nombres + nombres[:1])


def vecinos(ciclo: Sequence[int]) -> list[list[int]]:
    """Los n(n-3)/2 vecinos por inversión, en forma canónica."""
    return [
        ciclo_canonico(invertir_tramo(ciclo, i, j))
        for i, j in movimientos_inversion(len(ciclo))
    ]


def paisaje(distancias) -> list[dict]:
    """Cada ciclo con su longitud y el número de vecinos que lo mejoran.

    Un ciclo sin vecinos mejores es un óptimo local.
    """
    datos = []
    for ciclo in enumerar_ciclos(len(distancias)):
        valor = longitud_ciclo(ciclo, distancias)
        mejores = sum(
            longitud_ciclo(v, distancias) < valor for v in vecinos(ciclo)
        )
        datos.append({"ciclo": ciclo, "valor": valor, "mejores": mejores})
    return sorted(datos, key=lambda d: d["valor"])


def escribir_tabla_matriz(distancias) -> None:
    """Tiempos de viaje entre las cinco ubicaciones, en minutos."""
    nombres = [chr(ord("A") + i) for i in range(len(distancias))]
    filas = [[nombre, *fila] for nombre, fila in zip(nombres, distancias)]
    escribir_tabla_latex(
        carpeta_tablas(1) / "tsp5_matriz.tex",
        ["", *nombres],
        filas,
        alineacion="c" + "r" * len(nombres),
        fuente="instancias/libro/tsp5_cap01.tsp",
    )


def escribir_tabla_ciclos(datos: list[dict]) -> None:
    """Los 12 ciclos ordenados por longitud."""
    filas = []
    optimo = datos[0]["valor"]
    for k, d in enumerate(datos, start=1):
        tipo = ""
        if d["mejores"] == 0:
            global_ = d["valor"] == optimo
            tipo = "óptimo global" if global_ else "óptimo local"
        filas.append([k, letras(d["ciclo"]), d["valor"], d["mejores"],
                      tipo])
    escribir_tabla_latex(
        carpeta_tablas(1) / "tsp5_ciclos.tex",
        ["N.º", "Ciclo", "Longitud (min)", "Vecinos mejores", ""],
        filas,
        alineacion="rlrrl",
        fuente="cap01/ejemplo_tsp5.py (enumeración, sin aleatoriedad)",
    )


def dibujar_paisaje(datos: list[dict]) -> None:
    """Paisaje: ciclos (puntos) unidos si son vecinos por inversión.

    La altura es la longitud. Los óptimos locales van en negro.
    """
    estilo_libro()
    figura, ejes = crear_figura(proporcion=0.55)
    posicion = {}
    for k, d in enumerate(datos):
        x = 1.5 * (k % 4) + 0.75 * ((k // 4) % 2)  # zigzag: separa puntos
        posicion[tuple(d["ciclo"])] = (x, d["valor"])
    for d in datos:
        x1, y1 = posicion[tuple(d["ciclo"])]
        for v in vecinos(d["ciclo"]):
            x2, y2 = posicion[tuple(v)]
            ejes.plot([x1, x2], [y1, y2], color="0.8", linewidth=0.5,
                      zorder=1)
    for d in datos:
        x, y = posicion[tuple(d["ciclo"])]
        local = d["mejores"] == 0
        ejes.scatter([x], [y], s=28 if local else 14, zorder=2,
                     color="black" if local else "white",
                     edgecolors="black", linewidths=0.7)
        ejes.annotate(f"{letras(d['ciclo'])} ({d['valor']})", (x, y),
                      xytext=(5, -2), textcoords="offset points",
                      fontsize=6.5, zorder=3,
                      bbox={"facecolor": "white", "edgecolor": "none",
                            "pad": 0.6, "alpha": 1.0})
    ejes.set_xticks([])
    ejes.spines["bottom"].set_visible(False)
    ejes.set_xlim(-0.2, 6.9)
    ejes.set_ylabel("Longitud del ciclo (min)")
    guardar_figura(figura, carpeta_figuras(1) / "paisaje_tsp5.pdf")


def escribir_traza(distancias) -> list[tuple]:
    """Traza del Algoritmo 1.3 con L infinito."""
    traza: list[tuple] = []
    rng = crear_generador(SEMILLA_TRAZA)
    busqueda_local_estocastica(distancias, CICLO_INICIAL,
                               PRESUPUESTO_TRAZA, None, rng, traza)
    f0 = longitud_ciclo(CICLO_INICIAL, distancias)
    filas = [[1, "--", letras(CICLO_INICIAL), f0, "--", f0, f0]]
    for e, (mov, y, fy, acepta, fx, fmejor) in enumerate(traza, start=2):
        i, j = mov
        filas.append([e, f"({i + 1}, {j + 1})", letras(y), fy,
                      "sí" if acepta else "no", fx, fmejor])
    escribir_tabla_latex(
        carpeta_tablas(1) / "traza_ble_tsp5.tex",
        [r"\(e\)", r"\((i, j)\)", r"Candidata \(y\)", r"\(f(y)\)",
         "¿Acepta?", r"\(f(x)\)", r"\(f(\hat{x})\)"],
        filas,
        alineacion="rclrcrr",
        fuente=f"cap01/ejemplo_tsp5.py, semilla {SEMILLA_TRAZA}",
    )
    return filas


def main() -> None:
    instancia = leer_tsplib(RUTA_INSTANCIA)
    d = instancia.distancias.tolist()
    escribir_tabla_matriz(d)
    datos = paisaje(d)
    escribir_tabla_ciclos(datos)
    dibujar_paisaje(datos)
    print(f"Semilla de la traza: {SEMILLA_TRAZA}")
    for dato in datos:
        print(letras(dato["ciclo"]), dato["valor"], dato["mejores"])
    for fila in escribir_traza(d):
        print(*fila)


if __name__ == "__main__":
    main()
