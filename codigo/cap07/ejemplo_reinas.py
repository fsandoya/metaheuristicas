"""Las ocho reinas, un primer ejemplo de búsqueda local (sección 7.1).

Desde el tablero inicial del ejemplo aplica el descenso con mejor
mejora y las tres vecindades de mh.reinas: vertical, horizontal y
diagonal. Después repite los descensos desde TABLEROS tableros al azar
de dos tipos: con una reina por columna y con las ocho reinas en
casillas cualesquiera. Escribe:

- figuras/cap07/reinas.pdf: el tablero inicial y los tres finales;
- tablas/cap07/reinas.tex: el resumen de los descensos al azar;
- tablas/cap07/reinas_cifras.tex: las cifras que cita el texto.

Semilla: 1 (un generador nuevo para cada tipo de tablero).
Uso, desde la carpeta codigo/:
python -m cap07.ejemplo_reinas
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import combinations
from math import comb

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso, es_optimo_local
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.reinas import (
    DIRECCIONES,
    Casilla,
    ataques,
    ataques_desde,
    se_atacan,
    soluciones,
    tablero_libre,
    tablero_por_columnas,
    vecindad_reinas,
)
from mh.rutas import carpeta_figuras, carpeta_tablas

N = 8
SEMILLA = 1
TABLEROS = 1000
# a1, b4, c5, d4, e8, f7, g8 y h3, como pares (fila, columna)
INICIAL: list[Casilla] = [(1, 1), (4, 2), (5, 3), (4, 4),
                          (8, 5), (7, 6), (8, 7), (3, 8)]
CLAVES = {"vertical": "Ver", "horizontal": "Hor", "diagonal": "Dia"}
FUENTE = (f"cap07/ejemplo_reinas.py, semilla {SEMILLA}, "
          f"{TABLEROS} tableros de cada tipo")


def nombre(casilla: Casilla) -> str:
    """Nombre de la casilla en el ajedrez: columna a-h y fila 1-8."""
    return f"{'abcdefgh'[casilla[1] - 1]}{casilla[0]}"


def enumerar(textos: Sequence[str]) -> str:
    """a, b y c."""
    if len(textos) == 1:
        return textos[0]
    return ", ".join(textos[:-1]) + " y " + textos[-1]


def descender(
    reinas: Sequence[Casilla], direccion: str
) -> tuple[list[Casilla], int, Registro]:
    """Descenso con mejor mejora: tablero final, f y el registro."""
    registro = Registro()
    final, valor = descenso(list(reinas), ataques(reinas),
                            vecindad_reinas(direccion, N), "mejor",
                            registro)
    assert valor == ataques(final)
    assert es_optimo_local(final, vecindad_reinas(direccion, N))
    return final, valor, registro


def movimientos_texto(
    reinas: Sequence[Casilla], registro: Registro
) -> str:
    """De c5 a c2, de g8 a g5 y de a1 a a6."""
    actual, textos = list(reinas), []
    for _, (i, destino), *_ in registro.pasos:
        textos.append(f"de {nombre(actual[i])} a {nombre(destino)}")
        actual[i] = destino
    return enumerar(textos)


def invariantes(finales: dict[str, list[Casilla]]) -> None:
    """Lo que cada vecindad no puede cambiar, comprobado en el ejemplo:
    las columnas (vertical), las filas (horizontal) y el color de la
    casilla de cada reina (diagonal)."""
    columnas = [c for _, c in INICIAL]
    filas = [f for f, _ in INICIAL]
    colores = [(f + c) % 2 for f, c in INICIAL]
    assert [c for _, c in finales["vertical"]] == columnas
    assert [f for f, _ in finales["horizontal"]] == filas
    assert [(f + c) % 2 for f, c in finales["diagonal"]] == colores


def dibujar_tablero(
    panel: plt.Axes, reinas: Sequence[Casilla], titulo: str
) -> None:
    """Tablero con las reinas; una línea une cada par que se ataca y
    las reinas que no reciben ataques van en blanco."""
    for fila in range(1, N + 1):
        for columna in range(1, N + 1):
            tono = "0.80" if (fila + columna) % 2 == 0 else "1.0"
            panel.add_patch(Rectangle((columna - 0.5, fila - 0.5), 1, 1,
                                      facecolor=tono, edgecolor="none"))
    panel.add_patch(Rectangle((0.5, 0.5), N, N, fill=False,
                              edgecolor="black", linewidth=0.6))
    for a, b in combinations(reinas, 2):
        if se_atacan(a, b):
            panel.plot([a[1], b[1]], [a[0], b[0]], "-", color="black",
                       linewidth=0.7, zorder=2)
    for i, (fila, columna) in enumerate(reinas):
        libre = ataques_desde(reinas, i, (fila, columna)) == 0
        panel.add_patch(Circle(
            (columna, fila), 0.30, zorder=3, edgecolor="black",
            linewidth=0.7, facecolor="white" if libre else "black"))
    for k in range(1, N + 1):
        panel.text(k, 0.25, "abcdefgh"[k - 1], ha="center", va="top",
                   fontsize=6)
        panel.text(0.3, k, str(k), ha="right", va="center", fontsize=6)
    panel.set_title(titulo, fontsize=7.5)
    panel.set_xlim(-0.1, N + 0.6)
    panel.set_ylim(-0.3, N + 0.6)
    panel.set_aspect("equal")
    panel.set_axis_off()


def dibujar(finales: dict[str, list[Casilla]]) -> None:
    """El tablero inicial y el final de cada vecindad."""
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 4, figsize=(ancho, 0.29 * ancho))
    tableros = [("(a) Inicial", INICIAL),
                ("(b) Vertical", finales["vertical"]),
                ("(c) Horizontal", finales["horizontal"]),
                ("(d) Diagonal", finales["diagonal"])]
    for panel, (titulo, reinas) in zip(ejes, tableros):
        dibujar_tablero(panel, reinas,
                        f"{titulo}: $f = {ataques(reinas)}$")
    figura.subplots_adjust(wspace=0.05)
    guardar_figura(figura, carpeta_figuras(7) / "reinas.pdf")


def cifras_ejemplo() -> tuple[dict, dict[str, list[Casilla]]]:
    """Los tres descensos desde el tablero inicial."""
    inicial = ataques(INICIAL)
    todas = list(soluciones(N))
    cifras = {
        "LocReinasInicial": inicial,
        "LocReinasCasillas": enumerar([nombre(q) for q in INICIAL]),
        "LocReinasSoluciones": len(todas),
        "LocReinasLibres": comb(N * N, N),
        "LocReinasColumnas": N ** N,
    }
    # en todas las soluciones hay cuatro reinas en cada color
    assert {sum((f + c) % 2 for f, c in s) for s in todas} == {N // 2}
    finales = {}
    for direccion in DIRECCIONES:
        clave = CLAVES[direccion]
        vecinos = sum(1 for _ in vecindad_reinas(
            direccion, N).movimientos(INICIAL))
        final, valor, registro = descender(INICIAL, direccion)
        finales[direccion] = final
        valores = [inicial, *(paso[3] for paso in registro.pasos)]
        cifras |= {
            f"LocReinas{clave}Vecinos": vecinos,
            f"LocReinas{clave}Final": valor,
            f"LocReinas{clave}Pasos": len(registro.pasos),
            f"LocReinas{clave}Eval": registro.evaluaciones,
            f"LocReinas{clave}Valores": enumerar(
                [str(v) for v in valores]),
            f"LocReinas{clave}Movimientos": movimientos_texto(
                INICIAL, registro),
        }
    invariantes(finales)
    return cifras, finales


def resumen_azar(
    generar: Callable, clave: str
) -> tuple[dict, dict[str, tuple[float, float]]]:
    """Descensos desde TABLEROS tableros al azar de un tipo: f final
    promedio y porcentaje de tableros resueltos, por vecindad."""
    rng = crear_generador(SEMILLA)
    tableros = [generar(rng, N) for _ in range(TABLEROS)]
    cifras = {f"LocReinas{clave}Inicial":
              sum(ataques(t) for t in tableros) / TABLEROS}
    resumen = {}
    for direccion in DIRECCIONES:
        valores = [descender(t, direccion)[1] for t in tableros]
        resueltos = 100 * valores.count(0) / TABLEROS
        resumen[direccion] = (sum(valores) / TABLEROS, resueltos)
        cifras |= {
            f"LocReinas{clave}{CLAVES[direccion]}": resumen[direccion][0],
            f"LocReinas{clave}{CLAVES[direccion]}Cero":
                f"{resueltos:.1f}",
        }
    return cifras, resumen


def main() -> None:
    cifras, finales = cifras_ejemplo()
    dibujar(finales)
    cifras_col, por_columnas = resumen_azar(tablero_por_columnas, "Col")
    cifras_lib, libres = resumen_azar(tablero_libre, "Lib")
    atascados = 100 - por_columnas["vertical"][1]
    cifras |= cifras_col | cifras_lib | {
        "LocReinasTableros": TABLEROS,
        "LocReinasColVerAtascados": f"{atascados:.1f}"}
    filas = [[direccion.capitalize(), por_columnas[direccion][0],
              f"{por_columnas[direccion][1]:.1f}", libres[direccion][0],
              f"{libres[direccion][1]:.1f}"] for direccion in DIRECCIONES]
    superior = (r" & \multicolumn{2}{c}{Una reina por columna}"
                r" & \multicolumn{2}{c}{Casillas cualesquiera} \\"
                r" \cmidrule(lr){2-3} \cmidrule(lr){4-5}")
    escribir_tabla_latex(
        carpeta_tablas(7) / "reinas.tex",
        ["Vecindad", r"\(f\) final", r"Resueltos (\%)",
         r"\(f\) final", r"Resueltos (\%)"],
        filas, fuente=FUENTE, encabezado_superior=superior)
    escribir_cifras_latex(carpeta_tablas(7) / "reinas_cifras.tex", cifras,
                          decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
