"""El horario de ocho exámenes (sección 4.10).

Genera:

- tablas/cap04/examenes.tex: estudiantes en común entre exámenes;
- tablas/cap04/horarios_cifras.tex: las cifras que cita el texto;
- figuras/cap04/conflictos.pdf: el grafo de conflictos, con el
  horario de la búsqueda con retroceso.

El número mínimo de franjas se obtiene por búsqueda con retroceso y
el menor costo de proximidad, revisando todos los horarios factibles.
No hay aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap04.ejemplo_horarios
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence

from matplotlib.patches import Patch

from cap04.datos import ejemplos
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import (
    crear_figura,
    dibujar_red,
    estilo_libro,
    guardar_figura,
)
from mh.horarios import (
    coloreo_exacto,
    costo_proximidad,
    es_horario_factible,
    num_franjas,
)
from mh.rutas import carpeta_figuras, carpeta_tablas

FUENTE = "cap04/ejemplo_horarios.py (sin aleatoriedad)"
# Posiciones de los exámenes en la figura, elegidas a mano. El grafo no
# es plano: ningún dibujo evita los cruces, y este tiene solo dos.
POSICIONES = {"IO": (0.0, 3.0), "EST": (2.4, 1.2), "SIM": (1.3, 2.6),
              "MET": (0.0, 0.0), "TRA": (2.6, 3.4), "INV": (3.4, 0.6),
              "ECO": (5.0, 2.0), "ING": (5.0, 0.0)}
# Tono de fondo de cada franja (1, 2, 3 y 4), legible en grises.
TONOS_FRANJAS = ("white", "0.86", "0.7", "0.55")


def matriz_conflictos(n: int, lista: Sequence[Sequence[int]]) -> list:
    """Matriz simétrica a partir de la lista [i, k, estudiantes]."""
    s = [[0] * n for _ in range(n)]
    for i, k, valor in lista:
        s[i][k] = s[k][i] = valor
    return s


def horarios_factibles(s: list, franjas: int) -> Iterator[list[int]]:
    """Todos los horarios con a lo sumo ``franjas`` franjas que no
    ponen juntos dos exámenes en conflicto (retroceso)."""
    n = len(s)
    franja = [-1] * n

    def asignar(i: int) -> Iterator[list[int]]:
        if i == n:
            yield list(franja)
            return
        for f in range(franjas):
            if all(franja[k] != f or s[i][k] == 0 for k in range(i)):
                franja[i] = f
                yield from asignar(i + 1)
        franja[i] = -1

    yield from asignar(0)


def franjas_texto(franja: Sequence[int], siglas: list[str]) -> str:
    """Franja 1: IO, INV; franja 2: ... (desde 1)."""
    partes = []
    for f in range(max(franja) + 1):
        examenes = [siglas[i] for i in range(len(franja))
                    if franja[i] == f]
        partes.append(f"{f + 1}: {', '.join(examenes) or 'vacía'}")
    return "; ".join(partes)


def dibujar_conflictos(
    s: list, siglas: list[str], franja: Sequence[int],
    camarilla: list[str],
) -> None:
    """Grafo de conflictos con e_ik en las aristas, la camarilla en
    trazo grueso y cada examen con el tono de su franja."""
    n = len(siglas)
    aristas = [(i, k) for i in range(n) for k in range(i + 1, n)
               if s[i][k]]
    indice = {sigla: i for i, sigla in enumerate(siglas)}
    gruesas = [(i, k) for i, k in aristas
               if siglas[i] in camarilla and siglas[k] in camarilla]
    estilo_libro()
    figura, ejes = crear_figura(ancho_relativo=0.75, proporcion=0.6)
    dibujar_red(
        ejes, [POSICIONES[sigla] for sigla in siglas], aristas,
        rotulos=siglas, resaltadas=gruesas,
        textos_aristas={(i, k): str(s[i][k]) for i, k in aristas},
        ubicacion_textos={(indice["IO"], indice["EST"]): (0.8, 0, 0),
                          (indice["EST"], indice["SIM"]): (0.65, 0, 0),
                          (indice["TRA"], indice["INV"]): (0.3, 0, 0)},
        forma="round",
        rellenos=[TONOS_FRANJAS[f] for f in franja])
    leyenda = [Patch(facecolor=tono, edgecolor="black", linewidth=0.6,
                     label=f"Franja {f + 1}")
               for f, tono in enumerate(TONOS_FRANJAS)]
    ejes.legend(handles=leyenda, loc="upper center", ncol=4,
                bbox_to_anchor=(0.5, 0.0), frameon=False,
                handlelength=1.2, columnspacing=1.2)
    guardar_figura(figura, carpeta_figuras(4) / "conflictos.pdf")


def main() -> None:
    datos = ejemplos()["examenes"]
    siglas, total = datos["siglas"], datos["estudiantes"]
    n = len(siglas)
    s = matriz_conflictos(n, datos["conflictos"])
    filas = [[f"{siglas[i]} {datos['nombres'][i]}",
              *[s[i][k] if s[i][k] else "" for k in range(n)]]
             for i in range(n)]
    escribir_tabla_latex(
        carpeta_tablas(4) / "examenes.tex", ["", *siglas], filas,
        alineacion="@{}l" + "r" * n + "@{}", fuente=FUENTE)
    franja = coloreo_exacto(s)
    assert es_horario_factible(franja, s)
    k = num_franjas(franja)
    dibujar_conflictos(s, siglas, franja, ["IO", "EST", "SIM", "MET"])
    cifras: dict[str, object] = {
        "ExaN": n,
        "ExaEstudiantes": total,
        "ExaPares": sum(1 for i in range(n) for j in range(i + 1, n)
                        if s[i][j]),
        "ExaFranjas": k,
        "ExaColoreo": franjas_texto(franja, siglas),
        "ExaCostoColoreo": costo_proximidad(franja, s, total),
    }
    nombres = {k: "Min", k + 1: "MasUna", k + 2: "MasDos"}
    for franjas, sufijo in nombres.items():
        horarios = list(horarios_factibles(s, franjas))
        costos = [costo_proximidad(h, s, total) for h in horarios]
        mejor = horarios[costos.index(min(costos))]
        cifras[f"ExaHorarios{sufijo}"] = len(horarios)
        cifras[f"ExaCosto{sufijo}"] = min(costos)
        cifras[f"ExaMejor{sufijo}"] = franjas_texto(mejor, siglas)

    escribir_cifras_latex(carpeta_tablas(4) / "horarios_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
