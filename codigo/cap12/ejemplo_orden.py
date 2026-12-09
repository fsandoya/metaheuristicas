"""El cruce de orden en las nueve ciudades (secciones 12.3 y 12.5).

Padres: el ciclo de 1854 km de los capítulos 9 a 11, que es un óptimo
local de la vecindad 2-opt, y el ciclo del vecino más cercano desde
Quito. El script cruza los dos con el Algoritmo 12.2 y los cortes
CORTES (Ejemplo 12.2), y después con todos los pares de cortes que
copian entre 2 y n - 2 ciudades, para contar cuántos hijos mejoran a
sus padres y cuántos llegan al óptimo con el descenso 2-opt (con
la regla de la mejor mejora).

Genera tablas/cap12/orden.tex y tablas/cap12/orden_cifras.tex.
No usa números al azar.
Uso, desde la carpeta codigo/:  python -m cap12.ejemplo_orden
"""

from __future__ import annotations

from cap04.datos import ciudades_ecuador
from cap09.ejemplo_ils import ciclo_inicial
from mh.busqueda_local import Registro, descenso, es_optimo_local
from mh.experimentos import escribir_cifras_latex
from mh.genetico import hijo_orden, hijo_un_punto
from mh.rutas import carpeta_tablas
from mh.tsp import held_karp, longitud_ciclo, vecindad_2opt
from mh.tsp import vecino_mas_cercano

CORTES = (3, 6)  # el hijo copia las posiciones 4 a 6 del padre 1
OTROS_CORTES = (7, 9)  # el hijo que usa la sección 12.5
CORTE_UN_PUNTO = 4  # para mostrar que ese cruce repite ciudades
FUENTE = "cap12/ejemplo_orden.py (sin aleatoriedad)"


def aristas(ciclo: list[int]) -> set[tuple[int, int]]:
    """Aristas del ciclo, con el extremo menor primero."""
    return {(min(a, b), max(a, b))
            for a, b in zip(ciclo, ciclo[1:] + ciclo[:1])}


def herencia(hijo, p1, p2) -> tuple[int, int, int]:
    """Aristas del hijo que están en p1, las que están solo en p2 y
    las que no están en ninguno."""
    de_uno = len(aristas(hijo) & aristas(p1))
    de_dos = len((aristas(hijo) & aristas(p2)) - aristas(p1))
    return de_uno, de_dos, len(hijo) - de_uno - de_dos


def pares_de_cortes(n: int) -> list[tuple[int, int]]:
    """Cortes que copian entre 2 y n - 2 ciudades del primer padre."""
    return [(i, j) for i in range(n) for j in range(i + 2, n + 1)
            if j - i <= n - 2]


def guion(ciclo, nombres) -> str:
    """Quito-Quevedo-...-Quito."""
    return "-".join(nombres[v] for v in [*ciclo, ciclo[0]])


def celda(ciudad: str, negrita: bool) -> str:
    """El nombre de la ciudad, en negrita si está en el tramo."""
    return rf"\textbf{{{ciudad}}}" if negrita else ciudad


def escribir_tabla(p1, p2, hijo, nombres, c) -> None:
    """Los padres y el hijo, con una fila por posición y el tramo que
    se copia en negrita."""
    i, j = CORTES
    filas = [" & ".join([str(k + 1),
                         celda(nombres[p1[k]], i <= k < j),
                         nombres[p2[k]],
                         celda(nombres[hijo[k]], i <= k < j)]) + r" \\"
             for k in range(len(p1))]
    largos = [str(longitud_ciclo(t, c)) for t in (p1, p2, hijo)]
    lineas = [
        "% Archivo generado automáticamente; no editar a mano.",
        f"% Fuente: {FUENTE}",
        r"\begin{tabular}{@{}clll@{}}",
        r"\toprule",
        r"Posición & \(p_1\) & \(p_2\) & \(h\) \\",
        r"\midrule",
        *filas,
        r"\midrule",
        " & ".join(["Longitud (km)", *largos]) + r" \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    ruta = carpeta_tablas(12) / "orden.tex"
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8",
                    newline="\n")


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    n = len(c)
    vecindad = vecindad_2opt(c)
    _, optimo = held_karp(c)
    p1 = ciclo_inicial(c)
    p2 = vecino_mas_cercano(c, 0)
    largo_uno, largo_dos = longitud_ciclo(p1, c), longitud_ciclo(p2, c)
    assert es_optimo_local(p1, vecindad)
    # --- el hijo del Ejemplo 12.2 ------------------------------------
    hijo = hijo_orden(p1, p2, *CORTES)
    largo = longitud_ciclo(hijo, c)
    de_uno, de_dos, ajenas = herencia(hijo, p1, p2)
    assert largo_uno < largo < largo_dos and ajenas == 1
    escribir_tabla(p1, p2, hijo, nombres, c)
    _, tras_descenso = descenso(hijo, largo, vecindad, "mejor")
    # --- el hijo de la sección 12.5 ----------------------------------
    otro = hijo_orden(p1, p2, *OTROS_CORTES)
    largo_otro = longitud_ciclo(otro, c)
    registro = Registro()
    _, final_otro = descenso(otro, largo_otro, vecindad, "mejor",
                             registro)
    assert final_otro == optimo and len(registro.pasos) == 1
    # --- todos los hijos de los dos padres ---------------------------
    largos, finales = [], []
    for a, b in ((p1, p2), (p2, p1)):
        for i, j in pares_de_cortes(n):
            h = hijo_orden(a, b, i, j)
            largos.append(longitud_ciclo(h, c))
            finales.append(
                descenso(h, largos[-1], vecindad, "mejor")[1])
    # --- el cruce de un punto no da una permutación -------------------
    roto = hijo_un_punto(p1, p2, CORTE_UN_PUNTO)
    repite = [nombres[v] for v in p1 if roto.count(v) > 1]
    falta = [nombres[v] for v in p1 if v not in roto]
    assert repite and len(repite) == len(falta)
    ajena = next((a, b) for a, b in zip(hijo, hijo[1:] + hijo[:1])
                 if (min(a, b), max(a, b))
                 not in aristas(p1) | aristas(p2))
    cifras: dict[str, object] = {
        "PadreUno": guion(p1, nombres),
        "PadreUnoLargo": largo_uno,
        "PadreDosLargo": largo_dos,
        "UnPuntoCorte": CORTE_UN_PUNTO,
        "UnPuntoRepite": " y ".join(repite),
        "UnPuntoFalta": " ni ".join(falta),
        "HijoAjena": f"{nombres[ajena[0]]}-{nombres[ajena[1]]}",
        "TramoDesde": CORTES[0] + 1, "TramoHasta": CORTES[1],
        "SiguePosicion": CORTES[1] + 1,
        "Hijo": guion(hijo, nombres),
        "HijoLargo": largo,
        "HijoDeUno": de_uno, "HijoSoloDeDos": de_dos,
        "HijoTrasDescenso": tras_descenso,
        "OtroDesde": OTROS_CORTES[0] + 1, "OtroHasta": OTROS_CORTES[1],
        "Otro": guion(otro, nombres),
        "OtroLargo": largo_otro,
        "Optimo": optimo,
        "Hijos": len(largos),
        "HijosMejores": sum(1 for v in largos if v < largo_uno),
        "HijosIntermedios": sum(
            1 for v in largos if largo_uno <= v < largo_dos),
        "HijosPeores": sum(1 for v in largos if v >= largo_dos),
        "HijosAlOptimo": finales.count(optimo),
    }
    # macros \cifraGenOx...: el prefijo evita choques entre capítulos
    cifras = {f"GenOx{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(12) / "orden_cifras.tex", cifras,
                          fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
