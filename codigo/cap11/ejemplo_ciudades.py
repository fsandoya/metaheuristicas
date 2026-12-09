"""La tenencia y los atributos en las nueve ciudades (sección 11.3).

Búsqueda tabú con la vecindad 2-opt completa desde el ciclo de 1854 km
de los capítulos 9 y 10, que es un óptimo local. Los atributos son las
aristas, con dos reglas:

- "salen": una arista que sale del ciclo no puede volver mientras es
  tabú (``mh.tsp.atributos_2opt``);
- "entran": una arista que entra en el ciclo no puede salir mientras
  es tabú (``mh.tsp.aristas_2opt``, que da los grupos al revés).

Con cada regla y cada tenencia hace ITERACIONES iteraciones y anota
cuándo llega al óptimo, si termina repitiendo un ciclo, la peor
longitud que visita y cuántas iteraciones pasan sin ningún vecino
permitido.

Genera tablas/cap11/ciudades.tex y tablas/cap11/ciudades_cifras.tex.
No usa números al azar.
Uso, desde la carpeta codigo/:  python -m cap11.ejemplo_ciudades
"""

from __future__ import annotations

from cap04.datos import ciudades_ecuador
from cap07.ejemplo_ciudades import texto_aristas
from cap09.ejemplo_ils import ciclo_inicial
from mh.busqueda_local import Registro, es_optimo_local
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import carpeta_tablas
from mh.tabu import tabu
from mh.trayectorias import por_iteraciones
from mh.tsp import (
    aristas_2opt,
    atributos_2opt,
    ciclo_canonico,
    held_karp,
    invertir_tramo,
    longitud_ciclo,
    movimientos_inversion,
    vecindad_2opt,
)

ITERACIONES = 60
TENENCIAS = (0, 1, 2, 3, 4, 6, 8, 12)  # filas de la tabla
TENENCIA = 3  # la que el texto sigue paso a paso
REGLAS = {"salen": atributos_2opt, "entran": aristas_2opt}
FUENTE = "cap11/ejemplo_ciudades.py"


def correr(regla: str, tenencia: int, c) -> tuple[Registro, list]:
    """ITERACIONES iteraciones desde el ciclo inicial. Devuelve el
    registro y los ciclos visitados (el primero es el inicial)."""
    t = ciclo_inicial(c)
    registro = Registro()
    tabu(t, longitud_ciclo(t, c), vecindad_2opt(c), REGLAS[regla],
         tenencia, por_iteraciones(ITERACIONES), registro=registro)
    visitados = [t]
    for _, m, _, _, _ in registro.pasos:
        visitados.append(invertir_tramo(visitados[-1], *m))
    return registro, visitados


def periodo(visitados: list) -> int | None:
    """Longitud del ciclo de soluciones en el que termina la búsqueda:
    iteraciones entre las dos últimas visitas a la solución final."""
    vistos = [tuple(ciclo_canonico(t)) for t in visitados]
    antes = [k for k, t in enumerate(vistos[:-1]) if t == vistos[-1]]
    return len(vistos) - 1 - antes[-1] if antes else None


def resumen(regla: str, tenencia: int, c, optimo: int) -> dict:
    """Lo que la tabla dice de una regla y una tenencia. Cada
    iteración evalúa todos los vecinos, haga o no un movimiento: las
    evaluaciones dicen en qué iteración se llegó al óptimo."""
    registro, visitados = correr(regla, tenencia, c)
    vecinos = len(movimientos_inversion(len(c)))
    longitudes = [paso[3] for paso in registro.pasos]
    llegada = next((paso[4] // vecinos for paso in registro.pasos
                    if paso[3] == optimo), None)
    return {"llegada": llegada, "periodo": periodo(visitados),
            "peor": max(longitudes),
            "paradas": ITERACIONES - len(registro.pasos),
            "longitudes": longitudes}


def escribir_tabla(c, optimo: int) -> dict:
    """Una fila por tenencia y tres columnas por regla."""
    filas, datos = [], {}
    for tenencia in TENENCIAS:
        fila: list[object] = [tenencia]
        for regla in REGLAS:
            r = resumen(regla, tenencia, c, optimo)
            datos[regla, tenencia] = r
            fila += [r["llegada"] or "no", r["periodo"] or "--",
                     r["peor"], r["paradas"] or "--"]
        filas.append(fila)
    grupos = (r" & \multicolumn{4}{c}{Las aristas que salen no vuelven}"
              r" & \multicolumn{4}{c}{Las aristas que entran no salen} \\"
              r" \cmidrule(lr){2-5} \cmidrule(l){6-9}")
    columnas = ["Llega", "Repite", "Peor", "Paradas"]
    escribir_tabla_latex(
        carpeta_tablas(11) / "ciudades.tex",
        [r"\(\ell\)", *columnas, *columnas], filas,
        alineacion="@{}c" + "cccc" * 2 + "@{}", fuente=FUENTE,
        encabezado_superior=grupos)
    return datos


def cifras_de_la_traza(c, nombres, optimo: int) -> dict:
    """La búsqueda con TENENCIA y la regla "salen", paso a paso."""
    registro, visitados = correr("salen", TENENCIA, c)
    longitudes = [paso[3] for paso in registro.pasos]
    llegada = longitudes.index(optimo) + 1
    vuelta = periodo(visitados)
    assert visitados[vuelta] == visitados[0]
    assert longitudes[vuelta:2 * vuelta] == longitudes[:vuelta]
    salen, entran = aristas_2opt(visitados[0], registro.pasos[0][1])
    vuelven, _ = aristas_2opt(visitados[1], registro.pasos[1][1])
    camino = [str(v) for v in longitudes[:llegada]]
    resto = [str(v) for v in longitudes[llegada:vuelta]]
    return {
        "Tenencia": TENENCIA,
        "Llegada": llegada,
        "Camino": ", ".join(camino[:-1]) + " y " + camino[-1],
        "Resto": ", ".join(resto[:-1]) + " y " + resto[-1],
        "Vuelta": vuelta,
        "PrimeraSalen": texto_aristas(salen, nombres),
        "PrimeraEntran": texto_aristas(entran, nombres),
        "SegundaSalen": texto_aristas(vuelven, nombres),
        "SegundaKm": longitudes[1],
        "SegundaSube": longitudes[1] - longitudes[0],
    }


def cifras_del_bloqueo(t: list[int]) -> dict:
    """Cuántos movimientos quitan una arista dada del ciclo y cuántos
    meten una arista dada de las que están fuera: lo que bloquea una
    arista tabú con cada regla. Se cuentan uno por uno."""
    quitan: dict = {}
    meten: dict = {}
    for m in movimientos_inversion(len(t)):
        salen, entran = aristas_2opt(t, m)
        for a in salen:
            quitan[a] = quitan.get(a, 0) + 1
        for a in entran:
            meten[a] = meten.get(a, 0) + 1
    (por_dentro,) = set(quitan.values())  # el mismo número para todas
    (por_fuera,) = set(meten.values())
    assert len(quitan) == len(t)
    return {"QuitanUna": por_dentro, "MetenUna": por_fuera}


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    _, optimo = held_karp(c)
    t = ciclo_inicial(c)
    assert es_optimo_local(t, vecindad_2opt(c))
    datos = escribir_tabla(c, optimo)
    n = len(c)
    cifras: dict[str, object] = {
        "Inicial": longitud_ciclo(t, c),
        "Optimo": optimo,
        "Vecinos": n * (n - 3) // 2,
        "Iteraciones": ITERACIONES,
        "AristasDentro": n,
        "AristasFuera": n * (n - 1) // 2 - n,
    }
    cifras |= cifras_del_bloqueo(t)
    cifras |= cifras_de_la_traza(c, nombres, optimo)
    sin_memoria = datos["salen", 0]
    assert sin_memoria["periodo"] == 2
    for regla, clave in (("salen", "Salen"), ("entran", "Entran")):
        ciclan = [k for k in TENENCIAS if datos[regla, k]["periodo"]]
        paran = [k for k in TENENCIAS if datos[regla, k]["paradas"]]
        cifras |= {
            f"{clave}CiclaHasta": max(ciclan),
            f"{clave}ParaDesde": min(paran),
            f"{clave}PeorLarga": datos[regla, TENENCIAS[-1]]["peor"],
            f"{clave}ParadasLarga":
                datos[regla, TENENCIAS[-1]]["paradas"],
        }
    salen, entran = datos["salen", 4], datos["entran", 4]
    cifras |= {
        "TenenciaLarga": TENENCIAS[-1],
        "SalenLlegadaUno": datos["salen", 1]["llegada"],
        "SalenCicloUno": datos["salen", 1]["periodo"],
        "SalenCicloDos": datos["salen", 2]["periodo"],
        "SalenPeorCuatro": salen["peor"],
        "EntranLlegadaDos": datos["entran", 2]["llegada"],
        "EntranLlegadaCuatro": entran["llegada"],
        "EntranParadasCuatro": entran["paradas"],
    }
    assert datos["entran", 3]["llegada"] is None
    assert datos["salen", 2]["llegada"] == datos["salen", 1]["llegada"]
    # macros \cifraTabCiu...: el prefijo evita choques entre capítulos
    cifras = {f"TabCiu{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(11) / "ciudades_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
