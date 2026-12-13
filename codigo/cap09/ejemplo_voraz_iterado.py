"""Voraz iterado con los cinco trabajos (sección 9.2).

Con la instancia 5 × 5 de la 2.ª edición
(instancias/libro/fssp5x5_libro.txt), desde la secuencia 3-2-4-5-1 de
la voraz del capítulo 8 (makespan 51), genera:

- tablas/cap09/traza_voraz_iterado.tex: la reconstrucción después de
  quitar los trabajos QUITADOS, en ese orden, con el makespan de cada
  posición de inserción;
- tablas/cap09/voraz_iterado_cifras.tex: las cifras que cita el texto:
  el resultado de las 20 destrucciones ordenadas de dos trabajos, con y
  sin la búsqueda local por inserción, y la temperatura de Ruiz y
  Stützle (2007) en esta instancia y, en promedio, en ta011 a ta020.

No usa aleatoriedad: recorre todas las destrucciones posibles.
Uso, desde la carpeta codigo/:  python -m cap09.ejemplo_voraz_iterado
"""

from __future__ import annotations

import math
from collections import Counter
from itertools import permutations

from mh.busqueda_local import descenso
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.flowshop import (
    makespan,
    reconstruir,
    temperatura_ruiz,
    vecindad_insercion,
)
from mh.instancias import instancia_taillard, leer_flowshop_simple
from mh.rutas import INSTANCIAS, carpeta_tablas

INICIAL = [2, 1, 3, 4, 0]  # 3-2-4-5-1, la voraz de la sección 8.1
QUITADOS = (0, 3)  # se quitan el trabajo 1 y luego el 4
D = 2
PEOR = 2  # una secuencia PEOR unidades más larga (aceptación)
TAILLARD = [f"ta{k:03d}" for k in range(11, 21)]  # las del capítulo 8
ORDINALES = ["primera", "segunda", "tercera", "cuarta", "quinta"]
FUENTE = "cap09/ejemplo_voraz_iterado.py (sin aleatoriedad)"


def texto(secuencia) -> str:
    """3-2-4-5-1: los trabajos se numeran desde 1 en el texto."""
    return "-".join(str(j + 1) for j in secuencia)


def reinserciones(parcial, quitados, p) -> list[tuple]:
    """Para cada trabajo reinsertado: el trabajo, el makespan con él en
    cada posición, la posición elegida y la secuencia que queda."""
    pasos, secuencia = [], list(parcial)
    for j in quitados:
        valores = [makespan([*secuencia[:k], j, *secuencia[k:]], p)
                   for k in range(len(secuencia) + 1)]
        k = valores.index(min(valores))
        secuencia.insert(k, j)
        pasos.append((j, valores, k, list(secuencia)))
    return pasos


def filas_reconstruccion(parcial, quitados, p) -> list[list]:
    """Una fila por trabajo reinsertado; en negrita, la posición
    elegida."""
    quitar = " y ".join(str(j + 1) for j in quitados)
    filas = [["--", f"se quitan {quitar}", texto(parcial),
              makespan(parcial, p)]]
    for j, valores, k, secuencia in reinserciones(parcial, quitados, p):
        celdas = [rf"\textbf{{{v}}}" if i == k else str(v)
                  for i, v in enumerate(valores)]
        filas.append([j + 1, ", ".join(celdas), texto(secuencia),
                      valores[k]])
    return filas


def todas_las_destrucciones(p) -> tuple[Counter, Counter]:
    """Makespan tras reconstruir, sin y con búsqueda local, para cada
    destrucción ordenada de D trabajos."""
    vecindad = vecindad_insercion(p)
    sin_busqueda, con_busqueda = Counter(), Counter()
    for quitados in permutations(INICIAL, D):
        parcial = [j for j in INICIAL if j not in quitados]
        s, valor = reconstruir(parcial, quitados, p)
        sin_busqueda[valor] += 1
        con_busqueda[descenso(s, valor, vecindad)[1]] += 1
    return sin_busqueda, con_busqueda


def temperatura_taillard() -> float:
    """Temperatura media de Ruiz y Stützle en ta011 a ta020."""
    archivo = INSTANCIAS / "taillard" / "taillard1993.txt"
    valores = [temperatura_ruiz(instancia_taillard(nombre, archivo)
                                .tiempos) for nombre in TAILLARD]
    return sum(valores) / len(valores)


def reparto(conteo: Counter) -> str:
    """45 en 10 casos, 47 en 4, ... (de menor a mayor makespan)."""
    partes = [f"{v} en {k}" for v, k in sorted(conteo.items())]
    partes[0] += " casos"
    return ", ".join(partes[:-1]) + " y " + partes[-1]


def potencia_latex(x: float) -> str:
    """1.7e-05 como \\(1.7 \\cdot 10^{-5}\\)."""
    mantisa, exponente = f"{x:.1e}".split("e")
    return rf"\({mantisa} \cdot 10^{{{int(exponente)}}}\)"


def main() -> None:
    ruta = INSTANCIAS / "libro" / "fssp5x5_libro.txt"
    p = leer_flowshop_simple(ruta).tiempos
    parcial = [j for j in INICIAL if j not in QUITADOS]
    final, valor_final = reconstruir(parcial, QUITADOS, p)
    escribir_tabla_latex(
        carpeta_tablas(9) / "traza_voraz_iterado.tex",
        ["Trabajo", r"\emph{Makespan} en cada posición",
         "Secuencia", r"\(\Cmax\)"],
        filas_reconstruccion(parcial, QUITADOS, p),
        alineacion="@{}clcr@{}", fuente=FUENTE)
    sin_busqueda, con_busqueda = todas_las_destrucciones(p)
    optimo = min(makespan(list(s), p) for s in permutations(range(5)))
    temperatura = temperatura_ruiz(p)
    uno, dos = reinserciones(parcial, QUITADOS, p)
    t_taillard = temperatura_taillard()
    cifras = {
        "IgInicial": texto(INICIAL),
        "IgInicialMakespan": makespan(INICIAL, p),
        "IgQuitadoUno": QUITADOS[0] + 1,
        "IgQuitadoDos": QUITADOS[1] + 1,
        "IgParcial": texto(parcial),
        "IgProbadasUno": len(uno[1]),
        "IgElegidaUno": ORDINALES[uno[2]],
        "IgProbadasDos": len(dos[1]),
        "IgElegidaDos": ORDINALES[dos[2]],
        "IgFinal": texto(final),
        "IgFinalMakespan": valor_final,
        "IgOptimo": optimo,
        "IgDestrucciones": sum(sin_busqueda.values()),
        "IgAlOptimo": sin_busqueda[optimo],
        "IgReparto": reparto(sin_busqueda),
        "IgConBusqueda": con_busqueda[optimo],
        "IgSumaTiempos": sum(map(sum, p)),
        "IgTemperatura": temperatura,
        "IgPeor": PEOR,
        "IgProbPeor": potencia_latex(math.exp(-PEOR / temperatura)),
        "IgTemperaturaTaillard": t_taillard,
        "IgProbUnaTaillard": math.exp(-1 / t_taillard),
    }
    # macros \cifraTr...: el prefijo evita choques con otros capítulos
    cifras = {f"Tr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(
        carpeta_tablas(9) / "voraz_iterado_cifras.tex", cifras,
        decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
