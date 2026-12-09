"""Experimentos: réplicas, resúmenes, pruebas y tablas para LaTeX.

Ningún número del libro se copia a mano: los scripts de cada capítulo
corren sus réplicas con ``replicas_pareadas``, las resumen con
``resumir``, comparan variantes con ``wilcoxon_pareado`` y escriben
las tablas con ``escribir_tabla_latex`` en ``tablas/capNN/``. El texto
las incluye con ``\\input``.
"""

from __future__ import annotations

import random
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from mh.aleatorio import crear_generador
from mh.tsp import Numero


def gap(
    valor: Numero, referencia: Numero, sentido: str = "min"
) -> float:
    """Gap porcentual respecto del óptimo o mejor valor conocido.

    Para minimizar: 100 (f - f_ref) / f_ref. Para maximizar:
    100 (f_ref - f) / f_ref. Un gap negativo indica que se mejoró
    la referencia.
    """
    if referencia == 0:
        raise ValueError("la referencia no puede ser cero")
    if sentido == "min":
        return 100.0 * (valor - referencia) / referencia
    if sentido == "max":
        return 100.0 * (referencia - valor) / referencia
    raise ValueError("sentido debe ser 'min' o 'max'")


@dataclass
class Resumen:
    """Estadísticas de varias corridas independientes."""

    num_corridas: int
    mejor: float
    promedio: float
    desviacion: float
    peor: float
    gap_mejor: float | None = None
    gap_promedio: float | None = None


def resumir(
    valores: Sequence[Numero],
    referencia: Numero | None = None,
    sentido: str = "min",
) -> Resumen:
    """Resume los valores finales de las corridas.

    La desviación estándar es la muestral (divide entre r - 1). Si se
    da una referencia, se calculan los gaps del mejor valor y del
    promedio.
    """
    if len(valores) < 2:
        raise ValueError("se necesitan al menos dos corridas")
    elegir_mejor = min if sentido == "min" else max
    elegir_peor = max if sentido == "min" else min
    mejor = elegir_mejor(valores)
    promedio = statistics.fmean(valores)
    resumen = Resumen(
        num_corridas=len(valores),
        mejor=float(mejor),
        promedio=promedio,
        desviacion=statistics.stdev(valores),
        peor=float(elegir_peor(valores)),
    )
    if referencia is not None:
        resumen.gap_mejor = gap(mejor, referencia, sentido)
        resumen.gap_promedio = gap(promedio, referencia, sentido)
    return resumen


# [replicas_ini]
def replicas_pareadas(
    algoritmos: dict[str, Callable[[random.Random], Numero]],
    semillas: Sequence[int],
) -> dict[str, list[Numero]]:
    """Corre cada algoritmo una vez con cada semilla (Algoritmo 5.1).

    Cada algoritmo es una función que recibe un generador y devuelve
    el valor final de la corrida. Con la misma semilla, todos reciben
    un generador en el mismo estado: si lo primero que hacen es crear
    la solución inicial, todos parten de la misma.
    """
    resultados = {nombre: [] for nombre in algoritmos}  # línea 1
    for semilla in semillas:  # línea 2
        for nombre, algoritmo in algoritmos.items():  # línea 3
            rng = crear_generador(semilla)  # línea 4
            resultados[nombre].append(algoritmo(rng))  # líneas 5-6
    return resultados  # línea 7
# [replicas_fin]


def rangos_promedio(valores: Sequence[float]) -> list[float]:
    """Rangos 1, 2, ... de los valores, de menor a mayor.

    Los valores empatados reciben el promedio de los rangos que
    ocupan: en [10, 20, 20, 5], los rangos son [2, 3.5, 3.5, 1].
    """
    orden = sorted(range(len(valores)), key=lambda i: valores[i])
    rangos = [0.0] * len(valores)
    inicio = 0
    while inicio < len(orden):
        fin = inicio
        while (fin + 1 < len(orden)
               and valores[orden[fin + 1]] == valores[orden[inicio]]):
            fin += 1
        for k in range(inicio, fin + 1):
            rangos[orden[k]] = (inicio + fin) / 2 + 1
        inicio = fin + 1
    return rangos


@dataclass
class PruebaWilcoxon:
    """Resultado de la prueba de rangos con signo de Wilcoxon."""

    num_pares: int  # n: pares con diferencia distinta de cero
    w_mas: float  # suma de los rangos de las diferencias positivas
    w_menos: float  # suma de los rangos de las diferencias negativas
    valor_p: float  # bilateral y exacto


def wilcoxon_pareado(
    a: Sequence[Numero], b: Sequence[Numero]
) -> PruebaWilcoxon:
    """Prueba de rangos con signo de Wilcoxon, exacta (sección 5.5).

    a[i] y b[i] son resultados pareados: dos algoritmos con la misma
    semilla, o en la misma instancia. Hipótesis nula: las diferencias
    a[i] - b[i] se distribuyen simétricamente alrededor de cero, así
    que las 2^n asignaciones de signos a los rangos son igual de
    probables. El valor p cuenta las que dan una suma positiva menor o
    igual que T = min(W+, W-), sin enumerarlas: es la programación
    dinámica de la mochila (sección 3.4), con los rangos como pesos.
    Se descartan las diferencias nulas, y las empatadas en valor
    absoluto reciben el promedio de los rangos que ocupan.
    """
    d = [x - y for x, y in zip(a, b, strict=True)]
    d = [x for x in d if x != 0]
    rangos = rangos_promedio([abs(x) for x in d])
    w_mas = sum(r for r, x in zip(rangos, d) if x > 0)
    w_menos = sum(r for r, x in zip(rangos, d) if x < 0)
    t = min(w_mas, w_menos)
    # Con rangos dobles (2, 4, 5, ...) todas las sumas son enteras.
    dobles = [round(2 * r) for r in rangos]
    # cuentas[s]: subconjuntos de los rangos ya vistos con suma doble s
    cuentas = [1] + [0] * sum(dobles)
    for h in dobles:
        for s in range(len(cuentas) - 1, h - 1, -1):
            cuentas[s] += cuentas[s - h]
    cola = sum(cuentas[: round(2 * t) + 1]) / 2 ** len(d)
    valor_p = min(1.0, 2 * cola)  # las dos colas
    return PruebaWilcoxon(len(d), w_mas, w_menos, valor_p)


def cronometrar(funcion: Callable[[], object]) -> tuple[float, object]:
    """Tiempo de pared (en segundos) de una llamada y su resultado.

    El tiempo depende del equipo: los experimentos lo acompañan de una
    medida que no depende de él, como las operaciones contadas.
    """
    inicio = time.perf_counter()
    resultado = funcion()
    return time.perf_counter() - inicio, resultado


def media_desviacion(
    valores: Sequence[float], decimales: int = 2, factor: float = 1.0
) -> str:
    """Celda con la media y la desviación estándar de valores por factor.

    Con factor = 1000 los segundos se muestran en milisegundos.
    """
    media = factor * statistics.fmean(valores)
    desviacion = factor * statistics.stdev(valores)
    return rf"{media:.{decimales}f} \(\pm\) {desviacion:.{decimales}f}"


def entero_latex(valor: int) -> str:
    """Entero para LaTeX con espacio fino entre grupos de tres cifras.

    Sigue la norma de la RAE: los números de cuatro cifras no se
    separan (2448); los de cinco o más, sí (52\\,143).
    """
    signo = "-" if valor < 0 else ""
    texto = str(abs(valor))
    if len(texto) > 4:
        texto = f"{abs(valor):,}".replace(",", r"\,")
    return signo + texto


def _formatear(valor: object, decimales: int) -> str:
    """Texto de una celda: números con punto decimal fijo."""
    if isinstance(valor, bool) or valor is None:
        return "--" if valor is None else str(valor)
    if isinstance(valor, int):
        return entero_latex(valor)
    if isinstance(valor, float):
        return f"{valor:.{decimales}f}"
    # "_" se escapa en el texto, pero no dentro de las fórmulas \( \).
    partes = re.split(r"(\\\(.*?\\\))", str(valor))
    return "".join(p if p.startswith(r"\(") else p.replace("_", r"\_")
                   for p in partes)


def escribir_tabla_latex(
    ruta: str | Path,
    encabezados: Sequence[str],
    filas: Sequence[Sequence[object]],
    alineacion: str | None = None,
    decimales: int = 2,
    fuente: str = "",
    encabezado_superior: str = "",
) -> Path:
    """Escribe un entorno tabular con booktabs, listo para ``\\input``.

    Solo escribe la tabla; el entorno table, el título y la etiqueta
    quedan en el .tex del capítulo. ``fuente`` identifica el script y
    la semilla que generaron los datos. ``encabezado_superior`` es una
    fila opcional, en LaTeX, que agrupa columnas sobre los encabezados
    (por ejemplo, con \\multicolumn y \\cmidrule).
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    alineacion = alineacion or "l" + "r" * (len(encabezados) - 1)
    lineas = [
        "% Archivo generado automáticamente; no editar a mano.",
        f"% Fuente: {fuente}" if fuente else "% Fuente: no indicada",
        rf"\begin{{tabular}}{{{alineacion}}}",
        r"\toprule",
    ]
    if encabezado_superior:
        lineas.append(encabezado_superior)
    lineas += [
        " & ".join(encabezados) + r" \\",
        r"\midrule",
    ]
    for fila in filas:
        celdas = [_formatear(valor, decimales) for valor in fila]
        lineas.append(" & ".join(celdas) + r" \\")
    lineas += [r"\bottomrule", r"\end{tabular}", ""]
    ruta.write_text("\n".join(lineas), encoding="utf-8")
    return ruta


def escribir_cifras_latex(
    ruta: str | Path,
    cifras: dict[str, object],
    decimales: int = 2,
    fuente: str = "",
) -> Path:
    """Escribe macros para citar en el texto cifras sueltas.

    Cada clave, solo con letras ASCII, da la macro ``\\cifra<Clave>``;
    por ejemplo, {"OptimoEil": 426} define ``\\cifraOptimoEil``. Así el
    texto tampoco copia a mano ningún resultado.
    """
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    lineas = [
        "% Archivo generado automáticamente; no editar a mano.",
        f"% Fuente: {fuente}" if fuente else "% Fuente: no indicada",
    ]
    for clave, valor in cifras.items():
        if not (clave.isascii() and clave.isalpha()):
            raise ValueError(f"clave no válida para una macro: {clave}")
        texto = _formatear(valor, decimales)
        lineas.append(rf"\def\cifra{clave}{{{texto}}}")
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta
