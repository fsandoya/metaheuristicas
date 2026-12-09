"""Evaluación de funciones de prioridad para el empaquetamiento en
línea (sección 15.5).

Cada función candidata está en ``cap15/candidatas/cNN_*.py`` y define
``prioridad(w, libre, capacidad, k)``; el encabezado de cada archivo
dice quién la escribió, cuándo y en qué generación. Las dos funciones
escritas por personas, el primer ajuste y el mejor ajuste, están en
``mh.contenedores``.

Tres grupos de instancias, de N objetos cada una, generadas con
semilla:

- entrenamiento: pesos de Weibull (escala 45, forma 3), W = 100,
  semillas 1 a 10. Son las únicas que vio el modelo de lenguaje;
- prueba: la misma distribución, semillas 101 a 110;
- uniformes: pesos uniformes entre 20 y 100, W = 150, semillas 201 a
  210, otra clase de instancias.

La medida es el exceso de contenedores sobre la cota L1, en %, en
promedio sobre las diez instancias del grupo. Las heurísticas son
deterministas: no hay semillas de corrida.

Uso, desde la carpeta codigo/ (un par de minutos):
python -m cap15.empaquetamiento              (tabla y cifras)
python -m cap15.empaquetamiento --entrenamiento  (solo entrenamiento)
"""

from __future__ import annotations

import importlib
import math
import statistics
import sys
from collections.abc import Callable

from mh.aleatorio import crear_generador
from mh.busqueda_local import TOLERANCIA
from mh.contenedores import (
    empacar_en_linea,
    es_factible,
    exceso_l1,
    pesos_uniformes,
    pesos_weibull,
    prioridad_mejor_ajuste,
    prioridad_primer_ajuste,
)
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import CODIGO, carpeta_tablas

N = 1000
GRUPOS = {
    "entrenamiento": (list(range(1, 11)), 100),
    "prueba": (list(range(101, 111)), 100),
    "uniformes": (list(range(201, 211)), 150),
}
ESCALA, FORMA = 45.0, 3.0  # pesos de Weibull, como en FunSearch
MENOR, MAYOR = 20, 100  # pesos uniformes
CARPETA = CODIGO / "cap15" / "candidatas"
FUENTE = "cap15/empaquetamiento.py"


def instancia(grupo: str, semilla: int) -> tuple[list[int], int]:
    """Pesos y capacidad de una instancia."""
    _, capacidad = GRUPOS[grupo]
    rng = crear_generador(semilla)
    if grupo == "uniformes":
        return pesos_uniformes(N, rng, MENOR, MAYOR), capacidad
    return pesos_weibull(N, rng, ESCALA, FORMA, capacidad), capacidad


def pesos_medios() -> tuple[float, float]:
    """Peso medio de la distribución de Weibull, escala por
    Gamma(1 + 1/forma), y de la uniforme."""
    return ESCALA * math.gamma(1 + 1 / FORMA), (MENOR + MAYOR) / 2


def candidatas() -> dict[str, Callable]:
    """Las funciones de prioridad: las dos de referencia y las de
    ``cap15/candidatas``, en el orden de sus nombres."""
    funciones: dict[str, Callable] = {
        "primer_ajuste": prioridad_primer_ajuste,
        "mejor_ajuste": prioridad_mejor_ajuste,
    }
    for archivo in sorted(CARPETA.glob("c[0-9][0-9]_*.py")):
        modulo = importlib.import_module(
            f"cap15.candidatas.{archivo.stem}")
        funciones[archivo.stem] = modulo.prioridad
    return funciones


def exceso(prioridad: Callable, grupo: str) -> float:
    """Exceso promedio (%) de una función en un grupo de instancias."""
    valores = []
    for semilla in GRUPOS[grupo][0]:
        pesos, capacidad = instancia(grupo, semilla)
        asignacion = empacar_en_linea(pesos, capacidad, prioridad)
        assert es_factible(asignacion, pesos, capacidad)
        valores.append(exceso_l1(asignacion, pesos, capacidad))
    return statistics.fmean(valores)


def evaluar(grupos: list[str]) -> dict[str, dict[str, float]]:
    """Exceso de cada función en cada grupo."""
    return {nombre: {g: exceso(f, g) for g in grupos}
            for nombre, f in candidatas().items()}


def descripcion(funcion: Callable) -> tuple[str, str]:
    """Generación y descripción breve de una candidata, tomadas de la
    primera línea del docstring de su archivo."""
    if funcion is prioridad_primer_ajuste:
        return "", "primer ajuste (escrita por personas)"
    if funcion is prioridad_mejor_ajuste:
        return "", "mejor ajuste (escrita por personas)"
    linea = sys.modules[funcion.__module__].__doc__.splitlines()[0]
    cabeza, idea = linea.rstrip(".").split("): ")
    codigo = cabeza.split()[1]
    return cabeza.split("generación ")[1], f"{codigo}: {idea}"


def contenedores_promedio(prioridad: Callable, grupo: str) -> float:
    """Número promedio de contenedores en un grupo de instancias."""
    total = 0
    for semilla in GRUPOS[grupo][0]:
        pesos, capacidad = instancia(grupo, semilla)
        total += max(empacar_en_linea(pesos, capacidad, prioridad)) + 1
    return total / len(GRUPOS[grupo][0])


def escribir_salidas(resultados: dict[str, dict[str, float]]) -> None:
    """Tabla de la sección 15.5 y cifras del texto."""
    funciones = candidatas()
    filas = []
    for nombre, fila in resultados.items():
        generacion, idea = descripcion(funciones[nombre])
        filas.append([idea, generacion]
                     + [fila[g] for g in GRUPOS])
    escribir_tabla_latex(
        carpeta_tablas(15) / "empaquetamiento.tex",
        ["Función de prioridad", "Gen.", "Entren.", "Prueba",
         "Uniformes"],
        filas, alineacion="@{}lcrrr@{}", decimales=2, fuente=FUENTE)
    mejor = resultados["mejor_ajuste"]
    candidatas_nombres = [n for n in resultados if n[0] == "c"]
    c06, c10 = "c06_casi_exacto", "c10_relativa_a_capacidad"
    cifras = {
        "N": N,
        "Candidatas": len(candidatas_nombres),
        "MejoranEntrenamiento": sum(
            resultados[n]["entrenamiento"] < mejor["entrenamiento"]
            - TOLERANCIA for n in candidatas_nombres),
        "Menos": contenedores_promedio(prioridad_mejor_ajuste, "prueba")
        - contenedores_promedio(funciones[c06], "prueba"),
        # el hueco de 40 de c06 y el de 0.4 W de c10, frente a los
        # pesos medios de las dos distribuciones
        "PesoMedio": f"{pesos_medios()[0]:.1f}",
        "PesoMedioUniformes": round(pesos_medios()[1]),
        "CapUniformes": GRUPOS["uniformes"][1],
        "HuecoDiezUniformes": round(0.4 * GRUPOS["uniformes"][1]),
    }
    for clave, nombre in (("Primer", "primer_ajuste"),
                          ("Mejor", "mejor_ajuste"),
                          ("CTres", "c03_hueco_tipico_para_pequenos"),
                          ("CSeis", c06), ("CDiez", c10)):
        for grupo in GRUPOS:
            cifras[f"{clave}{grupo.capitalize()}"] = (
                resultados[nombre][grupo])
    # macros \cifraLinea...: el prefijo evita choques entre capítulos
    cifras = {f"Linea{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(
        carpeta_tablas(15) / "empaquetamiento_cifras.tex",
        cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


def main() -> None:
    """Con --entrenamiento, solo imprime los resultados de
    entrenamiento (lo que se le muestra al modelo de lenguaje)."""
    if "--entrenamiento" in sys.argv:
        for nombre, fila in evaluar(["entrenamiento"]).items():
            print(f"{nombre:28s} {fila['entrenamiento']:.3f}")
        return
    resultados = evaluar(list(GRUPOS))
    for nombre, fila in resultados.items():
        print(f"{nombre:28s}"
              + "".join(f"{fila[g]:8.3f}" for g in GRUPOS))
    escribir_salidas(resultados)


if __name__ == "__main__":
    main()
