"""Versiones de Python y de las bibliotecas (Tabla A.1).

Cada ejecución registra el entorno con que corre en
``apA/resultados/entornos.csv``: la versión de Python, la de cada
biblioteca y, con ``--pruebas``, cuántas pruebas pasan y cuántos
segundos tardan (dependen del equipo). Cuenta las pruebas del
repositorio público del código: sin las que revisan las fuentes LaTeX
del libro, que allí no están (tests/conftest.py). Después
escribe la Tabla A.1, con las versiones mínimas de requirements.txt,
las del entorno que produjo las salidas del libro y las de la
comprobación con la versión mínima de Python.

Uso, desde la carpeta codigo/:
    python -m apA.versiones --papel comprobacion --pruebas
    python -m apA.versiones --papel libro --pruebas
    python -m apA.versiones --solo-tablas

Algunas pruebas vuelven a escribir figuras y tablas del libro; por eso
la corrida del libro va al final: así quedan las que produce su entorno.
Los segundos que cita A.1 se midieron con el proceso fijado a un núcleo
rápido del equipo del autor, como los tiempos de los experimentos.
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import re
import subprocess
import sys
from importlib.metadata import version

from apA import TABLAS
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import CODIGO

PAQUETES = ("numpy", "matplotlib", "networkx", "scipy", "pytest")
NOMBRES = {"scipy": "SciPy"}
PAPELES = ("libro", "comprobacion")
RESULTADOS = CODIGO / "apA" / "resultados" / "entornos.csv"
COLUMNAS = ("papel", "python", *PAQUETES, "pruebas", "segundos")


def entorno_actual() -> dict[str, str]:
    """Versión de Python y de cada biblioteca del entorno en uso."""
    entorno = {"python": platform.python_version()}
    for paquete in PAQUETES:
        entorno[paquete] = version(paquete)
    return entorno


def contar_pruebas() -> tuple[int, float]:
    """Corre las pruebas del repositorio del código: cuántas pasan y
    cuántos segundos tardan.

    MH_SIN_LIBRO=1 salta las que revisan las fuentes LaTeX del libro,
    como en el repositorio. Si alguna falla, se detiene: la tabla solo
    informa entornos en los que todas pasan.
    """
    entorno = dict(os.environ, MH_SIN_LIBRO="1")
    # pytest.ini ya pide -q; otro -q quitaría la línea del resumen
    salida = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider"],
        cwd=CODIGO, env=entorno, capture_output=True, text=True,
        check=False,
    ).stdout
    resumen = salida.strip().splitlines()[-1]
    if "failed" in resumen or "error" in resumen:
        raise RuntimeError(f"hay pruebas que fallan: {resumen}")
    pasan = int(re.search(r"(\d+) passed", resumen).group(1))
    segundos = float(re.search(r" in ([\d.]+)s", resumen).group(1))
    return pasan, segundos


def versiones_minimas() -> dict[str, str]:
    """Versiones mínimas declaradas en requirements.txt."""
    texto = (CODIGO / "requirements.txt").read_text(encoding="utf-8")
    minimas = {
        "python": re.search(r"Python >= ([\d.]+)", texto).group(1)
    }
    for paquete, valor in re.findall(r"^(\w+)>=([\d.]+)", texto, re.M):
        minimas[paquete] = valor
    return minimas


def leer_entornos() -> dict[str, dict[str, str]]:
    """Entornos registrados, por papel."""
    if not RESULTADOS.exists():
        return {}
    with RESULTADOS.open(encoding="utf-8", newline="") as archivo:
        return {fila["papel"]: fila for fila in csv.DictReader(archivo)}


def registrar(papel: str, pruebas: bool) -> None:
    """Guarda el entorno actual con su papel (reemplaza el anterior)."""
    entornos = leer_entornos()
    fila = {"papel": papel, **entorno_actual()}
    fila["pruebas"] = fila["segundos"] = ""
    if pruebas:
        pasan, segundos = contar_pruebas()
        fila["pruebas"], fila["segundos"] = str(pasan), f"{segundos:.0f}"
    entornos[papel] = fila
    RESULTADOS.parent.mkdir(parents=True, exist_ok=True)
    with RESULTADOS.open("w", encoding="utf-8", newline="") as archivo:
        escritor = csv.DictWriter(archivo, fieldnames=COLUMNAS)
        escritor.writeheader()
        for clave in PAPELES:
            if clave in entornos:
                escritor.writerow(entornos[clave])


def pruebas_que_pasan(fila: dict[str, str]) -> int | str:
    """Número de pruebas que pasan, o "--" si no se corrieron."""
    return int(fila["pruebas"]) if fila["pruebas"] else "--"


def segundos(fila: dict[str, str]) -> int | str:
    """Segundos que tardan las pruebas, redondeados a 5, o "--"."""
    if not fila.get("segundos"):
        return "--"
    return max(5, 5 * round(float(fila["segundos"]) / 5))


def escribir_tablas() -> None:
    """Tabla A.1 y las cifras que cita el texto."""
    entornos = leer_entornos()
    libro, prueba = entornos["libro"], entornos["comprobacion"]
    minimas = versiones_minimas()
    filas = [["Python", minimas["python"], libro["python"],
              prueba["python"]]]
    for paquete in PAQUETES:
        filas.append([NOMBRES.get(paquete, paquete), minimas[paquete],
                      libro[paquete], prueba[paquete]])
    filas.append(["Pruebas que pasan", "--", pruebas_que_pasan(libro),
                  pruebas_que_pasan(prueba)])
    fuente = "apA/versiones.py (sin números al azar)"
    escribir_tabla_latex(
        TABLAS / "versiones.tex",
        ["", "Mínima", "Salidas del libro", "Comprobación"],
        filas, alineacion="lccc", fuente=fuente,
    )
    escribir_cifras_latex(
        TABLAS / "versiones_cifras.tex",
        {
            "ApPythonMinima": minimas["python"],
            "ApPythonLibro": libro["python"],
            "ApPythonComprobacion": prueba["python"],
            "ApPruebas": pruebas_que_pasan(libro),
            "ApSegundosPruebas": segundos(libro),
        },
        fuente=fuente,
    )


def main() -> None:
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument("--papel", choices=PAPELES)
    analizador.add_argument("--pruebas", action="store_true")
    analizador.add_argument("--solo-tablas", action="store_true")
    argumentos = analizador.parse_args()
    if not argumentos.solo_tablas:
        if argumentos.papel is None:
            analizador.error("falta --papel")
        registrar(argumentos.papel, argumentos.pruebas)
    if set(PAPELES) <= set(leer_entornos()):
        escribir_tablas()
    for fila in leer_entornos().values():
        print(", ".join(f"{k} {v}" for k, v in fila.items()))


if __name__ == "__main__":
    main()
