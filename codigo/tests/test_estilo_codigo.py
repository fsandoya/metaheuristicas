"""Reglas de estilo que el libro exige a todo archivo .py.

En los listados del libro caben unos 74 caracteres por línea; por
decisión del autor (2026-12-04), ese es el límite de todo archivo .py.
Los identificadores no llevan tildes ni ñ. Que sus caracteres quepan en
la tabla literate de listings lo revisa test_estilo_texto.py.
"""

import ast
from pathlib import Path

import pytest

from conftest import CODIGO

ARCHIVOS = sorted(
    p for p in CODIGO.rglob("*.py") if "__pycache__" not in p.parts
)
MAXIMO = 74


@pytest.mark.parametrize(
    "archivo", ARCHIVOS, ids=lambda p: str(p.relative_to(CODIGO))
)
def test_lineas_cortas_y_sin_tabuladores(archivo: Path):
    lineas = archivo.read_text(encoding="utf-8").splitlines()
    largas = [
        f"línea {k}: {len(x)} caracteres"
        for k, x in enumerate(lineas, start=1)
        if len(x) > MAXIMO
    ]
    assert not largas, largas
    assert not any("\t" in x for x in lineas)


@pytest.mark.parametrize(
    "archivo", ARCHIVOS, ids=lambda p: str(p.relative_to(CODIGO))
)
def test_identificadores_ascii(archivo: Path):
    arbol = ast.parse(archivo.read_text(encoding="utf-8"))
    nombres = set()
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Name):
            nombres.add(nodo.id)
        elif isinstance(nodo, (ast.FunctionDef, ast.ClassDef)):
            nombres.add(nodo.name)
        elif isinstance(nodo, ast.arg):
            nombres.add(nodo.arg)
    no_ascii = sorted(n for n in nombres if not n.isascii())
    assert not no_ascii, no_ascii
