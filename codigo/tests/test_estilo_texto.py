"""Reglas de estilo del texto del libro (.tex, referencias.bib y
la tabla literate de listings).

Decisiones del autor que se vigilan aquí:

- 2026-12-03: comillas inglesas, escritas con \\enquote{...}, y nunca
  comillas angulares. En los .py lo vigila la tabla literate de
  preambulo.tex, que ya no tiene las angulares.
- 2026-12-04: no se escribe "están graduados" ni la forma verbal "dé"
  (se usa otro verbo: construya, indique, encuentre), y no se citan
  obras anteriores a 1970, así que referencias.bib no las contiene.

Estas pruebas revisan las fuentes LaTeX del libro, que no están en el
repositorio público del código: allí se saltan (tests/conftest.py).
"""

import re
from pathlib import Path

import pytest

from conftest import CODIGO, HAY_LIBRO

if not HAY_LIBRO:
    pytest.skip("necesita las fuentes LaTeX del libro",
                allow_module_level=True)

RAIZ = CODIGO.parent
CARPETAS = ["capitulos", "preliminares", "solucionario"]
ARCHIVOS = sorted(
    [p for c in CARPETAS for p in (RAIZ / c).rglob("*.tex")]
    + [RAIZ / "main.tex", RAIZ / "preambulo.tex"]
)
ARCHIVOS_PY = sorted(
    p for p in CODIGO.rglob("*.py") if "__pycache__" not in p.parts
)
ANGULARES = (chr(0xAB), chr(0xBB))  # comillas angulares
PROHIBIDAS = re.compile(r"están\s+graduad|\bdé\b", re.IGNORECASE)
PRIMER_ANO = 1970  # año de la obra más antigua que se puede citar


def lineas_que_cumplen(archivo: Path, condicion) -> list[int]:
    """Números de las líneas de archivo que cumplen la condición."""
    lineas = archivo.read_text(encoding="utf-8").splitlines()
    return [
        k for k, x in enumerate(lineas, start=1) if condicion(x)
    ]


@pytest.mark.parametrize(
    "archivo", ARCHIVOS, ids=lambda p: str(p.relative_to(RAIZ))
)
def test_sin_comillas_angulares(archivo: Path):
    malas = lineas_que_cumplen(
        archivo, lambda x: any(c in x for c in ANGULARES)
    )
    assert not malas, f"líneas {malas}"


@pytest.mark.parametrize(
    "archivo", ARCHIVOS, ids=lambda p: str(p.relative_to(RAIZ))
)
def test_sin_expresiones_excluidas(archivo: Path):
    malas = lineas_que_cumplen(archivo, PROHIBIDAS.search)
    assert not malas, f"líneas {malas}"


def test_expresiones_excluidas_se_detectan():
    assert PROHIBIDAS.search("Los ejercicios están graduados:")
    assert PROHIBIDAS.search("Dé un grafo con cinco vértices")
    assert not PROHIBIDAS.search("Construya un grafo; véase de nuevo")


def test_bibliografia_sin_obras_anteriores_a_1970():
    texto = (RAIZ / "referencias.bib").read_text(encoding="utf-8")
    antiguas = []
    for entrada in re.split(r"\n(?=@)", texto):
        clave = re.match(r"@\w+\{([^,]+),", entrada)
        ano = re.search(r"\b(?:date|year)\s*=\s*\{(\d{4})", entrada)
        if clave and ano and int(ano.group(1)) < PRIMER_ANO:
            antiguas.append(clave.group(1))
    assert not antiguas, antiguas


def caracteres_literate() -> set[str]:
    """Caracteres no ASCII que la tabla "literate" de listings traduce."""
    texto = (RAIZ / "preambulo.tex").read_text(encoding="utf-8")
    inicio = texto.index("literate=")
    fin = texto.index("\n}", inicio)
    return {c for c in texto[inicio:fin] if not c.isascii()}


@pytest.mark.parametrize(
    "archivo", ARCHIVOS_PY, ids=lambda p: str(p.relative_to(CODIGO))
)
def test_caracteres_imprimibles_en_listings(archivo: Path):
    """listings no admite UTF-8: todo carácter no ASCII de un .py debe
    estar en la tabla "literate" de preambulo.tex."""
    permitidos = caracteres_literate()
    texto = archivo.read_text(encoding="utf-8")
    faltan = sorted({c for c in texto if not c.isascii()} - permitidos)
    assert not faltan, faltan
