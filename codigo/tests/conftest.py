"""Configuración común de las pruebas."""

import os
from pathlib import Path

import pytest

CODIGO = Path(__file__).resolve().parents[1]

# En el proyecto del autor, junto a codigo/ están las fuentes LaTeX del
# libro; en el repositorio público del código, no. Las pruebas que las
# revisan se saltan si faltan. MH_SIN_LIBRO=1 simula el repositorio:
# así cuenta apA.versiones las pruebas que cita el apéndice A.
HAY_LIBRO = (
    (CODIGO.parent / "main.tex").exists()
    and os.environ.get("MH_SIN_LIBRO") != "1"
)
SOLO_CON_LIBRO = pytest.mark.skipif(
    not HAY_LIBRO, reason="necesita las fuentes LaTeX del libro"
)

# Carpetas que no son del libro: las de un entorno virtual creado
# dentro de codigo/, con sus bibliotecas, y las ocultas (.venv).
AJENAS = {"__pycache__", "venv", "env", "site-packages"}


def archivos_py(carpeta: Path) -> list[Path]:
    """Los archivos .py del libro que hay dentro de carpeta."""
    return sorted(
        p for p in carpeta.rglob("*.py")
        if not any(parte in AJENAS or parte.startswith(".")
                   for parte in p.relative_to(carpeta).parts)
    )


@pytest.fixture
def carpeta_libro() -> Path:
    """Carpeta con las instancias pequeñas de los ejemplos del libro."""
    return CODIGO / "instancias" / "libro"
