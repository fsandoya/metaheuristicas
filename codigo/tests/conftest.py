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


@pytest.fixture
def carpeta_libro() -> Path:
    """Carpeta con las instancias pequeñas de los ejemplos del libro."""
    return CODIGO / "instancias" / "libro"
