"""Carpetas del proyecto, para que los scripts escriban sus salidas.

Los scripts se ejecutan desde ``codigo/`` (``python -m cap01.nombre``),
pero sus tablas y figuras van a las carpetas del libro, que están un
nivel más arriba: ``tablas/capNN/`` y ``figuras/capNN/``.
"""

from __future__ import annotations

from pathlib import Path

CODIGO = Path(__file__).resolve().parents[1]
RAIZ_LIBRO = CODIGO.parent
INSTANCIAS = CODIGO / "instancias"


def carpeta_tablas(capitulo: int) -> Path:
    """Carpeta ``tablas/capNN`` del capítulo; se crea si no existe."""
    carpeta = RAIZ_LIBRO / "tablas" / f"cap{capitulo:02d}"
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta


def carpeta_figuras(capitulo: int) -> Path:
    """Carpeta ``figuras/capNN`` del capítulo; se crea si no existe."""
    carpeta = RAIZ_LIBRO / "figuras" / f"cap{capitulo:02d}"
    carpeta.mkdir(parents=True, exist_ok=True)
    return carpeta
