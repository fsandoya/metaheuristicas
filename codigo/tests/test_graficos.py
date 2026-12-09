"""Pruebas de humo de las utilidades de gráficos."""

from mh.graficos import (
    _mitad_del_trazado,
    crear_figura,
    curva_convergencia,
    dibujar_ciclo,
    dibujar_mapa,
    dibujar_rutas,
    dibujar_tramos,
    escala_km,
    estilo_libro,
    guardar_figura,
)


def test_figuras_se_guardan_en_pdf(tmp_path):
    estilo_libro()
    puntos = [(0, 0), (0, 10), (10, 10), (10, 0), (5, 5)]
    figura, ejes = crear_figura(0.5, proporcion=1.0)
    dibujar_ciclo(ejes, puntos, [0, 1, 2, 3, 4], etiquetas=True)
    ruta = guardar_figura(figura, tmp_path / "f" / "ciclo.pdf")
    assert ruta.read_bytes().startswith(b"%PDF")

    figura, ejes = crear_figura()
    dibujar_rutas(ejes, puntos, [[1, 2], [3, 4]])
    assert guardar_figura(figura, tmp_path / "rutas.pdf").exists()

    figura, ejes = crear_figura()
    curva_convergencia(ejes, [10, 8, 8, 7], etiqueta="corrida 1")
    assert guardar_figura(figura, tmp_path / "conv.pdf").exists()


def test_pdf_reproducible(tmp_path):
    estilo_libro()
    contenidos = []
    for nombre in ("a.pdf", "b.pdf"):
        figura, ejes = crear_figura()
        curva_convergencia(ejes, [3, 2, 1])
        contenidos.append(guardar_figura(figura, tmp_path / nombre)
                          .read_bytes())
    assert contenidos[0] == contenidos[1]


def test_mitad_del_trazado():
    mitad, antes = _mitad_del_trazado([[0, 0], [1, 0], [3, 0]])
    assert mitad == (1.5, 0.0)
    assert antes[0] < 1.5 and antes[1] == 0.0  # la flecha va hacia +x
    assert _mitad_del_trazado([[2, 2], [2, 2]]) is None


def test_mapa_con_tramos_se_guarda(tmp_path):
    estilo_libro()
    mapa = {"agua_poligonos": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
            "vias_locales": [[[0, 0], [1, 1]]],
            "vias_principales": [[[0, 1], [1, 0]]]}
    figura, ejes = crear_figura()
    dibujar_mapa(ejes, mapa, (0, 0, 1, 1))
    dibujar_tramos(ejes, [[[0, 0], [0.5, 0.5], [1, 1]]])
    escala_km(ejes, 0.1, 0.1)
    assert all(b.get_visible() for b in ejes.spines.values())
    assert guardar_figura(figura, tmp_path / "mapa.pdf").exists()