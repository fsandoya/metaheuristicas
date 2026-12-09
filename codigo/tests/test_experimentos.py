"""Pruebas del resumen de experimentos y de la escritura de tablas."""

import statistics

import pytest

from mh.aleatorio import crear_generador, semillas_corridas
from mh.experimentos import (
    cronometrar,
    entero_latex,
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
    media_desviacion,
    resumir,
)


def test_gap_minimizar_y_maximizar():
    assert gap(110, 100) == pytest.approx(10.0)
    assert gap(90, 100, sentido="max") == pytest.approx(10.0)
    assert gap(95, 100) == pytest.approx(-5.0)
    with pytest.raises(ValueError):
        gap(1, 0)


def test_resumen_de_corridas():
    valores = [51, 49, 45, 47, 51]
    r = resumir(valores, referencia=45)
    assert r.num_corridas == 5
    assert (r.mejor, r.peor) == (45, 51)
    assert r.promedio == pytest.approx(48.6)
    assert r.desviacion == pytest.approx(statistics.stdev(valores))
    assert r.gap_mejor == pytest.approx(0.0)
    assert r.gap_promedio == pytest.approx(8.0)


def test_resumen_maximizar():
    r = resumir([20, 26, 24], referencia=26, sentido="max")
    assert (r.mejor, r.peor) == (26, 20)
    assert r.gap_mejor == pytest.approx(0.0)


def test_semillas_y_reproducibilidad():
    assert semillas_corridas(3, semilla_base=10) == [10, 11, 12]
    a = [crear_generador(5).random() for _ in range(2)]
    assert a[0] == a[1]
    with pytest.raises(ValueError):
        semillas_corridas(0)


def test_tabla_latex(tmp_path):
    ruta = escribir_tabla_latex(
        tmp_path / "cap99" / "tabla.tex",
        ["Instancia", "Mejor", "Gap (\\%)"],
        [["eil_51", 426, 1.23456], ["kroA100", 21282, 0.0]],
        fuente="prueba, semilla 1",
    )
    texto = ruta.read_text(encoding="utf-8")
    assert "\\toprule" in texto and "\\bottomrule" in texto
    assert "eil\\_51 & 426 & 1.23 \\\\" in texto
    assert "kroA100 & 21\\,282 & 0.00 \\\\" in texto
    assert "% Fuente: prueba, semilla 1" in texto


def test_tabla_latex_no_escapa_dentro_de_formulas(tmp_path):
    ruta = escribir_tabla_latex(
        tmp_path / "tabla.tex", ["f", "g"],
        [[r"\(\log_2 n\) en mi_tabla", r"\(v_j\)"]])
    texto = ruta.read_text(encoding="utf-8")
    assert r"\(\log_2 n\) en mi\_tabla & \(v_j\) \\" in texto


def test_cronometrar_y_media_desviacion():
    segundos, resultado = cronometrar(lambda: sum(range(10)))
    assert resultado == 45 and segundos >= 0
    assert media_desviacion([1.0, 3.0], 1) == r"2.0 \(\pm\) 1.4"
    assert media_desviacion([0.001, 0.003], 2, 1000) == \
        r"2.00 \(\pm\) 1.41"


def test_cifras_latex(tmp_path):
    ruta = escribir_cifras_latex(
        tmp_path / "cifras.tex",
        {"OptimoEil": 426, "Gap": 2.4361, "Exitos": "7/10"},
        fuente="prueba",
    )
    texto = ruta.read_text(encoding="utf-8")
    assert "\\def\\cifraOptimoEil{426}" in texto
    assert "\\def\\cifraGap{2.44}" in texto
    assert "\\def\\cifraExitos{7/10}" in texto
    with pytest.raises(ValueError):
        escribir_cifras_latex(tmp_path / "x.tex", {"eil51": 1})


@pytest.mark.parametrize("valor, texto", [
    (426, "426"),
    (2448, "2448"),
    (52143, r"52\,143"),
    (239500800, r"239\,500\,800"),
    (-12345, r"-12\,345"),
])
def test_entero_latex_norma_rae(valor, texto):
    # Cuatro cifras sin separar; cinco o más, con espacio fino.
    assert entero_latex(valor) == texto
