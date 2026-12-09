"""Pruebas del capítulo 5: instancias de prueba y experimentos.

La prueba de Wilcoxon se compara con la enumeración de todos los
signos y con la tabla clásica de valores críticos; las tablas y cifras
del capítulo se recalculan a partir de los datos que las generaron.
"""

import csv
import random
import re
from itertools import product

import pytest

from cap01.experimento import leer_mejores_conocidos
from cap05 import ajuste, cvrplib, experimento, taillard
from mh.experimentos import (
    gap,
    rangos_promedio,
    replicas_pareadas,
    wilcoxon_pareado,
)
from mh.flowshop import makespan
from mh.graficos import crear_figura, diagrama_cajas, guardar_figura
from mh.instancias import instancia_taillard, leer_tsplib
from mh.rutas import INSTANCIAS, RAIZ_LIBRO

TABLAS = RAIZ_LIBRO / "tablas" / "cap05"


def cifras(archivo: str) -> dict[str, str]:
    """Lee las macros \\def\\cifraX{valor} de un archivo de cifras."""
    texto = (TABLAS / archivo).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\cifra(\w+)\{(.*)\}", texto))


def leer_resultados() -> dict[tuple[str, str], list[int]]:
    """Valores finales del Experimento 5.1, por instancia y variante."""
    datos: dict[tuple[str, str], list[int]] = {}
    with experimento.CSV.open(encoding="utf-8") as archivo:
        for fila in csv.DictReader(archivo):
            clave = (fila["instancia"], fila["variante"])
            datos.setdefault(clave, []).append(int(fila["valor"]))
    return datos


# ---------------------------------------------------------------------
# Rangos y prueba de Wilcoxon
# ---------------------------------------------------------------------


def test_rangos_promedio():
    assert rangos_promedio([10, 20, 20, 5]) == [2, 3.5, 3.5, 1]
    assert rangos_promedio([7, 7, 7]) == [2, 2, 2]
    assert rangos_promedio([]) == []


def p_por_enumeracion(a, b) -> float:
    """Valor p bilateral contando las 2^n asignaciones de signos."""
    d = [x - y for x, y in zip(a, b) if x != y]
    rangos = rangos_promedio([abs(x) for x in d])
    t = min(sum(r for r, x in zip(rangos, d) if x > 0),
            sum(r for r, x in zip(rangos, d) if x < 0))
    casos = sum(
        sum(r for r, s in zip(rangos, signos) if s) <= t + 1e-9
        for signos in product([False, True], repeat=len(d))
    )
    return min(1.0, 2 * casos / 2 ** len(d))


@pytest.mark.parametrize("semilla", range(30))
def test_wilcoxon_igual_a_la_enumeracion(semilla):
    rng = random.Random(semilla)
    r = rng.randint(1, 11)
    a = [rng.randint(0, 6) for _ in range(r)]  # con empates y ceros
    b = [rng.randint(0, 6) for _ in range(r)]
    prueba = wilcoxon_pareado(a, b)
    assert prueba.valor_p == pytest.approx(p_por_enumeracion(a, b))
    n = prueba.num_pares
    assert prueba.w_mas + prueba.w_menos == pytest.approx(n * (n + 1) / 2)


def test_wilcoxon_valor_critico_de_tablas():
    """Con n = 10 y alfa = 0.05 bilateral, el valor crítico es T = 8."""
    def con_t(t: int) -> float:
        # diferencias 1, ..., 10 con signo negativo en rangos que suman t
        negativos = {8: {8}, 9: {9}}[t]
        d = [-k if k in negativos else k for k in range(1, 11)]
        return wilcoxon_pareado(d, [0] * 10).valor_p
    assert con_t(8) <= 0.05 < con_t(9)


def test_wilcoxon_simetrico_y_sin_diferencias():
    a, b = [5, 9, 3, 8], [4, 9, 6, 1]
    p1, p2 = wilcoxon_pareado(a, b), wilcoxon_pareado(b, a)
    assert (p1.w_mas, p1.w_menos) == (p2.w_menos, p2.w_mas)
    assert p1.valor_p == p2.valor_p
    nula = wilcoxon_pareado([3, 3], [3, 3])
    assert (nula.num_pares, nula.valor_p) == (0, 1.0)


def test_wilcoxon_todas_a_favor_con_cuatro_pares():
    """Con cuatro pares, el valor p más pequeño posible es 0.125."""
    assert wilcoxon_pareado([5, 6, 7, 8], [1, 1, 1, 1]).valor_p == 0.125


def test_replicas_pareadas_comparten_el_generador():
    algoritmos = {"a": lambda rng: rng.random(),
                  "b": lambda rng: rng.random()}
    res = replicas_pareadas(algoritmos, [1, 2, 3])
    assert res["a"] == res["b"]
    assert res["a"] == [random.Random(s).random() for s in (1, 2, 3)]


def test_diagrama_cajas(tmp_path):
    figura, ejes = crear_figura()
    diagrama_cajas(ejes, [[1, 2, 3], [2, 3, 9]], ["x", "y"], "Gap")
    assert [t.get_text() for t in ejes.get_xticklabels()] == ["x", "y"]
    assert guardar_figura(figura, tmp_path / "c.pdf").exists()


# ---------------------------------------------------------------------
# Gaps y cotas (sección 5.3)
# ---------------------------------------------------------------------


@pytest.mark.parametrize("semilla", range(20))
def test_gap_respecto_de_las_cotas_encierra_la_verdadera(semilla):
    rng = random.Random(semilla)
    inferior = rng.randint(100, 1000)
    optimo = inferior + rng.randint(0, 100)
    superior = optimo + rng.randint(0, 100)
    valor = superior + rng.randint(0, 300)
    assert (gap(valor, superior) <= gap(valor, optimo)
            <= gap(valor, inferior))


def test_cifras_de_ta001():
    c = cifras("taillard_cifras.tex")
    inst = instancia_taillard("ta001", taillard.CARPETA
                              / "taillard1993.txt")
    valor = makespan(list(range(20)), inst.tiempos)
    assert int(c["TaIdentidad"]) == valor >= int(c["TaSuperior"])
    assert int(c["TaInferior"]) == 1232
    assert float(c["TaGapInf"]) == pytest.approx(
        gap(valor, 1232), abs=0.005)


# ---------------------------------------------------------------------
# CVRPLIB (sección 5.2)
# ---------------------------------------------------------------------


def test_verificar_solucion_publicada():
    ruta = INSTANCIAS / "cvrplib" / "A" / "A-n32-k5.vrp"
    factible, declarado, calculado = cvrplib.verificar_solucion(
        ruta, ruta.with_suffix(".sol"))
    assert factible and declarado == calculado == 784


def test_verificar_detecta_una_solucion_mala(tmp_path):
    ruta = INSTANCIAS / "cvrplib" / "A" / "A-n32-k5.vrp"
    texto = ruta.with_suffix(".sol").read_text(encoding="utf-8")
    malo = tmp_path / "malo.sol"
    # El cliente 12 aparece también en la ruta 3: queda visitado dos
    # veces, aunque el costo declarado no cambie
    malo.write_text(texto.replace("27 24", "27 24 12"),
                    encoding="utf-8")
    factible, _, _ = cvrplib.verificar_solucion(ruta, malo)
    assert not factible


def test_cifras_de_cvrplib():
    c = cifras("cvrplib_cifras.tex")
    assert int(c["SolucionesVerificadas"]) == 46
    assert (c["CostoA"], c["RutasA"]) == ("784", "5")
    assert float(c["CostoRealA"]) > 784  # sin redondear, otro costo


# ---------------------------------------------------------------------
# Experimento 5.1 (sección 5.5) y ajuste (sección 5.6)
# ---------------------------------------------------------------------


def test_csv_del_experimento_se_reproduce():
    """Dos corridas de eil51 se repiten y dan los valores del CSV."""
    datos = leer_resultados()
    d = leer_tsplib(INSTANCIAS / "tsplib" / "eil51.tsp")
    distancias = d.distancias.tolist()
    vecinos = 51 * 48 // 2
    algoritmos = {
        "inf": experimento.variante(distancias, None),
        "dos": experimento.variante(distancias, 2 * vecinos),
    }
    res = replicas_pareadas(algoritmos, [1, 2])
    for v in ("inf", "dos"):
        assert res[v] == datos[("eil51", v)][:2]


def test_tabla_del_experimento_coincide_con_los_datos():
    datos = leer_resultados()
    c = cifras("experimento_cifras.tex")
    optimos = leer_mejores_conocidos()
    for nombre in experimento.INSTANCIAS_TSP:
        a, b = datos[(nombre, "inf")], datos[(nombre, "dos")]
        assert len(a) == len(b) == 30
        clave = experimento.CLAVE[nombre]
        p = wilcoxon_pareado(a, b).valor_p
        assert c[f"P{clave}"] == experimento.texto_p(p)
        media = sum(gap(f, optimos[nombre]) for f in b) / len(b)
        assert float(c[f"Gap{clave}Dos"]) == pytest.approx(
            media, abs=0.005)
    # El texto dice que los reinicios ganan en las cuatro instancias
    assert c["EntreN"] == "4" and c["EntreP"] == "0.125"


def test_valor_p_con_pocas_semillas():
    """Las cifras de la sección 5.5 con las primeras semillas de eil76:
    los reinicios ganan casi siempre y aun así p > 0.05."""
    datos = leer_resultados()
    nombre, k = experimento.POCAS
    a, b = datos[(nombre, "inf")][:k], datos[(nombre, "dos")][:k]
    prueba = wilcoxon_pareado(a, b)
    c = cifras("experimento_cifras.tex")
    assert int(c["PocasSemillas"]) == k
    assert int(c["PocasN"]) == prueba.num_pares
    assert int(c["PocasGana"]) == sum(x > y for x, y in zip(a, b))
    assert float(c["PocasP"]) == pytest.approx(prueba.valor_p, abs=5e-4)
    assert p_por_enumeracion(a, b) == pytest.approx(prueba.valor_p)
    assert prueba.valor_p > 0.05
    assert int(c["PocasGana"]) == prueba.num_pares - 1
    assert not (TABLAS / "traza_wilcoxon.tex").exists()


def test_ajuste_coincide_con_lo_que_dice_el_texto():
    assert ajuste.rotulo("inf") == r"\(\infty\)"
    assert ajuste.rotulo("0.5") == r"\(0.5\,\lvert\vecindad\rvert\)"
    datos = ajuste.leer_csv()
    assert sum(len(v) for d in datos.values() for v in d.values()) == 240
    medias, promedio = ajuste.rangos_por_instancia(datos)
    # L infinito queda último en las cuatro instancias de entrenamiento
    k = ajuste.FACTORES.index("inf")
    assert all(m[k] == max(m) for m in medias.values())
    # 2|N| y 4|N| empatan con el menor rango promedio
    menores = [c for c, r in zip(ajuste.FACTORES, promedio)
               if r == min(promedio)]
    assert menores == ["2", "4"]
    c = cifras("ajuste_cifras.tex")
    assert float(c["AjusteRango"]) == min(promedio)


def test_ajuste_con_tsplib_del_sobreajuste():
    """El ajuste con TSPLIB (sección 5.6): 120 corridas, su ganador es
    el que cita el texto, y las corridas con L = 2|N| son las mismas
    del Experimento 5.1, porque usan las mismas semillas."""
    datos = ajuste.leer_csv(ajuste.CSV_TSPLIB)
    assert list(datos) == list(experimento.INSTANCIAS_TSP)
    assert sum(len(v) for d in datos.values() for v in d.values()) == 120
    _, promedio = ajuste.rangos_por_instancia(datos,
                                              ajuste.FACTORES_TSPLIB)
    menores = [c for c, r in zip(ajuste.FACTORES_TSPLIB, promedio)
               if r == min(promedio)]
    c = cifras("ajuste_cifras.tex")
    assert c["AjusteTsplibElegido"] == ajuste.rotulo(menores[0])
    assert menores == ["4"]
    del_experimento = leer_resultados()
    for nombre in experimento.INSTANCIAS_TSP:
        assert datos[nombre]["2"] == del_experimento[(nombre, "dos")][:10]