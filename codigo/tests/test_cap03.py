"""Pruebas del capítulo 3: complejidad computacional.

Se prueban los algoritmos nuevos de mh (mochila, Held-Karp, lectura y
generación de mochilas) contra la fuerza bruta, los scripts del
capítulo y que las tablas y cifras del libro coincidan con el código.
"""

import math
import re
from itertools import combinations, permutations, product

import pytest

from cap03 import (
    crecimiento,
    decision,
    ejemplo_gasolineras,
    ejemplo_mochila,
    figura_clases,
)
from conftest import CODIGO
from mh.aleatorio import crear_generador, crear_generador_np
from mh.distancias import matriz_distancias
from mh.grafos import red_aleatoria
from mh.instancias import (
    CLASES_MOCHILA,
    generar_mochila,
    generar_puntos,
    leer_distancias_csv,
    leer_lugares_csv,
    leer_mochila,
)
from mh.mochila import (
    InstanciaMochila,
    es_factible,
    mochila_dp,
    mochila_dp_valor,
    mochila_enumeracion,
    valor_total,
    voraz_modificado,
    voraz_razon,
)
from mh.recorridos import ciclos_hamiltonianos
from mh.tsp import (
    ciclo_optimo_enumeracion,
    es_ciclo_valido,
    held_karp,
    longitud_ciclo,
)

TABLAS = CODIGO.parent / "tablas" / "cap03"
LIBRO = CODIGO / "instancias" / "libro"
FURGON = LIBRO / "mochila4_cap03.txt"


def leer_cifras(nombre: str) -> dict[str, str]:
    """Macros \\cifra... de un archivo de tablas/cap03."""
    texto = (TABLAS / nombre).read_text(encoding="utf-8")
    return dict(re.findall(r"\\def\\cifra(\w+)\{(.*)\}", texto))


def mochilas_pequenas():
    """Mochilas aleatorias de las tres clases con n = 1, ..., 9."""
    for clase in CLASES_MOCHILA:
        for n in range(1, 10):
            for semilla in range(3):
                yield generar_mochila(n, 30, clase, 100 * n + semilla)


# ------------------------------------------------------- mochila (mh)


def test_leer_el_furgon_del_ejemplo():
    inst = leer_mochila(FURGON)
    assert inst.valores == [10, 8, 12, 9]
    assert inst.pesos == [4, 2, 5, 2]
    assert inst.capacidad == 7


def test_leer_mochila_sin_capacidad(tmp_path):
    ruta = tmp_path / "mala.txt"
    ruta.write_text("OBJETOS: 1\n1 5 3\nFIN\n", encoding="utf-8")
    with pytest.raises(ValueError):
        leer_mochila(ruta)


def test_generar_mochila_clases_y_reproducibilidad():
    for clase in CLASES_MOCHILA:
        a = generar_mochila(40, 1000, clase, 7)
        assert a == generar_mochila(40, 1000, clase, 7)
        assert all(1 <= w <= 1000 for w in a.pesos)
        assert a.capacidad == sum(a.pesos) // 2
    fuerte = generar_mochila(40, 1000, "fuerte", 7)
    assert all(v == w + 100 for v, w in zip(fuerte.valores, fuerte.pesos))
    debil = generar_mochila(40, 1000, "debil", 7)
    assert all(v >= 1 and abs(v - w) <= 100
               for v, w in zip(debil.valores, debil.pesos))
    with pytest.raises(ValueError):
        generar_mochila(5, 10, "otra", 1)


def test_enumeracion_contra_todos_los_vectores():
    for inst in mochilas_pequenas():
        x, valor = mochila_enumeracion(inst)
        mejor = max(valor_total(y, inst)
                    for y in product((0, 1), repeat=inst.n)
                    if es_factible(y, inst))
        assert es_factible(x, inst) and valor == mejor
        assert valor_total(x, inst) == valor


def test_programacion_dinamica_contra_enumeracion():
    for inst in mochilas_pequenas():
        x, valor, F = mochila_dp(inst)
        assert valor == mochila_enumeracion(inst)[1]
        assert es_factible(x, inst) and valor_total(x, inst) == valor
        assert len(F) == inst.n + 1 and len(F[0]) == inst.capacidad + 1
        # F crece con la capacidad y con los objetos disponibles.
        assert all(F[j][c] <= F[j][c + 1] for j in range(inst.n + 1)
                   for c in range(inst.capacidad))
        assert all(F[j][c] <= F[j + 1][c] for j in range(inst.n)
                   for c in range(inst.capacidad + 1))


def test_programacion_dinamica_con_numpy():
    for inst in mochilas_pequenas():
        assert mochila_dp_valor(inst) == mochila_dp(inst)[1]
    reales = InstanciaMochila([2.5, 1.25, 3.0], [2, 1, 3], 3)
    assert mochila_dp_valor(reales) == mochila_dp(reales)[1] == 3.75


def test_programacion_dinamica_exige_enteros():
    with pytest.raises(ValueError):
        mochila_dp(InstanciaMochila([1, 2], [1.5, 2], 3))
    with pytest.raises(ValueError):
        mochila_dp_valor(InstanciaMochila([1, 2], [1, 2], -1))


def test_voraz_sin_garantia_y_voraz_modificado():
    # El voraz toma el objeto de razón 2 y el de valor 100 ya no cabe.
    inst = InstanciaMochila([2, 100], [1, 100], 100)
    assert valor_total(voraz_razon(inst), inst) == 2
    assert valor_total(voraz_modificado(inst), inst) == 100


def test_voraz_modificado_garantiza_la_mitad():
    for inst in mochilas_pequenas():
        optimo = mochila_enumeracion(inst)[1]
        for x in (voraz_razon(inst), voraz_modificado(inst)):
            assert es_factible(x, inst)
        assert 2 * valor_total(voraz_modificado(inst), inst) >= optimo


# -------------------------------------------------- Held-Karp (mh.tsp)


def test_held_karp_contra_enumeracion():
    for n in range(3, 9):
        for semilla in range(4):
            d = matriz_distancias(generar_puntos(n, semilla)).tolist()
            ciclo, valor = held_karp(d)
            assert es_ciclo_valido(ciclo, n) and ciclo[0] == 0
            assert longitud_ciclo(ciclo, d) == valor
            assert valor == ciclo_optimo_enumeracion(d)[1]


def test_held_karp_asimetrico():
    rng = crear_generador(5)
    for n in range(3, 7):
        d = [[0 if i == j else rng.randint(1, 50) for j in range(n)]
             for i in range(n)]
        _, valor = held_karp(d)
        fuerza_bruta = min(longitud_ciclo([0, *resto], d)
                           for resto in permutations(range(1, n)))
        assert valor == fuerza_bruta


def test_tabla_de_held_karp_del_tsp5():
    """El ejemplo de la sección 3.6: estados, recurrencia y cierre."""
    d = decision.datos_tsp5()["distancias"]
    tablas = {}
    ciclo, valor = held_karp(d, tablas)
    H, pred = tablas["H"], tablas["pred"]
    assert len(H) == 4 + 6 * 2 + 4 * 3 + 4 == 32
    assert all(H[(1 << j, j)] == d[0][j] for j in range(1, 5))
    # Recurrencia en un estado: S = {B, D}, j = D, desde B: 24 + 5.
    assert H[((1 << 1) | (1 << 3), 3)] == 29
    assert pred[((1 << 1) | (1 << 3), 3)] == 1
    assert H[(1 << 1, 1)] == 24 and d[1][3] == 5
    # Cierres de la última fila y empate entre C y D (se toma C).
    todas = (1 << 5) - 2
    cierres = [H[(todas, j)] + d[j][0] for j in range(1, 5)]
    assert cierres == [82, 77, 77, 82]
    # Cadena de predecesores del texto: C <- E <- B <- D <- A.
    assert pred[(todas, 2)] == 4
    assert pred[(todas & ~(1 << 2), 4)] == 1
    assert pred[((1 << 1) | (1 << 3), 1)] == 3
    assert pred[(1 << 3, 3)] == 0
    assert valor == 77 and decision.letras(ciclo) == "A-D-B-E-C-A"
    datos = decision.tabla_held_karp(d)
    assert datos["estados"] == 32 and datos["valor"] == 77
    assert datos["ultima"] == "C"


def test_held_karp_exige_tres_ciudades():
    with pytest.raises(ValueError):
        held_karp([[0, 1], [1, 0]])


# ----------------------------------------------- decisión y reducción


def test_optimo_del_tsp_de_cinco_ciudades():
    datos = decision.datos_tsp5()
    d = datos["distancias"]
    assert datos["optimo"] == ciclo_optimo_enumeracion(d)[1]
    assert decision.letras(datos["ciclo"]) == "A-C-E-B-D-A"
    cifras = leer_cifras("decision_cifras.tex")
    assert int(cifras["BinOptimo"]) == datos["optimo"]
    # Pares (S, j) con 30 ciudades: 29 * 2^28 = 7.78 x 10^9.
    assert decision.estados_held_karp(5) == 32
    assert decision.estados_held_karp(30) == 29 * 2**28
    assert cifras["HkEstadosTreinta"] == r"\(7.78\times 10^{9}\)"


def test_verificador_del_tsp():
    d = [[0, 1, 2, 1], [1, 0, 1, 2], [2, 1, 0, 1], [1, 2, 1, 0]]
    assert decision.verificar_tsp(d, 4, [0, 1, 2, 3])
    assert not decision.verificar_tsp(d, 3, [0, 1, 2, 3])  # muy largo
    assert decision.verificar_tsp(d, 6, [0, 2, 1, 3])  # longitud 6
    assert not decision.verificar_tsp(d, 9, [0, 1, 2])  # le falta uno
    assert not decision.verificar_tsp(d, 9, [0, 1, 1, 3])  # repite
    assert not decision.verificar_tsp(d, 9, [0, 1, 2, 4])  # no existe


def test_reduccion_en_grafos_aleatorios():
    rng = crear_generador_np(3)
    for n in range(3, 9):
        for p in (0.3, 0.5, 0.7):
            red = red_aleatoria(n, p, rng)
            c, umbral = decision.reducir_hamilton_a_tsp(red)
            hay_ciclo = next(ciclos_hamiltonianos(red), None) is not None
            assert umbral == n
            assert (held_karp(c)[1] <= umbral) == hay_ciclo


# ------------------------------------------- ejemplo del furgón (a mano)


def test_traza_del_furgon():
    """Las cifras del ejemplo a mano de las secciones 3.1, 3.4 y 3.5."""
    inst = leer_mochila(FURGON)
    x, valor, F = mochila_dp(inst)
    assert (x, valor) == ([0, 0, 1, 1], 21)
    assert F[4] == [0, 0, 9, 9, 17, 17, 19, 21]
    # Celdas que cita el Ejemplo de la sección 3.4.
    assert F[1] == [0, 0, 0, 0, 10, 10, 10, 10]
    assert (F[3][7], F[2][7], F[2][2]) == (20, 18, 8)
    assert (F[3][5], F[2][5]) == (12, 10)
    assert ejemplo_mochila.celdas_reconstruccion(inst, F) == {
        (4, 7), (3, 5), (2, 0), (1, 0), (0, 0)}
    assert voraz_razon(inst) == [0, 1, 0, 1]  # objetos 2 y 4, valor 17
    assert valor_total(voraz_modificado(inst), inst) == 17
    filas = ejemplo_mochila.traza_enumeracion(inst)
    assert len(filas) == 16 and filas[-1][-1] == 21
    assert sum(f[3] for f in filas) == 10
    # La mejor solución cambia en 0001, 0010 y 0011, y ya no más.
    cambios = [f[0] for k, f in enumerate(filas)
               if f[-1] > (filas[k - 1][-1] if k else 0)]
    assert cambios == ["0001", "0010", "0011"]


def test_cifras_del_furgon():
    inst = leer_mochila(FURGON)
    cifras = leer_cifras("mochila_cifras.tex")
    assert int(cifras["MochOptimo"]) == mochila_dp(inst)[1]
    assert int(cifras["MochOptimoPeso"]) == 7
    assert int(cifras["MochVoraz"]) == 17
    assert int(cifras["MochCambios"]) == 3
    assert int(cifras["MochFactibles"]) == 10
    assert int(cifras["MochCeldas"]) == 5 * 8
    assert int(cifras["MochModificado"]) == 17
    assert int(cifras["MochMasValioso"]) == 12


# ------------------------------------------------------ crecimiento


def test_tiempo_fino():
    assert crecimiento.tiempo_fino(3.3e-9) == "3.3 ns"
    assert crecimiento.tiempo_fino(1e-6) == r"1.0 \(\mu\)s"
    assert crecimiento.tiempo_fino(0.125) == "125 ms"
    assert crecimiento.tiempo_fino(13 * 86400) == "13.0 días"


# ------------------------------------------ gasolineras de Guayaquil


def test_leer_las_gasolineras():
    terminal = leer_lugares_csv(LIBRO / "terminal_pascuales.csv")
    lugares = leer_lugares_csv(LIBRO / "gasolineras_gye.csv")
    assert [g.id for g in terminal] == [0]
    assert [g.id for g in lugares] == list(range(1, 9))
    assert all(-80.0 < g.lon < -79.8 and -2.3 < g.lat < -2.0
               for g in terminal + lugares)
    nombres, d = leer_distancias_csv(
        LIBRO / "gasolineras_gye_distancias.csv")
    assert nombres == [str(k) for k in range(9)]
    assert all(d[i][i] == 0 for i in range(9))
    assert all(d[i][j] > 0 for i, j in permutations(range(9), 2))


def test_tramos_del_mapa_coinciden_con_la_matriz():
    lugares, d, mapa = ejemplo_gasolineras.leer_datos()
    assert [g.id for g in lugares] == list(range(9))
    assert len(mapa["tramos"]) == 9 * 8
    for (i, a), (j, b) in permutations(enumerate(lugares), 2):
        tramo = mapa["tramos"][f"{a.id}-{b.id}"]
        assert tramo["metros"] == d[i][j]
        assert len(tramo["trazado"]) >= 2


def test_held_karp_en_las_gasolineras():
    _, d, _ = ejemplo_gasolineras.leer_datos()
    tablas = {}
    ciclo, valor = held_karp(d, tablas)
    fuerza_bruta = min(longitud_ciclo([0, *resto], d)
                       for resto in permutations(range(1, 9)))
    assert valor == fuerza_bruta == ejemplo_gasolineras.enumerar(d)[0][0]
    assert ciclo[0] == 0  # sale de la terminal
    assert ejemplo_gasolineras.texto_ciclo(ciclo) == "0-8-7-3-2-4-1-5-6-0"
    inverso = [0, *reversed(ciclo[1:])]
    cifras = leer_cifras("gasolineras_cifras.tex")
    assert cifras["GasRecorrido"] == "0-8-7-3-2-4-1-5-6-0"
    assert cifras["GasKm"] == f"{valor / 1000:.0f}" == "52"
    assert cifras["GasKmInverso"] == (
        f"{longitud_ciclo(inverso, d) / 1000:.0f}")
    # En km enteros, la longitud coincide con la suma de los tramos de
    # la Tabla 3.7, que están redondeados a 0.1 km.
    peor = ejemplo_gasolineras.enumerar(d)[-1][1]
    for c, clave in ((ciclo, "GasKm"), (inverso, "GasKmInverso"),
                     (peor, "GasKmPeor")):
        tabla = sum(float(ejemplo_gasolineras.km(d[a][b]))
                    for a, b in zip(c, [*c[1:], c[0]]))
        assert f"{tabla:.0f}" == cifras[clave]
    assert int(cifras["GasGasolineras"]) == 8
    # Las cifras de cinco dígitos llevan el espacio fino de los miles.
    ciclos = int(cifras["GasCiclos"].replace(r"\,", ""))
    assert ciclos == math.factorial(8)
    assert int(cifras["GasEstados"]) == len(tablas["H"]) == 8 * 2**7


def test_atajos_de_las_gasolineras():
    _, d, _ = ejemplo_gasolineras.leer_datos()
    ternas = ejemplo_gasolineras.atajos(d)
    todas = [(i, j, k) for i, j, k in permutations(range(9), 3)
             if d[i][j] + d[j][k] < d[i][k]]
    assert sorted(ternas) == sorted(todas)
    cifras = leer_cifras("gasolineras_cifras.tex")
    assert int(cifras["GasAtajos"]) == len(todas)
    i, j, k = ternas[0]
    assert (i, j, k) == (int(cifras["GasAtajoDesde"]),
                         int(cifras["GasAtajoPor"]),
                         int(cifras["GasAtajoHasta"]))
    asimetricos = sum(d[i][j] != d[j][i]
                      for i, j in combinations(range(9), 2))
    assert int(cifras["GasParesAsimetricos"]) == asimetricos
    assert int(cifras["GasPares"]) == 36


def test_figura_de_las_clases_cada_rotulo_en_su_region():
    """Figura 3.1: P queda dentro de NP y no toca la región NP-dura,
    que sigue fuera del dibujo; el nombre de cada clase y sus
    problemas caen en su región."""
    fc = figura_clases
    elipses = {"NP": fc.ELIPSE_NP, "P": fc.ELIPSE_P,
               "duro": fc.ELIPSE_DURO}

    def regiones(x: float, y: float) -> set[str]:
        """Elipses que contienen el punto (x, y)."""
        return {
            nombre for nombre, ((cx, cy), ancho, alto) in elipses.items()
            if ((x - cx) / (ancho / 2)) ** 2
            + ((y - cy) / (alto / 2)) ** 2 < 1
        }

    esperadas = {"P": {"NP", "P"}, "NP-completo": {"NP", "duro"},
                 "NP-duro": {"duro"}}
    for x, clase, problemas in fc.REGIONES:
        ultimo = fc.Y_PROBLEMA - fc.SEPARACION * (len(problemas) - 1)
        for y in (fc.Y_CLASE, ultimo):
            assert regiones(x, y) == esperadas[clase], (clase, y)
    assert regiones(*fc.ROTULO_NP) == {"NP"}
    (cx, cy), ancho, alto = fc.ELIPSE_P
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        x, y = cx + 0.49 * dx * ancho, cy + 0.49 * dy * alto
        assert regiones(x, y) == {"NP", "P"}
    (cx, _), ancho, _ = fc.ELIPSE_DURO
    assert cx + ancho / 2 > fc.BORDE_DERECHO
