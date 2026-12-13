"""Pruebas del capítulo 15: matheurísticas y funciones de prioridad.

``mh.matheuristica``: la partición de conjuntos con HiGHS frente a la
enumeración, el registro de rutas y el ALNS con partición, que no
cambia la corrida del ALNS. ``mh.contenedores``: el empaquetamiento en
línea con las prioridades del primer y del mejor ajuste frente a sus
definiciones, y las candidatas de la sección 15.5.

Al final, lo que el texto dice del ejemplo a mano, de la sesión de
funciones candidatas y una corrida del experimento, que coincide con
su archivo.
"""

import itertools
import random

import pytest

from cap09.ejemplo_lns import instancia as instancia_libro
from cap09.ejemplo_lns import optimo_local_vnd
from cap09.experimento import leer
from cap15 import ejemplo_particion as ej
from cap15 import empaquetamiento as em
from cap15 import experimento, figura_particion
from mh import contenedores as co
from mh.matheuristica import (
    alns_particion,
    guardar_rutas,
    particion_conjuntos,
)
from mh.trayectorias import aceptar_mejor, alns, por_iteraciones
from mh.vrp import (
    costo_ruta,
    costo_solucion,
    cvrp_exacto,
    es_factible,
    insercion_arrepentimiento,
    insercion_voraz,
    quitar_al_azar,
)


# --- mh.matheuristica -------------------------------------------------

def conjunto_al_azar(n: int, num_rutas: int, semilla: int) -> dict:
    """Rutas al azar de hasta 4 clientes, con costos al azar, y una
    ruta de un solo cliente para cada uno (así hay partición)."""
    rng = random.Random(semilla)
    conjunto = {frozenset([i]): (rng.uniform(5, 20), [i])
                for i in range(1, n + 1)}
    for _ in range(num_rutas):
        clientes = rng.sample(range(1, n + 1), rng.randint(2, 4))
        conjunto[frozenset(clientes)] = (rng.uniform(5, 40), clientes)
    return conjunto


@pytest.mark.parametrize("semilla", range(1, 7))
def test_la_particion_es_la_de_la_enumeracion(semilla):
    n = 8
    conjunto = conjunto_al_azar(n, 14, semilla)
    elegidas, valor = particion_conjuntos(conjunto, n)
    assert sorted(i for r in elegidas for i in r) == list(range(1, n + 1))
    assert valor == pytest.approx(
        sum(conjunto[frozenset(r)][0] for r in elegidas))
    assert valor == pytest.approx(ej.particiones(conjunto, n)[0][0])


@pytest.mark.parametrize("semilla", range(1, 5))
def test_la_particion_respeta_el_maximo_de_rutas(semilla):
    n, k = 8, 3
    conjunto = conjunto_al_azar(n, 30, semilla)
    con_k = [v for v, rutas in ej.particiones(conjunto, n)
             if len(rutas) <= k]
    if not con_k:
        with pytest.raises(ValueError):
            particion_conjuntos(conjunto, n, max_rutas=k)
        return
    elegidas, valor = particion_conjuntos(conjunto, n, max_rutas=k)
    assert len(elegidas) <= k
    assert valor == pytest.approx(min(con_k))


def test_sin_particion_posible_lanza_un_error():
    conjunto = {frozenset([1, 2]): (3.0, [1, 2]),
                frozenset([2, 3]): (3.0, [2, 3])}
    with pytest.raises(ValueError):
        particion_conjuntos(conjunto, 3)


def test_guardar_rutas_se_queda_con_la_mas_barata():
    inst = instancia_libro()
    d = inst.distancias.tolist()
    ordenes = sorted(itertools.permutations([1, 2, 3]),
                     key=lambda r: costo_ruta(list(r), d))
    barata, cara = list(ordenes[0]), list(ordenes[-1])
    assert costo_ruta(barata, d) < costo_ruta(cara, d)
    conjunto = {}
    assert guardar_rutas(conjunto, [cara, [4]], d) == 2
    assert guardar_rutas(conjunto, [barata, []], d) == 1
    assert guardar_rutas(conjunto, [cara], d) == 0
    costo, ruta = conjunto[frozenset([1, 2, 3])]
    assert ruta == barata
    assert costo == pytest.approx(costo_ruta(barata, d))
    assert len(conjunto) == 2


def operadores(inst):
    """Una destrucción y dos reparaciones, como en el capítulo 9."""
    destruir = [lambda x, rng: quitar_al_azar(x, 3, rng)]
    reparar = [lambda p, rng: insercion_voraz(*p, inst),
               lambda p, rng: insercion_arrepentimiento(*p, inst)]
    return destruir, reparar


@pytest.mark.parametrize("semilla", [1, 2, 3])
def test_el_alns_no_se_entera_de_la_particion(semilla):
    """La misma semilla da la misma corrida del ALNS, con y sin el
    registro de rutas; la partición nunca empeora."""
    inst = instancia_libro()
    d = inst.distancias.tolist()
    x = optimo_local_vnd(inst)
    destruir, reparar = operadores(inst)
    solo, valor_solo, _ = alns(
        x, lambda r: costo_solucion(r, d), destruir, reparar,
        aceptar_mejor, por_iteraciones(60), random.Random(semilla),
        segmento=20)
    r = alns_particion(inst, x, destruir, reparar, aceptar_mejor,
                       por_iteraciones(60), random.Random(semilla),
                       segmento=20)
    assert r.alns == solo and r.valor_alns == pytest.approx(valor_solo)
    assert es_factible(r.mejor, inst)
    assert r.valor <= r.valor_alns + 1e-9
    assert r.valor == pytest.approx(costo_solucion(r.mejor, d))
    _, optimo, _ = cvrp_exacto(inst)
    assert r.valor >= optimo - 1e-9


def test_con_umbral_cero_se_guardan_menos_rutas():
    inst = instancia_libro()
    x = optimo_local_vnd(inst)
    destruir, reparar = operadores(inst)
    guardadas = []
    for umbral in (0.0, 0.05, float("inf")):
        r = alns_particion(inst, x, destruir, reparar, aceptar_mejor,
                           por_iteraciones(80), random.Random(4),
                           umbral=umbral, segmento=20)
        guardadas.append(r.rutas_guardadas)
    assert guardadas == sorted(guardadas)
    assert guardadas[0] < guardadas[-1]


# --- mh.contenedores: empaquetamiento en línea ------------------------

def mejor_ajuste_directo(pesos, capacidad):
    """El mejor ajuste escrito sin prioridades."""
    carga, asignacion = [], []
    for w in pesos:
        caben = [k for k, c in enumerate(carga) if c + w <= capacidad]
        if caben:
            k = min(caben, key=lambda k: (capacidad - carga[k] - w, k))
        else:
            carga.append(0)
            k = len(carga) - 1
        carga[k] += w
        asignacion.append(k)
    return asignacion


@pytest.mark.parametrize("semilla", range(1, 6))
def test_en_linea_con_primer_y_mejor_ajuste(semilla):
    rng = random.Random(semilla)
    pesos = co.pesos_weibull(300, rng)
    assert co.empacar_en_linea(pesos, 100, co.prioridad_primer_ajuste) \
        == co.primer_ajuste(pesos, 100)
    assert co.empacar_en_linea(pesos, 100, co.prioridad_mejor_ajuste) \
        == mejor_ajuste_directo(pesos, 100)


def test_el_contenedor_nuevo_solo_gana_si_es_estrictamente_mejor():
    # todas las prioridades iguales: siempre el primero en que cabe
    asignacion = co.empacar_en_linea([60, 30, 30, 50], 100,
                                     lambda w, libre, cap, k: 0.0)
    assert asignacion == [0, 0, 1, 1]
    # premiar los contenedores nuevos abre uno por objeto
    asignacion = co.empacar_en_linea(
        [10, 10, 10], 100, lambda w, libre, cap, k: float(libre == cap))
    assert asignacion == [0, 1, 2]


def test_exceso_y_generadores_de_pesos():
    assert co.exceso_l1([0, 0, 1, 2], [50, 50, 60, 60], 100) == \
        pytest.approx(100 * (3 - 3) / 3)
    assert co.exceso_l1([0, 1, 2, 3], [50, 50, 60, 60], 100) == \
        pytest.approx(100 / 3)
    pesos = co.pesos_weibull(2000, random.Random(1))
    assert min(pesos) >= 1 and max(pesos) <= 100
    assert 35 < sum(pesos) / len(pesos) < 45  # media 45 Gamma(4/3)
    uniformes = co.pesos_uniformes(500, random.Random(1))
    assert min(uniformes) >= 20 and max(uniformes) <= 100


def test_las_candidatas_son_factibles_y_deterministas():
    funciones = em.candidatas()
    assert len(funciones) == 2 + 12
    pesos = co.pesos_uniformes(400, random.Random(7), 1, 120)
    for f in funciones.values():
        a = co.empacar_en_linea(pesos, 150, f)
        assert co.es_factible(a, pesos, 150)
        assert a == co.empacar_en_linea(pesos, 150, f)


def test_cada_candidata_dice_su_procedencia():
    import sys
    for nombre, f in em.candidatas().items():
        if not nombre.startswith("c"):
            continue
        texto = sys.modules[f.__module__].__doc__
        assert "Claude, de Anthropic" in texto
        assert "generación" in texto and "sesion.md" in texto
        generacion, idea = em.descripcion(f)
        assert generacion in "123" and idea.startswith(nombre[:3])


def test_lo_que_dice_el_texto_de_las_candidatas():
    """Las frases de la sección 15.5 que no son cifras."""
    funciones = em.candidatas()
    entrenamiento = {n: em.exceso(f, "entrenamiento")
                     for n, f in funciones.items()}
    mejor = min(entrenamiento.values())
    empatadas = [n for n, v in entrenamiento.items()
                 if v == pytest.approx(mejor)]
    assert empatadas == ["c06_casi_exacto", "c10_relativa_a_capacidad",
                         "c11_el_mas_reciente"]
    # con W = 100, c10 es la misma función que c06
    c06 = funciones["c06_casi_exacto"]
    c10 = funciones["c10_relativa_a_capacidad"]
    for semilla in em.GRUPOS["prueba"][0]:
        pesos, w = em.instancia("prueba", semilla)
        assert co.empacar_en_linea(pesos, w, c06) == \
            co.empacar_en_linea(pesos, w, c10)
    # c01 y c04 son peores que el mejor ajuste; c02 empata
    base = entrenamiento["mejor_ajuste"]
    assert entrenamiento["c01_evita_huecos"] > base
    assert entrenamiento["c04_hueco_mas_probable"] > base
    assert entrenamiento["c02_desperdicio_esperado"] == \
        pytest.approx(base)
    cifras = (em.carpeta_tablas(15)
              / "empaquetamiento_cifras.tex").read_text("utf-8")
    assert (rf"\def\cifraLineaCSeisEntrenamiento"
            rf"{{{entrenamiento['c06_casi_exacto']:.2f}}}") in cifras


def test_lo_que_dice_el_texto_de_c06_y_c10():
    """Cómo describe la sección 15.5 a c06 y a c10."""
    funciones = em.candidatas()
    c06 = funciones["c06_casi_exacto"]
    c10 = funciones["c10_relativa_a_capacidad"]
    for w in range(1, 101):
        for libre in range(w, 101):
            hueco = libre - w
            p = c06(w, libre, 100, 0)
            # con W = 100, la misma prioridad que c10
            assert p == c10(w, libre, 100, 0)
            if hueco <= 3:  # gana; entre ellos, el menor hueco
                assert p == 100 - hueco and p > 0
            elif w < 30:  # hueco cercano a 40
                assert p == -abs(hueco - 40)
            else:  # mejor ajuste
                assert p == -hueco
    # el 40 de c06 y el 0.4 W de c10, frente a los pesos medios
    media_weibull, media_uniforme = em.pesos_medios()
    assert abs(media_weibull - 40) < 0.5
    assert 0.4 * em.GRUPOS["uniformes"][1] == media_uniforme
    # en las uniformes, c06 conserva poco y c10 conserva su ventaja
    uniformes = {n: em.exceso(funciones[n], "uniformes")
                 for n in ("mejor_ajuste", "c06_casi_exacto",
                           "c10_relativa_a_capacidad")}
    assert (uniformes["c10_relativa_a_capacidad"] + 0.5
            < uniformes["c06_casi_exacto"] < uniformes["mejor_ajuste"])


# --- ejemplo a mano y experimento -------------------------------------

def test_el_ejemplo_a_mano():
    inst = instancia_libro()
    d = inst.distancias.tolist()
    rutas_optimas, optimo, _ = cvrp_exacto(inst)
    soluciones = ej.tres_soluciones(inst, optimo)
    costos = {k: costo_solucion(x, d) for k, x in soluciones.items()}
    assert [round(costos[k], 2) for k in "ABC"] == [218.09, 241.06,
                                                    236.33]
    conjunto = {}
    for x in soluciones.values():
        guardar_rutas(conjunto, x, d)
    assert len(conjunto) == 8
    todas = ej.particiones(conjunto, inst.num_clientes)
    assert len(todas) == 4
    # tres de las cuatro particiones son A, B y C; la cuarta es nueva
    assert sorted(round(v, 2) for v, _ in todas) == sorted(
        [round(c, 2) for c in costos.values()] + [216.43])
    elegidas, valor = particion_conjuntos(conjunto, inst.num_clientes)
    assert valor == pytest.approx(todas[0][0])
    assert valor < min(costos.values()) and valor > optimo
    # ninguna ruta óptima aparece en A, B o C
    optimas = {frozenset(r) for r in rutas_optimas}
    assert not optimas & set(conjunto)
    # es el óptimo local del VND del Ejemplo 7.4
    local = optimo_local_vnd(inst)
    assert {frozenset(r) for r in elegidas} == {
        frozenset(r) for r in local}
    tabla = (ej.carpeta_tablas(15) / "ejemplo_rutas.tex").read_text(
        "utf-8")
    assert "0-8-4-0 & 67.8 & B y C &  \\\\" in tabla
    assert tabla.count("& sí") == 3
    # la enumeración del texto: R_1, ..., R_8 en el orden de la tabla
    columnas = list(conjunto)
    con = {i: {j for j, c in enumerate(columnas, 1) if i in c}
           for i in (1, 3)}
    assert con == {1: {1, 4, 8}, 3: {1, 6, 7}}
    indices = sorted(sorted(columnas.index(frozenset(r)) + 1
                            for r in rutas) for _, rutas in todas)
    assert indices == [[1, 2, 3], [2, 4, 7], [4, 5, 6], [5, 7, 8]]
    assert sorted(columnas.index(frozenset(r)) + 1
                  for r in elegidas) == [2, 4, 7]


@pytest.mark.parametrize("tarea", [("A-n39-k6", 3, 1000),
                                   ("A-n46-k7", 7, 1000)])
def test_una_corrida_del_experimento_coincide_con_el_csv(tarea):
    """Una corrida da la fila guardada en cap15/resultados (salvo los
    tiempos, que dependen del equipo)."""
    nombre, semilla, iteraciones = tarea
    fila = experimento.correr(tarea)
    guardada = next(f for f in leer(experimento.CSV_CORRIDAS)
                    if (f["instancia"], f["semilla"], f["iteraciones"])
                    == (nombre, str(semilla), str(iteraciones)))
    assert [str(v) for v in fila[:8]] == list(guardada.values())[:8]


def test_las_cifras_del_experimento_salen_del_csv():
    filas = leer(experimento.CSV_CORRIDAS)
    assert len(filas) == 2 * 100
    assert experimento.NOMBRES[0] == "A-n39-k6"
    assert experimento.NOMBRES[-1] == "A-n65-k9"
    for it in experimento.PRESUPUESTOS:
        sin = experimento.gaps(it, "alns")
        con = experimento.gaps(it, "particion")
        assert all(0 <= b <= a + 1e-9 for a, b in zip(sin, con))
    cifras = (experimento.carpeta_tablas(15)
              / "experimento_cifras.tex").read_text("utf-8")
    corto, largo = experimento.PRESUPUESTOS
    media = sum(experimento.gaps(largo, "particion")) / 100
    assert rf"\def\cifraMatExpLargoGapPart{{{media:.3f}}}" in cifras


def test_lo_que_dice_el_texto_del_experimento():
    """Las frases de la sección 15.2 que no son cifras."""
    corto, largo = experimento.PRESUPUESTOS
    filas = {(it, c): experimento.fila(c, experimento.gaps(it, c))
             for it in (corto, largo) for c in ("alns", "particion")}
    # con 5000 iteraciones, la partición lleva corridas al óptimo
    assert filas[(largo, "particion")][5] > filas[(largo, "alns")][5]
    # el ALNS largo solo es mejor que el corto con la partición
    assert filas[(largo, "alns")][2] < filas[(corto, "particion")][2]
    cifras = (experimento.carpeta_tablas(15)
              / "experimento_cifras.tex").read_text("utf-8")
    assert cifras.count(r"\(p < 0.001\)") == 3
    # menos de 65 clientes en todas las instancias
    assert max(experimento.tamano(n)[0] for n in experimento.NOMBRES) \
        <= 65


def test_rutas_de_la_figura_de_la_particion():
    """Figura 15.1: la partición toma una ruta de cada solución, con
    el trazo de la suya, y mejora a las tres sin llegar al óptimo."""
    fp = figura_particion
    inst = instancia_libro()
    d = inst.distancias.tolist()
    _, optimo, _ = cvrp_exacto(inst)
    soluciones = ej.tres_soluciones(inst, optimo)
    elegidas, origen = fp.rutas_elegidas(inst, soluciones)
    assert sorted(origen.values()) == sorted(soluciones) == list("ABC")
    assert set(fp.TRAZOS) == set(soluciones)
    assert len(set(fp.TRAZOS.values())) == len(fp.TRAZOS)
    assert es_factible(elegidas, inst)
    costo = costo_solucion(elegidas, d)
    assert optimo < costo < min(costo_solucion(x, d)
                                for x in soluciones.values())
