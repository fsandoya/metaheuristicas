"""Ejemplos a mano del capítulo 13 en la diversidad máxima de las nueve
ciudades, con m = 4 (secciones 13.2 y 13.3).

Ejemplo 13.1: una búsqueda dispersa sin método de mejora. P son los
seis conjuntos de la población del Ejemplo 12.1. El conjunto de
referencia tiene los B1 mejores y los B2 más alejados, y el método de
combinación es ``mh.mdp.combinar_conjuntos``.

Ejemplo 13.2: el camino del Algoritmo 13.2 desde el óptimo local que
no es el óptimo hasta la peor solución del conjunto de referencia que
deja la primera vuelta del Ejemplo 13.1.

Genera:

- tablas/cap13/referencia.tex: P y cómo se arma el conjunto de
  referencia;
- tablas/cap13/combinaciones.tex: las combinaciones de la primera
  vuelta;
- tablas/cap13/camino.tex: los pasos del camino;
- tablas/cap13/ejemplos_cifras.tex: las cifras que cita el texto.

Uso, desde la carpeta codigo/:  python -m cap13.ejemplos
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

from cap04.datos import ciudades_ecuador
from cap12 import ejemplo_mdp as genetico
from cap12.ejemplo_mdp import enumerar
from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso, es_optimo_local
from mh.dispersa import (
    busqueda_dispersa,
    conjunto_de_referencia,
    mejor_intermedia,
    reencadenar,
)
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.mdp import (
    combinar_conjuntos,
    distancia_conjuntos,
    diversidad,
    mdp_enumeracion,
    movimientos_hacia,
    vecindad_intercambio,
)
from mh.rutas import carpeta_tablas
from mh.trayectorias import por_iteraciones, sin_mejora

M = genetico.M
B1, B2 = 2, 2
FUENTE = (f"cap13/ejemplos.py, población del Ejemplo 12.1 (semilla "
          f"{genetico.SEMILLA})")


def poblacion(n: int) -> list[list[int]]:
    """Los conjuntos de la población inicial del Ejemplo 12.1."""
    cadenas = genetico.poblacion_al_azar(
        genetico.MU, n, M, crear_generador(genetico.SEMILLA))
    return [genetico.elegidos(x) for x in cadenas]


def dispersa_a_mano(c, conjuntos: Sequence[list[int]]) -> list[tuple]:
    """Traza del Algoritmo 13.1 con P dado, sin método de mejora y sin
    reconstruir el conjunto de referencia."""
    fuente = iter(conjuntos)
    traza: list[tuple] = []
    busqueda_dispersa(
        lambda: next(fuente), lambda x: -diversidad(x, c), sin_mejora,
        lambda a, b: combinar_conjuntos(a, b, c), distancia_conjuntos,
        len(conjuntos), B1, B2, por_iteraciones(1), traza)
    return traza


def por_vueltas(traza: list[tuple]) -> list[tuple[list, list]]:
    """Separa la traza en vueltas: (combinaciones, conjunto de
    referencia al terminar la vuelta). La primera entrada no tiene
    combinaciones: es el conjunto de referencia inicial."""
    vueltas, combinaciones = [], []
    for suceso in traza:
        if suceso[0] == "combinacion":
            combinaciones.append(suceso[1:])
        else:
            vueltas.append((combinaciones, suceso[1]))
            combinaciones = []
    return vueltas


def lejanias(c, conjuntos: Sequence[list[int]]) -> list[dict[int, int]]:
    """Para cada una de las B2 elecciones por diversidad: la distancia
    mínima de cada conjunto de P que aún no está en el conjunto de
    referencia a los que ya están. Las claves son posiciones en P."""
    evaluadas = [(x, -diversidad(x, c)) for x in conjuntos]
    pasos = []
    for k in range(B2):
        dentro = [x for x, _ in conjunto_de_referencia(
            evaluadas, B1, k, distancia_conjuntos)]
        pasos.append({
            i: min(distancia_conjuntos(x, y) for y in dentro)
            for i, x in enumerate(conjuntos) if x not in dentro})
    return pasos


def optimos_locales(c) -> list[list[int]]:
    """Los conjuntos de m elementos que ningún intercambio mejora, del
    mejor al peor."""
    vecindad = vecindad_intercambio(c)
    locales = [list(s) for s in combinations(range(len(c)), M)
               if es_optimo_local(list(s), vecindad)]
    return sorted(locales, key=lambda s: -diversidad(s, c))


def camino_a_mano(c, inicial: list[int], guia: list[int],
                  ) -> tuple[list, list[dict]]:
    """El camino del Algoritmo 13.2 y, para cada paso, la diversidad
    que deja cada intercambio que acerca a la guía."""
    vecindad = vecindad_intercambio(c)
    camino = reencadenar(inicial, -diversidad(inicial, c), guia,
                         movimientos_hacia, vecindad)
    opciones = [
        {mov: -(valor + vecindad.delta(x, mov))
         for mov in movimientos_hacia(x, guia)}
        for x, valor in camino[:-1]]
    return camino, opciones


def nombres_de(conjunto: Sequence[int], nombres: Sequence[str]) -> str:
    """Las ciudades de un conjunto, separadas por comas."""
    return ", ".join(nombres[v] for v in conjunto)


def cifras_de_la_referencia(filas: list[list]) -> dict:
    """Lo que el texto dice de la tabla de P: quién entra por
    calidad, quién por diversidad y con qué distancia mínima, y el
    mejor de los que quedan fuera."""
    calidad = [f for f in filas if f[-1] == "calidad"]
    calidad.sort(key=lambda f: -f[2])
    # el que entra en cada elección ya no tiene distancia en la otra
    primera = next(f for f in filas
                   if f[-1] == "diversidad" and f[4] is None)
    segunda = next(f for f in filas
                   if f[-1] == "diversidad" and f[4] is not None)
    fuera = max((f for f in filas if f[-1] == "no"),
                key=lambda f: f[2])
    assert fuera[2] > primera[2]  # mejor que una de las que entran
    assert primera[3] > segunda[4] > fuera[4]
    assert primera[3] == 3  # el texto: le faltan tres de cada uno
    return {
        "RefMejores": enumerar([str(f[0]) for f in calidad]),
        "RefDiversaUno": primera[0], "RefDiversaUnoDist": primera[3],
        "RefDiversaDos": segunda[0], "RefDiversaDosDist": segunda[4],
        "RefFuera": fuera[0], "RefFueraDist": fuera[4],
    }


def cifras_de_la_combinacion(c, x, y, nombres) -> dict:
    """Los pasos de una combinación, para explicarla en el texto."""
    pasos: list = []
    hijo = combinar_conjuntos(x, y, c, pasos)
    assert sum(g for _, g in pasos) == diversidad(hijo, c)
    assert diversidad(hijo, c) > max(diversidad(x, c), diversidad(y, c))
    (comun,) = set(x) & set(y)
    return {
        "CombComun": nombres[comun],
        "CombUno": nombres[pasos[0][0]], "CombUnoAporte": pasos[0][1],
        "CombDos": nombres[pasos[1][0]], "CombDosAporte": pasos[1][1],
        "CombTres": nombres[pasos[2][0]],
        "CombTresAporte": pasos[2][1],
        "CombHijo": diversidad(hijo, c),
    }


def tabla_referencia(c, conjuntos, nombres) -> list[list]:
    """Filas de P: su diversidad, su distancia mínima al conjunto de
    referencia en cada elección por diversidad y por qué entra."""
    evaluadas = [(x, -diversidad(x, c)) for x in conjuntos]
    referencia = [x for x, _ in conjunto_de_referencia(
        evaluadas, B1, B2, distancia_conjuntos)]
    pasos = lejanias(c, conjuntos)
    filas = []
    for i, x in enumerate(conjuntos):
        if x in referencia[:B1]:
            entra = "calidad"
        elif x in referencia:
            entra = "diversidad"
        else:
            entra = "no"
        filas.append([i + 1, nombres_de(x, nombres), diversidad(x, c),
                      *(paso.get(i) for paso in pasos), entra])
    return filas


def tabla_combinaciones(c, conjuntos, combinaciones, nombres):
    """Filas de las combinaciones de una vuelta: los padres (por su
    número en P), los elementos comunes, los que se agregan, en orden
    y con su aporte, y la diversidad del hijo."""
    filas = []
    for x, y, z, valor in combinaciones:
        pasos: list = []
        assert combinar_conjuntos(x, y, c, pasos) == z
        comunes = sorted(set(x) & set(y))
        agregados = ", ".join(f"{nombres[v]} ({g})" for v, g in pasos)
        filas.append([
            f"{conjuntos.index(x) + 1} y {conjuntos.index(y) + 1}",
            nombres_de(comunes, nombres), agregados, -valor])
    return filas


def tabla_camino(camino, opciones, nombres) -> list[list]:
    """Filas del camino: quién sale, quién entra, el conjunto y su
    diversidad, y cuántos intercambios se evaluaron."""
    filas = [[0, None, None, nombres_de(camino[0][0], nombres),
              -camino[0][1], None]]
    for paso in range(1, len(camino)):
        antes, ahora = camino[paso - 1][0], camino[paso][0]
        (sale,) = set(antes) - set(ahora)
        (entra,) = set(ahora) - set(antes)
        filas.append([paso, nombres[sale], nombres[entra],
                      nombres_de(ahora, nombres), -camino[paso][1],
                      len(opciones[paso - 1])])
    return filas


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    n = len(c)
    _, optimo = mdp_enumeracion(c, M)
    conjuntos = poblacion(n)
    vueltas = por_vueltas(dispersa_a_mano(c, conjuntos))
    inicial_r = vueltas[0][1]
    primera, r_uno = vueltas[1]
    segunda, r_dos = vueltas[2]
    tercera, r_tres = vueltas[3]
    hijos = sorted({(v, tuple(z)) for _, _, z, v in primera})
    carpeta = carpeta_tablas(13)
    escribir_tabla_latex(
        carpeta / "referencia.tex",
        ["", "Ciudades elegidas", r"\(\divers(M)\)", "1.ª", "2.ª",
         "¿Entra?"],
        tabla_referencia(c, conjuntos, nombres),
        alineacion="@{}clrccl@{}", fuente=FUENTE,
        encabezado_superior=(
            r" & & & \multicolumn{2}{c}{Distancia mínima} & \\"
            r" \cmidrule(lr){4-5}"))
    escribir_tabla_latex(
        carpeta / "combinaciones.tex",
        ["Padres", "Comunes", "Se agregan, en orden (aporte)",
         r"\(\divers(M)\)"],
        tabla_combinaciones(c, conjuntos, primera, nombres),
        alineacion="@{}cllr@{}", fuente=FUENTE)
    # --- el camino del Ejemplo 13.2 ----------------------------------
    locales = optimos_locales(c)
    inicial, guia = locales[1], r_uno[-1][0]
    camino, opciones = camino_a_mano(c, inicial, guia)
    escribir_tabla_latex(
        carpeta / "camino.tex",
        ["Paso", "Sale", "Entra", "Ciudades elegidas",
         r"\(\divers(M)\)", "Evaluados"],
        tabla_camino(camino, opciones, nombres),
        alineacion="@{}clllrc@{}", fuente=FUENTE)
    vuelta = reencadenar(guia, -diversidad(guia, c), inicial,
                         movimientos_hacia, vecindad_intercambio(c))
    elegida = mejor_intermedia(camino)
    registro = Registro()
    descenso(inicial, -diversidad(inicial, c), vecindad_intercambio(c),
             "mejor", registro)
    # --- lo que el texto afirma --------------------------------------
    valores_p = [diversidad(x, c) for x in conjuntos]
    assert [len(v[0]) for v in vueltas] == [0, 6, 6, 3]
    assert [-v for _, v in r_uno] == [-v for v, _ in hijos[:4]]
    assert min(-v for _, v in r_uno) > max(valores_p)
    assert -r_dos[0][1] == optimo and r_tres == r_dos
    assert len(locales) == 2 and diversidad(locales[0], c) == optimo
    assert diversidad(inicial, c) == genetico.correr(
        genetico.SEMILLA, "rechazar", c)[0]
    assert -elegida[1] == optimo and len(camino) == 4
    assert registro.pasos == []  # ningún intercambio mejora la inicial
    primer_paso = sorted(opciones[0].values())
    filas_camino = tabla_camino(camino, opciones, nombres)
    assert set(inicial) & set(guia) == {nombres.index("Zamora")}
    cifras: dict[str, object] = {
        "M": M, "P": len(conjuntos), "BUno": B1, "BDos": B2,
        "B": B1 + B2, "Optimo": optimo,
        "OptimoCiudades": enumerar([nombres[v] for v in locales[0]]),
        "RInicial": enumerar([str(-v) for _, v in inicial_r]),
        "Pares": len(primera),
        "HijosDistintos": len(hijos),
        "HijoRepetido": -next(
            v for v, z in hijos
            if sum(1 for h in primera if tuple(h[2]) == z) > 1),
        "HijoFuera": -hijos[-1][0],
        "RUno": enumerar([str(-v) for _, v in r_uno]),
        "MejorP": max(valores_p),
        "SegundaOptimo": sum(1 for h in segunda if -h[3] == optimo),
        "SegundaPares": len(segunda),
        "TerceraPares": len(tercera),
        "Combinaciones": sum(len(v[0]) for v in vueltas),
        "GeneticoEvaluaciones": (
            genetico.MU + genetico.GENERACIONES * (genetico.MU - 1)),
        "GeneticoGeneraciones": genetico.GENERACIONES,
        "GeneticoFinal": genetico.correr(
            genetico.SEMILLA, "rechazar", c)[0],
        "Locales": len(locales),
        "Inicial": diversidad(inicial, c),
        "InicialCiudades": enumerar([nombres[v] for v in inicial]),
        "Guia": diversidad(guia, c),
        "GuiaCiudades": enumerar([nombres[v] for v in guia]),
        "Distancia": distancia_conjuntos(inicial, guia),
        "PasoUnoOpciones": len(opciones[0]),
        "PasoUnoMejor": primer_paso[-1],
        "PasoUnoPeor": primer_paso[0],
        "PasoUnoBaja": diversidad(inicial, c) - primer_paso[-1],
        "PasoDos": -camino[2][1],
        "Evaluados": sum(len(o) for o in opciones),
        "Vuelta": enumerar([str(-v) for _, v in vuelta[1:-1]]),
        "CaminoComun": "Zamora",
        "Salen": enumerar([nombres[v] for v in inicial
                           if v not in guia]).replace(" y ", " o "),
        "Entran": enumerar([nombres[v] for v in guia
                            if v not in inicial]).replace(" y ", " o "),
        "PasoUnoSale": filas_camino[1][1],
        "PasoUnoEntra": filas_camino[1][2],
        "PasoDosOpciones": len(opciones[1]),
        "PasoDosSale": filas_camino[2][1],
        "PasoDosEntra": filas_camino[2][2],
    }
    cifras |= cifras_de_la_referencia(
        tabla_referencia(c, conjuntos, nombres))
    # la primera elegida por diversidad está igual de lejos de las dos
    # mejores, como dice el texto
    lejos = [distancia_conjuntos(inicial_r[B1][0], x)
             for x, _ in inicial_r[:B1]]
    assert lejos == [cifras["RefDiversaUnoDist"]] * B1
    cifras |= cifras_de_la_combinacion(c, *primera[0][:2], nombres)
    # macros \cifraDis...: el prefijo evita choques entre capítulos
    cifras = {f"Dis{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta / "ejemplos_cifras.tex", cifras,
                          fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
