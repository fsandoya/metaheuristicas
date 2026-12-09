"""Datos de los ejercicios de traza del capítulo 13 (sección 13.7).

- El conjunto de referencia con b1 = 4 y b2 = 0 en el conjunto P del
  Ejemplo 13.1, y su primera vuelta de combinaciones.
- El camino entre los dos mejores conjuntos de P, de ida y de vuelta.
  Ningún paso tiene empates.
- Un conjunto de élite de tres soluciones y seis candidatas. Ninguna
  actualización tiene empates, y la regla de la sección 13.4 y la
  regla "sale la peor" terminan en conjuntos distintos.

Comprueba lo que prometen los enunciados y genera
tablas/cap13/ejercicios_cifras.tex. No usa números al azar, aparte de
la población del Ejemplo 12.1.
Uso, desde la carpeta codigo/:  python -m cap13.ejercicios
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations

from cap04.datos import ciudades_ecuador
from cap13 import ejemplos as ej
from mh.busqueda_local import Numero
from mh.dispersa import (
    Evaluada,
    actualizar_elite,
    busqueda_dispersa,
    conjunto_de_referencia,
    esta,
)
from mh.experimentos import escribir_cifras_latex
from mh.mdp import combinar_conjuntos, distancia_conjuntos, diversidad
from mh.rutas import carpeta_tablas
from mh.trayectorias import por_iteraciones, sin_mejora

B1, B2 = 4, 0  # el conjunto de referencia sin diversidad
INICIAL, GUIA = 6, 2  # extremos del camino, numerados como en P
TAM_ELITE = 3
ELITE = (
    ("Quito", "Quevedo", "Cuenca", "Zamora"),
    ("Quevedo", "Puyo", "Loja", "Zamora"),
    ("Quevedo", "Riobamba", "Loja", "Zamora"),
)
CANDIDATAS = (
    ("Quevedo", "Riobamba", "Machala", "Zamora"),
    ("Quito", "Riobamba", "Loja", "Zamora"),
    ("Quito", "Quevedo", "Machala", "Zamora"),
    ("Quito", "Guayaquil", "Loja", "Zamora"),
    ("Quito", "Quevedo", "Machala", "Zamora"),
    ("Quito", "Puyo", "Machala", "Zamora"),
)
FUENTE = "cap13/ejercicios.py"


def evaluada(conjunto: Sequence[int], c) -> Evaluada:
    """El conjunto con su valor: la diversidad con signo menos."""
    return sorted(conjunto), -diversidad(conjunto, c)


def de_nombres(ciudades: Sequence[str], nombres: Sequence[str],
               ) -> list[int]:
    """Los índices de un conjunto de ciudades."""
    return sorted(nombres.index(ciudad) for ciudad in ciudades)


# ----------------------------------------------------------------------
# Conjunto de referencia sin diversidad
# ----------------------------------------------------------------------

def referencia_sin_diversidad(c, conjuntos: Sequence[list[int]],
                              ) -> list[tuple[list, list]]:
    """Las vueltas del Algoritmo 13.1 con B1 y B2, sin método de
    mejora y sin reconstruir el conjunto de referencia."""
    fuente = iter(conjuntos)
    traza: list[tuple] = []
    busqueda_dispersa(
        lambda: next(fuente), lambda x: -diversidad(x, c), sin_mejora,
        lambda a, b: combinar_conjuntos(a, b, c), distancia_conjuntos,
        len(conjuntos), B1, B2, por_iteraciones(1), traza)
    return ej.por_vueltas(traza)


def cifras_referencia(c) -> dict:
    """Comprueba el enunciado del ejercicio del conjunto de
    referencia: el conjunto que cambia respecto del Ejemplo 13.1 y
    las combinaciones que faltan en la Tabla 13.3."""
    conjuntos = ej.poblacion(len(c))
    solas = [evaluada(x, c) for x in conjuntos]
    numero = {tuple(sorted(x)): k for k, x in enumerate(conjuntos, 1)}
    del_ejemplo = {numero[tuple(x)] for x, _ in conjunto_de_referencia(
        solas, ej.B1, ej.B2, distancia_conjuntos)}
    ahora = {numero[tuple(x)] for x, _ in conjunto_de_referencia(
        solas, B1, B2, distancia_conjuntos)}
    entra, sale = ahora - del_ejemplo, del_ejemplo - ahora
    assert len(entra) == len(sale) == 1
    vueltas = referencia_sin_diversidad(c, conjuntos)
    primeras = vueltas[1][0]
    assert len(primeras) == B1 * (B1 - 1) // 2
    # una combinación devuelve a uno de sus padres
    copias = [1 for x, y, z, _ in primeras if sorted(z) in
              (sorted(x), sorted(y))]
    assert len(copias) == 1
    return {
        "RefBUno": B1, "RefBDos": B2,
        "RefEntra": entra.pop(), "RefSale": sale.pop(),
        "RefNuevas": len(ahora) - 1,
    }


# ----------------------------------------------------------------------
# Camino entre los dos mejores conjuntos de P
# ----------------------------------------------------------------------

def camino_sin_empates(c, inicial: list[int], guia: list[int],
                       ) -> list[Evaluada]:
    """El camino del Algoritmo 13.2. Falla si en algún paso hay dos
    intercambios igual de buenos, para que la traza a mano tenga una
    sola respuesta."""
    camino, opciones = ej.camino_a_mano(c, inicial, guia)
    for paso in opciones:
        valores = sorted(paso.values(), reverse=True)
        assert len(valores) == 1 or valores[0] > valores[1]
    return camino


def cifras_camino(c) -> dict:
    """Comprueba el enunciado del ejercicio del camino: los extremos
    son los dos mejores conjuntos de P y las dos soluciones
    intermedias superan a ambos y al hijo de la Tabla 13.3."""
    conjuntos = ej.poblacion(len(c))
    inicial, guia = conjuntos[INICIAL - 1], conjuntos[GUIA - 1]
    mejores = sorted(conjuntos, key=lambda x: -diversidad(x, c))[:2]
    assert sorted(map(sorted, mejores)) == sorted(
        map(sorted, (inicial, guia)))
    ida = camino_sin_empates(c, inicial, guia)
    vuelta = camino_sin_empates(c, guia, inicial)
    assert [x for x, _ in ida] == [x for x, _ in reversed(vuelta)]
    hijo = diversidad(combinar_conjuntos(inicial, guia, c), c)
    interiores = [-valor for _, valor in ida[1:-1]]
    assert min(interiores) >= hijo > -min(ida[0][1], ida[-1][1])
    assert max(interiores) > hijo
    return {"CamInicial": INICIAL, "CamGuia": GUIA}


# ----------------------------------------------------------------------
# Actualización del conjunto de élite
# ----------------------------------------------------------------------

def sale_la_peor(elite: list[Evaluada], x: list[int], valor: Numero,
                 tamano: int) -> bool:
    """La otra regla: si el conjunto está lleno, la solución entra
    cuando es mejor que la peor, y sale la peor."""
    if esta(x, elite):
        return False
    if len(elite) < tamano:
        elite.append((x, valor))
        return True
    peor = max(range(len(elite)), key=lambda k: elite[k][1])
    if elite[peor][1] <= valor:
        return False
    elite[peor] = (x, valor)
    return True


def sin_empates(elite: Sequence[Evaluada], x: list[int],
                valor: Numero) -> bool:
    """Indica si la regla de la sección 13.4 tiene una sola respuesta:
    entre las soluciones peores que x, la más parecida es una sola."""
    cerca = sorted(distancia_conjuntos(x, y)
                   for y, v in elite if v > valor)
    return len(cerca) < 2 or cerca[0] < cerca[1]


def historia_del_elite(c, nombres: Sequence[str], regla: str,
                       ) -> list[list[Evaluada]]:
    """El conjunto de élite después de cada candidata, con la regla
    "parecida" (sección 13.4) o "peor"."""
    elite = [evaluada(de_nombres(s, nombres), c) for s in ELITE]
    historia = []
    for ciudades in CANDIDATAS:
        x, valor = evaluada(de_nombres(ciudades, nombres), c)
        if regla == "peor":
            sale_la_peor(elite, x, valor, TAM_ELITE)
        else:
            assert esta(x, elite) or sin_empates(elite, x, valor)
            actualizar_elite(elite, x, valor, distancia_conjuntos,
                             TAM_ELITE)
        historia.append(sorted(elite, key=lambda e: e[1]))
    return historia


def separacion(elite: Sequence[Evaluada]) -> int:
    """La suma de las distancias entre las soluciones del conjunto."""
    return sum(distancia_conjuntos(x, y)
               for (x, _), (y, _) in combinations(elite, 2))


def cifras_elite(c, nombres: Sequence[str]) -> dict:
    """Comprueba el enunciado del ejercicio del conjunto de élite:
    no hay valores repetidos, una candidata no entra, otra se repite,
    y las dos reglas terminan en conjuntos distintos."""
    valores = [diversidad(de_nombres(s, nombres), c)
               for s in ELITE + CANDIDATAS]
    assert len(set(valores)) == len(valores) - 1  # una se repite
    parecida = historia_del_elite(c, nombres, "parecida")
    peor = historia_del_elite(c, nombres, "peor")
    assert parecida[-1] != peor[-1]
    assert separacion(parecida[-1]) > separacion(peor[-1])
    cifras: dict[str, object] = {"EliteTam": TAM_ELITE,
                                 "EliteCandidatas": len(CANDIDATAS)}
    letras = "ABCDEF"
    for letra, ciudades in zip(letras, ELITE):
        cifras[f"Elite{letra}"] = ", ".join(ciudades)
        cifras[f"Elite{letra}Km"] = diversidad(
            de_nombres(ciudades, nombres), c)
    for letra, ciudades in zip(letras, CANDIDATAS):
        cifras[f"Cand{letra}"] = ", ".join(ciudades)
        cifras[f"Cand{letra}Km"] = diversidad(
            de_nombres(ciudades, nombres), c)
    return cifras


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    cifras = (cifras_referencia(c) | cifras_camino(c)
              | cifras_elite(c, nombres))
    # macros \cifraDisEj...: el prefijo evita choques entre capítulos
    cifras = {f"DisEj{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(13) / "ejercicios_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
