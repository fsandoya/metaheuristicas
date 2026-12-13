"""Búsqueda de vecindad variable en la diversidad máxima (sección 9.3).

Nueve ciudades, m = 4. Parte del óptimo local de 2736 al que llega el
descenso con primera mejora en la sección 7.5, el único que no es el
global. Genera:

- tablas/cap09/traza_vns.tex: dos iteraciones de la VNS básica con las
  sacudidas fijas SACUDIDAS (una con k = 1 y otra con k = 2);
- tablas/cap09/vns_cifras.tex: las cifras que cita el texto: a qué
  óptimo local lleva cada sacudida de N_k, para k = 1, ..., m, cuántos
  conjuntos sacudidos ya mejoran sin búsqueda local (VNS reducida) y
  la probabilidad de llegar al óptimo en una vuelta de k = 1 a k_max.

No usa aleatoriedad: recorre todas las sacudidas.
Uso, desde la carpeta codigo/:  python -m cap09.ejemplo_vns
"""

from __future__ import annotations

from itertools import combinations

from cap04.datos import ciudades_ecuador
from mh.busqueda_local import Registro, descenso, es_optimo_local
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.mdp import diversidad, mdp_enumeracion, vecindad_intercambio
from mh.rutas import carpeta_tablas

M = 4
# sacudidas de la traza: (ciudades que salen, ciudades que entran)
SACUDIDAS = ((("Puyo",), ("Quevedo",)),
             (("Puyo", "Machala"), ("Guayaquil", "Loja")))
FUENTE = "cap09/ejemplo_vns.py (sin aleatoriedad)"


def inicio(c) -> list[int]:
    """Óptimo local de la sección 7.5: descenso con primera mejora
    desde las cuatro primeras ciudades."""
    x, _ = descenso(list(range(M)), -diversidad(range(M), c),
                    vecindad_intercambio(c))
    return x


def sacudidas(x, k, n):
    """Todos los conjuntos de N_k(x): salen k y entran k."""
    fuera = [v for v in range(n) if v not in x]
    for salen in combinations(x, k):
        for entran in combinations(fuera, k):
            yield sorted([u for u in x if u not in salen] + list(entran))


def lista(verbo: str, ciudades) -> str:
    """sale Quito; salen Quito y Puyo; salen Quito, Puyo y Loja."""
    ciudades = list(ciudades)
    if len(ciudades) == 1:
        return f"{verbo} {ciudades[0]}"
    return (f"{verbo}n " + ", ".join(ciudades[:-1]) + " y "
            + ciudades[-1])


def traza(x, c, nombres) -> list[list]:
    """Filas de la Tabla 9.3: una por sacudida de SACUDIDAS."""
    indice = {nombre: i for i, nombre in enumerate(nombres)}
    vecindad = vecindad_intercambio(c)
    actual, filas = list(x), []
    for k, (salen, entran) in enumerate(SACUDIDAS, start=1):
        y = sorted([u for u in actual if nombres[u] not in salen]
                   + [indice[v] for v in entran])
        registro = Registro()
        z, valor = descenso(y, -diversidad(y, c), vecindad, "primera",
                            registro)
        pasos = "; ".join(f"sale {nombres[u]}, entra {nombres[v]}"
                          for _, (u, v), *_ in registro.pasos)
        mejora = -valor > diversidad(actual, c)
        decision = (r"mejora: \(k \gets 1\)" if mejora
                    else rf"no mejora: \(k \gets {k + 1}\)")
        # coma dentro de la sacudida; el punto y coma separa los pasos
        sacudida = f"{lista('sale', salen)}, {lista('entra', entran)}"
        filas.append([k, sacudida,
                      diversidad(y, c), pasos, -valor, decision])
        if mejora:
            actual = z
    return filas


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    n = len(c)
    conjunto_optimo, optimo = mdp_enumeracion(c, M)
    x = inicio(c)
    valor_x = diversidad(x, c)
    vecindad = vecindad_intercambio(c)
    assert es_optimo_local(x, vecindad) and valor_x < optimo
    filas = traza(x, c, nombres)
    assert filas[-1][4] == optimo
    escribir_tabla_latex(
        carpeta_tablas(9) / "traza_vns.tex",
        [r"\(k\)", "Sacudida", r"\(\divers\)", "Descenso",
         r"\(\divers\)", "Decisión"], filas,
        alineacion=(r"@{}c>{\raggedright\arraybackslash}p{2.6cm}r"
                    r">{\raggedright\arraybackslash}p{2.6cm}r"
                    r">{\raggedright\arraybackslash}p{2.1cm}@{}"),
        fuente=FUENTE)
    cifras: dict[str, object] = {"VnInicial": valor_x}
    probabilidad, falla = [], 1.0
    for k in range(1, M + 1):
        conjuntos = list(sacudidas(x, k, n))
        finales = [-descenso(y, -diversidad(y, c), vecindad)[1]
                   for y in conjuntos]
        directos = sum(1 for y in conjuntos if diversidad(y, c) > valor_x)
        p = finales.count(optimo) / len(conjuntos)
        falla *= 1 - p
        probabilidad.append(1 - falla)
        letra = ("Uno", "Dos", "Tres", "Cuatro")[k - 1]
        cifras |= {f"VnSacudidas{letra}": len(conjuntos),
                   f"VnAlOptimo{letra}": finales.count(optimo),
                   f"VnDirectas{letra}": directos}
    # la única sacudida que mejora sin búsqueda local es el óptimo
    mejores = [y for k in (1, 2) for y in sacudidas(x, k, n)
               if diversidad(y, c) > valor_x]
    assert mejores == [conjunto_optimo]
    cifras |= {"VnVueltaDos": probabilidad[1],
               "VnVueltaTres": probabilidad[2],
               "VnVueltaCuatro": probabilidad[3]}
    # macros \cifraTr...: el prefijo evita choques con otros capítulos
    cifras = {f"Tr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(9) / "vns_cifras.tex", cifras,
                          decimales=3, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
