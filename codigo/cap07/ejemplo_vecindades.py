"""Vecindades del flow shop, del MDP y del CVRP (secciones 7.5 y 7.6).

Aplica el descenso y el VND a los ejemplos pequeños de los capítulos
4 y 6, cuyos óptimos se conocen:

- el flow shop de 5 trabajos y 5 máquinas (fssp5x5_libro.txt), con
  las vecindades de inserción y de intercambio;
- la diversidad máxima con m = 4 de las nueve ciudades, con la
  vecindad de intercambio y las dos reglas;
- el CVRP de diez clientes (vrp10_libro.vrp, distancias reales), con
  el VND de cuatro vecindades desde la solución del barrido.

Escribe tablas/cap07/vecindades_cifras.tex. No usa aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap07.ejemplo_vecindades
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, permutations

from cap04.datos import ciudades_ecuador
from mh.busqueda_local import Registro, descenso, es_optimo_local, vnd
from mh.experimentos import escribir_cifras_latex, gap
from mh.flowshop import (
    makespan,
    vecindad_insercion,
    vecindad_intercambio,
)
from mh.instancias import leer_cvrplib, leer_flowshop_simple
from mh.mdp import diversidad, mdp_enumeracion
from mh.mdp import vecindad_intercambio as vecindad_mdp
from mh.rutas import INSTANCIAS, carpeta_tablas
from mh.vrp import barrido, costo_solucion, cvrp_exacto, vecindades_cvrp

FUENTE = "cap07/ejemplo_vecindades.py (sin aleatoriedad)"


def secuencia_texto(secuencia: Sequence[int]) -> str:
    """Trabajos numerados desde 1: 5-4-1-2-3."""
    return "-".join(str(j + 1) for j in secuencia)


def cifras_flowshop() -> dict:
    """Descensos con inserción e intercambio en el flow shop 5 x 5."""
    tiempos = leer_flowshop_simple(
        INSTANCIAS / "libro" / "fssp5x5_libro.txt").tiempos
    n = len(tiempos[0])
    todas = [list(s) for s in permutations(range(n))]
    valores = [makespan(s, tiempos) for s in todas]
    optimo, peor = min(valores), max(valores)
    peores = [s for s, v in zip(todas, valores) if v == peor]
    assert len(peores) == 2  # el texto dice que las peores son dos
    secuencia_peor = peores[0]  # los descensos parten de la primera
    vecindades = {"Ins": vecindad_insercion(tiempos),
                  "Int": vecindad_intercambio(tiempos)}
    cifras = {"LocFsOptimo": optimo, "LocFsPeor": peor,
              "LocFsPeorSecuencia": secuencia_texto(secuencia_peor),
              "LocFsPeorSecuenciaDos": secuencia_texto(peores[1]),
              "LocFsOptimas": valores.count(optimo),
              "LocFsSecuencias": len(todas)}
    identidad = list(range(n))
    cifras["LocFsIdentidad"] = makespan(identidad, tiempos)
    for clave, vecindad in vecindades.items():
        registro = Registro()
        _, valor = descenso(secuencia_peor, peor, vecindad, "primera",
                            registro)
        assert valor == optimo
        locales = [v for s, v in zip(todas, valores)
                   if es_optimo_local(s, vecindad)]
        cifras |= {
            f"LocFs{clave}Vecinos": sum(
                1 for _ in vecindad.movimientos(identidad)),
            f"LocFs{clave}Pasos": len(registro.pasos),
            f"LocFs{clave}Eval": registro.evaluaciones,
            f"LocFs{clave}Locales": len(locales),
            f"LocFs{clave}LocalesMalos": sum(1 for v in locales
                                             if v > optimo),
        }
        _, desde_identidad = descenso(identidad, cifras["LocFsIdentidad"],
                                      vecindad)
        assert desde_identidad == optimo
    malos = [v for s, v in zip(todas, valores)
             if v > optimo and es_optimo_local(s, vecindades["Int"])]
    cifras["LocFsIntLocalMalo"] = min(malos)
    assert cifras["LocFsInsLocalesMalos"] == 0
    return cifras


def cifras_mdp() -> dict:
    """Primera y mejor mejora con el intercambio, m = 4."""
    nombres, _, c = ciudades_ecuador()
    m = 4
    inicio = list(range(m))  # las cuatro primeras ciudades
    _, optimo = mdp_enumeracion(c, m)
    vecindad = vecindad_mdp(c)
    cifras = {
        "LocMdpInicio": ", ".join(nombres[v] for v in inicio),
        "LocMdpInicioDiv": diversidad(inicio, c),
        "LocMdpOptimo": optimo,
        "LocMdpVecinos": sum(1 for _ in vecindad.movimientos(inicio)),
    }
    for regla, clave in (("primera", "Primera"), ("mejor", "Mejor")):
        registro = Registro()
        final, valor = descenso(inicio, -diversidad(inicio, c), vecindad,
                                regla, registro)
        assert -valor == diversidad(final, c)
        cifras |= {
            f"LocMdp{clave}": -valor,
            f"LocMdp{clave}Pasos": len(registro.pasos),
            f"LocMdp{clave}Eval": registro.evaluaciones,
            f"LocMdp{clave}Conjunto": ", ".join(nombres[v]
                                                for v in final),
        }
        if regla == "mejor":
            cifras["LocMdpMejorMovimientos"] = "; ".join(
                f"sale {nombres[u]} y entra {nombres[v]}"
                for _, (u, v), *_ in registro.pasos)
    locales = [diversidad(list(s), c)
               for s in combinations(range(len(c)), m)
               if es_optimo_local(list(s), vecindad)]
    cifras["LocMdpSubconjuntos"] = sum(
        1 for _ in combinations(range(len(c)), m))
    cifras["LocMdpLocales"] = len(locales)
    assert sorted(locales) == sorted({cifras["LocMdpPrimera"], optimo})
    return cifras


def rutas_texto(rutas: Sequence[Sequence[int]]) -> str:
    """0-5-2-1-9-0, 0-8-6-4-0 y 0-3-7-10-0."""
    textos = ["-".join(map(str, [0, *r, 0])) for r in rutas]
    return ", ".join(textos[:-1]) + " y " + textos[-1]


def cifras_cvrp() -> dict:
    """VND de cuatro vecindades desde la solución del barrido."""
    inst = leer_cvrplib(INSTANCIAS / "libro" / "vrp10_libro.vrp",
                        tipo_distancia="REAL")
    d = inst.distancias.tolist()
    _, optimo, _ = cvrp_exacto(inst)
    inicial = barrido(inst)
    costo_inicial = costo_solucion(inicial, d)
    vecindades = vecindades_cvrp(inst)
    registro = Registro()
    final, valor = vnd(inicial, costo_inicial, vecindades, "primera",
                       registro)
    assert all(es_optimo_local(final, v) for v in vecindades)
    assert abs(valor - costo_solucion(final, d)) < 1e-9
    nombre, (r1, i, r2, p), _, _, _ = registro.pasos[0]
    assert nombre == "reubicación" and len(registro.pasos) == 1
    cliente = inicial[r1][i]
    otra = inicial[r2]
    claves = ("Reub", "Inter", "DosOpt", "Estrella")
    return {
        "LocVrpBarrido": costo_inicial,
        "LocVrpBarridoRutas": rutas_texto(inicial),
        "LocVrpOptimo": optimo,
        "LocVrpBarridoGap": gap(costo_inicial, optimo),
        "LocVrpVnd": valor,
        "LocVrpVndRutas": rutas_texto(final),
        "LocVrpVndGap": gap(valor, optimo),
        "LocVrpVndEval": registro.evaluaciones,
        "LocVrpVndPasos": len(registro.pasos),
        "LocVrpCliente": cliente,
        "LocVrpEntre": f"{otra[p - 1]} y {otra[p]}",
        **{f"LocVrpMov{clave}": sum(1 for _ in v.movimientos(inicial))
           for clave, v in zip(claves, vecindades)},
    }


def main() -> None:
    cifras = cifras_flowshop() | cifras_mdp() | cifras_cvrp()
    escribir_cifras_latex(carpeta_tablas(7) / "vecindades_cifras.tex",
                          cifras, decimales=2, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
