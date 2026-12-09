"""GRASP para la diversidad máxima en las nueve ciudades (sección 8.5).

Con las distancias de las nueve ciudades del capítulo 4
(cap04.datos.ciudades_ecuador) y m = 4 genera:

tablas/cap08/mdp_cifras.tex, con las cifras que cita el texto: para
varios α, cuántos conjuntos puede dar la construcción aleatorizada y
con qué probabilidad el conjunto, o el descenso por intercambio
aplicado a él, es óptimo (probabilidades exactas: se recorren todas
las ramas), y una construcción con α = 0.5 y la semilla SEMILLA.

Uso, desde la carpeta codigo/:  python -m cap08.ejemplo_mdp
"""

from __future__ import annotations

from cap04.datos import ciudades_ecuador
from mh.aleatorio import crear_generador
from mh.busqueda_local import Registro, descenso
from mh.experimentos import escribir_cifras_latex
from mh.grasp import distribucion_construccion, lrc_valor
from mh.mdp import (
    diversidad,
    mdp_aleatorizada,
    mdp_enumeracion,
    mdp_voraz,
    piezas_mdp,
    vecindad_intercambio,
)
from mh.rutas import carpeta_tablas

M = 4
SEMILLA = 1
ALFA = 0.5
ALFAS = (0.0, 0.25, 0.5, 0.75, 1.0)
FUENTE = f"cap08/ejemplo_mdp.py (m = {M}; traza con la semilla {SEMILLA})"


def cifras_distribucion(c, optimo) -> dict:
    """Probabilidades exactas de la construcción y del descenso por
    intercambio (primera mejora) aplicado a lo que construye."""
    vecindad = vecindad_intercambio(c)
    cifras, locales = {}, set()
    nombres = ("Cero", "Cuarto", "Medio", "TresCuartos", "Uno")
    for alfa, nombre in zip(ALFAS, nombres):
        dist = distribucion_construccion(
            [], piezas_mdp(c, M),
            lambda g: lrc_valor(g, alfa, maximizar=True),
            clave=frozenset)
        assert abs(sum(dist.values()) - 1) < 1e-9
        p_optimo = float(sum(q for s, q in dist.items()
                             if diversidad(s, c) == optimo))
        media = sum(q * diversidad(s, c) for s, q in dist.items())
        p_local = 0.0
        for s, q in dist.items():
            inicio = sorted(s)
            _, valor = descenso(inicio, -diversidad(inicio, c), vecindad)
            locales.add(-valor)
            p_local += q * (-valor == optimo)
        cifras |= {f"Mdp{nombre}Conjuntos": len(dist),
                   f"Mdp{nombre}Optimo": p_optimo,
                   f"Mdp{nombre}Media": media,
                   f"Mdp{nombre}Local": p_local}
    # el texto dice que el único otro óptimo local que aparece es uno
    otros = sorted(locales - {optimo})
    assert len(otros) == 1
    cifras["MdpOtroLocal"] = otros[0]
    return cifras


def cifras_traza(c, nombres) -> dict:
    """Una construcción con α = ALFA y el descenso desde ella."""
    traza: list = []
    elegidos = mdp_aleatorizada(c, M, ALFA, crear_generador(SEMILLA),
                                traza)
    registro = Registro()
    final, valor = descenso(elegidos, -diversidad(elegidos, c),
                            vecindad_intercambio(c), "primera", registro)
    assert -valor == mdp_enumeracion(c, M)[1]  # la sección 8.5 lo afirma
    # el texto afirma que el primer elegido es el de la voraz (el primero
    # de la LRC) y el segundo no
    (_, lrc_uno, _, uno), (_, lrc_dos, _, dos) = traza[0], traza[1]
    assert uno == lrc_uno[0] and dos != lrc_dos[0]
    return {"MdpTrazaConjunto": ", ".join(nombres[v] for v in elegidos),
            "MdpTrazaDiv": diversidad(elegidos, c),
            "MdpTrazaLocal": -valor,
            "MdpTrazaLocalConjunto": ", ".join(nombres[v] for v in final),
            "MdpTrazaPasos": len(registro.pasos),
            "MdpTrazaEval": registro.evaluaciones,
            "MdpPasoUnoElige": nombres[uno],
            "MdpPasoDosElige": nombres[dos]}


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    conjunto, optimo = mdp_enumeracion(c, M)
    voraz = mdp_voraz(c, M)
    assert diversidad(voraz, c) == optimo  # la sección 8.5 lo afirma
    cifras = {"MdpOptimo": optimo,
              "MdpOptimoConjunto": ", ".join(nombres[v]
                                               for v in conjunto),
              "MdpM": M, "MdpAlfa": f"{ALFA:g}", "MdpSemilla": SEMILLA}
    cifras |= cifras_distribucion(c, optimo)
    cifras |= cifras_traza(c, nombres)
    # macros \cifraGr...: el prefijo evita choques con otros capítulos
    cifras = {f"Gr{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(8) / "mdp_cifras.tex", cifras,
                          decimales=3, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
