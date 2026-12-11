"""Primer ajuste y diversidad voraz (sección 6.8).

- Los bultos en pallets del capítulo 4 (ejemplos_cap04.json): primer
  ajuste con los bultos del más liviano al más pesado y primer ajuste
  decreciente.
- Las nueve ciudades del capítulo 4: la constructiva voraz del MDP
  con m = 4, comparada con la enumeración, y con m = 2, ..., 8.

Escribe tablas/cap06/bpp_mdp_cifras.tex. No hay aleatoriedad.
Uso, desde la carpeta codigo/:  python -m cap06.ejemplo_bpp_mdp
"""

from __future__ import annotations

from collections.abc import Sequence

from cap04.datos import ciudades_ecuador, ejemplos
from mh.contenedores import (
    cargas,
    cota_l1,
    num_contenedores,
    primer_ajuste,
    primer_ajuste_decreciente,
)
from mh.experimentos import escribir_cifras_latex
from mh.mdp import diversidad, mdp_enumeracion, mdp_voraz
from mh.rutas import carpeta_tablas

FUENTE = "cap06/ejemplo_bpp_mdp.py (sin aleatoriedad)"
M_DIVERSIDAD = 4  # como en el capítulo 4


def contenido_texto(asignacion: Sequence[int], pesos: Sequence[int],
                    orden: Sequence[int]) -> str:
    """{7, 3}, {6, 4}, ... y {5}: el contenido de cada pallet, con los
    bultos en el orden en que se cargaron (D170, S15)."""
    grupos: dict[int, list[int]] = {}
    for j in orden:
        grupos.setdefault(asignacion[j], []).append(pesos[j])
    textos = [r"\{" + ", ".join(str(w) for w in grupos[k]) + r"\}"
              for k in sorted(grupos)]
    return ", ".join(textos[:-1]) + " y " + textos[-1]


def main() -> None:
    datos = ejemplos()["contenedores"]
    pesos, capacidad = datos["pesos"], datos["capacidad"]
    creciente = sorted(range(len(pesos)), key=lambda j: (pesos[j], j))
    decreciente = sorted(range(len(pesos)),
                         key=lambda j: (-pesos[j], j))
    ff = primer_ajuste(pesos, capacidad, creciente)
    ffd = primer_ajuste_decreciente(pesos, capacidad)
    nombres, _, c = ciudades_ecuador()
    traza: list = []
    voraz = mdp_voraz(c, M_DIVERSIDAD, traza)
    optimo, valor_opt = mdp_enumeracion(c, M_DIVERSIDAD)
    iguales = sum(1 for m in range(2, len(c))
                  if diversidad(mdp_voraz(c, m), c)
                  == mdp_enumeracion(c, m)[1])
    primero = next(v for v in voraz if v not in [t[0] for t in traza])
    valores_m = len(c) - 2
    # El texto dice que el voraz es óptimo con cada valor de m (D170,
    # S16): si cambian los datos, el script se detiene.
    assert iguales == valores_m, "el voraz no es óptimo con todo m"
    cifras = {
        "FfPallets": num_contenedores(ff),
        "FfContenido": contenido_texto(ff, pesos, creciente),
        "FfdPallets": num_contenedores(ffd),
        "FfdContenido": contenido_texto(ffd, pesos, decreciente),
        "FfdCargas": ", ".join(str(x) for x in cargas(ffd, pesos)),
        "FfdCota": cota_l1(pesos, capacidad),
        "MdpM": M_DIVERSIDAD,
        "MdpPrimero": nombres[primero],
        "MdpPrimeraSuma": sum(c[primero]),
        "MdpPasos": "; ".join(f"{nombres[v]} (aporte {a})"
                              for v, a in traza),
        "MdpVoraz": ", ".join(nombres[v] for v in voraz),
        "MdpVorazValor": diversidad(voraz, c),
        "MdpOptimoValor": valor_opt,
        "MdpEsOptimo": "sí" if sorted(optimo) == voraz else "no",
        "MdpValoresM": valores_m,
    }
    escribir_cifras_latex(carpeta_tablas(6) / "bpp_mdp_cifras.tex",
                          cifras, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
