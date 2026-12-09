"""Ejemplo de la sección 7.7: VMC, 2-opt y VND en eil76.

Desde el ciclo del vecino más cercano que empieza en la ciudad 1,
aplica el descenso 2-opt y la VND (2-opt y Or-opt), los dos con
primera mejora y listas de kappa = 10 candidatos, como en el
experimento de la sección 7.7. Comprueba que los valores coinciden con
los de cap07/resultados/experimento.csv y que la VND aplicada al ciclo
del 2-opt llega al mismo resultado que desde el VMC. Escribe:

- figuras/cap07/eil76.pdf: los tres ciclos;
- tablas/cap07/eil76_cifras.tex: las cifras que cita el texto.

No usa aleatoriedad: desde un inicio fijo, el descenso es determinista.

Uso, desde la carpeta codigo/:
python -m cap07.ejemplo_tsplib
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt

from cap07.experimento import CSV_TSPLIB, KAPPA, TSPLIB, leer
from mh.busqueda_local import Registro, Vecindad, vnd
from mh.experimentos import escribir_cifras_latex, gap
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.instancias import leer_optimos_tsplib, leer_tsplib
from mh.rutas import carpeta_figuras, carpeta_tablas
from mh.tsp import (
    listas_candidatos,
    longitud_ciclo,
    vecindad_2opt_candidatos,
    vecindad_or_opt_candidatos,
    vecino_mas_cercano,
)

INSTANCIA = "eil76"
FUENTE = f"cap07/ejemplo_tsplib.py, {INSTANCIA}, kappa = {KAPPA}"
Punto = tuple[float, float]


def vecindades(c: list[list[int]]) -> tuple[Vecindad, Vecindad]:
    """2-opt y Or-opt con listas de KAPPA candidatos."""
    candidatos = listas_candidatos(c, KAPPA)
    return (vecindad_2opt_candidatos(c, candidatos),
            vecindad_or_opt_candidatos(c, candidatos))


def etapas(c: list[list[int]]) -> dict[str, tuple]:
    """(ciclo, longitud, registro) del VMC desde la ciudad 1, del
    descenso 2-opt desde el VMC y de la VND desde el VMC."""
    dos_opt, or_opt = vecindades(c)
    vmc = vecino_mas_cercano(c, 0)
    inicial = longitud_ciclo(vmc, c)
    resultado = {"vmc": (vmc, inicial, Registro())}
    for nombre, lista in (("2opt", [dos_opt]),
                          ("vnd", [dos_opt, or_opt])):
        registro = Registro()
        ciclo, valor = vnd(vmc, inicial, lista, "primera", registro)
        resultado[nombre] = (ciclo, valor, registro)
    return resultado


def orientacion(p: Punto, q: Punto, r: Punto) -> float:
    """Signo del giro p -> q -> r: positivo si es a la izquierda."""
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])


def se_cruzan(a: Punto, b: Punto, d: Punto, e: Punto) -> bool:
    """Indica si los segmentos ab y de se cortan en un punto interior."""
    return (orientacion(a, b, d) * orientacion(a, b, e) < 0
            and orientacion(d, e, a) * orientacion(d, e, b) < 0)


def cruces(puntos: Sequence[Punto], ciclo: Sequence[int]) -> int:
    """Número de pares de aristas del ciclo que se cruzan."""
    n = len(ciclo)
    aristas = [(puntos[ciclo[k]], puntos[ciclo[(k + 1) % n]])
               for k in range(n)]
    return sum(se_cruzan(*aristas[i], *aristas[j])
               for i in range(n) for j in range(i + 2, n)
               if not (i == 0 and j == n - 1))


def comprobar(c: list[list[int]], resultado: dict[str, tuple]) -> None:
    """Los valores coinciden con el experimento, y la VND aplicada al
    ciclo del 2-opt hace lo mismo que desde el VMC."""
    filas = {f["busqueda"]: f for f in leer(CSV_TSPLIB)
             if f["instancia"] == INSTANCIA and f["inicio"] == "vmc"}
    for nombre in ("2opt", "vnd"):
        _, valor, registro = resultado[nombre]
        assert int(filas[nombre]["final"]) == valor
        assert int(filas[nombre]["evaluaciones"]) == registro.evaluaciones
    pasos_dos = resultado["2opt"][2].pasos
    assert resultado["vnd"][2].pasos[:len(pasos_dos)] == pasos_dos
    ciclo_dos, valor_dos, _ = resultado["2opt"]
    _, valor = vnd(ciclo_dos, valor_dos, list(vecindades(c)))
    assert valor == resultado["vnd"][1]


def dibujar(puntos: Sequence[Punto], resultado: dict[str, tuple]) -> None:
    """Los tres ciclos, uno por panel, con su longitud en el título."""
    estilo_libro()
    ancho = ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(1, 3, figsize=(ancho, 0.40 * ancho))
    titulos = {"vmc": "(a) VMC", "2opt": "(b) Descenso 2-opt",
               "vnd": "(c) VND"}
    x, y = zip(*puntos)
    for panel, (nombre, etapa) in zip(ejes, resultado.items()):
        ciclo, valor, _ = etapa
        orden = [*ciclo, ciclo[0]]
        panel.plot([x[v] for v in orden], [y[v] for v in orden], "-",
                   color="black", linewidth=0.7)
        panel.plot(x, y, "o", color="black", markersize=1.8)
        panel.set_title(f"{titulos[nombre]}: {valor}", fontsize=8)
        panel.set_aspect("equal")
        panel.set_axis_off()
    guardar_figura(figura, carpeta_figuras(7) / f"{INSTANCIA}.pdf")


def cifras(puntos: Sequence[Punto], resultado: dict[str, tuple]) -> dict:
    """Cifras del Ejemplo de la sección 7.7."""
    optimos = leer_optimos_tsplib(TSPLIB / "bestSolutions.txt")
    optimo = optimos[INSTANCIA]
    otras = [gap(int(f["final"]), optimos[f["instancia"]])
             for f in leer(CSV_TSPLIB)
             if f["inicio"] == "vmc" and f["busqueda"] == "vnd"
             and f["instancia"] != INSTANCIA]
    vmc, dos, ult = (resultado[k] for k in ("vmc", "2opt", "vnd"))
    or_opt = sum(1 for paso in ult[2].pasos if paso[0] == "Or-opt")
    return {
        "EilN": len(puntos), "EilOptimo": optimo,
        "EilVmc": vmc[1], "EilVmcGap": gap(vmc[1], optimo),
        "EilVmcCruces": cruces(puntos, vmc[0]),
        "EilDos": dos[1], "EilDosGap": gap(dos[1], optimo),
        "EilDosPasos": len(dos[2].pasos),
        "EilDosEval": dos[2].evaluaciones,
        "EilDosCruces": cruces(puntos, dos[0]),
        "EilVnd": ult[1], "EilVndGap": gap(ult[1], optimo),
        "EilVndPasos": len(ult[2].pasos), "EilVndOr": or_opt,
        "EilVndDosMas": len(ult[2].pasos) - or_opt - len(dos[2].pasos),
        "EilVndEval": ult[2].evaluaciones,
        "EilOtras": len(otras), "EilOtrasMin": min(otras),
        "EilOtrasMax": max(otras),
    }


def main() -> None:
    inst = leer_tsplib(TSPLIB / f"{INSTANCIA}.tsp")
    c = inst.distancias.tolist()
    resultado = etapas(c)
    comprobar(c, resultado)
    dibujar(inst.coordenadas, resultado)
    datos = cifras(inst.coordenadas, resultado)
    escribir_cifras_latex(carpeta_tablas(7) / "eil76_cifras.tex", datos,
                          decimales=1, fuente=FUENTE)
    for clave, valor in datos.items():
        print(clave, valor)


if __name__ == "__main__":
    main()
