"""El recocido simulado en las nueve ciudades (secciones 10.1 y 10.2).

Parte del ciclo de 1854 km de los capítulos 7 y 9, que es un óptimo
local del 2-opt. Genera:

- figuras/cap10/aceptacion.pdf: la probabilidad de aceptar un vecino
  según cuánto empeora, con tres temperaturas, y sobre el eje los
  empeoramientos de los vecinos del ciclo;
- tablas/cap10/traza.tex: las primeras propuestas de una corrida con
  la semilla SEMILLA;
- figuras/cap10/perfil_ciudades.pdf: el perfil de búsqueda de esa
  corrida;
- tablas/cap10/ciudades_cifras.tex: las cifras que cita el texto,
  entre ellas en cuántas de CORRIDAS corridas se llega al óptimo.

Uso, desde la carpeta codigo/:  python -m cap10.ejemplo_ciudades
"""

from __future__ import annotations

import statistics
from itertools import accumulate

from cap04.datos import ciudades_ecuador
from cap07.ejemplo_ciudades import texto_aristas
from cap09.ejemplo_ils import aristas_cambiadas, ciclo_inicial
from mh.aleatorio import crear_generador
from mh.busqueda_local import es_optimo_local
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.graficos import crear_figura, estilo_libro, guardar_figura
from mh.recocido import probabilidad_de_aceptar, recocido
from mh.rutas import carpeta_figuras, carpeta_tablas
from mh.tsp import (
    delta_2opt,
    held_karp,
    longitud_ciclo,
    movimientos_inversion,
    vecindad_2opt,
    vecino_2opt_al_azar,
)

T_CERO = 100.0
BETA = 0.9
NIVELES = 20
SEMILLA = 1
FILAS = 14  # propuestas que muestra la tabla
CORRIDAS = 1000
TEMPERATURAS = (400, 100, 25)  # las curvas de la figura
EJERCICIO = (55, 66)  # propuestas del ejercicio de traza
TRAZOS = ("-", "--", ":")
FUENTE = f"cap10/ejemplo_ciudades.py (semilla {SEMILLA})"


def empeoramientos(t, c) -> list[int]:
    """Δf de los vecinos 2-opt del ciclo, de menor a mayor."""
    return sorted(delta_2opt(t, i, j, c)
                  for i, j in movimientos_inversion(len(t)))


def dibujar_aceptacion(deltas: list[int]) -> None:
    """Probabilidad de aceptar frente a Δf, con tres temperaturas."""
    estilo_libro()
    figura, ejes = crear_figura(0.8, 0.55)
    tope = 50 * (max(deltas) // 50 + 1)
    xs = [tope * k / 400 for k in range(401)]
    for temperatura, trazo in zip(TEMPERATURAS, TRAZOS):
        ejes.plot(xs, [probabilidad_de_aceptar(x, temperatura)
                       for x in xs], trazo, color="black",
                  linewidth=0.9, label=f"$T = {temperatura}$")
    ejes.plot(deltas, [0] * len(deltas), "|", color="black",
              markersize=7, markeredgewidth=0.7, clip_on=False)
    ejes.set_xlim(0, tope)
    ejes.set_ylim(0, 1.02)
    ejes.set_xlabel(r"Empeoramiento $\Delta f$ (km)")
    ejes.set_ylabel("Probabilidad de aceptar")
    ejes.legend(frameon=False)
    guardar_figura(figura, carpeta_figuras(10) / "aceptacion.pdf")


def corrida(t, c, semilla: int) -> tuple[int, list, list]:
    """Una corrida del Algoritmo 10.1; devuelve el mejor valor, la
    traza y los vecinos propuestos."""
    sortear = vecino_2opt_al_azar(c)
    propuestos: list = []

    def vecino(x, valor, rng):
        y, valor_y = sortear(x, valor, rng)
        propuestos.append((x, y))
        return y, valor_y

    traza: list = []
    _, mejor = recocido(t, longitud_ciclo(t, c), vecino, T_CERO, BETA,
                        len(movimientos_inversion(len(t))), NIVELES,
                        crear_generador(semilla), traza=traza)
    return mejor, traza, propuestos


def actuales(traza: list, inicial: int) -> list[int]:
    """f de la solución actual después de cada propuesta."""
    valores, valor = [], inicial
    for _, valor_y, _, p, u in traza:
        if u < p:
            valor = valor_y
        valores.append(valor)
    return valores


def escribir_traza(traza: list, valores: list[int]) -> None:
    """Las primeras FILAS propuestas, una por fila."""
    filas = []
    for k in range(FILAS):
        temperatura, valor_y, delta, p, u = traza[k]
        filas.append([
            k + 1, f"{temperatura:.0f}", valor_y, rf"\({delta}\)",
            f"{p:.3f}", f"{u:.3f}", "sí" if u < p else "no", valores[k],
        ])
    escribir_tabla_latex(
        carpeta_tablas(10) / "traza.tex",
        ["Propuesta", r"\(T\)", r"\(f(y)\)", r"\(\Delta f\)",
         r"\(p\)", r"\(u\)", "¿Se acepta?", r"\(f(x)\)"],
        filas, alineacion="@{}crrrrrcr@{}", fuente=FUENTE)


def escribir_ejercicio(traza: list, valores: list[int]) -> dict:
    """Las propuestas del ejercicio de traza: el vecino propuesto y
    el número sorteado, una propuesta por columna."""
    desde, hasta = EJERCICIO
    assert len({traza[k - 1][0] for k in range(desde, hasta + 1)}) == 1
    cuales = range(desde, hasta + 1)
    filas = [
        [r"\(f(y)\)", *[traza[k - 1][1] for k in cuales]],
        [r"\(u\)", *[f"{traza[k - 1][4]:.3f}" for k in cuales]],
    ]
    escribir_tabla_latex(
        carpeta_tablas(10) / "ej_traza.tex",
        ["Propuesta", *map(str, cuales)], filas,
        alineacion="@{}l" + "r" * len(cuales) + "@{}", fuente=FUENTE)
    return {"EjTrazaDesde": desde, "EjTrazaHasta": hasta,
            "EjTrazaT": f"{traza[desde - 1][0]:g}",
            "EjTrazaActual": valores[desde - 2],
            "EjTrazaMejor": min(valores[:desde - 1])}


def dibujar_perfil(traza: list, valores: list[int], inicial: int) -> None:
    """Perfil de búsqueda de la corrida de la tabla: longitud del
    ciclo actual y del mejor después de cada propuesta, y temperatura
    (en gris, eje de la derecha)."""
    estilo_libro()
    figura, ejes = crear_figura(0.9, 0.5)
    actual = [inicial, *valores]
    mejor = list(accumulate(actual, min))
    propuestas = range(len(actual))
    derecha = ejes.twinx()
    derecha.step(propuestas[1:], [fila[0] for fila in traza], "-",
                 where="pre", color="0.6", linewidth=0.8)
    derecha.set_ylim(0, 1.6 * T_CERO)
    derecha.set_ylabel("Temperatura", color="0.4")
    derecha.tick_params(axis="y", colors="0.4")
    derecha.spines["right"].set_visible(True)
    derecha.spines["right"].set_color("0.6")
    ejes.step(propuestas, actual, "-", where="post", color="black",
              linewidth=0.6, label="Ciclo actual")
    ejes.step(propuestas, mejor, "--", where="post", color="black",
              linewidth=1.0, label="Mejor ciclo")
    ejes.set_zorder(derecha.get_zorder() + 1)
    ejes.patch.set_visible(False)
    ejes.set_xlim(0, len(valores))
    ejes.set_xlabel("Propuestas")
    ejes.set_ylabel("Longitud (km)")
    ejes.legend(frameon=False, loc="upper right")
    guardar_figura(figura, carpeta_figuras(10) / "perfil_ciudades.pdf")


def mejoras(valores: list[int], inicial: int) -> list[tuple[int, int]]:
    """(propuesta, valor) cada vez que mejora el mejor valor."""
    hitos, mejor = [], inicial
    for k, valor in enumerate(valores, start=1):
        if valor < mejor:
            hitos.append((k, valor))
            mejor = valor
    return hitos


def cifras_de_la_traza(traza, valores, propuestos, nombres) -> dict:
    """Lo que el texto cuenta de la corrida de la tabla."""
    subida = next(k for k, fila in enumerate(traza)
                  if fila[2] > 0 and fila[4] < fila[3])
    salen, entran = aristas_cambiadas(*propuestos[subida])
    return {
        "TrazaFilas": FILAS,
        "TrazaSubida": subida + 1,
        "TrazaSubidaKm": traza[subida][2],
        "TrazaSubidaP": f"{traza[subida][3]:.3f}",
        "TrazaSubidaU": f"{traza[subida][4]:.3f}",
        "TrazaSalen": texto_aristas(salen, nombres),
        "TrazaEntran": texto_aristas(entran, nombres),
        "TrazaFinFilas": valores[FILAS - 1],
        "TrazaSubidas": sum(1 for fila in traza
                            if fila[2] > 0 and fila[4] < fila[3]),
    }


def cifras_del_perfil(traza, valores, optimo: int) -> dict:
    """Lo que el texto lee en el perfil de la corrida de la tabla."""
    subidas = [k for k, fila in enumerate(traza, start=1)
               if fila[2] > 0 and fila[4] < fila[3]]
    mitad = len(traza) // 2
    ultima = subidas[-1]
    salidas = sum(1 for antes, despues in zip(valores, valores[1:])
                  if antes == optimo < despues)
    return {
        "PerfilMitad": mitad,
        "PerfilSubidasAntes": sum(1 for k in subidas if k <= mitad),
        "PerfilSubidasDespues": sum(1 for k in subidas if k > mitad),
        "PerfilTAntes": f"{traza[mitad - 1][0]:.0f}",
        "PerfilTMitad": f"{traza[mitad][0]:.0f}",
        "PerfilUltimaSubida": ultima,
        "PerfilUltimaSubidaKm": traza[ultima - 1][2],
        "PerfilUltimaSubidaT": f"{traza[ultima - 1][0]:.0f}",
        "PerfilSalidas": salidas,
        "PerfilEnOptimo": valores.count(optimo),
    }


def main() -> None:
    nombres, _, c = ciudades_ecuador()
    _, optimo = held_karp(c)
    t = ciclo_inicial(c)
    inicial = longitud_ciclo(t, c)
    assert es_optimo_local(t, vecindad_2opt(c))
    deltas = empeoramientos(t, c)
    dibujar_aceptacion(deltas)
    subidas = [d for d in deltas if d > 0]
    mediana = statistics.median_low(deltas)
    cifras: dict[str, object] = {
        "InicialKm": inicial,
        "Optimo": optimo,
        "Vecinos": len(deltas),
        "Iguales": deltas.count(0),
        "SubidaMenor": subidas[0],
        "SubidaMediana": mediana,
        "SubidaMayor": subidas[-1],
        "TCero": f"{T_CERO:.0f}",
        "Beta": f"{BETA}",
        "Largo": len(deltas),
        "Niveles": NIVELES,
        "Propuestas": len(deltas) * NIVELES,
        "TFinal": f"{T_CERO * BETA ** (NIVELES - 1):.1f}",
        "Semilla": SEMILLA,
        "Corridas": CORRIDAS,
    }
    for temperatura, nombre in zip(TEMPERATURAS,
                                   ("Alta", "Media", "Baja")):
        p = [probabilidad_de_aceptar(d, temperatura) for d in deltas]
        cifras[f"T{nombre}"] = temperatura
        menor = probabilidad_de_aceptar(subidas[0], temperatura)
        cifras[f"ProbMenor{nombre}"] = f"{menor:.2f}"
        cifras[f"ProbMediana{nombre}"] = (
            f"{probabilidad_de_aceptar(mediana, temperatura):.2f}")
        cifras[f"Moverse{nombre}"] = f"{sum(p) / len(p):.2f}"
    mejor, traza, propuestos = corrida(t, c, SEMILLA)
    valores = actuales(traza, inicial)
    escribir_traza(traza, valores)
    dibujar_perfil(traza, valores, inicial)
    datos = cifras_de_la_traza(traza, valores, propuestos, nombres)
    datos["TrazaMaximo"] = max(valores)
    datos["TrazaFinal"] = valores[-1]
    hitos = mejoras(valores, inicial)
    textos = [f"{valor} en la {k}" for k, valor in hitos]
    datos["TrazaHitos"] = ", ".join(textos[:-1]) + " y " + textos[-1]
    datos["TrazaLlegada"] = hitos[-1][0]
    datos["TrazaMejor"] = mejor
    cifras.update(datos)
    cifras.update(cifras_del_perfil(traza, valores, optimo))
    cifras.update(escribir_ejercicio(traza, valores))
    cifras["SubidaPromedio"] = f"{statistics.fmean(subidas):.0f}"
    finales = [corrida(t, c, s)[0] for s in range(1, CORRIDAS + 1)]
    cifras["Exito"] = f"{100 * finales.count(optimo) / CORRIDAS:.1f}"
    cifras["Peor"] = max(finales)
    # macros \cifraRec...: el prefijo evita choques con otros capítulos
    cifras = {f"Rec{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(10) / "ciudades_cifras.tex",
                          cifras, decimales=3, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
