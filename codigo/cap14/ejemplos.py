"""Ejemplos a mano del capítulo 14.

Ejemplo 14.1 (sección 14.1): un centro de distribución para Quito,
Guayaquil, Cuenca y Puyo. Las coordenadas de las nueve ciudades se
pasan a kilómetros desde el punto (80 grados O, 3 grados S) con una
proyección equirectangular y se redondean a enteros. Tres partículas,
que parten de Quevedo, Machala y Loja, hacen dos iteraciones del
Algoritmo 14.1 con omega = OMEGA y phi1 = phi2 = PHI; los números al
azar se redondean a dos decimales para que la traza se pueda seguir
con una calculadora.

Sección 14.2: la regla del menor valor de posición, en el texto.

Ejemplo 14.2 (sección 14.3): la primera iteración del MAX-MIN Ant
System con dos hormigas en el ejemplo de cinco ciudades del capítulo
1, y las probabilidades desde A en la segunda iteración.

Genera:

- tablas/cap14/ciudades.tex: coordenadas de las nueve ciudades y f;
- tablas/cap14/pso_traza.tex: la traza del Ejemplo 14.1;
- tablas/cap14/hormigas.tex: los sorteos de las dos hormigas;
- tablas/cap14/ejemplos_cifras.tex: las cifras que cita el texto;
- figuras/cap14/pso_mano.pdf: el mapa del Ejemplo 14.1.

Uso, desde la carpeta codigo/:  python -m cap14.ejemplos
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np

from cap12.ejemplo_mdp import enumerar
from mh.enjambre import menor_valor_de_posicion, pso
from mh.experimentos import (
    escribir_cifras_latex,
    escribir_tabla_latex,
    gap,
)
from mh.graficos import ANCHO_TEXTO_CM, CM, estilo_libro, guardar_figura
from mh.grafos import leer_red
from mh.hormigas import limites, mmas, probabilidades, visibilidad
from mh.instancias import leer_tsplib
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas
from mh.trayectorias import por_iteraciones
from mh.tsp import longitud_ciclo, vecino_mas_cercano
from mh.ubicacion import TOLERANCIA, costo, paso_weiszfeld, weiszfeld

# --- Ejemplo 14.1 -----------------------------------------------------
RADIO = 6371.0  # radio medio de la Tierra, km
LON0, LAT0, LAT_MEDIA = -80.0, -3.0, -1.5
DEMANDA = ["Quito", "Guayaquil", "Cuenca", "Puyo"]
INICIALES = ["Quevedo", "Machala", "Loja"]
OMEGA, PHI = 0.7, 1.5
SEMILLA_PSO = 1
ITERACIONES = 2
INFERIOR, SUPERIOR = [0.0, -150.0], [250.0, 350.0]
TOLERANCIA_FINA = 1e-10  # para el óptimo exacto
DESPLAZAMIENTOS = {"Machala": (-4, -10)}  # rótulos en la figura (pt)

# --- Sección 14.2 -----------------------------------------------------
POSICION_SPV = [0.8, -0.3, 1.2, 0.1, -1.0]

# --- Ejemplo 14.2 -----------------------------------------------------
RUTA_TSP5 = INSTANCIAS / "libro" / "tsp5_cap01.tsp"
HORMIGAS, ALFA, BETA, RHO = 2, 1.0, 2.0, 0.5
SEMILLA_ACO = 1
INICIO = 0  # todas las hormigas salen de A, el centro de distribución

FUENTE = (f"cap14/ejemplos.py, semillas {SEMILLA_PSO} (PSO) y "
          f"{SEMILLA_ACO} (hormigas)")


# ---------------------------------------------------------------------
# Ejemplo 14.1: PSO a mano
# ---------------------------------------------------------------------

def coordenadas_km() -> dict[str, tuple[int, int]]:
    """(x, y) en km de las nueve ciudades, redondeadas a enteros."""
    red = leer_red(INSTANCIAS / "libro" / "ecuador9.red")
    escala = math.cos(math.radians(LAT_MEDIA))
    km = {}
    for nombre, (lat, lon) in zip(red.nombres, red.coordenadas):
        x = RADIO * math.radians(lon - LON0) * escala
        y = RADIO * math.radians(lat - LAT0)
        km[nombre] = (round(x), round(y))
    return km


def datos_pso() -> tuple[dict, np.ndarray, np.ndarray]:
    """Coordenadas, puntos de demanda y pesos (todos 1)."""
    km = coordenadas_km()
    puntos = np.array([km[c] for c in DEMANDA], dtype=float)
    return km, puntos, np.ones(len(DEMANDA))


def cruce_de_diagonales(a: Sequence[float], b: Sequence[float],
                        c: Sequence[float], d: Sequence[float]
                        ) -> np.ndarray:
    """Punto de cruce de los segmentos ac y bd (las diagonales del
    cuadrilátero convexo abcd)."""
    a, b, c, d = (np.asarray(p, dtype=float) for p in (a, b, c, d))
    # a + s (c - a) = b + t (d - b): un sistema de 2 x 2 en s y t
    s, _ = np.linalg.solve(np.column_stack([c - a, b - d]), b - a)
    return a + s * (c - a)


def optimo_exacto(puntos: np.ndarray, pesos: np.ndarray) -> np.ndarray:
    """Weiszfeld con una tolerancia muy fina."""
    return weiszfeld(puntos, pesos, tolerancia=TOLERANCIA_FINA,
                     max_pasos=100_000)


def traza_pso() -> tuple[list[dict], np.ndarray, np.ndarray]:
    """Las dos iteraciones del Ejemplo 14.1. Devuelve la traza, las
    posiciones iniciales y sus valores."""
    km, puntos, pesos = datos_pso()
    inicial = np.array([km[c] for c in INICIALES], dtype=float)
    rng = np.random.default_rng(SEMILLA_PSO)
    traza: list[dict] = []
    pso(lambda z: costo(z, puntos, pesos), INFERIOR, SUPERIOR,
        len(INICIALES), por_iteraciones(ITERACIONES), rng,
        omega=OMEGA, phi1=PHI, phi2=PHI, inicial=inicial,
        sortear=lambda forma: np.round(rng.random(forma), 2),
        traza=traza)
    valores = np.array([costo(x, puntos, pesos) for x in inicial])
    return traza, inicial, valores


def par(v: Sequence[float], decimales: int = 1) -> str:
    """Un vector de dos componentes en modo matemático."""
    a, b = (f"{float(c):.{decimales}f}" for c in v)
    return rf"$({a},\ {b})$"


def filas_traza_pso() -> list[list]:
    """Iteración 0 (las ciudades de partida) y las dos siguientes."""
    traza, inicial, valores = traza_pso()
    filas = [[0, i + 1, "--", "--", par((0, 0), 0), par(x, 0),
              f"{fx:.1f}", f"{fx:.1f}"]
             for i, (x, fx) in enumerate(zip(inicial, valores))]
    for k, t in enumerate(traza, start=1):
        for i in range(len(INICIALES)):
            filas.append([k, i + 1, par(t["u1"][i], 2),
                          par(t["u2"][i], 2), par(t["v"][i]),
                          par(t["x"][i]), f"{t['fx'][i]:.1f}",
                          f"{t['fb'][i]:.1f}"])
    return filas


def filas_ciudades() -> list[list]:
    """Las nueve ciudades, de norte a sur, con f en cada una."""
    km, puntos, pesos = datos_pso()
    filas = []
    for c in sorted(km, key=lambda c: -km[c][1]):
        valor = costo(np.array(km[c], dtype=float), puntos, pesos)
        marca = r"$^{*}$" if c in DEMANDA else ""
        x, y = (f"\\({v}\\)" for v in km[c])  # signo menos matemático
        filas.append([c + marca, x, y, f"{valor:.1f}"])
    return filas


def cifras_pso() -> dict:
    """Cifras del Ejemplo 14.1 y del paso de Weiszfeld."""
    km, puntos, pesos = datos_pso()
    traza, inicial, valores = traza_pso()
    q, g, c, p = (km[n] for n in DEMANDA)
    cruce = cruce_de_diagonales(q, p, c, g)
    optimo = optimo_exacto(puntos, pesos)
    assert np.allclose(cruce, optimo, atol=1e-6)
    rio = np.array(km["Riobamba"], dtype=float)
    centroide = puntos.mean(axis=0)
    pasos = [paso_weiszfeld(centroide, puntos, pesos)]
    while math.dist(pasos[-1], pasos[-2] if len(pasos) > 1
                    else centroide) >= TOLERANCIA:
        pasos.append(paso_weiszfeld(pasos[-1], puntos, pesos))
    optimo_f = costo(optimo, puntos, pesos)
    primero = traza[0]
    i_g = int(np.argmin(valores))  # la mejor posición inicial
    u2 = primero["u2"][1]
    cifras = {
        "Omega": f"{OMEGA:g}", "Phi": f"{PHI:g}",
        "Semilla": SEMILLA_PSO, "Iteraciones": ITERACIONES,
        # la caja X del ejemplo
        "CajaXInf": f"{INFERIOR[0]:g}", "CajaXSup": f"{SUPERIOR[0]:g}",
        "CajaYInf": f"{INFERIOR[1]:g}", "CajaYSup": f"{SUPERIOR[1]:g}",
        "CruceX": f"{cruce[0]:.2f}", "CruceY": f"{cruce[1]:.2f}",
        "OptimoF": f"{optimo_f:.2f}",
        "RiobambaF": f"{costo(rio, puntos, pesos):.1f}",
        "RiobambaDist": f"{math.dist(rio, optimo):.1f}",
        "GInicial": INICIALES[i_g],
        "GInicialF": f"{valores[i_g]:.1f}",
        # la velocidad de la partícula 2 en la iteración 1
        "DosUUnoX": f"{u2[0]:.2f}", "DosUUnoY": f"{u2[1]:.2f}",
        "DosDifX": f"{inicial[i_g][0] - inicial[1][0]:.0f}",
        "DosDifY": f"{inicial[i_g][1] - inicial[1][1]:.0f}",
        "DosVX": f"{primero['v'][1][0]:.1f}",
        "DosVY": f"{primero['v'][1][1]:.1f}",
        "DosX": f"{primero['x'][1][0]:.1f}",
        "DosY": f"{primero['x'][1][1]:.1f}",
        "CentroideX": f"{centroide[0]:.2f}",
        "CentroideY": f"{centroide[1]:.2f}",
        "CentroideF": f"{costo(centroide, puntos, pesos):.2f}",
        "WeisUnoX": f"{pasos[0][0]:.2f}",
        "WeisUnoY": f"{pasos[0][1]:.2f}",
        "WeisUnoF": f"{costo(pasos[0], puntos, pesos):.2f}",
        "WeisPasos": len(pasos),
    }
    for k, t in enumerate(traza, start=1):
        mejor = int(np.argmin(t["fb"]))
        nombre = ["Uno", "Dos"][k - 1]
        cifras[f"G{nombre}F"] = f"{t['fb'][mejor]:.1f}"
        cifras[f"G{nombre}Particula"] = mejor + 1
        cifras[f"G{nombre}Gap"] = f"{gap(t['fb'][mejor], optimo_f):.1f}"
    return cifras


def dibujar_pso() -> None:
    """Mapa del Ejemplo 14.1: curvas de nivel de f, las diagonales, el
    óptimo y el recorrido de las tres partículas."""
    km, puntos, pesos = datos_pso()
    traza, inicial, _ = traza_pso()
    optimo = optimo_exacto(puntos, pesos)
    estilo_libro()
    ancho = 0.56 * ANCHO_TEXTO_CM * CM
    figura, ejes = plt.subplots(figsize=(ancho, 1.45 * ancho))
    xs = np.linspace(-20, 260, 141)
    ys = np.linspace(-140, 360, 251)
    malla = np.array([[costo(np.array([x, y]), puntos, pesos)
                       for x in xs] for y in ys])
    curvas = ejes.contour(xs, ys, malla, levels=[550, 600, 700, 800,
                                                 900, 1000],
                          colors="0.75", linewidths=0.5)
    ejes.clabel(curvas, fontsize=5.5, fmt="%d")
    q, g, c, p = (km[n] for n in DEMANDA)
    for a, b in ((q, c), (p, g)):
        ejes.plot([a[0], b[0]], [a[1], b[1]], "--", color="0.5",
                  linewidth=0.6)
    for nombre, (x, y) in km.items():
        marca = "s" if nombre in DEMANDA else "o"
        ejes.plot(x, y, marca, color="black", markersize=3.2,
                  markerfacecolor="black" if marca == "s" else "white")
        ejes.annotate(nombre, (x, y), xytext=DESPLAZAMIENTOS.get(
            nombre, (3, 2)), textcoords="offset points", fontsize=6.5)
    ejes.plot(*optimo, "*", color="black", markersize=7)
    recorridos = np.stack([inicial] + [t["x"] for t in traza])
    for i in range(len(INICIALES)):
        r = recorridos[:, i, :]
        for k in range(len(r) - 1):
            ejes.annotate("", xy=r[k + 1], xytext=r[k],
                          arrowprops={"arrowstyle": "->", "lw": 0.8,
                                      "color": "black",
                                      "shrinkA": 2, "shrinkB": 1})
        ejes.plot(r[1:, 0], r[1:, 1], "x", color="black", markersize=3)
        for k in range(1, len(r)):
            ejes.annotate(f"{i + 1}.{k}", r[k], xytext=(3, -7),
                          textcoords="offset points", fontsize=6)
    ejes.set_xlim(-20, 260)
    ejes.set_ylim(-140, 360)
    ejes.set_aspect("equal")
    ejes.set_xlabel("$x$ (km)")
    ejes.set_ylabel("$y$ (km)")
    guardar_figura(figura, carpeta_figuras(14) / "pso_mano.pdf")


# ---------------------------------------------------------------------
# Ejemplo 14.2: MAX-MIN Ant System a mano
# ---------------------------------------------------------------------

def letra(ciudad: int) -> str:
    """0 -> A, 1 -> B, ..."""
    return chr(ord("A") + ciudad)


def letras(ciclo: Sequence[int]) -> str:
    """[0, 3, 1] -> A-D-B-A, como en el capítulo 1: cada ciudad en
    modo matemático."""
    nombres = [rf"\({letra(c)}\)" for c in ciclo]
    return "-".join(nombres + nombres[:1])


def traza_hormigas(iteraciones: int = 1) -> list[dict]:
    """La traza de ``mmas`` en el Ejemplo 14.2: en cada iteración, los
    pasos sorteados de cada hormiga, sus ciclos, el mejor, los límites
    y la feromona."""
    d = leer_tsplib(RUTA_TSP5).distancias
    traza: list[dict] = []
    mmas(d, HORMIGAS, por_iteraciones(iteraciones),
         random.Random(SEMILLA_ACO), ALFA, BETA, RHO, inicio=INICIO,
         traza=traza)
    return traza


def filas_hormigas() -> list[list]:
    """Una fila por sorteo: hormiga, ciudad actual, probabilidad de
    cada ciudad libre, u y ciudad elegida."""
    filas = []
    for h, propios in enumerate(traza_hormigas()[0]["pasos"], start=1):
        for i, libres, probs, u, j in propios:
            celdas = ["--"] * 5
            for ciudad, prob in zip(libres, probs):
                celdas[ciudad] = f"{prob:.3f}"
            filas.append([h, rf"\({letra(i)}\)", *celdas, f"{u:.3f}",
                          rf"\({letra(j)}\)"])
    return filas


def cifras_hormigas() -> dict:
    """Cifras del Ejemplo 14.2."""
    d = leer_tsplib(RUTA_TSP5).distancias
    n = len(d)
    vmc = vecino_mas_cercano(d)
    largo_vmc = longitud_ciclo(vmc, d)
    primera = traza_hormigas()[0]
    pasos = primera["pasos"]
    ciclos = [c for c, _ in primera["ciclos"]]
    _, _, _, u_uno, _ = pasos[0][0]  # primer sorteo de la hormiga 1
    _, libres_b, probs_b, _, elegida_b = pasos[0][1]  # desde B
    largos = [longitud_ciclo(c, d) for c in ciclos]
    tau_min, tau_max = primera["limites"]
    assert (tau_min, tau_max) == limites(min(largos), RHO, n)
    tau = primera["tau"]
    mejor, valor = primera["mejor"]
    en_ciclo = {frozenset((mejor[k], mejor[(k + 1) % n]))
                for k in range(n)}
    dentro = {tau[i][j] for i in range(n) for j in range(i + 1, n)
              if frozenset((i, j)) in en_ciclo}
    fuera = {tau[i][j] for i in range(n) for j in range(i + 1, n)
             if frozenset((i, j)) not in en_ciclo}
    assert len(dentro) == 1 and len(fuera) == 1
    libres = list(range(1, n))
    antes = probabilidades(0, libres, [[1.0] * n] * n, visibilidad(d),
                           ALFA, BETA)
    despues = probabilidades(0, libres, tau, visibilidad(d), ALFA, BETA)
    cifras = {
        "Rho": f"{RHO:g}", "Alfa": f"{ALFA:g}", "Beta": f"{BETA:g}",
        "Semilla": SEMILLA_ACO, "Hormigas": HORMIGAS,
        "Vmc": letras(vmc), "VmcL": largo_vmc,
        "TauCero": f"{1 / (RHO * largo_vmc):.4f}",
        "TauMax": f"{tau_max:.4f}", "TauMin": f"{tau_min:.4f}",
        "TauDentro": f"{dentro.pop():.4f}",
        "TauFuera": f"{fuera.pop():.4f}",
        "HUno": letras(ciclos[0]), "HUnoL": largos[0],
        "HDos": letras(ciclos[1]), "HDosL": largos[1],
        "MejorIt": letras(mejor), "MejorItL": round(valor),
        "HUnoU": f"{u_uno:.3f}",
        "HUnoDesdeB": f"{probs_b[libres_b.index(elegida_b)]:.3f}",
        "HUnoDesdeBVa": rf"\({letra(elegida_b)}\)",
    }
    for ciudad, p0, p1 in zip(libres, antes, despues):
        cifras[f"Antes{letra(ciudad)}"] = f"{p0:.3f}"
        cifras[f"Despues{letra(ciudad)}"] = f"{p1:.3f}"
    return cifras


# ---------------------------------------------------------------------
# Salidas
# ---------------------------------------------------------------------

def main() -> None:
    """Escribe las tablas, la figura y las cifras."""
    tablas = carpeta_tablas(14)
    escribir_tabla_latex(
        tablas / "ciudades.tex",
        ["Ciudad", "$x$ (km)", "$y$ (km)", "$f$ (km)"],
        filas_ciudades(), alineacion="@{}lrrr@{}", fuente=FUENTE)
    escribir_tabla_latex(
        tablas / "pso_traza.tex",
        ["$t$", "$i$", r"$\mathbf{U}_1$", r"$\mathbf{U}_2$",
         r"$\mathbf{v}_i$", r"$\mathbf{x}_i$", r"$f(\mathbf{x}_i)$",
         r"$f(\mathbf{b}_i)$"],
        filas_traza_pso(), alineacion="@{}ccccccrr@{}",
        fuente=FUENTE)
    escribir_tabla_latex(
        tablas / "hormigas.tex",
        ["Hormiga", "Desde", *(rf"\({c}\)" for c in "ABCDE"), "$u$",
         "Va a"],
        filas_hormigas(), alineacion="@{}cccccccrc@{}", fuente=FUENTE,
        encabezado_superior=(
            r" & & \multicolumn{5}{c}{Probabilidad de ir a} & & \\"
            r" \cmidrule(lr){3-7}"))
    dibujar_pso()
    cifras = cifras_pso()
    cifras |= {f"Aco{k}": v for k, v in cifras_hormigas().items()}
    orden = menor_valor_de_posicion(POSICION_SPV)
    cifras["SpvOrden"] = enumerar([str(j + 1) for j in orden])
    cifras = {f"PsoEj{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(tablas / "ejemplos_cifras.tex", cifras,
                          fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")
    for fila in filas_traza_pso():
        print(fila)
    for fila in filas_hormigas():
        print(fila)


if __name__ == "__main__":
    main()
