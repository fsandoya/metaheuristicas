"""Ejemplo a mano del capítulo 11: una máquina con seis trabajos.

Son los datos del Ejercicio 10.10 (cap10/ejercicio_maquina.py): se
minimiza la tardanza ponderada con tiempos de preparación. La vecindad
intercambia dos trabajos (15 vecinos) y el atributo tabú es la pareja
intercambiada. La búsqueda parte de la secuencia 2, 1, 3, 6, 5, 4.

Genera, en tablas/cap11/:

- vecindad.tex: los 15 vecinos de la iteración de la aspiración;
- traza.tex: la búsqueda con la tenencia del ejemplo, hasta el óptimo;
- maquina_cifras.tex: las cifras que cita el texto (sin memoria, con
  tenencias cortas, con la penalización por frecuencia de la sección
  11.4 y desde las 720 secuencias).

No usa números al azar. Los trabajos se numeran desde 0 en el código y
desde 1 en las tablas.
Uso, desde la carpeta codigo/:  python -m cap11.ejemplo_maquina
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import permutations

from cap10.ejercicio_maquina import (
    ENTREGA,
    PESO,
    PREPARACION,
    PROCESO,
    REFERENCIA,
)
from mh.busqueda_local import Registro, descenso, es_optimo_local
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.flowshop import intercambiar
from mh.maquina import (
    tardanza_ponderada,
    terminaciones,
    vecindad_intercambio,
)
from mh.rutas import carpeta_tablas
from mh.tabu import Memoria, pareja_intercambiada, tabu
from mh.trayectorias import por_iteraciones

TENENCIA = 3  # la del ejemplo
CORTAS = (1, 2)  # tenencias con las que la búsqueda entra en un ciclo
LARGO = 40  # iteraciones para buscar ciclos y llegadas al óptimo
GAMMA = 1.0  # penalización por frecuencia (sección 11.4)
TENENCIA_LARGO_PLAZO = 2
ITERACIONES_720 = 20  # iteraciones desde cada una de las secuencias
FUENTE = "cap11/ejemplo_maquina.py"


def evaluar(secuencia: Sequence[int]) -> float:
    """Tardanza ponderada con los tiempos de preparación."""
    return tardanza_ponderada(secuencia, PROCESO, ENTREGA, PESO,
                              PREPARACION)


def inicial() -> list[int]:
    """La secuencia inicial, con los trabajos numerados desde 0."""
    return [j - 1 for j in REFERENCIA]


def texto(secuencia: Sequence[int]) -> str:
    """La secuencia con los trabajos numerados desde 1: 2, 5, 3."""
    return ", ".join(str(j + 1) for j in secuencia)


def pareja(secuencia: Sequence[int], m: tuple[int, int]) -> str:
    """Los dos trabajos que intercambia m, numerados desde 1."""
    a, b = sorted((secuencia[m[0]] + 1, secuencia[m[1]] + 1))
    return f"{a} y {b}"


def correr(tenencia: int, iteraciones: int, gamma: float = 0.0,
           x: Sequence[int] | None = None):
    """Una búsqueda tabú desde x (o desde la secuencia inicial).
    Devuelve el mejor valor, las secuencias visitadas (la primera es
    la inicial), el registro, las iteraciones con aspiración y la
    memoria."""
    x = list(x) if x is not None else inicial()
    registro, aspirados, memoria = Registro(), [], Memoria()
    _, mejor = tabu(x, evaluar(x), vecindad_intercambio(evaluar),
                    pareja_intercambiada, tenencia,
                    por_iteraciones(iteraciones), gamma=gamma,
                    memoria=memoria, registro=registro,
                    aspirados=aspirados)
    visitadas = [x]
    for _, m, _, _, _ in registro.pasos:
        visitadas.append(intercambiar(visitadas[-1], *m))
    return mejor, visitadas, registro, aspirados, memoria


def valores(registro: Registro) -> list[float]:
    """f después de cada iteración."""
    return [paso[3] for paso in registro.pasos]


def llegada(registro: Registro, optimo: float) -> int | None:
    """Primera iteración que alcanza el óptimo, o None."""
    return next((k for k, v in enumerate(valores(registro), start=1)
                 if abs(v - optimo) < 1e-9), None)


def periodo(visitadas: list[list[int]]) -> int | None:
    """Longitud del ciclo en el que termina la búsqueda: la menor
    distancia entre dos apariciones de la última secuencia."""
    ultima = visitadas[-1]
    antes = [k for k, s in enumerate(visitadas[:-1]) if s == ultima]
    return len(visitadas) - 1 - antes[-1] if antes else None


def filas_vecindad(k: int) -> tuple[list[list], dict]:
    """Los vecinos que se evalúan en la iteración k de la búsqueda con
    TENENCIA: trabajos, f, Δf y hasta qué iteración es tabú la pareja.
    El elegido va en negrita."""
    _, visitadas, _, _, memoria = correr(TENENCIA, k - 1)
    x, valor = visitadas[-1], evaluar(visitadas[-1])
    mejor = min(evaluar(s) for s in visitadas)
    vecindad = vecindad_intercambio(evaluar)
    filas, deltas, tabues, permitidos = [], [], [], []
    for m in vecindad.movimientos(x):
        delta = vecindad.delta(x, m)
        (atributo,), _ = pareja_intercambiada(x, m)
        es_tabu = memoria.es_tabu((atributo,), k)
        if not es_tabu or valor + delta < mejor - 1e-9:
            permitidos.append((delta, len(filas)))
        deltas.append(delta)
        tabues.append(es_tabu)
        filas.append([pareja(x, m), f"{valor + delta:.1f}",
                      rf"\({delta:+.1f}\)",
                      str(memoria.hasta[atributo]) if es_tabu else "--"])
    elegido = min(permitidos)[1]
    trabajos, f_vecino, _, hasta = filas[elegido]
    filas[elegido] = [rf"\textbf{{{trabajos}}}",
                      rf"\textbf{{{f_vecino}}}",
                      rf"\(\mathbf{{{deltas[elegido]:+.1f}}}\)",
                      rf"\textbf{{{hasta}}}"]
    libres = [d for d, t in zip(deltas, tabues) if not t]
    datos = {
        "VecK": k,
        "VecSecuencia": texto(x),
        "VecValor": f"{valor:.1f}",
        "VecMejorAntes": f"{mejor:.1f}",
        "VecTabues": sum(tabues),
        "VecMejoran": sum(1 for d in deltas if d < -1e-9),
        "VecElegidoTabu": "sí" if tabues[elegido] else "no",
        "VecMejorLibre": f"{valor + min(libres):.1f}",
        "VecMejorLibreDelta": f"{min(libres):+.1f}",
    }
    return filas, datos


def escribir_vecindad(k: int) -> dict:
    """La tabla de la vecindad, en dos mitades, una al lado de otra."""
    filas, datos = filas_vecindad(k)
    mitad = (len(filas) + 1) // 2
    vacia = [""] * 4
    dobles = [[*filas[i], *(filas[i + mitad] if i + mitad < len(filas)
                            else vacia)] for i in range(mitad)]
    columnas = ["Trabajos", r"\(f(y)\)", r"\(\Delta f\)", "Tabú hasta"]
    escribir_tabla_latex(
        carpeta_tablas(11) / "vecindad.tex", columnas * 2, dobles,
        alineacion="@{}crrc@{\\qquad}crrc@{}", fuente=FUENTE)
    return datos


def escribir_traza(optimo: float) -> dict:
    """La traza de la búsqueda con TENENCIA, hasta llegar al óptimo:
    una fila por iteración. Un asterisco marca la aspiración."""
    _, _, registro, _, _ = correr(TENENCIA, LARGO)
    total = llegada(registro, optimo)
    _, visitadas, registro, aspirados, _ = correr(TENENCIA, total)
    filas, mejor = [], evaluar(visitadas[0])
    recientes: list[str] = []
    for k, (_, m, delta, valor, _) in enumerate(registro.pasos, 1):
        x = visitadas[k - 1]
        recientes = [*recientes, pareja(x, m)][-TENENCIA:]
        mejor = min(mejor, valor)
        filas.append([
            f"{k}*" if k in aspirados else k, pareja(x, m),
            texto(visitadas[k]), f"{valor:.1f}", f"{mejor:.1f}",
            "; ".join(recientes)])
    escribir_tabla_latex(
        carpeta_tablas(11) / "traza.tex",
        [r"\(k\)", "Intercambio", r"Secuencia \(x\)", r"\(f(x)\)",
         r"\(f(\hat{x})\)", "Parejas tabú al terminar"],
        filas, alineacion="@{}cccrrl@{}", fuente=FUENTE)
    vals = valores(registro)
    peor = max(vals)
    asp = aspirados[0]
    return {
        "Tenencia": TENENCIA,
        "Llegada": total,
        "Evaluaciones": registro.evaluaciones,
        "Aspiraciones": len(aspirados),
        "AspK": asp,
        "AspPareja": pareja(visitadas[asp - 1],
                            registro.pasos[asp - 1][1]),
        "AspValor": f"{vals[asp - 1]:.1f}",
        "AspProhibida": next(
            k for k, paso in enumerate(registro.pasos, start=1)
            if pareja(visitadas[k - 1], paso[1])
            == pareja(visitadas[asp - 1], registro.pasos[asp - 1][1])),
        "RegresoK": next(k for k in range(2, total + 1)
                         if visitadas[k] == visitadas[1]),
        "RegresoTabuHasta": asp + TENENCIA,
        "Peor": f"{peor:.1f}",
        "PeorK": vals.index(peor) + 1,
        "Subidas": sum(1 for paso in registro.pasos if paso[2] > 1e-9),
        "Penultimo": f"{vals[-2]:.1f}",
    }


def frase(valores: Sequence[float]) -> str:
    """Los valores en una frase: 8, 16 y 19."""
    textos = [f"{v:g}" for v in valores]
    return ", ".join(textos[:-1]) + " y " + textos[-1]


def cifras_a_mano() -> dict:
    """El cálculo de f para la secuencia inicial: cuándo termina cada
    trabajo, cuáles se atrasan y sus productos de peso por tardanza."""
    x = inicial()
    c = terminaciones(x, PROCESO, PREPARACION)
    productos = {j: PESO[j] * max(0, c[j] - ENTREGA[j]) for j in x}
    atrasados = [j for j in x if productos[j] > 0]
    uno, dos = x[0], x[1]
    espera = PREPARACION[uno][dos]
    return {
        "ManoPrimero": uno + 1,
        "ManoSegundo": dos + 1,
        "ManoPreparacion": espera,
        "ManoCuenta": f"{c[uno]} + {espera} + {PROCESO[dos]} = {c[dos]}",
        "ManoTerminan": frase([c[j] for j in x]),
        "ManoAtrasados": frase([j + 1 for j in atrasados]),
        "ManoSuma": " + ".join(f"{productos[j]:g}" for j in atrasados),
    }


def cifras_sin_memoria() -> dict:
    """El descenso y la búsqueda con tenencia 0: dos secuencias que se
    alternan."""
    x = inicial()
    registro = Registro()
    local, valor = descenso(x, evaluar(x), vecindad_intercambio(evaluar),
                            "mejor", registro)
    _, visitadas, reg, _, _ = correr(0, LARGO)
    assert periodo(visitadas) == 2
    assert visitadas[1] == local
    return {
        "Inicial": texto(x),
        "InicialValor": f"{evaluar(x):g}",
        "Local": texto(local),
        "LocalValor": f"{valor:.1f}",
        "LocalPasos": len(registro.pasos),
        "LocalPareja": pareja(x, registro.pasos[0][1]),
        "Otra": texto(visitadas[2]),
        "OtraValor": f"{valores(reg)[1]:.1f}",
        "OtraPareja": pareja(visitadas[1], reg.pasos[1][1]),
        "OtraSube": f"{valores(reg)[1] - valores(reg)[0]:.1f}",
    }


def cifras_tenencias(optimo: float) -> dict:
    """Con las tenencias cortas la búsqueda repite un ciclo; con la
    penalización por frecuencia sale de él."""
    cifras: dict[str, object] = {}
    ciclos = set()
    for tenencia in CORTAS:
        mejor, visitadas, registro, _, _ = correr(tenencia, LARGO)
        assert llegada(registro, optimo) is None
        ciclos.add((periodo(visitadas), f"{mejor:.1f}"))
    assert len(ciclos) == 1  # el mismo ciclo con todas las cortas
    largo_ciclo, mejor_ciclo = ciclos.pop()
    _, _, registro, _, _ = correr(TENENCIA_LARGO_PLAZO, LARGO, GAMMA)
    cifras |= {
        "CortasCiclo": largo_ciclo,
        "CortasMejor": mejor_ciclo,
        "FrecTenencia": TENENCIA_LARGO_PLAZO,
        "FrecGamma": f"{GAMMA:g}",
        "FrecLlegada": llegada(registro, optimo),
    }
    return cifras


def cifras_720(todas: dict, optimo: float) -> dict:
    """Desde cuántas secuencias iniciales llegan al óptimo el descenso
    y la búsqueda tabú con ITERACIONES_720 iteraciones."""
    vecindad = vecindad_intercambio(evaluar)
    con_descenso = con_tabu = 0
    for s, valor in todas.items():
        _, local = descenso(list(s), valor, vecindad, "mejor")
        con_descenso += abs(local - optimo) < 1e-9
        mejor, *_ = correr(TENENCIA, ITERACIONES_720, x=s)
        con_tabu += abs(mejor - optimo) < 1e-9
    return {
        "TodasDescenso": con_descenso,
        "TodasTabu": con_tabu,
        "TodasIteraciones": ITERACIONES_720,
        "TodasDescensoPct": f"{100 * con_descenso / len(todas):.0f}",
        "TodasTabuPct": f"{100 * con_tabu / len(todas):.0f}",
    }


def main() -> None:
    n = len(PROCESO)
    todas = {s: evaluar(s) for s in permutations(range(n))}
    optimo = min(todas.values())
    mejores = [s for s, v in todas.items() if abs(v - optimo) < 1e-9]
    assert len(mejores) == 1
    vecindad = vecindad_intercambio(evaluar)
    cifras: dict[str, object] = {
        "Trabajos": n,
        "Secuencias": len(todas),
        "Vecinos": n * (n - 1) // 2,
        "Optimo": f"{optimo:.1f}",
        "OptimoSecuencia": texto(mejores[0]),
        "Locales": sum(1 for s in todas
                       if es_optimo_local(list(s), vecindad)),
    }
    cifras |= cifras_a_mano()
    cifras |= cifras_sin_memoria()
    traza = escribir_traza(optimo)
    cifras |= traza
    cifras |= escribir_vecindad(traza["AspK"])
    cifras |= cifras_tenencias(optimo)
    cifras |= cifras_720(todas, optimo)
    # macros \cifraTabMaq...: el prefijo evita choques entre capítulos
    cifras = {f"TabMaq{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(11) / "maquina_cifras.tex",
                          cifras, decimales=1, fuente=FUENTE)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
