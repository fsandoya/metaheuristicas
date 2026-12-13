"""Ejemplo de la sección 15.1: la partición de conjuntos combina las
rutas de tres soluciones del CVRP de diez clientes.

Las tres soluciones, A, B y C, salen de PASOS pasos de destrucción y
reparación como los de la sección 9.4: se quitan tres clientes al azar
(``quitar_al_azar``) y se reinsertan con la inserción voraz o con la
de arrepentimiento, con probabilidad 1/2 cada una. Los pasos pares
parten del óptimo local del VND (Ejemplo 7.4); el paso impar t,
del barrido que empieza en la posición t mód 10. Se guardan las
soluciones distintas y no óptimas en el orden en que aparecen, y se
toman las de las posiciones ELEGIDAS (contando desde 0), escogidas
para el ejemplo porque la partición mejora a las tres.

Genera:

- tablas/cap15/ejemplo_rutas.tex: las rutas de R' (las de A, B y C),
  su costo, de qué solución vienen y cuáles elige la partición;
- tablas/cap15/ejemplo_cifras.tex: las cifras que cita el texto.

Uso, desde la carpeta codigo/:  python -m cap15.ejemplo_particion
"""

from __future__ import annotations

from cap07.ejemplo_vecindades import rutas_texto
from cap09.ejemplo_lns import instancia, optimo_local_vnd
from mh.aleatorio import crear_generador
from mh.busqueda_local import TOLERANCIA
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.instancias import InstanciaCVRP
from mh.matheuristica import (
    ConjuntoRutas,
    guardar_rutas,
    particion_conjuntos,
)
from mh.rutas import carpeta_tablas
from mh.vrp import (
    Rutas,
    barrido,
    costo_solucion,
    cvrp_exacto,
    es_factible,
    insercion_arrepentimiento,
    insercion_voraz,
    quitar_al_azar,
)

PASOS = 400
SEMILLA = 1
QUITA = 3  # clientes que quita cada paso
ELEGIDAS = {"A": 15, "B": 19, "C": 24}
FUENTE = f"cap15/ejemplo_particion.py (semilla {SEMILLA})"


def soluciones_lns(inst: InstanciaCVRP, optimo: float) -> list[Rutas]:
    """Soluciones distintas y no óptimas de los PASOS pasos, en el
    orden en que aparecen."""
    d = inst.distancias.tolist()
    rng = crear_generador(SEMILLA)
    local = optimo_local_vnd(inst)
    barridos = [barrido(inst, k) for k in range(10)]
    vistas: dict[frozenset, Rutas] = {}
    for paso in range(PASOS):
        x = local if paso % 2 == 0 else barridos[paso % 10]
        parcial, libres = quitar_al_azar(x, QUITA, rng)
        if rng.random() < 0.5:
            y = insercion_voraz(parcial, libres, inst)
        else:
            y = insercion_arrepentimiento(parcial, libres, inst)
        clave = frozenset(frozenset(r) for r in y)
        if (clave not in vistas
                and costo_solucion(y, d) > optimo + TOLERANCIA):
            vistas[clave] = y
    return list(vistas.values())


def particiones(conjunto: ConjuntoRutas,
                n: int) -> list[tuple[float, Rutas]]:
    """Todas las particiones de los clientes 1, ..., n con rutas de
    ``conjunto``, de la más barata a la más cara. Se enumeran como a
    mano: el cliente de menor número que falta debe estar en alguna
    ruta elegida, y se prueba cada ruta que lo contiene y no repite
    clientes; así cada partición aparece una sola vez."""
    todas: list[tuple[float, Rutas]] = []

    def extender(cubiertos: frozenset, elegidas: list) -> None:
        faltan = [i for i in range(1, n + 1) if i not in cubiertos]
        if not faltan:
            todas.append((sum(conjunto[c][0] for c in elegidas),
                          [conjunto[c][1] for c in elegidas]))
            return
        for clave in conjunto:
            if faltan[0] in clave and not clave & cubiertos:
                extender(cubiertos | clave, elegidas + [clave])

    extender(frozenset(), [])
    return sorted(todas, key=lambda par: par[0])


def tres_soluciones(inst: InstanciaCVRP,
                    optimo: float) -> dict[str, Rutas]:
    """Las soluciones A, B y C del ejemplo."""
    soluciones = soluciones_lns(inst, optimo)
    return {nombre: soluciones[k] for nombre, k in ELEGIDAS.items()}


def main() -> None:
    inst = instancia()
    d = inst.distancias.tolist()
    n = inst.num_clientes
    rutas_optimas, optimo, _ = cvrp_exacto(inst)
    soluciones = tres_soluciones(inst, optimo)
    conjunto: ConjuntoRutas = {}
    origen: dict[frozenset, list[str]] = {}
    for nombre, x in soluciones.items():
        assert es_factible(x, inst)
        guardar_rutas(conjunto, x, d)
        for ruta in x:
            origen.setdefault(frozenset(ruta), []).append(nombre)
    elegidas, valor = particion_conjuntos(conjunto, n)
    todas = particiones(conjunto, n)
    assert abs(todas[0][0] - valor) < 1e-6
    usadas = {frozenset(r) for r in elegidas}
    filas = [[rf"\(R_{{{j}}}\)", "-".join(map(str, [0, *ruta, 0])),
              costo, " y ".join(origen[c]),
              "sí" if c in usadas else ""]
             for j, (c, (costo, ruta)) in enumerate(conjunto.items(), 1)]
    escribir_tabla_latex(
        carpeta_tablas(15) / "ejemplo_rutas.tex",
        ["Columna", "Ruta", "Costo", "Viene de", "Elegida"], filas,
        alineacion="@{}clrcc@{}", decimales=1, fuente=FUENTE)
    # la suma de los costos redondeados de la tabla y el valor
    # redondeado difieren por el redondeo (leyenda de la Tabla 15.1)
    suma = sum(round(conjunto[frozenset(r)][0], 1) for r in elegidas)
    diferencia = abs(suma - round(valor, 1))
    cifras = {"Pasos": PASOS, "Quita": QUITA, "Rutas": len(conjunto),
              "Particiones": len(todas), "Valor": valor,
              "Diferencia": f"{diferencia:.1f}",
              "Elegidas": rutas_texto(elegidas), "Optimo": optimo,
              "OptimoRutas": rutas_texto(rutas_optimas)}
    for nombre, x in soluciones.items():
        cifras[f"Costo{nombre}"] = costo_solucion(x, d)
        cifras[f"Rutas{nombre}"] = rutas_texto(x)
    # macros \cifraSp...: el prefijo evita choques entre capítulos
    cifras = {f"Sp{clave}": v for clave, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(15) / "ejemplo_cifras.tex",
                          cifras, decimales=1, fuente=FUENTE)
    for clave, v in cifras.items():
        print(f"{clave}: {v}")
    for v, rutas in todas:
        print(f"partición {v:.2f}: {rutas_texto(rutas)}")


if __name__ == "__main__":
    main()
