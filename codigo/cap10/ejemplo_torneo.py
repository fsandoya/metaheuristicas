"""Los cinco movimientos del torneo itinerante (sección 10.5).

Dos ejemplos con las distancias del cuadro del MTOP:

1. Seis equipos, con sedes entre las nueve ciudades de la Tabla 4.2
   (Quito, Guayaquil, Cuenca, Loja, Machala y Riobamba). A un
   calendario sin violaciones, el mejor de una corrida corta del
   recocido con la semilla SEMILLA, se le aplica un movimiento de
   cada tipo. Genera tablas/cap10/mov_inicio.tex y una tabla por
   movimiento (mov_localias.tex, etc.), con las celdas que cambian en
   negrita.
2. Cuatro equipos (los del Ejemplo 4.9). Se revisan los 5760
   calendarios de doble vuelta: cuántos vecinos distintos da cada
   conjunto de movimientos, en cuántos grupos de calendarios
   conectados entre sí divide al conjunto y cuántos óptimos locales
   deja. Genera tablas/cap10/alcance.tex.

Las cifras que cita el texto van a tablas/cap10/torneo_cifras.tex.
Uso, desde la carpeta codigo/:  python -m cap10.ejemplo_torneo
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from cap04.datos import distancias_mtop, ejemplos
from cap04.ejemplo_torneo import calendarios
from mh.aleatorio import crear_generador
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.recocido import (
    factor_de_enfriamiento,
    probabilidad_de_aceptar,
    recocido,
    temperatura_inicial,
)
from mh.rutas import carpeta_tablas
from mh.torneo import (
    MOVIMIENTOS,
    Tabla,
    distancia_y_violaciones,
    intercambiar_equipos,
    intercambiar_fechas,
    intercambiar_localias,
    intercambio_parcial_de_equipos,
    intercambio_parcial_de_fechas,
    metodo_del_circulo,
    tabla_de,
    vecino_torneo,
    vecinos,
)

SEMILLA = 1
FUENTE = f"cap10/ejemplo_torneo.py (semilla {SEMILLA})"
SEDES_SEIS = ["Quito", "Guayaquil", "Cuenca", "Loja", "Machala",
              "Riobamba"]
PALABRAS = ["ninguno", "uno", "dos", "tres", "cuatro", "cinco"]
NIVELES, LARGO = 200, 300  # corrida corta que da el calendario
TEMPERATURA = 500  # para la probabilidad de aceptar del ejemplo
# Conjuntos de movimientos que se comparan (también en el experimento)
CONJUNTOS = {
    "localias": ("localias",),
    "simples": ("localias", "fechas", "equipos"),
    "parciales": ("parcial_fechas", "parcial_equipos"),
    "cinco": MOVIMIENTOS,
}
NOMBRES = {
    "localias": "Intercambiar localías",
    "fechas": "Intercambiar fechas",
    "equipos": "Intercambiar equipos",
    "parcial_fechas": "Intercambio parcial de fechas",
    "parcial_equipos": "Intercambio parcial de equipos",
    "simples": "Los tres simples",
    "parciales": "Los dos parciales",
    "cinco": "Los cinco",
}
# nombres cortos de los movimientos, para la tabla de cuatro equipos
CORTOS = {"localias": "Localías", "fechas": "Fechas",
          "equipos": "Equipos", "parcial_fechas": "Parcial de fechas",
          "parcial_equipos": "Parcial de equipos"}


def peso_de(c: Sequence[Sequence[int]]) -> int:
    """Costo de una violación: dos veces la distancia media entre
    sedes, redondeada."""
    n = len(c)
    return round(2 * sum(map(sum, c)) / (n * (n - 1)))


def clave(tabla: Tabla) -> tuple:
    """La tabla como tupla, para usarla en conjuntos y diccionarios."""
    return tuple(map(tuple, tabla))


# ---------------------------------------------------------------------
# Seis equipos: un movimiento de cada tipo
# ---------------------------------------------------------------------

def filas_que_cambian(antes: Tabla, ahora: Tabla) -> int:
    return sum(1 for a, b in zip(antes, ahora) if a != b)


def fechas_que_cambian(antes: Tabla, ahora: Tabla) -> int:
    return sum(1 for r in range(len(antes[0]))
               if any(a[r] != b[r] for a, b in zip(antes, ahora)))


def calendario_del_ejemplo(
    c: Sequence[Sequence[int]], peso: int
) -> Tabla:
    """Un calendario sin violaciones para el ejemplo: el mejor de una
    corrida corta del recocido con los cinco movimientos."""
    rng = crear_generador(SEMILLA)
    x = metodo_del_circulo(len(c), rng)
    vecino = vecino_torneo(c, MOVIMIENTOS, peso)
    distancia, violaciones = distancia_y_violaciones(x, c)
    valor = distancia + peso * violaciones
    t0 = temperatura_inicial(x, valor, vecino, rng)
    beta = factor_de_enfriamiento(t0, 0.002 * t0, NIVELES)
    mejor, _ = recocido(
        x, valor, vecino, t0, beta, LARGO, NIVELES, rng,
        factible=lambda t: distancia_y_violaciones(t, c)[1] == 0)
    return mejor


def elegir_movimientos(tabla: Tabla) -> dict[str, tuple]:
    """Un movimiento de cada tipo, con sus argumentos. De los
    parciales se toma el primero que cambia menos que el movimiento
    completo: cuatro equipos en el de fechas, y el menor número de
    fechas en el de equipos."""
    n, fechas = len(tabla), len(tabla[0])
    parcial_f = next(
        (i, k, m) for i in range(n) for k in range(fechas)
        for m in range(k + 1, fechas)
        if filas_que_cambian(
            tabla, intercambio_parcial_de_fechas(tabla, i, k, m)) == 4)
    posibles = [(i, j, k) for i in range(n) for j in range(i + 1, n)
                for k in range(fechas) if tabla[i][k][0] != j]
    parcial_e = min(posibles, key=lambda a: fechas_que_cambian(
        tabla, intercambio_parcial_de_equipos(tabla, *a)))
    return {
        "localias": (intercambiar_localias, (0, 1)),
        "fechas": (intercambiar_fechas, (1, 6)),
        "equipos": (intercambiar_equipos, (2, 3)),
        "parcial_fechas": (intercambio_parcial_de_fechas, parcial_f),
        "parcial_equipos": (intercambio_parcial_de_equipos, parcial_e),
    }


def parcial_del_ejercicio(tabla: Tabla) -> tuple[int, int, int]:
    """El intercambio parcial de fechas del Ejercicio 10.6: el primero
    que cambia cuatro filas en un par de fechas distinto del que usa
    la Tabla 10.2."""
    n, fechas = len(tabla), len(tabla[0])
    usadas = elegir_movimientos(tabla)["parcial_fechas"][1][1:]
    return next(
        (i, k, m) for i in range(n) for k in range(fechas)
        for m in range(k + 1, fechas)
        if (k, m) != usadas and filas_que_cambian(
            tabla, intercambio_parcial_de_fechas(tabla, i, k, m)) == 4)


def escribir_calendario(nombre: str, tabla: Tabla, siglas: list[str],
                        antes: Tabla | None = None) -> None:
    """Tabla del calendario, un equipo por fila, como la Tabla 4.9;
    en negrita, las celdas distintas de las de ``antes``."""
    filas = []
    for e, fila in enumerate(tabla):
        celdas = []
        for r, (rival, en_casa) in enumerate(fila):
            texto = siglas[rival] if en_casa else "@" + siglas[rival]
            if antes is not None and antes[e][r] != (rival, en_casa):
                texto = rf"\textbf{{{texto}}}"
            celdas.append(texto)
        filas.append([siglas[e], *celdas])
    fechas = len(tabla[0])
    escribir_tabla_latex(
        carpeta_tablas(10) / f"mov_{nombre}.tex",
        ["", *[str(r + 1) for r in range(fechas)]], filas,
        alineacion="@{}l" + "c" * fechas + "@{}", fuente=FUENTE)


def texto_argumentos(tipo: str, argumentos: tuple,
                     sedes: list[str]) -> str:
    """Los argumentos del movimiento con nombres de sedes y fechas
    numeradas desde 1."""
    if tipo in ("localias", "equipos"):
        return " y ".join(sedes[e] for e in argumentos)
    if tipo == "fechas":
        return " y ".join(str(r + 1) for r in argumentos)
    if tipo == "parcial_fechas":
        i, k, m = argumentos
        return f"{sedes[i]}, fechas {k + 1} y {m + 1}"
    i, j, k = argumentos
    return f"{sedes[i]} y {sedes[j]}, fecha {k + 1}"


def lista(nombres: list[str]) -> str:
    """Quito, Loja y Manta."""
    return ", ".join(nombres[:-1]) + " y " + nombres[-1]


def ejemplo_seis() -> dict:
    """Un movimiento de cada tipo sobre el calendario del ejemplo."""
    c = distancias_mtop(SEDES_SEIS)
    siglas = [nombre[0] for nombre in SEDES_SEIS]
    peso = peso_de(c)
    inicio = calendario_del_ejemplo(c, peso)
    distancia, violaciones = distancia_y_violaciones(inicio, c)
    costo = distancia + peso * violaciones
    escribir_calendario("inicio", inicio, siglas)
    cifras: dict[str, object] = {
        "SeisPeso": peso, "SeisDistancia": distancia,
        "SeisViolaciones": violaciones, "SeisCosto": costo,
        "SeisFechas": len(inicio[0]), "SeisT": TEMPERATURA,
    }
    claves = {"localias": "Loc", "fechas": "Fec", "equipos": "Equ",
              "parcial_fechas": "ParFec", "parcial_equipos": "ParEqu"}
    resumen = []
    for tipo, (mover, argumentos) in elegir_movimientos(inicio).items():
        nueva = mover(inicio, *argumentos)
        escribir_calendario(tipo, nueva, siglas, antes=inicio)
        d, v = distancia_y_violaciones(nueva, c)
        delta = d + peso * v - costo
        p = probabilidad_de_aceptar(delta, TEMPERATURA)
        celdas = sum(1 for a, b in zip(inicio, nueva)
                     for x, y in zip(a, b) if x != y)
        resumen.append([NOMBRES[tipo], celdas, d, v, rf"\({delta}\)",
                        f"{p:.2f}"])
        cifras |= {
            f"Seis{claves[tipo]}Que": texto_argumentos(
                tipo, argumentos, SEDES_SEIS),
            f"Seis{claves[tipo]}Distancia": d,
            f"Seis{claves[tipo]}Violaciones": v,
            f"Seis{claves[tipo]}Delta": rf"\({delta}\)",
            f"Seis{claves[tipo]}P": f"{p:.2f}",
            f"Seis{claves[tipo]}Celdas": celdas,
            f"Seis{claves[tipo]}Filas": filas_que_cambian(inicio, nueva),
            f"Seis{claves[tipo]}Fechas": fechas_que_cambian(inicio,
                                                           nueva),
        }
        cambian = [e for e in range(len(c)) if nueva[e] != inicio[e]]
        if tipo == "parcial_fechas":
            cifras |= {
                "SeisParFecGrupo": lista(
                    [SEDES_SEIS[e] for e in cambian]),
                "SeisParFecResto": lista(
                    [SEDES_SEIS[e] for e in range(len(c))
                     if e not in cambian])}
        if tipo == "parcial_equipos":
            cifras["SeisParEquCuales"] = lista(
                [str(r + 1) for r in range(len(inicio[0]))
                 if any(nueva[e][r] != inicio[e][r] for e in cambian)])
    escribir_tabla_latex(
        carpeta_tablas(10) / "mov_resumen.tex",
        ["Movimiento", "Celdas", "Distancia", "Violaciones",
         r"\(\Delta g\)", r"\(p\)"],
        resumen, alineacion="@{}lrrrrr@{}", fuente=FUENTE)
    cifras["SeisConViolacion"] = PALABRAS[
        sum(1 for fila in resumen if fila[3] > 0)]
    todos = {clave(v): distancia_y_violaciones(v, c)
             for tipo in MOVIMIENTOS for v in vecinos(inicio, tipo)}
    todos.pop(clave(inicio), None)
    # el calendario del ejemplo es un óptimo local del costo
    assert all(d + peso * v > costo for d, v in todos.values())
    cifras["SeisVecinos"] = len(todos)
    cifras["SeisVecinosConViolacion"] = sum(
        1 for _, v in todos.values() if v > 0)
    cifras["SeisSedes"] = lista(
        [f"{nombre} ({nombre[0]})" for nombre in SEDES_SEIS])
    ejercicio = parcial_del_ejercicio(inicio)
    cifras["EjTorneoQue"] = texto_argumentos(
        "parcial_fechas", ejercicio, SEDES_SEIS)
    cifras["EjTorneoDistancia"] = distancia_y_violaciones(
        intercambio_parcial_de_fechas(inicio, *ejercicio), c)[0]
    return cifras


# ---------------------------------------------------------------------
# Cuatro equipos: qué alcanza cada conjunto de movimientos
# ---------------------------------------------------------------------

def grafo(tablas: list[Tabla], tipos: Sequence[str]) -> list[list[int]]:
    """Para cada calendario, los índices de sus vecinos distintos."""
    indice = {clave(t): k for k, t in enumerate(tablas)}
    return [sorted({indice[clave(v)] for tipo in tipos
                    for v in vecinos(t, tipo)} - {k})
            for k, t in enumerate(tablas)]


def grupos(adyacentes: list[list[int]]) -> list[list[int]]:
    """Componentes conexas: calendarios que se alcanzan entre sí."""
    visto = [False] * len(adyacentes)
    componentes = []
    for inicio in range(len(adyacentes)):
        if visto[inicio]:
            continue
        visto[inicio] = True
        pila, miembros = [inicio], [inicio]
        while pila:
            for b in adyacentes[pila.pop()]:
                if not visto[b]:
                    visto[b] = True
                    pila.append(b)
                    miembros.append(b)
        componentes.append(miembros)
    return componentes


def rango(valores: Sequence[int]) -> str:
    """Un número, o el menor y el mayor si no son todos iguales."""
    menor, mayor = min(valores), max(valores)
    return str(menor) if menor == mayor else f"{menor}--{mayor}"


def analisis_cuatro() -> dict:
    """Vecinos, grupos y óptimos locales con cuatro equipos."""
    datos = ejemplos()["torneo"]
    c = distancias_mtop(datos["sedes"])
    n, peso = len(c), peso_de(c)
    tablas = [tabla_de(cal, n) for cal in calendarios(n)]
    valores = [distancia_y_violaciones(t, c) for t in tablas]
    costos = [d + peso * v for d, v in valores]
    optimo = min(d for d, v in valores if v == 0)
    conjuntos = {tipo: (tipo,) for tipo in MOVIMIENTOS} | {
        k: v for k, v in CONJUNTOS.items() if k != "localias"}
    filas, cifras, grafos = [], {}, {}
    for nombre, tipos in conjuntos.items():
        adyacentes = grafos[nombre] = grafo(tablas, tipos)
        componentes = grupos(adyacentes)
        con_optimo = sum(
            1 for comp in componentes
            if any(valores[k] == (optimo, 0) for k in comp))
        locales = sum(
            1 for k, vecinos_k in enumerate(adyacentes)
            if all(costos[b] >= costos[k] for b in vecinos_k))
        filas.append([
            CORTOS.get(nombre, NOMBRES[nombre]),
            rango([len(a) for a in adyacentes]),
            len(componentes), rango([len(comp) for comp in componentes]),
            con_optimo, locales])
        if nombre in CONJUNTOS or nombre == "parcial_fechas":
            sufijo = {"localias": "Loc", "simples": "Sim",
                      "parciales": "Par", "cinco": "Cin",
                      "parcial_fechas": "ParFec"}[nombre]
            cifras |= {f"Cuatro{sufijo}Vecinos": filas[-1][1],
                       f"Cuatro{sufijo}Grupos": len(componentes),
                       f"Cuatro{sufijo}ConOptimo": con_optimo,
                       f"Cuatro{sufijo}Locales": locales}
    escribir_tabla_latex(
        carpeta_tablas(10) / "alcance.tex",
        ["Movimientos", "Vecinos", "Grupos", "Por grupo", "Con óptimo",
         "Óptimos locales"],
        filas, alineacion="@{}lccccc@{}", fuente=FUENTE)
    # con cuatro equipos los parciales no dan ningún vecino nuevo
    assert grafos["cinco"] == grafos["simples"]
    globales = sum(1 for d, v in valores if (d, v) == (optimo, 0))
    cifras |= {"CuatroCalendarios": len(tablas), "CuatroPeso": peso,
               "CuatroOptimo": optimo, "CuatroOptimos": globales,
               "CuatroGruposLoc": len(grupos(grafo(tablas,
                                                   ("localias",)))),
               "CuatroPorGrupoLoc": math.prod([2] * (n * (n - 1) // 2))}
    return cifras


def main() -> None:
    cifras = ejemplo_seis() | analisis_cuatro()
    # macros \cifraRec...: el prefijo evita choques con otros capítulos
    cifras = {f"Rec{k}": v for k, v in cifras.items()}
    escribir_cifras_latex(carpeta_tablas(10) / "torneo_cifras.tex",
                          cifras, fuente=FUENTE)
    for nombre, valor in cifras.items():
        print(f"{nombre}: {valor}")


if __name__ == "__main__":
    main()
