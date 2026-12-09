"""Problema de ruteo de vehículos con capacidad (CVRP).

Una solución es una lista de rutas. Cada ruta es la lista de clientes
(1, ..., n) en el orden de visita; el depósito 0 no se escribe, porque
toda ruta sale de él y regresa a él.

Además de la evaluación y del método exacto del capítulo 4, el módulo
tiene las heurísticas constructivas del capítulo 6: ahorros de Clarke
y Wright, barrido y la partición óptima de un recorrido gigante; y las
vecindades de la búsqueda local del capítulo 7: reubicación,
intercambio, 2-opt dentro de una ruta y 2-opt*; y los operadores de
destrucción y reparación de la búsqueda en vecindades grandes del
capítulo 9.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Iterator, Sequence

from mh.busqueda_local import Vecindad
from mh.instancias import InstanciaCVRP
from mh.tsp import Numero, _escalar, held_karp

Rutas = Sequence[Sequence[int]]


def costo_ruta(
    ruta: Sequence[int], distancias: Sequence[Sequence[Numero]]
) -> Numero:
    """Costo de la ruta depósito → clientes → depósito."""
    if not ruta:
        return 0
    total = distancias[0][ruta[0]] + distancias[ruta[-1]][0]
    for a, b in zip(ruta, ruta[1:]):
        total += distancias[a][b]
    return _escalar(total)


def costo_solucion(
    rutas: Rutas, distancias: Sequence[Sequence[Numero]]
) -> Numero:
    """Costo total: suma de los costos de las rutas."""
    return _escalar(sum(costo_ruta(r, distancias) for r in rutas))


def carga_ruta(ruta: Sequence[int], demandas: Sequence[int]) -> int:
    """Demanda total atendida por la ruta."""
    return sum(demandas[c] for c in ruta)


def problemas_solucion(
    rutas: Rutas,
    instancia: InstanciaCVRP,
    max_vehiculos: int | None = None,
) -> list[str]:
    """Lista de violaciones de factibilidad; vacía si es factible.

    Comprueba que cada cliente se visite exactamente una vez, que el
    depósito no aparezca dentro de una ruta, que ninguna ruta exceda la
    capacidad y, si se indica, el número máximo de vehículos.
    """
    problemas = []
    visitas = [c for ruta in rutas for c in ruta]
    clientes = set(range(1, instancia.num_clientes + 1))
    if 0 in visitas:
        problemas.append("el depósito aparece dentro de una ruta")
    faltan = clientes - set(visitas)
    if faltan:
        problemas.append(f"clientes sin visitar: {sorted(faltan)}")
    repetidos = {c for c in visitas if visitas.count(c) > 1}
    if repetidos:
        problemas.append(f"clientes repetidos: {sorted(repetidos)}")
    ajenos = set(visitas) - clientes - {0}
    if ajenos:
        problemas.append(f"nodos inexistentes: {sorted(ajenos)}")
    for k, ruta in enumerate(rutas, start=1):
        carga = carga_ruta(ruta, instancia.demandas)
        if carga > instancia.capacidad:
            problemas.append(
                f"ruta {k}: carga {carga} > capacidad "
                f"{instancia.capacidad}"
            )
    usadas = sum(1 for ruta in rutas if ruta)
    if max_vehiculos is not None and usadas > max_vehiculos:
        problemas.append(f"{usadas} rutas > {max_vehiculos} vehículos")
    return problemas


def es_factible(
    rutas: Rutas,
    instancia: InstanciaCVRP,
    max_vehiculos: int | None = None,
) -> bool:
    """Indica si la solución cumple todas las restricciones."""
    return not problemas_solucion(rutas, instancia, max_vehiculos)


def mejor_ruta(
    clientes: Sequence[int], distancias: Sequence[Sequence[Numero]]
) -> tuple[list[int], Numero]:
    """Ruta más corta que sale del depósito, visita los clientes dados
    y vuelve: un TSP sobre el depósito y esos clientes (Held y Karp)."""
    if len(clientes) == 1:
        return list(clientes), costo_ruta(clientes, distancias)
    nodos = [0, *clientes]
    sub = [[distancias[a][b] for b in nodos] for a in nodos]
    ciclo, _ = held_karp(sub)
    ruta = [nodos[k] for k in ciclo[1:]]
    return ruta, costo_ruta(ruta, distancias)


def cvrp_exacto(
    instancia: InstanciaCVRP,
) -> tuple[list[list[int]], Numero, int]:
    """CVRP exacto por partición de conjuntos (solo para n pequeño).

    1. Para cada subconjunto S de clientes que cabe en un vehículo,
       calcula la mejor ruta que lo atiende (``mejor_ruta``).
    2. Elige las rutas que forman una partición de los clientes con el
       menor costo total, por programación dinámica sobre los
       subconjuntos: F(U) = mín { costo(S) + F(U \\ S) }, donde S
       contiene al cliente de menor índice de U.
    Devuelve las rutas, su costo y el número de subconjuntos
    factibles. El tiempo crece como 3^n.
    """
    n, q = instancia.num_clientes, instancia.demandas
    d = instancia.distancias
    rutas: dict[int, tuple[list[int], Numero]] = {}
    for mascara in range(1, 1 << n):
        clientes = [k + 1 for k in range(n) if mascara >> k & 1]
        if sum(q[c] for c in clientes) <= instancia.capacidad:
            rutas[mascara] = mejor_ruta(clientes, d)
    F: dict[int, tuple[Numero, list[int]]] = {0: (0, [])}
    for todos in range(1, 1 << n):
        menor = todos & -todos  # bit del cliente de menor índice
        mejor: tuple[Numero, list[int]] | None = None
        S = todos
        while S:  # recorre los subconjuntos S de todos
            if S & menor and S in rutas and (todos ^ S) in F:
                costo = rutas[S][1] + F[todos ^ S][0]
                if mejor is None or costo < mejor[0]:
                    mejor = (costo, [S, *F[todos ^ S][1]])
            S = (S - 1) & todos
        if mejor is not None:
            F[todos] = mejor
    costo, elegidas = F[(1 << n) - 1]
    return ([rutas[S][0] for S in elegidas], _escalar(costo),
            len(rutas))


def ahorro(i: int, j: int, distancias: Sequence[Sequence[Numero]],
           lam: float = 1.0) -> Numero:
    """s_ij = c_i0 + c_0j - lam c_ij: lo que se ahorra al atender i y j
    seguidos en lugar de con dos rutas de ida y vuelta (si lambda = 1)."""
    return _escalar(distancias[i][0] + distancias[0][j]
                    - lam * distancias[i][j])


def es_extremo(ruta: Sequence[int], i: int) -> bool:
    """Indica si el cliente i es el primero o el último de la ruta, es
    decir, si está unido al depósito."""
    return i in (ruta[0], ruta[-1])


def unir_rutas(ruta_i: list[int], i: int, ruta_j: list[int],
               j: int) -> list[int]:
    """Une dos rutas por la arista {i, j}: i debe quedar al final de la
    primera y j al principio de la segunda (se invierten si hace
    falta; con costos simétricos, el costo de una ruta no cambia)."""
    if ruta_i[-1] != i:
        ruta_i = ruta_i[::-1]
    if ruta_j[0] != j:
        ruta_j = ruta_j[::-1]
    return ruta_i + ruta_j


# [ahorros_ini]
def ahorros(
    instancia: InstanciaCVRP, lam: float = 1.0,
    traza: list | None = None,
) -> list[list[int]]:
    """Heurística de ahorros de Clarke y Wright, versión paralela
    (Algoritmo 6.5). Si se da ``traza``, guarda en ella
    (s_ij, i, j, decisión) para cada par con ahorro positivo."""
    d, q = instancia.distancias, instancia.demandas
    clientes = range(1, instancia.num_clientes + 1)
    rutas = {i: [i] for i in clientes}  # línea 1: una ruta por cliente
    carga = {i: q[i] for i in clientes}
    ruta_de = {i: i for i in clientes}  # nombre de la ruta de i
    pares = [(ahorro(i, j, d, lam), i, j) for i in clientes
             for j in clientes if i < j]  # línea 2
    pares.sort(key=lambda t: (-t[0], t[1], t[2]))  # línea 3
    for s, i, j in pares:  # línea 4
        if s <= 0:
            break
        a, b = ruta_de[i], ruta_de[j]
        if a == b:
            decision = "misma ruta"
        elif not (es_extremo(rutas[a], i) and es_extremo(rutas[b], j)):
            decision = "no es extremo"
        elif carga[a] + carga[b] > instancia.capacidad:
            decision = "capacidad"
        else:  # línea 5: se cumplen las tres condiciones
            rutas[a] = unir_rutas(rutas[a], i, rutas.pop(b), j)  # l. 6
            carga[a] += carga.pop(b)
            for k in rutas[a]:
                ruta_de[k] = a
            decision = "unir"
        if traza is not None:
            traza.append((s, i, j, decision))
    return list(rutas.values())  # línea 7
# [ahorros_fin]


def angulos(instancia: InstanciaCVRP) -> dict[int, float]:
    """Ángulo polar theta_i de cada cliente alrededor del depósito, en
    radianes, entre -pi y pi (función atan2)."""
    x0, y0 = instancia.coordenadas[0]
    return {i: math.atan2(y - y0, x - x0)
            for i, (x, y) in enumerate(instancia.coordenadas) if i > 0}


# [barrido_ini]
def barrido(
    instancia: InstanciaCVRP,
    inicio: int = 0,
    ordenar_ruta: Callable = mejor_ruta,
) -> list[list[int]]:
    """Heurística de barrido (Algoritmo 6.6).

    Recorre los clientes por ángulo creciente desde el de la posición
    ``inicio`` de ese orden y abre una ruta nueva cuando el siguiente
    ya no cabe. ``ordenar_ruta(clientes, distancias)`` devuelve la
    ruta y su costo; por omisión, la óptima (Held y Karp).
    """
    q, capacidad = instancia.demandas, instancia.capacidad
    theta = angulos(instancia)  # línea 1
    orden = sorted(theta, key=lambda i: (theta[i], i))  # línea 2
    orden = orden[inicio:] + orden[:inicio]
    grupos, grupo, carga = [], [], 0  # línea 3
    for i in orden:  # línea 4
        if carga + q[i] > capacidad:  # línea 5: no cabe
            grupos.append(grupo)
            grupo, carga = [], 0
        grupo.append(i)  # línea 6
        carga += q[i]
    grupos.append(grupo)  # línea 7
    d = instancia.distancias
    return [ordenar_ruta(g, d)[0] for g in grupos]  # línea 8
# [barrido_fin]


def barrido_rotaciones(
    instancia: InstanciaCVRP, ordenar_ruta: Callable = mejor_ruta
) -> tuple[list[list[int]], int]:
    """La mejor solución del barrido entre las n que empiezan en cada
    cliente del orden angular, y la posición inicial que la da."""
    soluciones = [barrido(instancia, k, ordenar_ruta)
                  for k in range(instancia.num_clientes)]
    costos = [costo_solucion(s, instancia.distancias)
              for s in soluciones]
    k = costos.index(min(costos))
    return soluciones[k], k


def particion_optima(
    recorrido: Sequence[int], instancia: InstanciaCVRP
) -> list[list[int]]:
    """Divide un recorrido gigante de todos los clientes en rutas
    consecutivas factibles de costo total mínimo (Beasley, 1983).

    V[j] es el costo mínimo de atender los j primeros clientes del
    recorrido; se calcula como un camino mínimo en un grafo acíclico,
    con O(n^2) operaciones.
    """
    d, q = instancia.distancias, instancia.demandas
    n = len(recorrido)
    V = [0.0] + [math.inf] * n
    pred = [0] * (n + 1)
    for i in range(n):  # la ruta empieza en recorrido[i]
        carga, costo = 0, 0.0
        for j in range(i, n):  # y termina en recorrido[j]
            c = recorrido[j]
            carga += q[c]
            if carga > instancia.capacidad:
                break
            if j == i:
                costo = d[0][c] + d[c][0]
            else:
                b = recorrido[j - 1]
                costo += d[b][c] + d[c][0] - d[b][0]
            if V[i] + costo < V[j + 1]:
                V[j + 1], pred[j + 1] = V[i] + costo, i
    rutas, j = [], n
    while j > 0:
        rutas.append(list(recorrido[pred[j]:j]))
        j = pred[j]
    return rutas[::-1]


# ----------------------------------------------------------------------
# Búsqueda local (capítulo 7)
# ----------------------------------------------------------------------

def _nodo(ruta: Sequence[int], k: int) -> int:
    """Cliente de la posición k de la ruta; fuera de ella, el depósito."""
    return ruta[k] if 0 <= k < len(ruta) else 0


def _sin_vacias(rutas: Rutas) -> list[list[int]]:
    """Copia de las rutas sin las que quedaron vacías."""
    return [list(r) for r in rutas if r]


def movimientos_reubicacion(
    rutas: Rutas, demandas: Sequence[int], capacidad: int
) -> Iterator[tuple[int, int, int, int]]:
    """(r1, i, r2, p): el cliente de la posición i de la ruta r1 pasa a
    la posición p de otra ruta r2 que tiene espacio para él."""
    cargas = [carga_ruta(r, demandas) for r in rutas]
    for r1, ruta in enumerate(rutas):
        for i, v in enumerate(ruta):
            for r2, otra in enumerate(rutas):
                if r2 != r1 and cargas[r2] + demandas[v] <= capacidad:
                    for p in range(len(otra) + 1):
                        yield r1, i, r2, p


# [reubicacion_ini]
def delta_reubicacion(
    rutas: Rutas, movimiento: tuple[int, int, int, int],
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Δf de reubicar un cliente v: sale de entre a y b y entra entre
    u y w (el depósito, 0, en los extremos de cada ruta)."""
    r1, i, r2, p = movimiento
    ruta, otra = rutas[r1], rutas[r2]
    a, v, b = _nodo(ruta, i - 1), ruta[i], _nodo(ruta, i + 1)
    u, w = _nodo(otra, p - 1), _nodo(otra, p)
    sale = distancias[a][v] + distancias[v][b] - distancias[a][b]
    entra = distancias[u][v] + distancias[v][w] - distancias[u][w]
    return entra - sale
# [reubicacion_fin]


def reubicar(rutas: Rutas, movimiento: tuple[int, int, int, int]
             ) -> list[list[int]]:
    """Copia de las rutas con el cliente reubicado."""
    r1, i, r2, p = movimiento
    nuevas = [list(r) for r in rutas]
    nuevas[r2].insert(p, nuevas[r1].pop(i))
    return _sin_vacias(nuevas)


def movimientos_intercambio(
    rutas: Rutas, demandas: Sequence[int], capacidad: int
) -> Iterator[tuple[int, int, int, int]]:
    """(r1, i, r2, j), r1 < r2: se intercambian dos clientes de rutas
    distintas, si las dos cargas siguen dentro de la capacidad."""
    cargas = [carga_ruta(r, demandas) for r in rutas]
    for r1 in range(len(rutas)):
        for r2 in range(r1 + 1, len(rutas)):
            for i, v in enumerate(rutas[r1]):
                for j, w in enumerate(rutas[r2]):
                    cambio = demandas[w] - demandas[v]
                    if (cargas[r1] + cambio <= capacidad
                            and cargas[r2] - cambio <= capacidad):
                        yield r1, i, r2, j


def delta_intercambio(
    rutas: Rutas, movimiento: tuple[int, int, int, int],
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Δf de intercambiar v (entre a y b) con w (entre u y z)."""
    r1, i, r2, j = movimiento
    ra, rb = rutas[r1], rutas[r2]
    a, v, b = _nodo(ra, i - 1), ra[i], _nodo(ra, i + 1)
    u, w, z = _nodo(rb, j - 1), rb[j], _nodo(rb, j + 1)
    d = distancias
    return (d[a][w] + d[w][b] - d[a][v] - d[v][b]
            + d[u][v] + d[v][z] - d[u][w] - d[w][z])


def intercambiar_clientes(
    rutas: Rutas, movimiento: tuple[int, int, int, int]
) -> list[list[int]]:
    """Copia de las rutas con los dos clientes intercambiados."""
    r1, i, r2, j = movimiento
    nuevas = [list(r) for r in rutas]
    nuevas[r1][i], nuevas[r2][j] = nuevas[r2][j], nuevas[r1][i]
    return nuevas


def movimientos_2opt_ruta(rutas: Rutas) -> Iterator[tuple[int, int, int]]:
    """(r, i, j): se invierte el tramo i..j de la ruta r. Se omite
    invertir la ruta entera, que no cambia su costo."""
    for r, ruta in enumerate(rutas):
        largo = len(ruta)
        for i in range(largo - 1):
            for j in range(i + 1, largo):
                if (i, j) != (0, largo - 1):
                    yield r, i, j


def delta_2opt_ruta(
    rutas: Rutas, movimiento: tuple[int, int, int],
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Δf del 2-opt dentro de una ruta (ecuación 7.1 con el depósito)."""
    r, i, j = movimiento
    ruta = rutas[r]
    a, b = _nodo(ruta, i - 1), ruta[i]
    e, g = ruta[j], _nodo(ruta, j + 1)
    d = distancias
    return d[a][e] + d[b][g] - d[a][b] - d[e][g]


def invertir_en_ruta(
    rutas: Rutas, movimiento: tuple[int, int, int]
) -> list[list[int]]:
    """Copia de las rutas con el tramo invertido."""
    r, i, j = movimiento
    nuevas = [list(x) for x in rutas]
    nuevas[r][i:j + 1] = nuevas[r][i:j + 1][::-1]
    return nuevas


def movimientos_2opt_estrella(
    rutas: Rutas, demandas: Sequence[int], capacidad: int
) -> Iterator[tuple[int, int, int, int]]:
    """(r1, i, r2, j), r1 < r2: las rutas r1 y r2 se cortan antes de
    las posiciones i y j e intercambian sus colas, si caben."""
    for r1 in range(len(rutas)):
        for r2 in range(r1 + 1, len(rutas)):
            ra, rb = rutas[r1], rutas[r2]
            pa = [0]
            for v in ra:
                pa.append(pa[-1] + demandas[v])
            pb = [0]
            for v in rb:
                pb.append(pb[-1] + demandas[v])
            for i in range(len(ra) + 1):
                for j in range(len(rb) + 1):
                    if (i, j) in ((0, 0), (len(ra), len(rb))):
                        continue  # mismas rutas, con otro nombre
                    if (pa[i] + pb[-1] - pb[j] <= capacidad
                            and pb[j] + pa[-1] - pa[i] <= capacidad):
                        yield r1, i, r2, j


def delta_2opt_estrella(
    rutas: Rutas, movimiento: tuple[int, int, int, int],
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Δf del 2-opt*: salen {a, b} y {u, w}; entran {a, w} y {u, b}."""
    r1, i, r2, j = movimiento
    ra, rb = rutas[r1], rutas[r2]
    a, b = _nodo(ra, i - 1), _nodo(ra, i)
    u, w = _nodo(rb, j - 1), _nodo(rb, j)
    d = distancias
    return d[a][w] + d[u][b] - d[a][b] - d[u][w]


def cruzar_colas(
    rutas: Rutas, movimiento: tuple[int, int, int, int]
) -> list[list[int]]:
    """Copia de las rutas con las colas intercambiadas (2-opt*)."""
    r1, i, r2, j = movimiento
    nuevas = [list(r) for r in rutas]
    ra, rb = nuevas[r1], nuevas[r2]
    nuevas[r1], nuevas[r2] = ra[:i] + rb[j:], rb[:j] + ra[i:]
    return _sin_vacias(nuevas)


def vecindades_cvrp(instancia: InstanciaCVRP) -> list[Vecindad]:
    """Reubicación, intercambio, 2-opt en una ruta y 2-opt*, en el
    orden en que las usa el VND (sección 7.6)."""
    d = instancia.distancias.tolist()
    q, cap = instancia.demandas, instancia.capacidad
    return [
        Vecindad("reubicación",
                 lambda r: movimientos_reubicacion(r, q, cap),
                 lambda r, m: delta_reubicacion(r, m, d), reubicar),
        Vecindad("intercambio",
                 lambda r: movimientos_intercambio(r, q, cap),
                 lambda r, m: delta_intercambio(r, m, d),
                 intercambiar_clientes),
        Vecindad("2-opt en la ruta", movimientos_2opt_ruta,
                 lambda r, m: delta_2opt_ruta(r, m, d), invertir_en_ruta),
        Vecindad("2-opt*",
                 lambda r: movimientos_2opt_estrella(r, q, cap),
                 lambda r, m: delta_2opt_estrella(r, m, d),
                 cruzar_colas),
    ]


# ----------------------------------------------------------------------
# Destrucción y reparación (capítulo 9)
# ----------------------------------------------------------------------

Parcial = tuple[list[list[int]], list[int]]


def ahorro_quitar(
    ruta: Sequence[int], k: int, distancias: Sequence[Sequence[Numero]]
) -> Numero:
    """Cuánto baja el costo al quitar el cliente v de la posición k:
    c_av + c_vb - c_ab, con a y b sus vecinos en la ruta."""
    a, v, b = _nodo(ruta, k - 1), ruta[k], _nodo(ruta, k + 1)
    return distancias[a][v] + distancias[v][b] - distancias[a][b]


def costo_insertar(
    ruta: Sequence[int], k: int, v: int,
    distancias: Sequence[Sequence[Numero]],
) -> Numero:
    """Cuánto sube el costo al insertar v en la posición k de la ruta:
    c_av + c_vb - c_ab, con a y b los que quedan a sus lados."""
    a, b = _nodo(ruta, k - 1), _nodo(ruta, k)
    return distancias[a][v] + distancias[v][b] - distancias[a][b]


def quitar_clientes(rutas: Rutas, quitados: Sequence[int]) -> Parcial:
    """Solución parcial: las rutas sin los clientes quitados (y sin las
    que quedan vacías) y la lista de los quitados."""
    fuera = set(quitados)
    return (_sin_vacias([[v for v in r if v not in fuera]
                         for r in rutas]), list(quitados))


def quitar_al_azar(
    rutas: Rutas, d: int, rng: random.Random
) -> Parcial:
    """Destrucción al azar: quita d clientes, todos con la misma
    probabilidad. Devuelve las rutas que quedan y los quitados."""
    clientes = [v for ruta in rutas for v in ruta]
    return quitar_clientes(rutas, rng.sample(clientes, d))


def quitar_peores(
    rutas: Rutas, d: int, distancias: Sequence[Sequence[Numero]],
    rng: random.Random, p: float = 3.0,
) -> Parcial:
    """Destrucción de los peores (Ropke y Pisinger, 2006): quita d
    clientes, uno a uno. En cada paso ordena los clientes de mayor a
    menor ahorro_quitar y toma el de la posición floor(y^p L), con y
    al azar en [0, 1) y L clientes: con p grande, casi siempre el
    primero; con p = 1, cualquiera."""
    rutas = [list(r) for r in rutas]
    quitados = []
    for _ in range(d):
        lista = sorted(((ahorro_quitar(r, k, distancias), a, k)
                        for a, r in enumerate(rutas)
                        for k in range(len(r))), reverse=True)
        _, a, k = lista[int(rng.random() ** p * len(lista))]
        quitados.append(rutas[a].pop(k))
    return _sin_vacias(rutas), quitados


def quitar_relacionados(
    rutas: Rutas, d: int, distancias: Sequence[Sequence[Numero]],
    rng: random.Random, p: float = 6.0,
) -> Parcial:
    """Destrucción de los relacionados (Shaw, 1998), con la distancia
    como medida de relación: quita un cliente al azar y después, uno a
    uno, clientes cercanos a uno de los ya quitados, elegido al azar.
    Los que quedan se ordenan de más cerca a más lejos de él, y se toma
    el de la posición floor(y^p L), como en quitar_peores."""
    clientes = [v for ruta in rutas for v in ruta]
    quitados = [rng.choice(clientes)]
    while len(quitados) < d:
        r = rng.choice(quitados)
        resto = sorted((v for v in clientes if v not in quitados),
                       key=lambda v: distancias[r][v])
        quitados.append(resto[int(rng.random() ** p * len(resto))])
    return quitar_clientes(rutas, quitados)


# [reparacion_ini]
def opciones(
    rutas: Rutas, v: int, instancia: InstanciaCVRP,
    distancias: Sequence[Sequence[Numero]],
) -> list[tuple[Numero, int, int]]:
    """(costo, ruta, posición) de la mejor inserción de v en cada ruta
    con espacio para él y en una ruta nueva, de menor a mayor costo."""
    q, capacidad = instancia.demandas, instancia.capacidad
    lista = []
    for a, ruta in enumerate(rutas):
        if carga_ruta(ruta, q) + q[v] <= capacidad:
            costo, k = min((costo_insertar(ruta, k, v, distancias), k)
                           for k in range(len(ruta) + 1))
            lista.append((costo, a, k))
    lista.append((2 * distancias[0][v], len(rutas), 0))  # ruta nueva
    return sorted(lista)


def insercion_voraz(
    rutas: Rutas, libres: Sequence[int], instancia: InstanciaCVRP,
    traza: list | None = None,
) -> list[list[int]]:
    """Reparación voraz: mientras queden clientes libres, inserta el
    que menos aumenta el costo, en su mejor posición; puede abrir una
    ruta nueva. Si se da ``traza``, guarda (v, ruta, posición, costo)."""
    d = instancia.distancias.tolist()
    rutas, libres = [list(r) for r in rutas], list(libres)
    while libres:
        costo, a, k, v = min((*opciones(rutas, v, instancia, d)[0], v)
                             for v in libres)
        _insertar(rutas, v, a, k)
        libres.remove(v)
        if traza is not None:
            traza.append((v, a, k, costo))
    return rutas
# [reparacion_fin]


def _insertar(rutas: list[list[int]], v: int, a: int, k: int) -> None:
    """Inserta v en la posición k de la ruta a (a = len: ruta nueva)."""
    if a == len(rutas):
        rutas.append([v])
    else:
        rutas[a].insert(k, v)


def insercion_arrepentimiento(
    rutas: Rutas, libres: Sequence[int], instancia: InstanciaCVRP,
    traza: list | None = None,
) -> list[list[int]]:
    """Reparación con arrepentimiento (regret-2; Ropke y Pisinger,
    2006): inserta primero el cliente con la mayor diferencia entre el
    costo de su segunda mejor ruta y el de la mejor (empates: el de
    menor costo), en su mejor posición."""
    d = instancia.distancias.tolist()
    rutas, libres = [list(r) for r in rutas], list(libres)
    while libres:
        mejor = None
        for v in libres:
            lista = opciones(rutas, v, instancia, d)
            segunda = lista[1][0] if len(lista) > 1 else math.inf
            clave = (segunda - lista[0][0], -lista[0][0])
            if mejor is None or clave > mejor[0]:
                mejor = (clave, v, lista[0])
        _, v, (costo, a, k) = mejor
        _insertar(rutas, v, a, k)
        libres.remove(v)
        if traza is not None:
            traza.append((v, a, k, costo))
    return rutas
