"""Modelos de programación entera resueltos con HiGHS.

Apéndice B.

Cada modelo se escribe en la forma que recibe ``scipy.optimize.milp``:
minimizar c x sujeto a b_inf <= A x <= b_sup, con una cota inferior y
otra superior para cada variable y la lista de las variables enteras.
La clase ``Modelo`` arma esa forma fila por fila.

HiGHS se ejecuta siempre con ``mip_rel_gap = 0``. Por omisión se
detiene cuando el gap relativo entre su mejor solución y su cota baja
de 1e-4, y para demostrar un óptimo hay que cerrarlo del todo. Con un
límite de tiempo, si HiGHS no termina, las funciones devuelven la cota
alcanzada y ``optimo = False``.

Modelos: el agente viajero con las desigualdades de subciclos
agregadas por rondas (Algoritmo B.1) y con las variables de orden de
Miller, Tucker y Zemlin; el ruteo de vehículos de dos índices; y el
modelo posicional del flow shop de permutación.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from itertools import combinations

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

from mh.busqueda_local import Numero
from mh.flowshop import makespan
from mh.instancias import InstanciaCVRP
from mh.tsp import longitud_ciclo
from mh.vrp import costo_solucion

EPSILON = 1e-6  # tolerancia para comparar valores de las variables
Coeficientes = Iterable[tuple[int, float]]
Matriz = Sequence[Sequence[Numero]]


@dataclass
class Respuesta:
    """Respuesta de HiGHS: la solución x (None si no halló ninguna), su
    valor, la cota inferior, si el óptimo quedó demostrado, los nodos
    del árbol de ramificación y los segundos que tardó."""

    x: np.ndarray | None
    valor: float | None
    cota: float
    optimo: bool
    nodos: int
    segundos: float


class Modelo:
    """Modelo lineal entero mixto escrito fila por fila. Al crearlo,
    todas las variables son continuas, con cotas 0 e infinito y costo
    0; los atributos costos, cota_inf, cota_sup y enteras (1 si la
    variable es entera) se cambian directamente."""

    def __init__(self, num_variables: int) -> None:
        self.costos = np.zeros(num_variables)
        self.cota_inf = np.zeros(num_variables)
        self.cota_sup = np.full(num_variables, np.inf)
        self.enteras = np.zeros(num_variables)
        self.b_inf: list[float] = []
        self.b_sup: list[float] = []
        self._filas: list[int] = []
        self._columnas: list[int] = []
        self._valores: list[float] = []

    @property
    def num_restricciones(self) -> int:
        """Número de filas de la matriz A."""
        return len(self.b_inf)

    def restriccion(self, coeficientes: Coeficientes, inf: float,
                    sup: float) -> None:
        """Agrega la fila inf <= suma de a_k x_k <= sup, con los pares
        (k, a_k) de ``coeficientes``."""
        fila = self.num_restricciones
        for k, a in coeficientes:
            self._filas.append(fila)
            self._columnas.append(k)
            self._valores.append(a)
        self.b_inf.append(inf)
        self.b_sup.append(sup)

    def matriz(self) -> csr_matrix:
        """La matriz A, dispersa."""
        forma = (self.num_restricciones, len(self.costos))
        return csr_matrix(
            (self._valores, (self._filas, self._columnas)), shape=forma)

    def resolver(self, limite: float | None = None,
                 relajacion: bool = False) -> Respuesta:
        """Resuelve con HiGHS hasta el óptimo o hasta ``limite``
        segundos. Con ``relajacion`` resuelve la relajación lineal."""
        opciones: dict = {"mip_rel_gap": 0.0}
        if limite is not None:
            opciones["time_limit"] = max(limite, 0.01)
        enteras = 0 * self.enteras if relajacion else self.enteras
        inicio = time.perf_counter()
        res = milp(self.costos, integrality=enteras,
                   bounds=Bounds(self.cota_inf, self.cota_sup),
                   constraints=LinearConstraint(
                       self.matriz(), self.b_inf, self.b_sup),
                   options=opciones)
        segundos = time.perf_counter() - inicio
        return _respuesta(res, segundos)


def _respuesta(res, segundos: float) -> Respuesta:
    """Traduce el resultado de milp. Estados: 0, óptimo; 1, límite de
    tiempo o de iteraciones; 2, infactible; 3, no acotado."""
    if res.status in (2, 3):
        raise ValueError(f"HiGHS no puede resolverlo: {res.message}")
    nodos = int(getattr(res, "mip_node_count", 0) or 0)
    if res.status == 0:
        return Respuesta(res.x, float(res.fun), float(res.fun), True,
                         nodos, segundos)
    cota = getattr(res, "mip_dual_bound", None)
    if cota is None or not np.isfinite(cota):
        cota = -np.inf
    valor = None if res.x is None else float(res.fun)
    return Respuesta(res.x, valor, float(cota), False, nodos, segundos)


def _restante(limite: float | None, inicio: float) -> float | None:
    """Segundos que quedan del límite (None si no hay límite)."""
    if limite is None:
        return None
    return limite - (time.perf_counter() - inicio)


# ----------------------------------------------------------------------
# El agente viajero
# ----------------------------------------------------------------------

@dataclass
class ResultadoExacto:
    """Resultado de un método exacto. ``solucion`` es un ciclo (TSP),
    una lista de rutas (CVRP) o una secuencia (flow shop); vale None si
    se acabó el tiempo. ``traza`` guarda, por ronda, el valor del
    modelo y los conjuntos S cuyas desigualdades se agregaron."""

    solucion: list | None
    valor: Numero | None
    cota: float
    optimo: bool
    rondas: int = 1
    desigualdades: int = 0
    nodos: int = 0
    segundos: float = 0.0
    traza: list[tuple[float, list[list[int]]]] = field(
        default_factory=list)


def modelo_grados(distancias: Matriz) -> tuple[Modelo, list]:
    """Modelo DFJ sin las desigualdades de subciclos (ecs. 4.7 y 4.8):
    una variable binaria x_e por arista e = (i, j), i < j, en el orden
    de la lista que también se devuelve, y grado 2 en cada ciudad."""
    n = len(distancias)
    aristas = list(combinations(range(n), 2))
    modelo = Modelo(len(aristas))
    modelo.costos[:] = [distancias[i][j] for i, j in aristas]
    modelo.cota_sup[:] = 1
    modelo.enteras[:] = 1
    incidentes: list[list[int]] = [[] for _ in range(n)]
    for k, (i, j) in enumerate(aristas):
        incidentes[i].append(k)
        incidentes[j].append(k)
    for i in range(n):
        modelo.restriccion(((k, 1.0) for k in incidentes[i]), 2, 2)
    return modelo, aristas


def agregar_subciclo(modelo: Modelo, aristas: list,
                     S: Iterable[int]) -> None:
    """Desigualdad (4.9) del conjunto S: x(E(S)) <= |S| - 1."""
    S = set(S)
    modelo.restriccion(
        ((k, 1.0) for k, (i, j) in enumerate(aristas)
         if i in S and j in S),
        -np.inf, len(S) - 1)


def grafo_solucion(x: np.ndarray, aristas: list,
                   nodos: Iterable[int]) -> nx.Graph:
    """Grafo con los nodos dados y las aristas e con x_e >= 1 que unen
    dos de ellos."""
    grafo = nx.Graph()
    grafo.add_nodes_from(nodos)
    grafo.add_edges_from(
        e for k, e in enumerate(aristas)
        if x[k] > 1 - EPSILON and e[0] in grafo and e[1] in grafo)
    return grafo


def ciclo_de_aristas(grafo: nx.Graph) -> list[int]:
    """Recorre desde 0 el ciclo hamiltoniano formado por las aristas."""
    ciclo, anterior = [0], None
    while len(ciclo) < grafo.number_of_nodes():
        actual = ciclo[-1]
        siguiente = next(v for v in sorted(grafo[actual])
                         if v != anterior)
        ciclo.append(siguiente)
        anterior = actual
    return ciclo


def ronda_dfj(modelo: Modelo, aristas: list, n: int,
              r: ResultadoExacto, limite: float | None,
              inicio: float) -> tuple[nx.Graph | None, list | None]:
    """Una ronda del Algoritmo B.1: resuelve el modelo (líneas 2 y 6)
    y halla las componentes conexas del grafo de la solución (líneas
    3 y 7). Anota la ronda en ``r``. Devuelve (None, None) si se acabó
    el tiempo."""
    if limite is not None and _restante(limite, inicio) <= 0:
        return None, None
    resp = modelo.resolver(_restante(limite, inicio))
    r.rondas += 1
    r.nodos += resp.nodos
    r.cota = max(r.cota, resp.cota)
    if not resp.optimo:
        return None, None
    grafo = grafo_solucion(resp.x, aristas, range(n))
    partes = [sorted(S) for S in nx.connected_components(grafo)]
    r.traza.append((resp.valor, partes))
    return grafo, partes


def tsp_dfj(distancias: Matriz,
            limite: float | None = None) -> ResultadoExacto:
    """TSP simétrico exacto con el modelo DFJ y las desigualdades de
    subciclos agregadas por rondas (Algoritmo B.1). Si se acaba el
    tiempo, devuelve la mayor cota obtenida y optimo = False."""
    n = len(distancias)
    modelo, aristas = modelo_grados(distancias)  # línea 1
    r = ResultadoExacto(None, None, -np.inf, False, rondas=0)
    inicio = time.perf_counter()
    grafo, partes = ronda_dfj(  # líneas 2 y 3
        modelo, aristas, n, r, limite, inicio)
    while partes is not None and len(partes) > 1:  # línea 4
        for S in partes:  # línea 5
            agregar_subciclo(modelo, aristas, S)
        r.desigualdades += len(partes)
        grafo, partes = ronda_dfj(  # líneas 6 y 7
            modelo, aristas, n, r, limite, inicio)
    if partes is not None:  # línea 8
        r.solucion = ciclo_de_aristas(grafo)
        r.valor = longitud_ciclo(r.solucion, distancias)
        r.optimo = True
    r.segundos = time.perf_counter() - inicio
    return r


def subciclo_violado(x: np.ndarray, aristas: list,
                     n: int) -> list[int] | None:
    """Un conjunto S cuya desigualdad (4.9) viola la solución
    fraccionaria x, o None si no hay ninguno. Busca el corte mínimo
    del grafo con pesos x_e (algoritmo de Stoer y Wagner): S viola su
    desigualdad si y solo si x(delta(S)) < 2."""
    grafo = nx.Graph()
    grafo.add_nodes_from(range(n))
    for k in np.flatnonzero(x > EPSILON):
        grafo.add_edge(*aristas[k], weight=float(x[k]))
    if not nx.is_connected(grafo):
        return sorted(min(nx.connected_components(grafo), key=len))
    corte, (A, B) = nx.stoer_wagner(grafo)
    if corte >= 2 - EPSILON:
        return None
    return sorted(A if len(A) <= len(B) else B)


def cota_dfj(distancias: Matriz) -> tuple[float, int]:
    """Cota de la relajación lineal del modelo DFJ con todas sus
    desigualdades de subciclos. Se agregan por rondas, como en el
    Algoritmo B.1, pero se buscan en la solución fraccionaria con
    subciclo_violado. Devuelve la cota y el número de rondas."""
    n = len(distancias)
    modelo, aristas = modelo_grados(distancias)
    rondas = 0
    while True:
        resp = modelo.resolver(relajacion=True)
        rondas += 1
        S = subciclo_violado(resp.x, aristas, n)
        if S is None:
            return resp.valor, rondas
        agregar_subciclo(modelo, aristas, S)


def modelo_mtz(distancias: Matriz) -> tuple[Modelo, list]:
    """Modelo de Miller, Tucker y Zemlin para el TSP (también el
    asimétrico): una variable binaria x_ij por arco, en el orden de la
    lista que se devuelve, y después las variables de orden u_1, ...,
    u_{n-1}, con 1 <= u_i <= n - 1. La ciudad 0 es el origen."""
    n = len(distancias)
    arcos = [(i, j) for i in range(n) for j in range(n) if i != j]
    indice = {a: k for k, a in enumerate(arcos)}
    m = len(arcos)
    modelo = Modelo(m + n - 1)  # la variable u_i es la m + i - 1
    modelo.costos[:m] = [distancias[i][j] for i, j in arcos]
    modelo.cota_sup[:m] = 1
    modelo.enteras[:m] = 1
    modelo.cota_inf[m:], modelo.cota_sup[m:] = 1, n - 1
    for i in range(n):
        salen = ((indice[(i, j)], 1.0) for j in range(n) if j != i)
        llegan = ((indice[(j, i)], 1.0) for j in range(n) if j != i)
        modelo.restriccion(salen, 1, 1)
        modelo.restriccion(llegan, 1, 1)
    for i, j in arcos:  # u_i - u_j + (n - 1) x_ij <= n - 2
        if i > 0 and j > 0:
            modelo.restriccion(
                [(m + i - 1, 1.0), (m + j - 1, -1.0),
                 (indice[(i, j)], n - 1.0)], -np.inf, n - 2)
    return modelo, arcos


def tsp_mtz(distancias: Matriz,
            limite: float | None = None) -> ResultadoExacto:
    """TSP exacto (simétrico o asimétrico) con el modelo MTZ. Si se
    acaba el tiempo, devuelve el mejor ciclo que HiGHS haya
    encontrado, si hay alguno, con optimo = False."""
    modelo, arcos = modelo_mtz(distancias)
    resp = modelo.resolver(limite)
    r = ResultadoExacto(None, None, resp.cota, resp.optimo,
                        nodos=resp.nodos, segundos=resp.segundos)
    if resp.x is not None:
        siguiente = {i: j for k, (i, j) in enumerate(arcos)
                     if resp.x[k] > 1 - EPSILON}
        ciclo = [0]
        while len(ciclo) < len(distancias):
            ciclo.append(siguiente[ciclo[-1]])
        r.solucion = ciclo
        r.valor = longitud_ciclo(ciclo, distancias)
    return r


def cota_mtz(distancias: Matriz) -> float:
    """Cota de la relajación lineal del modelo MTZ."""
    return modelo_mtz(distancias)[0].resolver(relajacion=True).valor


# ----------------------------------------------------------------------
# El ruteo de vehículos con capacidad
# ----------------------------------------------------------------------

def modelo_dos_indices(instancia: InstanciaCVRP,
                       max_vehiculos: int | None = None
                       ) -> tuple[Modelo, list]:
    """Modelo de dos índices del CVRP sin las desigualdades de
    capacidad: una variable entera x_e por arista, que vale 0, 1 o 2 si
    une al depósito con un cliente y 0 o 1 en otro caso; grado 2 en
    cada cliente y, si se da K = max_vehiculos, a lo sumo 2K aristas
    en el depósito."""
    d = instancia.distancias
    nodos = len(instancia.demandas)  # el depósito y los clientes
    aristas = list(combinations(range(nodos), 2))
    modelo = Modelo(len(aristas))
    modelo.costos[:] = [d[i][j] for i, j in aristas]
    modelo.cota_sup[:] = [2 if i == 0 else 1 for i, _ in aristas]
    modelo.enteras[:] = 1
    for c in range(1, nodos):
        modelo.restriccion(
            ((k, 1.0) for k, e in enumerate(aristas) if c in e), 2, 2)
    if max_vehiculos is not None:
        modelo.restriccion(
            ((k, 1.0) for k, (i, _) in enumerate(aristas) if i == 0),
            0, 2 * max_vehiculos)
    return modelo, aristas


def capacidad_violada(x: np.ndarray, aristas: list,
                      instancia: InstanciaCVRP) -> list[list[int]]:
    """Conjuntos S de clientes cuya desigualdad de capacidad,
    x(delta(S)) >= 2 techo(q(S)/Q), viola la solución entera x. Se
    revisan las componentes conexas de los clientes."""
    clientes = range(1, len(instancia.demandas))
    grafo = grafo_solucion(x, aristas, clientes)
    violados = []
    for S in nx.connected_components(grafo):
        vehiculos = math.ceil(
            sum(instancia.demandas[c] for c in S) / instancia.capacidad)
        frontera = sum(x[k] for k, (i, j) in enumerate(aristas)
                       if (i in S) != (j in S))
        if frontera < 2 * vehiculos - EPSILON:
            violados.append(sorted(S))
    return violados


def agregar_capacidad(modelo: Modelo, aristas: list, S: list[int],
                      instancia: InstanciaCVRP) -> None:
    """Desigualdad de capacidad del conjunto S de clientes."""
    vehiculos = math.ceil(
        sum(instancia.demandas[c] for c in S) / instancia.capacidad)
    S = set(S)
    modelo.restriccion(
        ((k, 1.0) for k, (i, j) in enumerate(aristas)
         if (i in S) != (j in S)),
        2 * vehiculos, np.inf)


def rutas_de_aristas(x: np.ndarray, aristas: list,
                     nodos: int) -> list[list[int]]:
    """Las rutas de una solución entera, cada una sin el depósito."""
    vecinos: dict[int, list[int]] = {v: [] for v in range(nodos)}
    for k, (i, j) in enumerate(aristas):
        for _ in range(round(x[k])):
            vecinos[i].append(j)
            vecinos[j].append(i)
    rutas, vistos = [], set()
    for inicio in vecinos[0]:
        if inicio in vistos:
            continue
        ruta, anterior = [inicio], 0
        while True:
            actual = ruta[-1]
            vistos.add(actual)
            otros = list(vecinos[actual])
            otros.remove(anterior)
            if otros[0] == 0:
                break
            ruta.append(otros[0])
            anterior = actual
        rutas.append(ruta)
    return rutas


def cvrp_dos_indices(instancia: InstanciaCVRP,
                     max_vehiculos: int | None = None,
                     limite: float | None = None) -> ResultadoExacto:
    """CVRP exacto con el modelo de dos índices y las desigualdades de
    capacidad agregadas por rondas: el Algoritmo B.1 con otra búsqueda
    de desigualdades violadas (capacidad_violada)."""
    modelo, aristas = modelo_dos_indices(instancia, max_vehiculos)
    nodos = len(instancia.demandas)
    r = ResultadoExacto(None, None, -np.inf, False, rondas=0)
    inicio = time.perf_counter()
    while True:
        resp = modelo.resolver(_restante(limite, inicio))
        r.rondas += 1
        r.nodos += resp.nodos
        r.cota = max(r.cota, resp.cota)
        if not resp.optimo:
            break
        violados = capacidad_violada(resp.x, aristas, instancia)
        r.traza.append((resp.valor, violados))
        if not violados:
            r.solucion = rutas_de_aristas(resp.x, aristas, nodos)
            r.valor = costo_solucion(r.solucion, instancia.distancias)
            r.optimo = True
            break
        for S in violados:
            agregar_capacidad(modelo, aristas, S, instancia)
        r.desigualdades += len(violados)
        if limite is not None and _restante(limite, inicio) <= 0:
            break
    r.segundos = time.perf_counter() - inicio
    return r


# ----------------------------------------------------------------------
# El flow shop de permutación
# ----------------------------------------------------------------------

def modelo_posicional(tiempos: Matriz) -> Modelo:
    """Modelo posicional del flow shop de permutación. Variables: z_jk
    = 1 si el trabajo j va en la posición k (índice j n + k) y C_ik, el
    instante en que la máquina i termina el trabajo de la posición k
    (índice n^2 + i n + k). Cada restricción es una rama del máximo de
    la recurrencia de la sección 4.8: C_ik >= C_{i-1,k} + p y
    C_ik >= C_{i,k-1} + p, donde p = suma de p_ij z_jk es el tiempo del
    trabajo de la posición k en la máquina i. Se minimiza C_mn
    (sección B.4)."""
    m, n = len(tiempos), len(tiempos[0])
    modelo = Modelo(n * n + m * n)

    def C(i: int, k: int) -> int:
        return n * n + i * n + k
    modelo.cota_sup[:n * n] = 1
    modelo.enteras[:n * n] = 1
    modelo.costos[C(m - 1, n - 1)] = 1
    for j in range(n):  # cada trabajo en una posición
        modelo.restriccion(((j * n + k, 1.0) for k in range(n)), 1, 1)
    for k in range(n):  # cada posición con un trabajo
        modelo.restriccion(((j * n + k, 1.0) for j in range(n)), 1, 1)
    for i in range(m):
        for k in range(n):
            p = [(j * n + k, -float(tiempos[i][j])) for j in range(n)]
            antes = [C(i - 1, k)] if i > 0 else []
            if k > 0:
                antes.append(C(i, k - 1))
            for a in antes or [None]:
                fila = [(C(i, k), 1.0), *p]
                if a is not None:
                    fila.append((a, -1.0))
                modelo.restriccion(fila, 0, np.inf)
    return modelo


def flow_shop_posicional(tiempos: Matriz,
                         limite: float | None = None
                         ) -> ResultadoExacto:
    """Flow shop de permutación exacto con el modelo posicional; la
    solución es la secuencia de los trabajos. Si se acaba el tiempo,
    devuelve la mejor secuencia que HiGHS haya encontrado, si hay
    alguna, con optimo = False."""
    n = len(tiempos[0])
    resp = modelo_posicional(tiempos).resolver(limite)
    r = ResultadoExacto(None, None, resp.cota, resp.optimo,
                        nodos=resp.nodos, segundos=resp.segundos)
    if resp.x is not None:
        r.solucion = [next(j for j in range(n)
                           if resp.x[j * n + k] > 1 - EPSILON)
                      for k in range(n)]
        r.valor = makespan(r.solucion, tiempos)
    return r
