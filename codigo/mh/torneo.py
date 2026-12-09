"""Problema del torneo itinerante (TTP, traveling tournament problem).

Hay n equipos (n par) 0, ..., n-1, cada uno con su sede, y la
distancia c[i][j] entre las sedes. Un calendario es una lista de
2(n - 1) fechas; cada fecha es una lista de partidos (local,
visitante). Un equipo empieza en su sede, viaja directamente de una
sede a otra entre fechas seguidas y al final vuelve a la suya.

El capítulo 10 usa otra representación del mismo calendario, una tabla
con una fila por equipo y una columna por fecha, y cinco movimientos
sobre ella (Anagnostopoulos et al., 2006).
"""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator, Sequence
from itertools import combinations

Partido = tuple[int, int]
Calendario = Sequence[Sequence[Partido]]


def es_doble_round_robin(calendario: Calendario, n: int) -> bool:
    """Cada equipo juega una vez por fecha, hay 2(n - 1) fechas y cada
    par ordenado (local, visitante) aparece exactamente una vez."""
    if len(calendario) != 2 * (n - 1):
        return False
    vistos = set()
    for fecha in calendario:
        equipos = [e for partido in fecha for e in partido]
        if sorted(equipos) != list(range(n)):
            return False
        vistos.update(fecha)
    return len(vistos) == n * (n - 1)


def sedes(calendario: Calendario, equipo: int) -> list[int]:
    """Sede en que juega el equipo en cada fecha."""
    lugar = []
    for fecha in calendario:
        for local, visitante in fecha:
            if equipo in (local, visitante):
                lugar.append(local)
    return lugar


# [torneo_ini]
def distancia_equipo(
    calendario: Calendario, equipo: int, c: Sequence[Sequence[int]]
) -> int:
    """Lo que viaja un equipo: de su sede a la primera, de cada sede a
    la siguiente y de la última de vuelta a la suya."""
    recorrido = [equipo, *sedes(calendario, equipo), equipo]
    return sum(c[a][b] for a, b in zip(recorrido, recorrido[1:]))


def distancia_total(
    calendario: Calendario, c: Sequence[Sequence[int]]
) -> int:
    """Función objetivo del TTP: suma de lo que viajan los equipos."""
    return sum(distancia_equipo(calendario, e, c) for e in range(len(c)))
# [torneo_fin]


def rachas_excedidas(
    calendario: Calendario, n: int, maximo: int = 3
) -> int:
    """Veces que un equipo juega más de ``maximo`` fechas seguidas en
    casa o más de ``maximo`` seguidas fuera (cuenta cada fecha de más).
    """
    exceso = 0
    for e in range(n):
        en_casa = [lugar == e for lugar in sedes(calendario, e)]
        racha = 0
        for k, valor in enumerate(en_casa):
            racha = racha + 1 if k and valor == en_casa[k - 1] else 1
            if racha > maximo:
                exceso += 1
    return exceso


def repeticiones(calendario: Calendario) -> int:
    """Veces que dos equipos se enfrentan en dos fechas seguidas
    (partido de ida y de vuelta sin otra fecha en medio)."""
    total = 0
    for fecha, siguiente in zip(calendario, calendario[1:]):
        total += sum(1 for local, visitante in fecha
                     if (visitante, local) in siguiente)
    return total


def es_factible(
    calendario: Calendario, n: int, maximo: int = 3
) -> bool:
    """Doble round robin, sin rachas de más de ``maximo`` fechas en
    casa o fuera y sin repeticiones."""
    return (es_doble_round_robin(calendario, n)
            and rachas_excedidas(calendario, n, maximo) == 0
            and repeticiones(calendario) == 0)


# ----------------------------------------------------------------------
# Capítulo 10: el calendario como tabla y sus cinco movimientos
# ----------------------------------------------------------------------

Celda = tuple[int, bool]  # (rival, ¿juega en casa?)
Tabla = list[list[Celda]]
MOVIMIENTOS = ("localias", "fechas", "equipos", "parcial_fechas",
               "parcial_equipos")


def tabla_de(calendario: Calendario, n: int) -> Tabla:
    """El calendario como tabla: la celda de la fila e y la columna r
    dice contra quién juega el equipo e en la fecha r y si es local."""
    tabla: Tabla = [[(e, False)] * len(calendario) for e in range(n)]
    for r, fecha in enumerate(calendario):
        for local, visitante in fecha:
            tabla[local][r] = (visitante, True)
            tabla[visitante][r] = (local, False)
    return tabla


def calendario_de(tabla: Tabla) -> list[list[Partido]]:
    """La lista de fechas, con los partidos (local, visitante)."""
    return [[(e, fila[r][0]) for e, fila in enumerate(tabla)
             if fila[r][1]] for r in range(len(tabla[0]))]


def metodo_del_circulo(
    n: int, rng: random.Random | None = None
) -> Tabla:
    """Calendario de doble vuelta por el método del círculo. En la
    fecha r de la ida, el puesto n - 1 juega con el puesto r, y los
    puestos a y b con a + b = 2r (módulo n - 1) juegan entre sí; la
    vuelta repite la ida con las localías invertidas. Con ``rng``, los
    equipos se reparten al azar entre los puestos. El calendario puede
    violar la regla de las rachas."""
    puestos = list(range(n))
    if rng is not None:
        rng.shuffle(puestos)
    ida = []
    for r in range(n - 1):
        pares = [(n - 1, r)]
        pares += [((r + d) % (n - 1), (r - d) % (n - 1))
                  for d in range(1, n // 2)]
        fecha = []
        for q, (a, b) in enumerate(pares):
            if (r + q) % 2:  # alterna quién es local
                a, b = b, a
            fecha.append((puestos[a], puestos[b]))
        ida.append(fecha)
    vuelta = [[(b, a) for a, b in fecha] for fecha in ida]
    return tabla_de(ida + vuelta, n)


def fechas_gemelas(tabla: Tabla) -> int:
    """Parejas de fechas con los mismos enfrentamientos: cada equipo
    tiene el mismo rival en las dos, con la localía invertida."""
    fechas = len(tabla[0])
    return sum(1 for r, s in combinations(range(fechas), 2)
               if all(fila[r][0] == fila[s][0] for fila in tabla))


# [evaluar_ini]
def distancia_y_violaciones(
    tabla: Tabla, c: Sequence[Sequence[int]], maximo: int = 3
) -> tuple[int, int]:
    """Distancia total del calendario y número de violaciones de las
    dos reglas: fechas de más en una racha en casa o fuera, y partidos
    de ida y vuelta en fechas seguidas."""
    distancia = violaciones = 0
    for e, fila in enumerate(tabla):
        lugar, racha, antes = e, 0, None
        for r, (rival, en_casa) in enumerate(fila):
            sede = e if en_casa else rival
            distancia += c[lugar][sede]
            lugar = sede
            racha = racha + 1 if en_casa == antes else 1
            antes = en_casa
            if racha > maximo:
                violaciones += 1
            if r > 0 and fila[r - 1][0] == rival and e < rival:
                violaciones += 1
        distancia += c[lugar][e]  # vuelve a su sede
    return distancia, violaciones
# [evaluar_fin]


def intercambiar_localias(tabla: Tabla, i: int, j: int) -> Tabla:
    """Los dos partidos entre i y j cambian de sede."""
    nueva = [fila[:] for fila in tabla]
    for r, (rival, en_casa) in enumerate(tabla[i]):
        if rival == j:
            nueva[i][r] = (j, not en_casa)
            nueva[j][r] = (i, en_casa)
    return nueva


def intercambiar_fechas(tabla: Tabla, k: int, m: int) -> Tabla:
    """Todos los partidos de la fecha k pasan a la m y viceversa."""
    nueva = [fila[:] for fila in tabla]
    for fila in nueva:
        fila[k], fila[m] = fila[m], fila[k]
    return nueva


# [parcial_fechas_ini]
def intercambio_parcial_de_fechas(
    tabla: Tabla, i: int, k: int, m: int
) -> Tabla:
    """El equipo i intercambia sus partidos de las fechas k y m, y con
    él, los equipos que hagan falta: sus rivales de esas fechas, los
    rivales de estos, etcétera."""
    grupo, pendientes = {i}, [i]
    while pendientes:
        e = pendientes.pop()
        for r in (k, m):
            rival = tabla[e][r][0]
            if rival not in grupo:
                grupo.add(rival)
                pendientes.append(rival)
    nueva = [fila[:] for fila in tabla]
    for e in grupo:
        nueva[e][k], nueva[e][m] = nueva[e][m], nueva[e][k]
    return nueva
# [parcial_fechas_fin]


def _cambiar_en_fecha(tabla: Tabla, i: int, j: int, r: int) -> None:
    """En la fecha r, i juega el partido de j, y j el de i (modifica
    la tabla). Los rivales de i y de j conservan su localía."""
    (a, casa_i), (b, casa_j) = tabla[i][r], tabla[j][r]
    tabla[i][r], tabla[j][r] = (b, casa_j), (a, casa_i)
    tabla[a][r] = (j, not casa_i)
    tabla[b][r] = (i, not casa_j)


def intercambio_parcial_de_equipos(
    tabla: Tabla, i: int, j: int, k: int
) -> Tabla | None:
    """En la fecha k, i juega el partido de j, y j el de i, y lo mismo
    en las fechas que hagan falta: como i ya tenía ese partido en otra
    fecha, allí también intercambian, y así hasta cerrar la cadena.
    Devuelve None si i y j juegan entre sí en la fecha k."""
    if tabla[i][k][0] == j:
        return None
    fecha_de = {celda: r for r, celda in enumerate(tabla[i])}
    nueva = [fila[:] for fila in tabla]
    r = k
    while True:
        _cambiar_en_fecha(nueva, i, j, r)
        r = fecha_de[tabla[j][r]]  # donde i tenía el partido que recibe
        if r == k:
            return nueva


def intercambiar_equipos(tabla: Tabla, i: int, j: int) -> Tabla:
    """i y j intercambian sus partidos de todas las fechas, salvo las
    dos en que juegan entre sí."""
    nueva = [fila[:] for fila in tabla]
    for r, (rival, _) in enumerate(tabla[i]):
        if rival != j:
            _cambiar_en_fecha(nueva, i, j, r)
    return nueva


def vecinos(tabla: Tabla, tipo: str) -> Iterator[Tabla]:
    """Todos los calendarios que da un tipo de movimiento (puede haber
    repetidos: dos movimientos distintos pueden dar la misma tabla)."""
    n, fechas = len(tabla), len(tabla[0])
    if tipo == "localias":
        for i, j in combinations(range(n), 2):
            yield intercambiar_localias(tabla, i, j)
    elif tipo == "fechas":
        for k, m in combinations(range(fechas), 2):
            yield intercambiar_fechas(tabla, k, m)
    elif tipo == "equipos":
        for i, j in combinations(range(n), 2):
            yield intercambiar_equipos(tabla, i, j)
    elif tipo == "parcial_fechas":
        for i in range(n):
            for k, m in combinations(range(fechas), 2):
                yield intercambio_parcial_de_fechas(tabla, i, k, m)
    elif tipo == "parcial_equipos":
        for i, j in combinations(range(n), 2):
            for k in range(fechas):
                nueva = intercambio_parcial_de_equipos(tabla, i, j, k)
                if nueva is not None:
                    yield nueva
    else:
        raise ValueError(f"movimiento desconocido: {tipo}")


# [vecino_ini]
def movimiento_al_azar(
    tabla: Tabla, tipos: Sequence[str], rng: random.Random
) -> Tabla:
    """Sortea un tipo de movimiento entre ``tipos`` y después sus
    equipos y sus fechas; repite si el movimiento no se puede hacer."""
    n, fechas = len(tabla), len(tabla[0])
    while True:
        tipo = rng.choice(tipos)
        i, j = rng.sample(range(n), 2)
        k, m = rng.sample(range(fechas), 2)
        if tipo == "localias":
            return intercambiar_localias(tabla, i, j)
        if tipo == "fechas":
            return intercambiar_fechas(tabla, k, m)
        if tipo == "equipos":
            return intercambiar_equipos(tabla, i, j)
        if tipo == "parcial_fechas":
            return intercambio_parcial_de_fechas(tabla, i, k, m)
        nueva = intercambio_parcial_de_equipos(tabla, i, j, k)
        if nueva is not None:
            return nueva


def vecino_torneo(
    c: Sequence[Sequence[int]], tipos: Sequence[str], peso: int,
    maximo: int = 3,
) -> Callable[[Tabla, int, random.Random], tuple[Tabla, int]]:
    """Función ``vecino`` para ``mh.recocido``: un calendario vecino al
    azar y su costo, la distancia más ``peso`` por cada violación."""
    for tipo in tipos:
        if tipo not in MOVIMIENTOS:
            raise ValueError(f"movimiento desconocido: {tipo}")

    def vecino(tabla: Tabla, valor: int, rng: random.Random):
        nueva = movimiento_al_azar(tabla, tipos, rng)
        distancia, violaciones = distancia_y_violaciones(nueva, c, maximo)
        return nueva, distancia + peso * violaciones

    return vecino
# [vecino_fin]
