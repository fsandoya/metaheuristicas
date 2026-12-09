"""Lectura y generación de instancias de prueba.

Formatos admitidos:

* TSPLIB 95 (Reinelt, 1991): TSP con coordenadas o matriz explícita.
* CVRPLIB (formato TSPLIB extendido) y sus archivos de solución .sol.
* Flow shop de Taillard (1993) y un formato simple propio del libro.
* Job shop en el formato de OR-Library.
* Mochila 0-1 en un formato simple propio del libro, y generador de
  las clases de Pisinger (2005).
* Matrices de distancias en CSV: una fila de encabezado con los
  nombres y una fila por lugar (cuadro del MTOP, gasolineras).
* Lugares con coordenadas geográficas en CSV (gasolineras).
* Torneo itinerante en el formato XML de RobinX (Van Bulck et al.,
  2020): solo los equipos y las distancias.

Los nodos se renumeran desde 0. En el CVRP el depósito queda en el
índice 0 y los clientes en 1, ..., n.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mh.aleatorio import crear_generador
from mh.distancias import Punto, matriz_distancias
from mh.mochila import InstanciaMochila

# ----------------------------------------------------------------------
# Lectura genérica del formato TSPLIB
# ----------------------------------------------------------------------

_SECCION = re.compile(r"^[A-Z_]+_SECTION$")


def _leer_tsplib_crudo(texto: str) -> tuple[dict, dict]:
    """Separa un archivo TSPLIB en encabezado y secciones.

    Devuelve dos diccionarios: claves del encabezado (texto) y, por
    cada sección, la lista de filas (cada fila, lista de cadenas).
    """
    encabezado: dict[str, str] = {}
    secciones: dict[str, list[list[str]]] = {}
    actual: str | None = None
    for linea in texto.splitlines():
        linea = linea.strip()
        if not linea:
            continue
        if linea == "EOF":
            break
        if _SECCION.match(linea):
            actual = linea
            secciones[actual] = []
        elif ":" in linea and not linea[0].isdigit():
            clave, valor = linea.split(":", 1)
            encabezado[clave.strip().upper()] = valor.strip()
            actual = None
        elif actual is not None:
            secciones[actual].append(linea.split())
    return encabezado, secciones


def _numero(cadena: str) -> float | int:
    """Convierte a int si es entero; si no, a float."""
    valor = float(cadena)
    return int(valor) if valor.is_integer() else valor


def _matriz_explicita(
    numeros: list[float], n: int, formato: str
) -> np.ndarray:
    """Construye la matriz completa a partir de EDGE_WEIGHT_SECTION."""
    matriz = np.zeros((n, n), dtype=float)
    k = 0
    if formato == "FULL_MATRIX":
        return np.array(numeros, dtype=float).reshape(n, n)
    for i in range(n):
        if formato == "UPPER_ROW":
            columnas = range(i + 1, n)
        elif formato == "UPPER_DIAG_ROW":
            columnas = range(i, n)
        elif formato == "LOWER_ROW":
            columnas = range(0, i)
        elif formato == "LOWER_DIAG_ROW":
            columnas = range(0, i + 1)
        else:
            raise ValueError(f"EDGE_WEIGHT_FORMAT no admitido: {formato}")
        for j in columnas:
            matriz[i, j] = matriz[j, i] = numeros[k]
            k += 1
    return matriz


def _a_enteros_si_corresponde(matriz: np.ndarray) -> np.ndarray:
    """Usa enteros si todos los valores lo son (caso usual en TSPLIB)."""
    if np.all(np.equal(np.mod(matriz, 1), 0)):
        return matriz.astype(int)
    return matriz


def _coordenadas(filas: list[list[str]]) -> list[Punto]:
    """Lee NODE_COORD_SECTION: "id x y" por fila, en orden de id."""
    ordenadas = sorted(filas, key=lambda fila: int(fila[0]))
    return [(float(fila[1]), float(fila[2])) for fila in ordenadas]


# ----------------------------------------------------------------------
# TSP
# ----------------------------------------------------------------------


@dataclass
class InstanciaTSP:
    """Instancia del problema del agente viajero (TSP simétrico)."""

    nombre: str
    distancias: np.ndarray
    coordenadas: list[Punto] | None = None
    tipo_distancia: str = "EUC_2D"

    @property
    def n(self) -> int:
        """Número de ciudades."""
        return len(self.distancias)


def leer_tsplib(
    ruta: str | Path, tipo_distancia: str | None = None
) -> InstanciaTSP:
    """Lee un archivo TSPLIB de tipo TSP.

    ``tipo_distancia`` permite reemplazar el EDGE_WEIGHT_TYPE del
    archivo, por ejemplo con "REAL" para usar distancias sin redondeo.
    """
    texto = Path(ruta).read_text(encoding="utf-8")
    encabezado, secciones = _leer_tsplib_crudo(texto)
    nombre = encabezado.get("NAME", Path(ruta).stem)
    n = int(encabezado["DIMENSION"])
    tipo = tipo_distancia or encabezado.get("EDGE_WEIGHT_TYPE", "EUC_2D")
    coordenadas = None
    if "NODE_COORD_SECTION" in secciones:
        coordenadas = _coordenadas(secciones["NODE_COORD_SECTION"])
    if tipo == "EXPLICIT":
        numeros = [
            float(x)
            for fila in secciones["EDGE_WEIGHT_SECTION"]
            for x in fila
        ]
        formato = encabezado.get("EDGE_WEIGHT_FORMAT", "FULL_MATRIX")
        matriz = _matriz_explicita(numeros, n, formato)
        distancias = _a_enteros_si_corresponde(matriz)
    else:
        if coordenadas is None:
            raise ValueError("faltan coordenadas en el archivo")
        distancias = matriz_distancias(coordenadas, tipo)
    return InstanciaTSP(nombre, distancias, coordenadas, tipo)


def leer_tour_tsplib(ruta: str | Path) -> list[int]:
    """Lee un recorrido TSPLIB (.opt.tour) y lo devuelve desde 0.

    TSPLIB numera las ciudades desde 1 y termina la sección
    TOUR_SECTION con -1.
    """
    ciudades: list[int] = []
    leyendo = False
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea.startswith("TOUR_SECTION"):
            leyendo = True
            continue
        if not leyendo:
            continue
        for valor in linea.split():
            if valor in ("-1", "EOF"):
                return ciudades
            ciudades.append(int(valor) - 1)
    return ciudades


def leer_optimos_tsplib(ruta: str | Path) -> dict[str, int]:
    """Valores óptimos de bestSolutions.txt de TSPLIB.

    Cada línea tiene la forma "nombre : valor", y el valor puede ir
    seguido de un comentario.
    """
    valores = {}
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        if ":" in linea:
            nombre, valor = linea.split(":", 1)
            valores[nombre.strip()] = int(valor.split()[0])
    return valores


def generar_puntos(
    n: int, semilla: int, lado: float = 100.0
) -> list[Punto]:
    """Genera ``n`` puntos uniformes en el cuadrado [0, lado]²."""
    rng = crear_generador(semilla)
    return [(rng.uniform(0, lado), rng.uniform(0, lado))
            for _ in range(n)]


# ----------------------------------------------------------------------
# CVRP
# ----------------------------------------------------------------------


@dataclass
class InstanciaCVRP:
    """Instancia del problema de ruteo de vehículos con capacidad.

    El depósito es el nodo 0 y ``demandas[0] == 0``.
    """

    nombre: str
    coordenadas: list[Punto]
    demandas: list[int]
    capacidad: int
    distancias: np.ndarray
    num_vehiculos: int | None = None

    @property
    def num_clientes(self) -> int:
        """Número de clientes (sin contar el depósito)."""
        return len(self.demandas) - 1


def leer_cvrplib(
    ruta: str | Path, tipo_distancia: str | None = None
) -> InstanciaCVRP:
    """Lee una instancia CVRP en formato CVRPLIB (TSPLIB extendido).

    El depósito se mueve al índice 0; los demás nodos conservan su
    orden. ``num_vehiculos`` se toma del sufijo "-kNN" del nombre, si
    existe (en los conjuntos A, B y P es el mínimo de vehículos).
    """
    texto = Path(ruta).read_text(encoding="utf-8")
    encabezado, secciones = _leer_tsplib_crudo(texto)
    nombre = encabezado.get("NAME", Path(ruta).stem)
    tipo = tipo_distancia or encabezado.get("EDGE_WEIGHT_TYPE", "EUC_2D")
    coordenadas = _coordenadas(secciones["NODE_COORD_SECTION"])
    filas = sorted(secciones["DEMAND_SECTION"], key=lambda f: int(f[0]))
    demandas = [int(fila[1]) for fila in filas]
    depositos = [
        int(x) for fila in secciones["DEPOT_SECTION"] for x in fila
    ]
    deposito = depositos[0] - 1  # el archivo numera desde 1
    orden = [deposito] + [
        i for i in range(len(coordenadas)) if i != deposito
    ]
    coordenadas = [coordenadas[i] for i in orden]
    demandas = [demandas[i] for i in orden]
    k = re.search(r"-k(\d+)", nombre)
    return InstanciaCVRP(
        nombre=nombre,
        coordenadas=coordenadas,
        demandas=demandas,
        capacidad=int(encabezado["CAPACITY"]),
        distancias=matriz_distancias(coordenadas, tipo),
        num_vehiculos=int(k.group(1)) if k else None,
    )


def leer_solucion_cvrplib(
    ruta: str | Path,
) -> tuple[list[list[int]], float | None]:
    """Lee un archivo .sol de CVRPLIB.

    Cada línea "Route #r: c1 c2 ..." numera los clientes de 1 a n sin
    el depósito, que es justo la numeración de ``InstanciaCVRP`` cuando
    el depósito es el primer nodo del archivo (caso de los conjuntos
    A, B, P y X). Devuelve las rutas y el costo declarado.
    """
    rutas: list[list[int]] = []
    costo: float | None = None
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea.lower().startswith("route"):
            clientes = linea.split(":", 1)[1].split()
            rutas.append([int(c) for c in clientes])
        elif linea.lower().startswith("cost"):
            costo = _numero(linea.split()[1])
    return rutas, costo


# ----------------------------------------------------------------------
# Flow shop de permutación
# ----------------------------------------------------------------------


@dataclass
class InstanciaFlowShop:
    """Instancia del flow shop de permutación.

    ``tiempos[i][j]`` es el tiempo del trabajo j en la máquina i
    (notación de Pinedo, 2022, y de los archivos de Taillard).
    """

    nombre: str
    tiempos: list[list[int]]
    cota_superior: int | None = None
    cota_inferior: int | None = None

    @property
    def num_maquinas(self) -> int:
        """Número de máquinas m."""
        return len(self.tiempos)

    @property
    def num_trabajos(self) -> int:
        """Número de trabajos n."""
        return len(self.tiempos[0])


def leer_taillard(ruta: str | Path) -> list[InstanciaFlowShop]:
    """Lee un archivo de Taillard (1993) con una o varias instancias.

    Las cotas del archivo son las de 1993. Muchas mejores soluciones
    conocidas son posteriores: verifíquelas antes de calcular gaps.
    """
    texto = Path(ruta).read_text(encoding="utf-8")
    bloques = texto.split("number of jobs")[1:]
    instancias = []
    for k, bloque in enumerate(bloques, start=1):
        lineas = [x for x in bloque.splitlines() if x.strip()]
        n, m, _semilla, superior, inferior = map(int, lineas[1].split())
        filas = lineas[3 : 3 + m]  # lineas[2] es "processing times :"
        tiempos = [[int(x) for x in fila.split()] for fila in filas]
        if any(len(fila) != n for fila in tiempos):
            raise ValueError(f"bloque {k}: filas de longitud incorrecta")
        nombre = f"{Path(ruta).stem}_{k}"
        instancias.append(
            InstanciaFlowShop(nombre, tiempos, superior, inferior)
        )
    return instancias


# [taillard_ini]
def unif_taillard(semilla: int, bajo: int, alto: int) -> tuple[int, int]:
    """Generador de Taillard (1993): devuelve (nueva semilla, número).

    Es el generador lineal congruencial m = 2^31 - 1, a = 16807, con
    el método de Schrage para no desbordar enteros de 32 bits.
    """
    m, a, b, c = 2_147_483_647, 16_807, 127_773, 2_836
    k = semilla // b
    semilla = a * (semilla % b) - k * c
    if semilla < 0:
        semilla += m
    valor_0_1 = semilla / m
    return semilla, bajo + int(valor_0_1 * (alto - bajo + 1))


def generar_taillard(
    semilla: int, num_trabajos: int, num_maquinas: int
) -> list[list[int]]:
    """Tiempos de proceso de una instancia de Taillard (1993).

    Con la semilla publicada reproduce exactamente las instancias
    ta001-ta120: tiempos uniformes en 1..99, máquina por máquina.
    """
    tiempos = []
    for _ in range(num_maquinas):
        fila = []
        for _ in range(num_trabajos):
            semilla, p = unif_taillard(semilla, 1, 99)
            fila.append(p)
        tiempos.append(fila)
    return tiempos
# [taillard_fin]


def instancia_taillard(nombre: str,
                       ruta: str | Path) -> InstanciaFlowShop:
    """Genera la instancia ``nombre`` (p. ej. "ta001") de Taillard.

    ``ruta`` es la tabla ``instancias/taillard/taillard1993.txt``, con
    una línea por instancia: nombre, n, m, semilla y las cotas
    superior e inferior publicadas en 1993.
    """
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        campos = linea.split()
        if campos and campos[0] == nombre:
            n, m, semilla, superior, inferior = map(int, campos[1:6])
            tiempos = generar_taillard(semilla, n, m)
            return InstanciaFlowShop(nombre, tiempos, superior, inferior)
    raise KeyError(f"{nombre} no está en {ruta}")


def leer_optimos_taillard(ruta: str | Path) -> dict[str, int]:
    """Makespan óptimo de cada instancia, del archivo
    ``instancias/taillard/optimos.txt``: una línea "nombre valor" por
    instancia; las que empiezan con # son comentarios."""
    valores = {}
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        campos = linea.split()
        if campos and not campos[0].startswith("#"):
            valores[campos[0]] = int(campos[1])
    return valores


def leer_flowshop_simple(ruta: str | Path) -> InstanciaFlowShop:
    """Lee el formato simple del libro.

    Primera línea útil: "n m". Luego m filas con n tiempos (una fila
    por máquina). Las líneas que empiezan con # son comentarios.
    """
    lineas = [
        x.split()
        for x in Path(ruta).read_text(encoding="utf-8").splitlines()
        if x.strip() and not x.lstrip().startswith("#")
    ]
    n, m = int(lineas[0][0]), int(lineas[0][1])
    tiempos = [[int(x) for x in fila] for fila in lineas[1 : 1 + m]]
    if len(tiempos) != m or any(len(f) != n for f in tiempos):
        raise ValueError('dimensiones inconsistentes con "n m"')
    return InstanciaFlowShop(Path(ruta).stem, tiempos)


# ----------------------------------------------------------------------
# Job shop
# ----------------------------------------------------------------------


@dataclass
class InstanciaJobShop:
    """Instancia del job shop.

    ``operaciones[j]`` es la ruta tecnológica del trabajo j: lista de
    pares (máquina, tiempo) en el orden obligatorio de proceso.
    """

    nombre: str
    operaciones: list[list[tuple[int, int]]]

    @property
    def num_trabajos(self) -> int:
        """Número de trabajos."""
        return len(self.operaciones)

    @property
    def num_maquinas(self) -> int:
        """Número de máquinas (índice máximo + 1)."""
        return 1 + max(maq for ruta in self.operaciones
                       for maq, _ in ruta)


def leer_jobshop_orlib(ruta: str | Path) -> InstanciaJobShop:
    """Lee una instancia de job shop en el formato de OR-Library.

    Primera línea útil: "n m". Luego una fila por trabajo con m pares
    "máquina tiempo"; las máquinas se numeran desde 0.
    """
    lineas = [
        x.split()
        for x in Path(ruta).read_text(encoding="utf-8").splitlines()
        if x.strip() and not x.lstrip().startswith("#")
    ]
    n = int(lineas[0][0])
    operaciones = []
    for fila in lineas[1 : 1 + n]:
        valores = [int(x) for x in fila]
        pares = list(zip(valores[0::2], valores[1::2]))
        operaciones.append(pares)
    return InstanciaJobShop(Path(ruta).stem, operaciones)


# ----------------------------------------------------------------------
# Mochila 0-1
# ----------------------------------------------------------------------

CLASES_MOCHILA = ("no_correlacionada", "debil", "fuerte")


def leer_mochila(ruta: str | Path) -> InstanciaMochila:
    """Lee una mochila en el formato del libro (instancias/libro).

    Líneas "CAPACIDAD: W" y "OBJETOS: n", seguidas de n filas
    "j valor peso" con j = 1, ..., n. Lo que sigue a # es comentario.
    """
    capacidad, valores, pesos = None, [], []
    for linea in Path(ruta).read_text(encoding="utf-8").splitlines():
        linea = linea.split("#", 1)[0].strip()
        if not linea or linea.startswith(("NOMBRE", "COMENTARIO")):
            continue
        if linea.startswith("CAPACIDAD"):
            capacidad = _numero(linea.split(":", 1)[1].strip())
        elif linea.startswith(("OBJETOS", "FIN")):
            continue
        else:
            _, valor, peso = linea.split()
            valores.append(_numero(valor))
            pesos.append(_numero(peso))
    if capacidad is None:
        raise ValueError("falta la línea CAPACIDAD")
    return InstanciaMochila(valores, pesos, capacidad)


def leer_distancias_csv(
    ruta: str | Path,
) -> tuple[list[str], list[list[int]]]:
    """Lee una matriz de distancias en CSV (codificación UTF-8).

    La primera fila es "lugar,nombre_1,...,nombre_n"; cada una de las
    n filas siguientes es "nombre_i,d_i1,...,d_in". Devuelve los nombres
    y la matriz como lista de listas de enteros. Comprueba que la
    matriz sea cuadrada y que los nombres de filas y columnas coincidan.
    """
    with open(ruta, encoding="utf-8", newline="") as archivo:
        filas = list(csv.reader(archivo))
    nombres = filas[0][1:]
    matriz = [[int(x) for x in fila[1:]] for fila in filas[1:]]
    if [fila[0] for fila in filas[1:]] != nombres:
        raise ValueError("los nombres de filas y columnas no coinciden")
    if any(len(fila) != len(nombres) for fila in matriz):
        raise ValueError("la matriz no es cuadrada")
    return nombres, matriz


@dataclass(frozen=True)
class Lugar:
    """Un lugar con coordenadas geográficas en grados decimales."""

    id: int
    nombre: str
    lon: float
    lat: float


def leer_lugares_csv(ruta: str | Path) -> list[Lugar]:
    """Lee lugares de un CSV con columnas id, nombre, lon y lat."""
    with open(ruta, encoding="utf-8", newline="") as archivo:
        return [
            Lugar(int(f["id"]), f["nombre"], float(f["lon"]),
                  float(f["lat"]))
            for f in csv.DictReader(archivo)
        ]


def generar_mochila(
    n: int, rango: int, clase: str, semilla: int
) -> InstanciaMochila:
    """Mochila aleatoria de una de las clases de Pisinger (2005).

    Los pesos son enteros uniformes en [1, rango]. Los valores son:
    uniformes en [1, rango] ("no_correlacionada"); uniformes en
    [w_j - rango/10, w_j + rango/10] y al menos 1 ("debil"); o
    w_j + rango/10 ("fuerte"). La capacidad es la mitad de la suma de
    los pesos, redondeada hacia abajo: esta elección es del libro.
    """
    if clase not in CLASES_MOCHILA:
        raise ValueError(f"clase desconocida: {clase}")
    rng = crear_generador(semilla)
    decimo = rango // 10
    pesos = [rng.randint(1, rango) for _ in range(n)]
    if clase == "no_correlacionada":
        valores = [rng.randint(1, rango) for _ in range(n)]
    elif clase == "debil":
        valores = [max(1, rng.randint(w - decimo, w + decimo))
                   for w in pesos]
    else:
        valores = [w + decimo for w in pesos]
    return InstanciaMochila(valores, pesos, sum(pesos) // 2)


# ----------------------------------------------------------------------
# Torneo itinerante
# ----------------------------------------------------------------------

_ATRIBUTO = re.compile(r'(\w+)="([^"]*)"')


@dataclass
class InstanciaTTP:
    """Instancia del torneo itinerante: una sede por equipo y la
    distancia entre cada par de sedes."""

    nombre: str
    equipos: list[str]
    distancias: list[list[int]]

    @property
    def n(self) -> int:
        """Número de equipos."""
        return len(self.equipos)


def leer_ttp_robinx(ruta: str | Path) -> InstanciaTTP:
    """Lee los equipos y las distancias de una instancia del torneo
    itinerante en el formato XML de RobinX (Van Bulck et al., 2020).

    Solo se usan las etiquetas ``team`` y ``distance``; las reglas del
    archivo (rachas de tres fechas como máximo y sin repeticiones) son
    las de la Definición 4.7 y no se leen.
    """
    texto = Path(ruta).read_text(encoding="utf-8")
    nombres = {}
    for etiqueta in re.findall(r"<team\s([^>]*)/>", texto):
        campos = dict(_ATRIBUTO.findall(etiqueta))
        nombres[int(campos["id"])] = campos["name"]
    n = len(nombres)
    if sorted(nombres) != list(range(n)):
        raise ValueError("los equipos no están numerados de 0 a n - 1")
    distancias: list[list[int | None]] = [[None] * n for _ in range(n)]
    for etiqueta in re.findall(r"<distance\s([^>]*)/>", texto):
        campos = dict(_ATRIBUTO.findall(etiqueta))
        i, j = int(campos["team1"]), int(campos["team2"])
        distancias[i][j] = int(campos["dist"])
    if any(d is None for fila in distancias for d in fila):
        raise ValueError("faltan distancias en el archivo")
    return InstanciaTTP(Path(ruta).stem, [nombres[k] for k in range(n)],
                        distancias)
