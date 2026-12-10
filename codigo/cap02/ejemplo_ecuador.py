"""Ejemplos del capítulo 2 con la red de fibra óptica de 9 ciudades.

A partir de ``instancias/libro/ecuador9.red`` genera:

- tablas/cap02/traza_dijkstra.tex: el Algoritmo 2.3 desde Riobamba;
- tablas/cap02/hamilton.tex: los ciclos hamiltonianos de la red;
- tablas/cap02/ecuador_cifras.tex: las cifras que cita el texto;
- figuras/cap02/red_ecuador.pdf, figuras/cap02/arboles_ecuador.pdf y
  figuras/cap02/hamilton_ecuador.pdf.

Los vértices se numeran desde 1 en las tablas, como en el texto. No hay
aleatoriedad. Uso, desde la carpeta codigo/:
python -m cap02.ejemplo_ecuador
"""

from __future__ import annotations

from collections.abc import Sequence

from mh.arboles import kruskal, prim
from mh.caminos import camino, dijkstra
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.grafos import (
    INFINITO,
    Red,
    aristas,
    costo_total,
    crear_red,
    grado,
    leer_red,
    num_aristas,
)
from mh.graficos import (
    crear_paneles,
    dibujar_red,
    estilo_libro,
    guardar_figura,
)
from mh.recorridos import bfs, ciclos_hamiltonianos
from mh.rutas import INSTANCIAS, carpeta_figuras, carpeta_tablas

RUTA = INSTANCIAS / "libro" / "ecuador9.red"
FUENTE = "cap02/ejemplo_ecuador.py (sin aleatoriedad)"
# Origen de los ejemplos de Dijkstra y de Prim: Riobamba (3 en el
# texto). Desde Riobamba, el algoritmo de Dijkstra mejora dos etiquetas
# ya finitas; desde Quito no mejoraría ninguna.
ORIGEN = 2
# Enlaces cuyo costo cita el ejemplo de Prim (sección 2.6).
ENLACES_PRIM = {
    "EcuPuyoZamora": ("Puyo", "Zamora"),
    "EcuLojaZamora": ("Loja", "Zamora"),
    "EcuQuevedoMachala": ("Quevedo", "Machala"),
    "EcuGuayaquilMachala": ("Guayaquil", "Machala"),
    "EcuRiobambaCuenca": ("Riobamba", "Cuenca"),
    "EcuCuencaMachala": ("Cuenca", "Machala"),
}
# Único enlace cuya distancia es de OSRM y no del MTOP (sección 2.1).
ENLACE_OSRM = ("Quevedo", "Riobamba")
# Dos subciclos que dan grado 2 a cada ciudad (sección 2.7), en la
# numeración de Python: un triángulo y un hexágono.
SUBCICLOS = [[1, 4, 6], [0, 2, 5, 7, 8, 3]]
# Posición del nombre de cada ciudad respecto de su vértice (puntos).
DESPLAZAMIENTO = {
    "Quito": (0, 9, "center"), "Quevedo": (-9, 0, "right"),
    "Riobamba": (-9, -3, "right"), "Puyo": (9, 0, "left"),
    "Guayaquil": (-9, 0, "right"), "Cuenca": (-8, 6, "right"),
    "Machala": (-9, 0, "right"), "Loja": (-9, -3, "right"),
    "Zamora": (9, -3, "left"),
}
# Ubicación del costo en aristas muy juntas o muy cortas: (t, dx, dy).
UBICACION = {(1, 4): (0.45, -8, 0), (1, 6): (0.55, 9, 0),
             (3, 8): (0.35, 0, 0), (4, 6): (0.5, -9, 0),
             (7, 8): (0.5, 0, -9)}


def texto_ciclo(ciclo: Sequence[int]) -> str:
    """Ciclo en la numeración del texto: [0, 2, 1] -> "1-3-2-1"."""
    return "-".join(str(v + 1) for v in [*ciclo, ciclo[0]])


def longitud_ciclo(red: Red, ciclo: Sequence[int]) -> int:
    """Suma de los costos de las aristas de un ciclo de la red."""
    pares = zip(ciclo, [*ciclo[1:], ciclo[0]])
    return sum(red.ady[a][b] for a, b in pares)


def etiqueta(valor, previo: int | None, fija: bool) -> str:
    """Celda de una traza: valor con el predecesor como subíndice.

    Las etiquetas ya fijadas van en negrita. El subíndice se escribe
    con \\sb, porque escribir_tabla_latex protege el carácter "_".
    """
    if valor == INFINITO:
        return r"\(\infty\)"
    cuerpo = rf"\mathbf{{{valor}}}" if fija else str(valor)
    indice = "" if previo is None else rf"\sb{{{previo + 1}}}"
    return rf"\({cuerpo}{indice}\)"


def filas_traza(traza: list, n: int, inicial) -> list[list[str]]:
    """Filas de las trazas de Dijkstra y de Prim: una por iteración."""
    filas = [["0", "--", *[etiqueta(v, None, False) for v in inicial]]]
    fijados: set[int] = set()
    for k, (i, etiquetas, previos) in enumerate(traza, start=1):
        fijados.add(i)
        celdas = [etiqueta(etiquetas[j], previos[j], j in fijados)
                  for j in range(n)]
        filas.append([str(k), str(i + 1), *celdas])
    return filas


def mejoras(traza: list, n: int, origen: int) -> list[tuple]:
    """Etiquetas finitas que bajan durante una traza de Dijkstra o de
    Prim: tuplas (iteración, vértice fijado, vértice cuya etiqueta
    baja, etiqueta anterior, etiqueta nueva)."""
    previa = [0 if j == origen else INFINITO for j in range(n)]
    resultado = []
    for k, (i, etiquetas, _) in enumerate(traza, start=1):
        for j in range(n):
            if previa[j] != INFINITO and etiquetas[j] < previa[j]:
                resultado.append((k, i, j, previa[j], etiquetas[j]))
        previa = list(etiquetas)
    return resultado


def texto_mejora(red: Red, d: list, mejora: tuple) -> str:
    """La relajación que baja una etiqueta: "255 + 170 = 425 < 508"."""
    _, i, j, antes, nueva = mejora
    return f"{d[i]} + {red.ady[i][j]} = {nueva} < {antes}"


def escribir_traza_dijkstra(red: Red) -> tuple[list, list, list]:
    """Traza del Algoritmo 2.3 desde el origen."""
    traza: list = []
    d, p = dijkstra(red, ORIGEN, traza)
    inicial = [0 if j == ORIGEN else INFINITO for j in range(red.n)]
    escribir_tabla_latex(
        carpeta_tablas(2) / "traza_dijkstra.tex",
        ["It.", "Fija", *[f"\\(d({j + 1})\\)" for j in range(red.n)]],
        filas_traza(traza, red.n, inicial),
        alineacion="cc|" + "r" * red.n, fuente=FUENTE,
    )
    return d, p, traza


def ciclo_cerrado(bosque: list, n: int, i: int, j: int) -> str:
    """Camino de i a j en el bosque ya construido, como "6-7-8": el
    ciclo que cerraría la arista {i, j} (pruebas de kruskal)."""
    _, padre, _ = bfs(crear_red(n, bosque), i)
    return "-".join(str(v + 1) for v in camino(padre, i, j))


def escribir_tabla_hamilton(red: Red) -> list[tuple[int, list[int]]]:
    """Los ciclos hamiltonianos de la red, de menor a mayor longitud."""
    ciclos = sorted(
        (longitud_ciclo(red, c), c) for c in ciclos_hamiltonianos(red)
    )
    filas = [[k, texto_ciclo(c), largo]
             for k, (largo, c) in enumerate(ciclos, start=1)]
    escribir_tabla_latex(
        carpeta_tablas(2) / "hamilton.tex",
        ["N.º", "Ciclo hamiltoniano", "Longitud (km)"],
        filas, alineacion="rlr", fuente=FUENTE,
    )
    return ciclos


def pareos(vertices: list[int]) -> list[list[tuple[int, int]]]:
    """Todas las formas de agrupar un número par de vértices en pares."""
    if not vertices:
        return [[]]
    primero, resto = vertices[0], vertices[1:]
    resultado = []
    for k, otro in enumerate(resto):
        quedan = resto[:k] + resto[k + 1:]
        for pareo in pareos(quedan):
            resultado.append([(primero, otro), *pareo])
    return resultado


def cartero(red: Red) -> tuple[list[int], list[tuple[int, list]]]:
    """Vértices de grado impar y costo de cada forma de emparejarlos.

    El costo de un par es la distancia del camino mínimo entre ambos
    (sección 2.7, problema del cartero chino).
    """
    impares = [v for v in range(red.n) if grado(red, v) % 2 == 1]
    distancia = {v: dijkstra(red, v)[0] for v in impares}
    opciones = [
        (sum(distancia[a][b] for a, b in pareo), pareo)
        for pareo in pareos(impares)
    ]
    return impares, sorted(opciones)


def posiciones(red: Red) -> list[tuple[float, float]]:
    """Coordenadas para dibujar: (longitud, latitud)."""
    return [(lon, lat) for lat, lon in red.coordenadas]


def poner_nombres(ejes, red: Red) -> None:
    """Escribe el nombre de cada ciudad junto a su vértice."""
    for (x, y), nombre in zip(posiciones(red), red.nombres):
        dx, dy, alineacion = DESPLAZAMIENTO[nombre]
        ejes.annotate(nombre, (x, y), xytext=(dx, dy),
                      textcoords="offset points", fontsize=7,
                      ha=alineacion, va="center")


def dibujar_red_ecuador(red: Red) -> None:
    """La red con la longitud de cada conexión posible."""
    estilo_libro()
    figura, (ejes,) = crear_paneles(1, ancho_relativo=0.5,
                                     proporcion=1.6)
    textos = {(i, j): str(c) for i, j, c in aristas(red)}
    dibujar_red(ejes, posiciones(red), aristas(red),
                textos_aristas=textos, ubicacion_textos=UBICACION)
    poner_nombres(ejes, red)
    guardar_figura(figura, carpeta_figuras(2) / "red_ecuador.pdf")


def dibujar_arboles(red: Red, p: list, arbol: list) -> None:
    """(a) Árbol de caminos mínimos desde el origen; (b) árbol
    generador mínimo."""
    estilo_libro()
    figura, ejes = crear_paneles(2, proporcion=0.9)
    caminos = [(p[j], j) for j in range(red.n) if p[j] is not None]
    origen = red.nombres[ORIGEN]
    for panel, resaltadas, titulo in (
        (ejes[0], caminos, f"(a) Caminos mínimos desde {origen}"),
        (ejes[1], arbol, "(b) Árbol generador mínimo"),
    ):
        textos = {(min(i, j), max(i, j)): str(red.ady[i][j])
                  for i, j, *_ in resaltadas}
        dibujar_red(panel, posiciones(red), aristas(red),
                    resaltadas=resaltadas, textos_aristas=textos,
                    ubicacion_textos=UBICACION)
        poner_nombres(panel, red)
        panel.set_title(titulo, fontsize=8)
    guardar_figura(figura, carpeta_figuras(2) / "arboles_ecuador.pdf")


def dibujar_hamilton(red: Red, ciclo: list[int]) -> None:
    """(a) El ciclo hamiltoniano más corto; (b) dos subciclos."""
    estilo_libro()
    figura, ejes = crear_paneles(2, proporcion=0.9)
    hamilton = list(zip(ciclo, [*ciclo[1:], ciclo[0]]))
    subciclos = [par for s in SUBCICLOS
                 for par in zip(s, [*s[1:], s[0]])]
    for panel, resaltadas, titulo in (
        (ejes[0], hamilton, "(a) Ciclo hamiltoniano más corto"),
        (ejes[1], subciclos, "(b) Dos subciclos"),
    ):
        dibujar_red(panel, posiciones(red), aristas(red),
                    resaltadas=resaltadas)
        poner_nombres(panel, red)
        panel.set_title(titulo, fontsize=8)
    guardar_figura(figura, carpeta_figuras(2) / "hamilton_ecuador.pdf")


def texto_pareo(pareo: list[tuple[int, int]]) -> str:
    """Pares de vértices en la numeración del texto: "{1, 2} y {4, 8}"."""
    pares = [f"\\{{{a + 1}, {b + 1}\\}}" for a, b in pareo]
    return " y ".join(pares)


def comprobar_subciclos(red: Red) -> None:
    """Cada ciudad tiene grado 2 en los subciclos y estos usan aristas
    de la red."""
    grados = [0] * red.n
    for s in SUBCICLOS:
        for a, b in zip(s, [*s[1:], s[0]]):
            assert b in red.ady[a], (a, b)
            grados[a] += 1
            grados[b] += 1
    assert grados == [2] * red.n


def cifras_dijkstra(red: Red, d: list, p: list, traza: list) -> dict:
    """Cifras del ejemplo de Dijkstra (sección 2.5). El texto narra
    exactamente dos mejoras de etiquetas: si los datos cambian y no son
    dos, el desempaquetado falla y hay que revisar el texto."""
    puyo = red.nombres.index("Puyo")
    zamora = red.nombres.index("Zamora")
    primera, segunda = mejoras(traza, red.n, ORIGEN)
    caminos = [(p[j], j, red.ady[p[j]][j]) for j in range(red.n)
               if p[j] is not None]
    return {
        "EcuPorPuyo": red.ady[ORIGEN][puyo] + red.ady[puyo][zamora],
        "EcuMejoraUnoAntes": primera[3],
        "EcuMejoraUno": texto_mejora(red, d, primera),
        "EcuEtiquetaLoja": d[red.nombres.index("Loja")],
        "EcuMejoraDos": texto_mejora(red, d, segunda),
        "EcuOrigenZamora": d[zamora],
        "EcuArbolCaminos": costo_total(caminos),
    }


def cifras_prim(red: Red) -> dict:
    """Costos de los enlaces que cita el ejemplo de Prim."""
    indice = red.nombres.index
    return {clave: red.ady[indice(a)][indice(b)]
            for clave, (a, b) in ENLACES_PRIM.items()}


def texto_lista(nombres: Sequence[str]) -> str:
    """["a", "b", "c"] -> "a, b y c"."""
    return ", ".join(nombres[:-1]) + " y " + nombres[-1]


def main() -> None:
    red = leer_red(RUTA)
    d, p, traza_d = escribir_traza_dijkstra(red)
    arbol = kruskal(red)
    traza_p: list = []
    assert costo_total(prim(red, ORIGEN, traza_p)) == costo_total(arbol)
    ciclos = escribir_tabla_hamilton(red)
    comprobar_subciclos(red)
    impares, opciones = cartero(red)
    dibujar_red_ecuador(red)
    dibujar_arboles(red, p, arbol)
    dibujar_hamilton(red, ciclos[0][1])
    n, m = red.n, num_aristas(red)
    a, b = (red.nombres.index(c) for c in ENLACE_OSRM)
    cifras = {
        "EcuAristas": m,
        "EcuDensidad": m / (n * (n - 1) / 2),
        "EcuSuma": costo_total(aristas(red)),
        "EcuQuevedoRiobamba": red.ady[a][b],
        **cifras_dijkstra(red, d, p, traza_d),
        **cifras_prim(red),
        "EcuAGM": costo_total(arbol),
        "EcuNumHamilton": len(ciclos),
        "EcuHamiltonMin": ciclos[0][0],
        "EcuHamiltonMax": ciclos[-1][0],
        "EcuImpares": len(impares),
        "EcuImparesNombres": texto_lista([red.nombres[v]
                                          for v in impares]),
        "EcuParesMin": opciones[0][0],
        "EcuParesMax": opciones[-1][0],
        "EcuCartero": costo_total(aristas(red)) + opciones[0][0],
        "EcuPareoMin": texto_pareo(opciones[0][1]),
    }
    escribir_cifras_latex(carpeta_tablas(2) / "ecuador_cifras.tex",
                          cifras, fuente=FUENTE)
    print(f"Distancias desde {red.nombres[ORIGEN]}:", d)
    print("Mejoras (Dijkstra):", mejoras(traza_d, n, ORIGEN))
    print("Mejoras (Prim):", mejoras(traza_p, n, ORIGEN))
    print("Ciclos hamiltonianos:", [(c, texto_ciclo(x))
                                    for c, x in ciclos])
    print("Impares:", [v + 1 for v in impares])
    for costo, pareo in opciones:
        print("  pareo", [(a + 1, b + 1) for a, b in pareo], costo)
    for clave, valor in cifras.items():
        print(f"{clave}: {valor}")


if __name__ == "__main__":
    main()
