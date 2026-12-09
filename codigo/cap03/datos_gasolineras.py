"""Datos del ejemplo de las gasolineras de Guayaquil (capítulo 3).

A partir de instancias/libro/terminal_pascuales.csv (la terminal de
combustible de la que sale el camión, con el número 0) y de
instancias/libro/gasolineras_gye.csv (las 8 gasolineras que entregó el
autor) consulta dos servicios públicos y guarda:

- instancias/libro/gasolineras_gye_distancias.csv: la distancia por
  calle, en metros, de cada punto a cada otro, según el servicio de
  rutas OSRM (perfil de automóvil). No es simétrica: por las calles de
  un solo sentido, ir de i a j no cuesta lo mismo que ir de j a i;
- instancias/libro/gasolineras_gye_mapa.json: las calles y las zonas
  de agua de OpenStreetMap alrededor de los puntos (servicio Overpass)
  y el trazado por calle de los 72 tramos entre ellos (servicio OSRM),
  simplificados para que el archivo sea pequeño.

Los datos de OpenStreetMap son de sus colaboradores y se distribuyen
con la licencia ODbL. Este script necesita conexión a internet y no lo
ejecutan las pruebas: los demás programas leen los archivos guardados.
Con --crudo CARPETA guarda allí las respuestas de los servicios y las
reutiliza si ya existen. Uso, desde la carpeta codigo/:
python -m cap03.datos_gasolineras --crudo ../../crudo_gye
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

from mh.instancias import Lugar, leer_lugares_csv
from mh.rutas import INSTANCIAS

TERMINAL = INSTANCIAS / "libro" / "terminal_pascuales.csv"
LUGARES = INSTANCIAS / "libro" / "gasolineras_gye.csv"
DISTANCIAS = INSTANCIAS / "libro" / "gasolineras_gye_distancias.csv"
MAPA = INSTANCIAS / "libro" / "gasolineras_gye_mapa.json"
OSRM = "https://router.project-osrm.org"
OVERPASS = "https://overpass-api.de/api/interpreter"
CABECERA = {"User-Agent": "libro-metaheuristicas/1.0 (libro de texto)"}
# Zona consultada: sur, oeste, norte, este (grados).
LIMITES = (-2.205, -79.965, -2.050, -79.865)
PRINCIPALES = "motorway|trunk|primary|secondary|tertiary"
LOCALES = "residential|unclassified|living_street"
TOLERANCIA = 2e-5  # grados, unos 2 m: simplificación de las líneas
Coordenadas = list[list[float]]


def pedir_json(url: str, datos: dict | None = None,
               cache: Path | None = None) -> dict:
    """Pide una respuesta JSON; reintenta si el servicio falla."""
    if cache is not None and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    cuerpo = urllib.parse.urlencode(datos).encode() if datos else None
    for intento in range(5):
        try:
            pedido = urllib.request.Request(url, data=cuerpo,
                                            headers=CABECERA)
            with urllib.request.urlopen(pedido, timeout=200) as r:
                texto = r.read().decode("utf-8")
            break
        except OSError:
            if intento == 4:
                raise
            time.sleep(30 * (intento + 1))
    if cache is not None:
        cache.write_text(texto, encoding="utf-8")
    return json.loads(texto)


def coordenadas_osrm(lugares: list[Lugar]) -> str:
    """Coordenadas "lon,lat;lon,lat;..." en el formato de OSRM."""
    return ";".join(f"{g.lon:.7f},{g.lat:.7f}" for g in lugares)


def distancias_osrm(lugares: list[Lugar],
                    crudo: Path | None) -> list[list[int]]:
    """Matriz de distancias por calle, en metros (servicio table)."""
    url = (f"{OSRM}/table/v1/driving/{coordenadas_osrm(lugares)}"
           "?annotations=distance")
    cache = crudo / "osrm_table.json" if crudo else None
    respuesta = pedir_json(url, cache=cache)
    return [[round(d) for d in fila] for fila in respuesta["distances"]]


def tramo_osrm(a: Lugar, b: Lugar, crudo: Path | None) -> dict:
    """Trazado por calle del tramo de a hasta b (servicio route)."""
    url = (f"{OSRM}/route/v1/driving/{coordenadas_osrm([a, b])}"
           "?overview=full&geometries=geojson")
    cache = crudo / f"osrm_ruta_{a.id}_{b.id}.json" if crudo else None
    ruta = pedir_json(url, cache=cache)["routes"][0]
    if cache is None or not cache.exists():
        time.sleep(1)  # uso moderado del servidor público
    return {"metros": round(ruta["distance"]),
            "trazado": ruta["geometry"]["coordinates"]}


def consulta_overpass(cuerpo: str, cache: Path | None) -> dict:
    """Elementos de OpenStreetMap con su geometría."""
    texto = f"[out:json][timeout:170];{cuerpo}out geom;"
    return pedir_json(OVERPASS, {"data": texto}, cache)


def lineas_de_vias(clases: str, crudo: Path | None, nombre: str,
                   mitades: bool) -> list[Coordenadas]:
    """Calles de las clases dadas. Si son muchas, se piden en dos
    mitades (sur y norte), porque el servicio rechaza las consultas
    grandes."""
    sur, oeste, norte, este = LIMITES
    medio = (sur + norte) / 2
    partes = ({"_sur": (sur, medio), "_norte": (medio, norte)}
              if mitades else {"": (sur, norte)})
    lineas = []
    for parte, (s, n) in partes.items():
        caja = f"{s},{oeste},{n},{este}"
        cuerpo = f'way["highway"~"^({clases})(_link)?$"]({caja});'
        cache = crudo / f"{nombre}{parte}.json" if crudo else None
        for via in consulta_overpass(cuerpo, cache)["elements"]:
            lineas.append([[p["lon"], p["lat"]]
                           for p in via["geometry"]])
    return lineas


def unir_anillos(tramos: list[Coordenadas]) -> list[Coordenadas]:
    """Une tramos abiertos por sus extremos hasta cerrar anillos."""
    anillos, pendientes = [], [list(t) for t in tramos]
    while pendientes:
        anillo = pendientes.pop()
        cambio = True
        while anillo[0] != anillo[-1] and cambio:
            cambio = False
            for k, t in enumerate(pendientes):
                if t[0] == anillo[-1]:
                    anillo += t[1:]
                elif t[-1] == anillo[-1]:
                    anillo += t[-2::-1]
                else:
                    continue
                pendientes.pop(k)
                cambio = True
                break
        if anillo[0] == anillo[-1]:
            anillos.append(anillo)
    return anillos


def zonas_de_agua(crudo: Path | None) -> tuple[list, list]:
    """Polígonos de agua y líneas de costa de la zona."""
    sur, oeste, norte, este = LIMITES
    caja = f"{sur},{oeste},{norte},{este}"
    cuerpo = (f'(way["natural"="water"]({caja});'
              f'relation["natural"="water"]({caja});'
              f'way["natural"="coastline"]({caja});'
              f'way["waterway"="riverbank"]({caja});'
              f'relation["waterway"="riverbank"]({caja}););')
    cache = crudo / "agua.json" if crudo else None
    poligonos, lineas = [], []
    for e in consulta_overpass(cuerpo, cache)["elements"]:
        if e["type"] == "way":
            linea = [[p["lon"], p["lat"]] for p in e["geometry"]]
            destino = poligonos if linea[0] == linea[-1] else lineas
            destino.append(linea)
        else:
            exteriores = [[[p["lon"], p["lat"]] for p in m["geometry"]]
                          for m in e["members"]
                          if m.get("role") == "outer" and "geometry" in m]
            poligonos += unir_anillos(exteriores)
    return poligonos, lineas


def distancia_a_recta(p: list, a: list, b: list) -> float:
    """Distancia del punto p a la recta que pasa por a y b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    largo = (dx * dx + dy * dy) ** 0.5
    if largo == 0:
        return ((p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2) ** 0.5
    return abs(dy * (p[0] - a[0]) - dx * (p[1] - a[1])) / largo


def simplificar(linea: Coordenadas) -> Coordenadas:
    """Algoritmo de Douglas y Peucker, con coordenadas redondeadas.

    Conserva los puntos que se alejan más de TOLERANCIA de la recta
    entre los extremos del tramo que los contiene.
    """
    conservar = {0, len(linea) - 1}
    pendientes = [(0, len(linea) - 1)]
    while pendientes:
        i, j = pendientes.pop()
        if j - i < 2:
            continue
        lejos, k = max((distancia_a_recta(linea[k], linea[i], linea[j]),
                        k) for k in range(i + 1, j))
        if lejos > TOLERANCIA:
            conservar.add(k)
            pendientes += [(i, k), (k, j)]
    return [[round(linea[k][0], 5), round(linea[k][1], 5)]
            for k in sorted(conservar)]


def escribir_distancias(lugares: list[Lugar],
                        matriz: list[list[int]]) -> None:
    """Guarda la matriz en el formato de leer_distancias_csv."""
    nombres = [str(g.id) for g in lugares]
    with open(DISTANCIAS, "w", encoding="utf-8", newline="\n") as f:
        escritor = csv.writer(f, lineterminator="\n")
        escritor.writerow(["desde", *nombres])
        for nombre, fila in zip(nombres, matriz):
            escritor.writerow([nombre, *fila])


def main() -> None:
    argumentos = argparse.ArgumentParser(description=__doc__)
    argumentos.add_argument("--crudo", type=Path, default=None)
    crudo = argumentos.parse_args().crudo
    if crudo is not None:
        crudo.mkdir(parents=True, exist_ok=True)
    lugares = leer_lugares_csv(TERMINAL) + leer_lugares_csv(LUGARES)
    matriz = distancias_osrm(lugares, crudo)
    escribir_distancias(lugares, matriz)
    tramos = {}
    for a in lugares:
        for b in lugares:
            if a.id != b.id:
                tramo = tramo_osrm(a, b, crudo)
                tramo["trazado"] = simplificar(tramo["trazado"])
                tramos[f"{a.id}-{b.id}"] = tramo
    poligonos, costas = zonas_de_agua(crudo)
    mapa = {
        "atribucion": "\u00a9 colaboradores de OpenStreetMap (ODbL); "
                      "rutas: OSRM",
        "consultado": date.today().isoformat(),
        "limites": list(LIMITES),
        "vias_principales": [simplificar(x) for x in lineas_de_vias(
            PRINCIPALES, crudo, "vias_principales", False)],
        "vias_locales": [simplificar(x) for x in lineas_de_vias(
            LOCALES, crudo, "vias_locales", True)],
        "agua_poligonos": [simplificar(x) for x in poligonos],
        "agua_lineas": [simplificar(x) for x in costas],
        "tramos": tramos,
    }
    MAPA.write_text(json.dumps(mapa, ensure_ascii=False,
                               separators=(",", ":")), encoding="utf-8")
    print(f"{DISTANCIAS.name} y {MAPA.name}: "
          f"{MAPA.stat().st_size // 1024} KB")
    for fila in matriz:
        print(fila)


if __name__ == "__main__":
    main()
