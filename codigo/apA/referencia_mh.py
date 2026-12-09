"""Referencia del paquete mh (sección A.3): Tablas A.3 y A.4.

La Tabla A.3 lista los módulos de mh, con una descripción breve, el
primer capítulo cuyos programas lo usan y su número de funciones y
clases públicas. La Tabla A.4 dice dónde está implementado cada
algoritmo del libro; sus números y páginas los pone LaTeX con \\ref y
\\pageref. Las descripciones y la correspondencia entre algoritmos y
funciones son las únicas partes escritas a mano; las pruebas
comprueban que cubren todos los módulos y todos los algoritmos, y que
cada función existe.

Uso, desde la carpeta codigo/:  python -m apA.referencia_mh
"""

from __future__ import annotations

import ast
import importlib
import pydoc
import re
from pathlib import Path

from apA import TABLAS
from mh.experimentos import escribir_cifras_latex, escribir_tabla_latex
from mh.rutas import CODIGO, RAIZ_LIBRO

FUENTE = "apA/referencia_mh.py (sin números al azar)"

MODULOS = {
    "aleatorio": "generadores con semilla",
    "arboles": "árbol generador mínimo: Kruskal y Prim",
    "armonica": r"búsqueda armónica y EE \((\mu + 1)\)",
    "asignacion": "asignación cuadrática y generalizada",
    "busqueda_local": "descenso, VND y el objeto Vecindad",
    "caminos": "caminos mínimos: Dijkstra",
    "conjuntos": "recubrimiento, partición y empaquetamiento",
    "contenedores": "empaquetamiento en contenedores",
    "dispersa": "búsqueda dispersa y reencadenamiento",
    "distancias": "distancias de TSPLIB y sus matrices",
    "enjambre": "enjambre de partículas (PSO)",
    "exactos": "modelos exactos con HiGHS",
    "experimentos": r"\emph{gap}, réplicas, Wilcoxon y tablas",
    "flowshop": r"\emph{flow shop} de permutación",
    "genetico": "algoritmos genéticos y meméticos",
    "graficos": "estilo de las figuras y gráficos",
    "grafos": "representación y lectura de redes",
    "grasp": "construcción aleatorizada y GRASP",
    "horarios": "horarios de exámenes",
    "hormigas": r"colonias de hormigas (\emph{MAX--MIN})",
    "instancias": "lectura y generación de instancias",
    "jobshop": r"\emph{job shop}: programa semiactivo",
    "maquina": "programación de una máquina",
    "matheuristica": "ALNS con partición de conjuntos",
    "mdp": "diversidad máxima (MDP)",
    "mochila": "mochila 0-1",
    "recocido": "recocido simulado",
    "recorridos": "anchura, profundidad, Euler y Hamilton",
    "reinas": r"las \(n\) reinas",
    "rutas": "carpetas de tablas y figuras",
    "tabu": "búsqueda tabú",
    "torneo": "torneo itinerante (TTP)",
    "trayectorias": "ILS, VNS y ALNS",
    "tsp": "agente viajero (TSP)",
    "ubicacion": "problema de Weber y Cooper",
    "vrp": "ruteo de vehículos (CVRP)",
}

# Algoritmo del libro (su etiqueta) -> funciones que lo implementan,
# como "módulo.función". Los esquemas generales no tienen función.
ALGORITMOS = {
    "alg:trayectoria": [],
    "alg:poblacion": [],
    "alg:ble": ["cap01.busqueda.busqueda_local_estocastica"],
    "alg:bfs": ["mh.recorridos.bfs"],
    "alg:dfs": ["mh.recorridos.dfs"],
    "alg:dijkstra": ["mh.caminos.dijkstra"],
    "alg:prim": ["mh.arboles.prim"],
    "alg:hierholzer": ["mh.recorridos.circuito_euleriano"],
    "alg:reduccion": ["cap03.decision.reducir_hamilton_a_tsp"],
    "alg:dp-mochila": ["mh.mochila.mochila_dp"],
    "alg:voraz-modificado": ["mh.mochila.voraz_modificado"],
    "alg:held-karp": ["mh.tsp.held_karp"],
    "alg:terminacion-pfsp": ["mh.flowshop.tiempos_terminacion"],
    "alg:semiactivo": ["mh.jobshop.programa_semiactivo"],
    "alg:replicas": ["mh.experimentos.replicas_pareadas"],
    "alg:voraz": [],
    "alg:vmc": ["mh.tsp.vecino_mas_cercano"],
    "alg:insercion": ["mh.tsp.insercion"],
    "alg:christofides": ["mh.tsp.christofides"],
    "alg:ahorros": ["mh.vrp.ahorros"],
    "alg:barrido": ["mh.vrp.barrido"],
    "alg:neh": ["mh.flowshop.neh"],
    "alg:primer-ajuste": ["mh.contenedores.primer_ajuste_decreciente"],
    "alg:descenso": ["mh.busqueda_local.descenso"],
    "alg:no-mirar": ["mh.tsp.descenso_2opt_rapido"],
    "alg:vnd": ["mh.busqueda_local.vnd"],
    "alg:construccion-aleatorizada": [
        "mh.grasp.construccion_aleatorizada"],
    "alg:grasp": ["mh.grasp.grasp"],
    "alg:grasp-reactivo": ["mh.grasp.grasp_reactivo"],
    "alg:ils": ["mh.trayectorias.ils"],
    "alg:destruccion": ["mh.flowshop.destruir",
                        "mh.flowshop.reconstruir"],
    "alg:vns": ["mh.trayectorias.vns"],
    "alg:alns": ["mh.trayectorias.alns"],
    "alg:recocido": ["mh.recocido.recocido"],
    "alg:tabu": ["mh.tabu.tabu"],
    "alg:genetico": ["mh.genetico.genetico"],
    "alg:ox": ["mh.genetico.hijo_orden"],
    "alg:memetico": ["mh.genetico.genetico_estable"],
    "alg:dispersa": ["mh.dispersa.busqueda_dispersa"],
    "alg:reencadenar": ["mh.dispersa.reencadenar"],
    "alg:grasp-pr": ["mh.dispersa.grasp_con_reencadenamiento"],
    "alg:pso": ["mh.enjambre.pso"],
    "alg:mmas": ["mh.hormigas.mmas"],
    "alg:ee": ["mh.armonica.ee_mu_mas_uno"],
    "alg:cooper": ["mh.ubicacion.cooper"],
    "alg:alns-particion": ["mh.matheuristica.alns_particion"],
    "alg:en-linea": ["mh.contenedores.empacar_en_linea"],
    "alg:dfj-rondas": ["mh.exactos.tsp_dfj"],
}

# Lo que la tabla dice de los esquemas generales.
ESQUEMAS = {
    "alg:trayectoria": "esquema; capítulos 7 a 11",
    "alg:poblacion": "esquema; capítulos 12 a 14",
    "alg:voraz": "esquema; capítulo 6",
}


def modulos_mh() -> list[str]:
    """Nombres de los módulos de mh, en orden alfabético."""
    return sorted(p.stem for p in (CODIGO / "mh").glob("*.py")
                  if p.stem != "__init__")


def publicas(modulo: str) -> int:
    """Funciones y clases públicas definidas en un módulo de mh."""
    texto = (CODIGO / "mh" / f"{modulo}.py").read_text(encoding="utf-8")
    return sum(
        1 for nodo in ast.parse(texto).body
        if isinstance(nodo, (ast.FunctionDef, ast.ClassDef))
        and not nodo.name.startswith("_")
    )


# Capítulos y apéndices, en el orden del libro: (rótulo, carpeta).
PARTES = [(c, f"cap{c:02d}") for c in range(1, 16)] + [
    (letra, f"ap{letra}") for letra in "AB"]


def primer_capitulo(modulo: str) -> int | str:
    """Primer capítulo cuyos programas (codigo/capNN) usan el módulo;
    si solo lo usa un apéndice (codigo/apX), su letra. Si ningún
    programa lo usa, el primer capítulo cuyo texto lo cita (así
    mh.jobshop, que el capítulo 4 presenta sin un ejemplo en Python)."""
    patron = re.compile(
        rf"^\s*(from mh\.{modulo} import|import mh\.{modulo}\b"
        rf"|from mh import .*\b{modulo}\b)", re.M)
    for rotulo, nombre in PARTES:
        for archivo in sorted((CODIGO / nombre).rglob("*.py")):
            if patron.search(archivo.read_text(encoding="utf-8")):
                return rotulo
    cita = re.compile(rf"mh\.{modulo}\b")
    for rotulo, nombre in PARTES:
        carpeta = CODIGO.parent / "capitulos" / nombre
        for archivo in sorted(carpeta.glob("*.tex")):
            if cita.search(archivo.read_text(encoding="utf-8")):
                return rotulo
    raise ValueError(f"ningún capítulo usa mh.{modulo}")


def leer_llaves(texto: str, inicio: int) -> str:
    """Contenido entre la llave que abre en ``inicio`` y su pareja."""
    nivel = 0
    for k in range(inicio, len(texto)):
        if texto[k] == "{":
            nivel += 1
        elif texto[k] == "}":
            nivel -= 1
            if nivel == 0:
                return texto[inicio + 1:k]
    raise ValueError("llaves sin cerrar")


def archivos_del_libro() -> list[Path]:
    """Archivos .tex de los capítulos y apéndices, en el orden del
    libro."""
    archivos = []
    for _, nombre in PARTES:
        maestro = RAIZ_LIBRO / "capitulos" / f"{nombre}.tex"
        for linea in maestro.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*\\input\{(capitulos/%s/[^}]+)\}" % nombre,
                         linea)
            if m:
                archivos.append(RAIZ_LIBRO / f"{m.group(1)}.tex")
    return archivos


def titulo_corto(bloque: str) -> str:
    """Título de \\caption[corto]{largo}: el corto, si lo hay."""
    k = bloque.index(r"\caption") + len(r"\caption")
    if bloque[k] != "[":
        return leer_llaves(bloque, k)
    nivel = 0
    for fin in range(k + 1, len(bloque)):
        if bloque[fin] == "{":
            nivel += 1
        elif bloque[fin] == "}":
            nivel -= 1
        elif bloque[fin] == "]" and nivel == 0:
            return bloque[k + 1:fin]
    raise ValueError("corchete sin cerrar")


def algoritmos_del_libro() -> list[tuple[str, str]]:
    """(etiqueta, título) de cada algoritmo, en el orden del libro."""
    encontrados = []
    for archivo in archivos_del_libro():
        texto = archivo.read_text(encoding="utf-8")
        for bloque in re.findall(r"\\begin\{algorithm\}.*?"
                                 r"\\end\{algorithm\}", texto, re.S):
            titulo = " ".join(titulo_corto(bloque).split())
            etiqueta = re.search(r"\\label\{(alg:[^}]+)\}", bloque)
            encontrados.append((etiqueta.group(1), titulo))
    return encontrados


def existe(nombre: str) -> bool:
    """Indica si "módulo.función" se puede importar."""
    modulo, funcion = nombre.rsplit(".", 1)
    return hasattr(importlib.import_module(modulo), funcion)


def celda_funcion(etiqueta: str) -> str:
    """Texto de la columna de la función (o del esquema)."""
    if not ALGORITMOS[etiqueta]:
        return ESQUEMAS[etiqueta]
    modulo = ALGORITMOS[etiqueta][0].rsplit(".", 1)[0]
    funciones = ", ".join(r"\texttt{" + f.rsplit(".", 1)[1] + "}"
                          for f in ALGORITMOS[etiqueta])
    return rf"{funciones} (\texttt{{{modulo}}})"


def tabla_algoritmos() -> str:
    """Tabla A.4 completa, en un longtable (ocupa más de una página)."""
    encabezado = r"Alg. & Nombre & Función (módulo) & Pág. \\"
    lineas = [
        "% Archivo generado automáticamente; no editar a mano.",
        f"% Fuente: {FUENTE}",
        r"\begin{longtable}{@{}l>{\raggedright}p{3.9cm}"
        r">{\raggedright\arraybackslash}p{5.5cm}r@{}}",
        r"\caption{Dónde está cada algoritmo del libro}"
        r"\label{tab:ap-algoritmos}\\",
        r"\toprule", encabezado, r"\midrule", r"\endfirsthead",
        r"\multicolumn{4}{@{}l}{\emph{(continuación)}}\\",
        r"\toprule", encabezado, r"\midrule", r"\endhead",
        r"\bottomrule", r"\endfoot",
    ]
    for etiqueta, titulo in algoritmos_del_libro():
        celdas = [rf"\ref{{{etiqueta}}}", titulo,
                  celda_funcion(etiqueta).replace("_", r"\_"),
                  rf"\pageref{{{etiqueta}}}"]
        lineas.append(" & ".join(celdas) + r" \\")
    lineas += [r"\end{longtable}", ""]
    return "\n".join(lineas)


def ayuda_gap() -> str:
    """Lo que muestra help(gap): la firma y el docstring."""
    from mh.experimentos import gap
    texto = pydoc.render_doc(gap, renderer=pydoc.plaintext)
    return texto.split("\n", 2)[2].rstrip() + "\n"


def escribir_modulos(ruta: Path) -> Path:
    """Tabla A.3: módulo, contenido, capítulo y funciones públicas."""
    filas = [[rf"\texttt{{{m}}}", MODULOS[m], primer_capitulo(m),
              publicas(m)] for m in modulos_mh()]
    return escribir_tabla_latex(
        ruta, ["Módulo", "Contenido", "Cap.", "Funciones"], filas,
        alineacion="@{}llrr@{}", fuente=FUENTE,
    )


def main() -> None:
    modulos = modulos_mh()
    escribir_modulos(TABLAS / "modulos.tex")
    (TABLAS / "algoritmos.tex").write_text(tabla_algoritmos(),
                                           encoding="utf-8")
    (TABLAS / "ayuda_gap.txt").write_text(ayuda_gap(), encoding="utf-8")
    escribir_cifras_latex(
        TABLAS / "referencia_cifras.tex",
        {
            "ApModulos": len(modulos),
            "ApFunciones": sum(publicas(m) for m in modulos),
            "ApAlgoritmos": len(algoritmos_del_libro()),
        },
        fuente=FUENTE,
    )
    print(f"{len(modulos)} módulos; "
          f"{len(algoritmos_del_libro())} algoritmos")


if __name__ == "__main__":
    main()
