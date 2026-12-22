# Metaheurísticas: algoritmos inteligentes y códigos en Python para problemas complejos

Código del libro de **Fernando Sandoya** (ORCID
[0000-0002-0011-4003](https://orcid.org/0000-0002-0011-4003)),
tercera edición, JB Grupo Editorial, Guayaquil, Ecuador, 2026.

- **Página web del libro:**
  <https://fsandoya.github.io/metaheuristicas/>
- **Libro impreso:**
  [Metaheurísticas en Amazon](https://www.amazon.com/dp/990702502X)
- **DOI:**
  [10.5281/zenodo.25293510](https://doi.org/10.5281/zenodo.25293510)
- **ISBN:** 978-9907-0-2502-6
- **Indexado en:**
  [Dialnet](https://dialnet.unirioja.es/servlet/libro?codigo=1038756)

El libro enseña a entender, programar y evaluar heurísticas y
metaheurísticas para problemas de optimización combinatoria de la
logística, el transporte y la producción. Cada método se explica por
cuatro vías que se corresponden entre sí: la idea intuitiva, el
seudocódigo, un ejemplo resuelto a mano y una implementación en Python
con un experimento computacional.

Aquí están todos los programas del libro, sus pruebas, las instancias
de prueba y las tablas y figuras que esos programas escriben, tal como
aparecen en el libro. El texto del libro no forma parte de este
repositorio.

## Contenido

| Carpeta | Qué contiene |
|---|---|
| `codigo/mh/` | El paquete `mh`, común a todo el libro: lectura de instancias, evaluación de soluciones (TSP, VRP, *flow shop*, *job shop*, mochila, MDP y otros), vecindades, metaheurísticas, experimentos y gráficos. El apéndice A del libro lo describe. |
| `codigo/cap01/` a `codigo/cap15/` | Los programas de cada capítulo: ejemplos resueltos a mano, experimentos y figuras. |
| `codigo/apA/`, `codigo/apB/` | Los programas de los apéndices A (Python y el paquete `mh`) y B (modelos exactos con HiGHS). |
| `codigo/tests/` | Las pruebas, con pytest. |
| `codigo/instancias/` | Las instancias de prueba. Cada carpeta explica su fuente en `FUENTE.md` o `LEEME.md`. |
| `codigo/capNN/resultados/` | Los resultados de cada corrida de los experimentos, en archivos CSV. |
| `tablas/`, `figuras/` | Las tablas (LaTeX) y figuras (PDF) que escriben los programas, por capítulo. |

## Requisitos

Python 3.12 o posterior y cinco bibliotecas: numpy, matplotlib,
networkx, scipy y pytest. El archivo `codigo/requirements.txt` indica
las versiones mínimas.

## Instalación

1. Descargue el repositorio con el botón verde **Code → Download ZIP**
   y descomprímalo, o cópielo con `git clone`.
2. Abra una terminal en la carpeta `codigo/`. Todo se ejecuta desde
   ahí.
3. Cree un entorno virtual e instale las bibliotecas. En Windows
   (PowerShell):

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   python -m pip install -r requirements.txt
   ```

   Si Windows no permite ejecutar el archivo de activación, la
   documentación de Python indica cómo autorizarlo para el usuario;
   otra salida es no activar el entorno y escribir
   `.venv\Scripts\python` en lugar de `python`.

   En macOS o Linux:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

## Uso

Cada programa se ejecuta como un módulo, sin la extensión `.py`. Por
ejemplo, el primer programa del libro:

```
python -m cap01.primer_contacto
```

Todas las pruebas:

```
python -m pytest
```

Deben pasar 1803 pruebas. Además, pytest informa unas pocas pruebas
saltadas (*skipped*): revisan los archivos LaTeX del libro, que no están
en este repositorio.

Los programas de los experimentos guardan cada corrida en
`capNN/resultados/` y después escriben sus tablas y figuras. Con la
opción `--solo-tablas` rehacen las tablas y las figuras desde esos
archivos, en segundos; repetir un experimento completo toma de minutos a
varias horas, según el capítulo. Las semillas de cada experimento están
en su programa.

Dos programas necesitan algo que no está aquí: `apA.referencia_mh` lee
los archivos LaTeX del libro, y `cap03.datos_gasolineras` descarga datos
de internet. Sus resultados ya están en `tablas/` y en
`codigo/instancias/libro/`.

## Instancias de la literatura

Las instancias de TSPLIB, CVRPLIB, Taillard y RobinX conservan la cita
de su fuente original en `codigo/instancias/*/FUENTE.md`. Los datos de
las gasolineras de Guayaquil provienen de OpenStreetMap
(© colaboradores de OpenStreetMap, licencia ODbL).

## Cómo citar

Sandoya, F. (2026). *Metaheurísticas: algoritmos inteligentes y códigos
en Python para problemas complejos* (3.ª ed.). JB Grupo Editorial.
ISBN 978-9907-0-2502-6. <https://doi.org/10.5281/zenodo.25293510>

## Licencia

El código se distribuye con la licencia MIT (archivo
[`LICENSE`](LICENSE)): se puede usar, modificar y redistribuir, también
con fines comerciales, siempre que se conserven el aviso de derechos de
autor y el texto de la licencia. Se entrega sin garantía de ningún tipo.

La licencia MIT no cubre los datos tomados de otras fuentes en
`codigo/instancias/`: conservan las condiciones de sus fuentes, que se
indican en cada `FUENTE.md` y en `codigo/instancias/libro/LEEME.md`. En
particular, los datos de OpenStreetMap tienen la licencia ODbL. El texto
del libro no está en este repositorio.
