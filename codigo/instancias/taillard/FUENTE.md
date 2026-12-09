# Instancias de Taillard para el flow shop de permutación

- **Fuente original:** Taillard (1993), `taillard1993`. Son 120
  instancias, ta001 a ta120, en 12 clases de 10, de 20 × 5 a 500 × 20.
- **Cómo se obtienen:** no se guardan las matrices.
  `mh.instancias.instancia_taillard("ta001", ruta)` las genera con el
  generador que publicó Taillard y la semilla de cada instancia.
  El generador está en `mh.instancias.generar_taillard`.
- **Semillas:** OR-Library (Beasley), archivo `flowshop2.txt` de
  `https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/`, descargado el
  2026-12-03. El sitio de Taillard
  (`mistic.heig-vd.ch/taillard/`) no respondió desde la red del autor.
- **Cotas de 1993** (columnas 5 y 6 de `taillard1993.txt`): tomadas de la
  copia de los archivos originales de Taillard en el repositorio
  `chneau/go-taillard` de GitHub, carpeta `pfsp/instances/`, commit
  `176cbd9b0fc257345a49fc27243e070d8069b35c`.
- **Verificación** (2026-12-03, y en `tests/test_instancias_literatura.py`):
  - Las 120 matrices generadas son idénticas a las de esa copia.
  - Las 120 semillas de OR-Library coinciden con las de los archivos.
  - La cota inferior de Taillard, recalculada con
    `mh.flowshop.cota_inferior_taillard`, coincide con la publicada en
    las 120 instancias.
- `referencia_ta001.txt`: copia sin cambios del archivo de ta001
  (`tai20_5_0.fsp`), que la prueba compara con la instancia generada.
- **Advertencia:** las cotas superiores son las de 1993. Muchas se han
  mejorado o se ha probado que son óptimas. Antes de calcular gaps
  hay que usar los mejores valores conocidos actuales, con su fuente.
- **Óptimos de ta001 a ta020** (`optimos.txt`, capítulo 8): del conjunto
  de datos de Brunner (2025), versión 7, publicado en Zenodo el
  2025-09-01, DOI 10.5281/zenodo.17028980, licencia CC BY 4.0, que
  actualiza la recopilación de Gmys (2021, DOI 10.5281/zenodo.4542886).
  En las 20 instancias la cota inferior y la superior coinciden. Tres
  difieren de la cota superior de 1993: ta005 (1235, no 1236), ta007
  (1234, no 1239) y ta014 (1377, no 1378). Consultado el 2026-12-06; el
  sitio de Taillard no respondió, así que es una fuente secundaria. La
  prueba `tests/test_cap08.py` comprueba que cada óptimo está entre la
  cota inferior de Taillard y la superior de 1993.
