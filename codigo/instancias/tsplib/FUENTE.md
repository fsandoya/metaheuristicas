# Instancias de TSPLIB

- **Fuente original:** TSPLIB 95, de Gerhard Reinelt (Universität
  Heidelberg). Citar como Reinelt (1991), `reinelt1991`, y `tsplib95`.
- **Copia usada:** el sitio oficial
  (`comopt.ifi.uni-heidelberg.de/software/TSPLIB95/`) no respondió desde
  la red del autor el 2026-12-03 (tiempo de conexión agotado, también en
  el navegador). Los archivos se tomaron de la copia íntegra de TSPLIB95
  en GitHub, repositorio `williamhallatt/tsplib.net`, carpeta
  `TSPLIB95/tsp/`, commit `08b3dac6d40490d6d54f5b863c3884438491a1b7`,
  descargada el 2026-12-03.
- **Contenido:**
  - Las 10 instancias de la tabla 4 de la 2.ª edición: a280, bays29,
    ch130, eil51, eil76, gil262, kroA100, kroA200, pr226 y lin318.
  - Los recorridos óptimos (`.opt.tour`) que TSPLIB publica para a280,
    bays29, ch130, eil51, eil76 y kroA100.
  - `bestSolutions.txt`: los valores óptimos que publica TSPLIB.
- **Verificación de integridad** (`tests/test_instancias_literatura.py`):
  la longitud de cada `.opt.tour`, calculada con `mh` y la distancia
  TSPLIB del archivo, coincide con el valor de `bestSolutions.txt`.
- Los archivos no se modificaron.
