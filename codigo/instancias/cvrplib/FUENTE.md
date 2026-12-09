# Instancias de CVRPLIB

El sitio oficial de CVRPLIB (`galgos.inf.puc-rio.br/cvrplib/`, antes
`vrp.galgos.inf.puc-rio.br`) no respondió desde la red del autor el
2026-12-03: se agotó el tiempo de conexión, también en el navegador. Los
archivos se tomaron de las copias que se indican abajo. La integridad de
cada copia se verifica recalculando con `mh` el costo de la solución
publicada (`tests/test_instancias_literatura.py`).

## Conjuntos A y B (`A/`, `B/`)

- **Fuente original:** Augerat et al. (1995), `augerat1995`.
- **Copia usada:** NEO, *Networking and Emerging Optimization*,
  Universidad de Málaga, archivos `A-VRP.zip`, `A-VRP-sol.zip`,
  `B-VRP.zip` y `B-VRP-sol.zip` de
  `https://neo.lcc.uma.es/vrp/wp-content/data/instances/Augerat/`,
  descargados el 2026-12-03.
- **Cambios:**
  - Los archivos de solución `opt-A-n32-k5` (etc.) se renombraron como
    `A-n32-k5.sol`.
  - Los finales de línea CRLF se convirtieron a LF.
  - NEO publica como `A-n44-k7.vrp` la instancia cuyo `NAME` es
    `A-n44-k6`, el nombre que usa CVRPLIB. Se renombró el archivo.
  - Se eliminaron tres soluciones defectuosas de NEO:
    - `A-n45-k7`: todas las rutas aparecen dos veces.
    - `B-n57-k7`: las rutas suman 1155, no el costo declarado de 1153.
    - `B-n57-k9`: faltan siete clientes.
    Ninguna se usa en la 2.ª edición.
  - El contenido de los demás archivos no se tocó.
- Las distancias son EUC_2D redondeadas al entero más cercano, como en
  CVRPLIB.

## Conjunto X (`X/`)

- **Fuente original:** Uchoa et al. (2017), `uchoa2017`.
- **Copia usada:** los datos de prueba del paquete `vrplib`, repositorio
  `PyVRP/VRPLIB` en GitHub, carpeta `tests/data/cvrplib/Vrp-Set-X/X/`,
  commit `309f18900f54a91ec3aeaf8b840c0db351aa8c5d`, descargada el
  2026-12-03. Se descargaron las 10 instancias de las tablas 3 y 12 de
  la 2.ª edición, con sus soluciones `.sol`.
- El conjunto X usa distancias EUC_2D redondeadas al entero más cercano
  (Uchoa et al., 2017).
- Los archivos no se modificaron.
