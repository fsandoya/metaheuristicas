# Instancias propias del libro

| Archivo | Capítulo | Contenido |
|---|---|---|
| `tsp5_cap01.tsp` | 1 | TSP de cinco ubicaciones (centro de distribución $A$ y tiendas $B$ a $E$), matriz explícita de tiempos en minutos. |
| `vrp10_libro.vrp` | 4 y 6 | CVRP de 10 clientes de la 2.ª edición (barrido y ahorros), formato CVRPLIB. |
| `tsp10_tabu_libro.tsp` | 11 | TSP de 10 ciudades del ejemplo de búsqueda tabú de la 2.ª edición. |
| `fssp5x5_libro.txt` | 4 y 8 | Flow shop de 5 trabajos y 5 máquinas del ejemplo de GRASP de la 2.ª edición. |
| `ecuador9.red` | 2 y 4 | Red de fibra óptica entre 9 ciudades del Ecuador: las 15 conexiones de la figura 12 del cap. 1 de la 2.ª edición, con la distancia por carretera como costo (ver la fuente al final). |
| `fronteras12.red` | 2 | Fronteras terrestres entre los 12 países de América del Sur. |
| `reparto13.red` | 2 | Almacén, 13 clientes y las rutas de 4 camiones (figura 2 del cap. 1 de la 2.ª edición), como grafo dirigido. |
| `red4_cap02.red` | 2 | Red dirigida de 4 vértices y 5 arcos para las representaciones. |
| `barrio6.red` | 2 | Calles de un barrio con 6 intersecciones, todas de grado par (ciclo euleriano). |
| `mochila4_cap03.txt` | 3 y 4 | Furgón de reparto con capacidad 7 (cientos de kg) y cuatro envíos; datos ilustrativos. |
| `ecuador33_mtop.csv` | 2 y siguientes | Cuadro de distancias por carretera (km) del MTOP entre 33 ciudades del Ecuador (ver la fuente al final). |
| `terminal_pascuales.csv` | 3 | Ubicación de la Terminal Pascuales de EP Petroecuador (punto 0 de la ruta de las gasolineras), tomada de OpenStreetMap. |
| `gasolineras_gye.csv` | 3 | Ubicación (longitud y latitud) de 8 gasolineras de Guayaquil, entregada por el autor. |
| `gasolineras_gye_distancias.csv` | 3 | Distancias por calle, en metros, entre la terminal y las 8 gasolineras (asimétricas; ver la fuente al final). |
| `gasolineras_gye_mapa.json` | 3 | Calles, zonas de agua y trazado de los 72 tramos entre los 9 puntos, para dibujar el mapa. |
| `ejemplos_cap04.json` | 4 | Datos de los ejemplos y ejercicios del capítulo 4: contenedores, técnicos, taller de camiones, taller metalmecánico (solo el solucionario), torneo y exámenes. Los índices empiezan en 0. Lo lee `cap04.datos.ejemplos`. |

## Formato de las mochilas (capítulo 3)

Texto UTF-8. Lo lee `mh.instancias.leer_mochila`. Lo que sigue a `#`
es un comentario.

```
NOMBRE: mochila4_cap03
COMENTARIO: texto libre
CAPACIDAD: 7
OBJETOS: 4
# j valor peso
1 10 4
...
FIN
```

- Los objetos se numeran desde 1 en el archivo y desde 0 en Python.
- Para la programación dinámica, los pesos y la capacidad deben ser
  enteros; los valores pueden ser reales.
- Las mochilas aleatorias de los experimentos no se guardan en
  archivos: las genera `mh.instancias.generar_mochila` con las clases
  de Pisinger (2005) y una semilla.

## Formato `.red` (redes del capítulo 2)

Texto UTF-8. Lo lee `mh.grafos.leer_red`. Lo que sigue a `#` es un
comentario.

```
NOMBRE: ecuador9
TIPO: NO_DIRIGIDA          # o DIRIGIDA
COSTO: EXPLICITO           # UNITARIO, EXPLICITO, EUC_2D u ORTODROMICA
NODOS: 9
1 Quito -0.229722 -78.525000     # k nombre x y
...
ARISTAS: 15
1 2 238                    # i j costo (sin costo si no es EXPLICITO)
...
FIN
```

- Los vértices se numeran desde 1 en el archivo y desde 0 en Python.
- Los nombres no llevan espacios.
- Con `ORTODROMICA`, $x$ e $y$ son la latitud y la longitud en grados
  decimales (sur y oeste negativos), y el costo de una arista es la
  distancia en línea recta sobre una esfera de radio 6371 km,
  redondeada al kilómetro (`mh.distancias.ortodromica` y
  `mh.distancias.nint`).
- Con `EUC_2D`, el costo es la distancia euclidiana redondeada, como
  en TSPLIB. Con `UNITARIO`, todos los costos valen 1; las
  coordenadas solo sirven para dibujar.

## Fuente de los datos de `ecuador9.red`

- Conexiones posibles: las 15 de la figura 12 del capítulo 1 de la
  2.ª edición.
- Costos: distancia por carretera, en kilómetros, del cuadro de
  distancias del Ministerio de Transporte y Obras Públicas (MTOP) que
  entregó el autor el 2026-12-04 (`ecuador33_mtop.csv`, ya corregido;
  ver abajo). El script de pruebas comprueba que los 15 costos
  coinciden con ese cuadro.
- Excepción: Quevedo–Riobamba vale 198 km, la distancia del servicio de
  rutas OSRM (198.2 km), en lugar de los 268 km del
  cuadro, a pedido del autor (2026-12-04).
- Hasta el 2026-12-04 los costos fueron provisionales, calculados con el
  servicio de rutas OSRM; se reemplazaron por los del MTOP (decisión D32
  del documento de control).
- Coordenadas, solo para dibujar: GeoNames
  (<https://www.geonames.org>), consultado el 2026-12-03. Cada línea
  del archivo guarda el identificador de GeoNames.

## Fuente de los datos de `ecuador33_mtop.csv`

- Origen: «Cuadro de distancias entre las diferentes ciudades del
  Ecuador (kilómetros)» del Ministerio de Transporte y Obras Públicas
  (MTOP), entregado por el autor el 2026-12-04 como «distancias ciudades
  del ecuador.csv» (codificación Windows-1252). Año: 2016 (el cuadro
  está actualizado a ese año, según indicó el autor el 2026-12-13).
  El autor no dio un enlace de publicación.
- Conversión: se pasó a UTF-8 y se quitaron los separadores de miles.
  En el original, las distancias mayores que 999 km se escriben «1,04»,
  «1,087», «1,088», «1,092» y «1,014»; se leyeron como 1040, 1087,
  1088, 1092 y 1014 km.
- Formato: una fila de encabezado `ciudad,Ambato,...,Pedernales` y una
  fila por ciudad. Se lee con `mh.instancias.leer_distancias_csv`.
- Correcciones pedidas por el autor el 2026-12-04:
  - Baeza: en el original, la columna de Baeza estaba desplazada en las
    filas de Macará a Pedernales (por ejemplo, Huaquillas–Baeza valía
    191 y Baeza–Huaquillas 696). Se tomaron los valores de la fila de
    Baeza, que concuerdan con las distancias a las ciudades vecinas
    (Baeza–Loja 747 y Baeza–Macará 926; Baeza–Ibarra 187 y
    Baeza–Otavalo 163). Cambiaron 10 valores.
  - Quevedo–Riobamba: 198 km (OSRM) en lugar de 268 km.
- Advertencias sobre los datos, sin corregir:
  - la matriz no es simétrica en dos pares: Babahoyo–Baños (237 y 230)
    y Babahoyo–Pedernales (428 y 324);
  - hay pares que no cumplen la desigualdad triangular, porque el cuadro
    da la distancia por la ruta oficial, que no siempre es la más corta.
  Entre las 9 ciudades de `ecuador9.red` la matriz es simétrica y las
  violaciones son pequeñas (a lo sumo 32 km).

## Fuente de los datos de las gasolineras de Guayaquil

- `gasolineras_gye.csv`: el autor entregó el 2026-12-04 el archivo
  «gasolineras Gye.csv» con el nombre, la longitud y la latitud de 8
  gasolineras. Se pasó a UTF-8 con las columnas `id,nombre,lon,lat`;
  se lee con `mh.instancias.leer_lugares_csv`. El libro identifica las
  gasolineras solo por su número.
- `terminal_pascuales.csv`: a pedido del autor (2026-12-04), el camión
  sale de una terminal de combustible y vuelve a ella. Se eligió la
  Terminal Pascuales de EP Petroecuador, en el norte de Guayaquil; su
  ubicación es la de la vía de OpenStreetMap 241553574
  (<https://www.openstreetmap.org/way/241553574>), consultada el
  2026-12-04. Tiene el número 0 y el mismo formato que
  `gasolineras_gye.csv`.
- `gasolineras_gye_distancias.csv`: matriz de 9 × 9 con la longitud,
  en metros, de la ruta en automóvil de cada punto a cada otro (0 es la
  terminal y 1 a 8 son las gasolineras), según el servicio de rutas
  OSRM (<https://router.project-osrm.org>, servicio `table`, perfil de
  automóvil), consultado el 2026-12-04. OSRM respeta el sentido de
  circulación y propone la ruta más rápida, no necesariamente la más
  corta. Por eso la matriz no es simétrica (en los 36 pares) y no
  siempre cumple la desigualdad triangular (19 ternas). Se lee con
  `mh.instancias.leer_distancias_csv` (encabezado `desde,0,1,...,8`).
- `gasolineras_gye_mapa.json`: calles principales y locales y zonas de
  agua de OpenStreetMap en el rectángulo de longitud −79.965 a −79.865
  y latitud −2.205 a −2.050, obtenidas con el servicio Overpass
  (<https://overpass-api.de>), y el trazado de los 72 tramos según el
  servicio `route` de OSRM, todo consultado el 2026-12-04. Las líneas
  se simplificaron con el algoritmo de Douglas y Peucker (tolerancia
  de unos 2 m). La longitud de cada tramo coincide con la de la matriz
  de distancias (lo comprueban las pruebas).
- Licencia: los datos de OpenStreetMap son © colaboradores de
  OpenStreetMap y se distribuyen con la licencia ODbL
  (<https://www.openstreetmap.org/copyright>). Toda figura hecha con
  ellos debe llevar esa atribución.
- Los dos últimos archivos los genera `cap03/datos_gasolineras.py`, que
  necesita conexión a internet; las pruebas y los demás programas leen
  los archivos guardados. Si los servicios cambian sus datos, una nueva
  consulta puede dar distancias algo distintas.