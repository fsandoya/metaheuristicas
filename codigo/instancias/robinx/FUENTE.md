# Instancias del torneo itinerante (RobinX)

- **Fuente original:** las instancias NL de Easton, Nemhauser y Trick
  (2001), `easton2001`, con las distancias entre ciudades de la Liga
  Nacional de béisbol de Estados Unidos.
- **Copia usada:** el repositorio RobinX de Van Bulck, Goossens,
  Schönberger y Guajardo (2020), `vanbulck2020`, carpeta
  `https://robinxval.ugent.be/validator/Repository/TravelOptimization/Instances/`,
  archivos `NL4.xml`, `NL6.xml` y `NL8.xml`, descargados el 2026-12-07.
- **Contenido:**
  - `NL4.xml`, `NL6.xml` y `NL8.xml`: cuatro, seis y ocho equipos. Los
    equipos de NL4 son los cuatro primeros de NL6, y los de NL6, los
    seis primeros de NL8, con las mismas distancias.
  - `optimos.txt`: la distancia óptima de cada instancia según la
    página del repositorio (consultada el 2026-12-07), donde la cota
    inferior y la mejor solución conocida coinciden: 8276, 23 916 y
    39 721.
- **Reglas:** los tres archivos declaran las reglas de la Definición 4.7
  del libro con U = 3: a lo sumo tres partidos seguidos en casa o fuera
  (restricciones `CA3`) y sin partidos de ida y vuelta en fechas
  seguidas (restricción `SE1` con `min="1"`).
- **Verificación de integridad** (`tests/test_instancias_literatura.py`):
  las matrices son simétricas, con ceros en la diagonal; cada instancia
  contiene a la anterior; y el óptimo de NL4, calculado con `mh` por
  enumeración de los 5760 calendarios de doble vuelta, coincide con el
  publicado.
- Los archivos no se modificaron.

SHA-256 de las copias:

    NL4.xml  6e53959c3a468f38b5be01dd70ad566a039e7993eff087ae23a6c251c4e42757
    NL6.xml  46cf641d7a9e76394fe0b969f8ef4b7279fc28457d47e33e0e4e51ee42370d9b
    NL8.xml  a5756a969bacd4e7ce827232c1bed3dd82255736ab8f4bb4bb3c785f8efa6307
