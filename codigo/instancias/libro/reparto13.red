NOMBRE: reparto13
COMENTARIO: almacen, 13 clientes y las rutas de 4 camiones (cap. 2)
# Ejemplo de la figura 2 del cap. 1 de la 2.a ed. El vertice 1 del
# archivo es el almacen (vertice 0 en Python y en el texto); el vertice
# k + 1 del archivo es el cliente k. Cada arco es un tramo de una ruta.
# Coordenadas planas, solo para dibujar: cada ruta es un petalo que sale
# del almacen, y ningun arco pasa sobre otro vertice (redistribuidas el
# 2026-12-09; antes se tomaban de la figura original). El libro no usa
# los costos.
TIPO: DIRIGIDA
COSTO: EUC_2D
NODOS: 14
# k  nombre    x     y
1  Almacen    30    60
2  C1         15    95
3  C2         68    88
4  C3         30   110
5  C4         48    95
6  C5         88    80
7  C6         90    58
8  C7         60    58
9  C8         55    75
10 C9         12    35
11 C10        70    18
12 C11        85    30
13 C12        48    22
14 C13        28    15
ARISTAS: 17
# Camion 1: almacen, 1, 3, 4, almacen
1 2
2 4
4 5
5 1
# Camion 2: almacen, 7, 6, 5, 2, 8, almacen
1 8
8 7
7 6
6 3
3 9
9 1
# Camion 3: almacen, 11, 10, 12, almacen
1 12
12 11
11 13
13 1
# Camion 4: almacen, 9, 13, almacen
1 10
10 14
14 1
FIN
