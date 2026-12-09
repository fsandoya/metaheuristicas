NOMBRE: reparto13
COMENTARIO: almacen, 13 clientes y las rutas de 4 camiones (cap. 2)
# Ejemplo de la figura 2 del cap. 1 de la 2.a ed. El vertice 1 del
# archivo es el almacen (vertice 0 en Python y en el texto); el vertice
# k + 1 del archivo es el cliente k. Cada arco es un tramo de una ruta.
# Coordenadas planas aproximadas, tomadas de la figura original.
TIPO: DIRIGIDA
COSTO: EUC_2D
NODOS: 14
# k  nombre    x     y
1  Almacen    22    71
2  C1         22   117
3  C2         45    90
4  C3         49   124
5  C4         57   117
6  C5         80    83
7  C6        100    71
8  C7         88    63
9  C8         49    56
10 C9         26    48
11 C10        80    48
12 C11       100    44
13 C12        49    40
14 C13        30    13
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
