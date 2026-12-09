NOMBRE: red4_cap02
COMENTARIO: red dirigida pequena para las representaciones (cap. 2)
# Una planta (1), dos bodegas (2 y 3) y un cliente (4). El costo de
# cada arco es el costo de transporte por unidad, en dolares.
TIPO: DIRIGIDA
COSTO: EXPLICITO
NODOS: 4
# k  nombre    x    y
1  Planta     0    1
2  Bodega2    2    2
3  Bodega3    2    0
4  Cliente    4    1
ARISTAS: 5
1 2 4
1 3 2
2 4 5
3 2 1
3 4 8
FIN
