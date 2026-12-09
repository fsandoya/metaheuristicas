NOMBRE: ecuador9
COMENTARIO: red de fibra optica entre 9 ciudades del Ecuador (cap. 2)
# Conexiones posibles: las 15 de la figura 12 del cap. 1 de la 2.a ed.
# Costo: distancia por carretera (km) entre las dos ciudades, del
# cuadro de distancias del MTOP (ecuador33_mtop.csv, entregado por
# el autor el 2026-12-04), salvo Quevedo-Riobamba: 198 km de OSRM,
# a pedido del autor. Detalle en LEEME.md.
# Coordenadas, solo para dibujar: GeoNames, consultado el 2026-12-03.
TIPO: NO_DIRIGIDA
COSTO: EXPLICITO
NODOS: 9
# k  nombre     latitud     longitud
1 Quito       -0.229722  -78.525000   # GeoNames 3652462
2 Quevedo     -1.028889  -79.462778   # GeoNames 3652567
3 Riobamba    -1.665000  -78.658889   # GeoNames 3652350
4 Puyo        -1.491667  -78.003333   # GeoNames 3652584
5 Guayaquil   -2.196111  -79.886111   # GeoNames 3657509
6 Cuenca      -2.895278  -78.996389   # GeoNames 3658666
7 Machala     -3.258889  -79.958889   # GeoNames 3654533
8 Loja        -3.993056  -79.204167   # GeoNames 3654667
9 Zamora      -4.064444  -78.951111   # GeoNames 3649959
ARISTAS: 15
# i j km
1 2 224
1 3 165
1 4 213
2 3 198
2 5 166
2 6 375
2 7 305
3 4 113
3 6 268
4 9 453
5 7 176
6 7 160
6 8 207
7 8 246
8 9 57
FIN
