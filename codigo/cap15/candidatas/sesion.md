# Sesión de generación de funciones de prioridad (sección 15.5)

Fecha: 2026-12-08. Modelo de lenguaje: Claude, de Anthropic, el mismo
asistente que ayudó a preparar esta edición. El autor del libro pidió
que el modelo escribiera las funciones (decisión D134 del documento de
control).

## Protocolo

- Instrucciones: `instruccion.md`, iguales en las tres generaciones.
- En cada generación el modelo recibió, además, el código y el exceso
  en entrenamiento de las dos mejores funciones hasta ese momento, y
  escribió cuatro funciones nuevas.
- Solo se evaluó en el grupo de entrenamiento (semillas 1 a 10) durante
  la sesión: `python -m cap15.empaquetamiento --entrenamiento`.
- Ninguna función se corrigió después de evaluarla. Los únicos cambios
  posteriores fueron editoriales: la primera línea del docstring de
  c10 y los comentarios marcadores de c06, que delimitan el extracto
  del libro.
- Al cerrar la tercera generación se evaluaron todas las funciones, a
  la vez, en los grupos de prueba y de uniformes:
  `python -m cap15.empaquetamiento`, que también escribe la tabla y las
  cifras del libro.

Una sesión real con un modelo que se consulta por una API haría lo
mismo con un programa: armar el texto de la instrucción, pedir las
funciones, guardarlas, evaluarlas y repetir. Aquí el modelo escribió
los archivos directamente.

## Generación 1

Se le mostró: el mejor ajuste (4.334) y el primer ajuste (4.758).

| Función | Idea | Entrenamiento |
|---|---|---|
| c01_evita_huecos | mejor ajuste; un hueco de 1 a 9 cuenta como 20 más | 5.255 |
| c02_desperdicio_esperado | hueco por la probabilidad de que no se llene | 4.334 |
| c03_hueco_tipico_para_pequenos | los objetos chicos buscan un hueco de 40 | 4.008 |
| c04_hueco_mas_probable | densidad de Weibull del hueco | 4.832 |

c02 da el mismo número de contenedores que el mejor ajuste en las diez
instancias y la misma asignación en nueve de ellas.

## Generación 2

Se le mostró: c03 (4.008) y el mejor ajuste (4.334).

| Función | Idea | Entrenamiento |
|---|---|---|
| c05_chicos_menos_de_25 | c03 con umbral 25 y hueco 45 | 4.212 |
| c06_casi_exacto | c03; un hueco de 3 o menos también gana | 3.612 |
| c07_dos_objetivos | los chicos buscan un hueco cerca de 0 o de 40 | 4.086 |
| c08_franja_para_chicos | los chicos buscan un hueco entre 30 y 60 | 4.085 |

## Generación 3

Se le mostró: c06 (3.612) y c03 (4.008).

| Función | Idea | Entrenamiento |
|---|---|---|
| c09_casi_exacto_5 | c06 con margen de 5 | 3.761 |
| c10_relativa_a_capacidad | c06 con umbrales en fracciones de W | 3.612 |
| c11_el_mas_reciente | c06; desempate por el contenedor más reciente | 3.612 |
| c12_casi_exacto_y_franja | c06 con la franja de c08 | 4.210 |

c06, c10 y c11 empatan en entrenamiento: con W = 100, c10 es la misma
función que c06, y el desempate de c11 casi nunca decide.

## Evaluación final

Salida de `python -m cap15.empaquetamiento` (exceso sobre L1, en %;
columnas: entrenamiento, prueba, uniformes):

```
primer_ajuste                  4.758   5.158   5.310
mejor_ajuste                   4.334   4.614   4.935
c01_evita_huecos               5.255   5.577   5.884
c02_desperdicio_esperado       4.334   4.663   5.111
c03_hueco_tipico_para_pequenos   4.008   4.221   4.835
c04_hueco_mas_probable         4.832   4.962   5.374
c05_chicos_menos_de_25         4.212   4.592   4.962
c06_casi_exacto                3.612   3.901   4.761
c07_dos_objetivos              4.086   4.418   4.761
c08_franja_para_chicos         4.085   4.490   4.684
c09_casi_exacto_5              3.761   4.098   4.761
c10_relativa_a_capacidad       3.612   3.901   3.756
c11_el_mas_reciente            3.612   3.901   4.736
c12_casi_exacto_y_franja       4.210   4.491   4.809
```

Lo que se observa:

- Nueve de las doce candidatas mejoran al mejor ajuste en
  entrenamiento; tres no (c01 y c04 empeoran, c02 empata).
- La mejora se mantiene en las instancias de prueba de la misma
  distribución.
- En las instancias uniformes con W = 150 se pierde la mayor parte de
  la ventaja de c06, porque sus umbrales están escritos para W = 100. c10, que
  en entrenamiento es idéntica a c06, conserva la ventaja. Los datos de
  entrenamiento no podían distinguirlas: esa diferencia se vio solo al
  evaluar en otra clase de instancias.
