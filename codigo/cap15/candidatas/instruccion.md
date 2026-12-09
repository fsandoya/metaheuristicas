# Instrucciones para el modelo de lenguaje (sección 15.5)

Este texto se le dio al modelo al comienzo de cada generación, seguido
del código y del exceso de las dos mejores funciones hasta ese
momento.

---

**Tarea.** Escriba funciones de prioridad para el empaquetamiento en
línea. Los objetos llegan uno a uno; cada uno tiene un peso entero w
entre 1 y la capacidad W de los contenedores. Cuando llega un objeto,
se elige un contenedor entre los abiertos en que cabe y uno nuevo,
vacío, y la elección no se puede deshacer. Se quiere usar el menor
número de contenedores.

La función tiene esta firma:

    def prioridad(w: int, libre: int, capacidad: int, k: int) -> float:

`libre` es la capacidad libre del contenedor k antes de poner el
objeto (`libre == capacidad` si el contenedor es nuevo) y `k` es su
índice; el contenedor nuevo tiene el índice mayor. El objeto va al
contenedor de mayor prioridad; en un empate, al de menor índice.

**Reglas.** Solo la biblioteca estándar de Python. La función no
guarda nada entre llamadas y da siempre el mismo resultado con los
mismos datos. Líneas de 74 caracteres como máximo, nombres en español
sin tildes ni eñes, y un docstring que explique la idea en una o dos
frases.

**Evaluación.** El exceso de contenedores sobre la cota L1 (el techo
de la suma de los pesos dividida entre W), en %, en promedio sobre
diez instancias de 1000 objetos con pesos de una distribución de
Weibull de escala 45 y forma 3, redondeados, y W = 100. Menos es
mejor.

**Pedido.** Proponga cuatro funciones nuevas, distintas entre sí y de
las que se le muestran, cada una con una idea que se pueda explicar en
una frase.
