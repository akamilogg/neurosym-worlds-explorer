# ConceptLM · T5 y T6 · Atención sobre cantidades y realimentación

La atención utiliza el contexto de las menciones. En estos ensayos, sustituir completamente el selector anterior redujo la recuperación de cadenas. La combinación con la memoria de procedencia es prometedora para un paso. Sigue pendiente mejorar la representación de cada resultado generado.

## Diseño

El experimento compara variantes desde el primer cierre aritmético real de cada respuesta. El lector local de T2 se evalúa aparte para contabilizar los inicios perdidos. Como en [T4](RESULTADOS-CONCEPTLM-TX.md), medimos si una lista de candidatos contiene la siguiente operación explícita de Qwen y sus dos operandos en orden. Se fuerza la continuación durante uno o dos pasos. Hay hasta 16 candidatos iniciales y 16 hijos por candidato. La puntuación de cada ruta es el producto de probabilidades y se conservan hasta 16 rutas. El cálculo con Decimal es externo. No se observa la continuación de Qwen durante la búsqueda. El algoritmo no resuelve desde el enunciado ni verifica la respuesta final.

* Memoria inicial de doce menciones visibles y el resultado del primer cierre. Cada aparición recibe una clave diferente aunque coincida el valor. La parte contextual promedia el estado proyectado del bloque 13 de Qwen al terminar el número y hasta tres posiciones posteriores que ya se han leído. La proyección tiene 192 dimensiones. El valor asociado es el decimal exacto.
* Cada operación candidata tiene dos consultas de 16 dimensiones, generadas a partir del estado de la GRU congelada y la clase previa. El producto de cada consulta con las claves da puntuaciones para su operando. La distribución conjunta sobre pares ordenados incorpora relaciones de orden, igualdad y posición. La probabilidad de apariciones con el mismo par de valores se suma antes de elegir las propuestas.
* Se usa el mismo predictor de tipos de operación de T4 y se ajustan solo los selectores nuevos. El control numérico mantiene los rasgos de procedencia sin las representaciones de Qwen. Otro control desplaza cíclicamente las claves contextuales una posición dentro de la pregunta, dejando valores y rasgos intactos.
* La rama escribe el resultado y los operandos elegidos en memoria. Para un valor repetido toma la primera aparición después de sumar probabilidades. La clave del nuevo resultado se aproxima por la media de las dos claves seleccionadas. Esto borra la distinción entre apariciones y entre orden de los operandos en esa clave. La clase previa y el orden numérico siguen disponibles por separado.
* El adaptador T5 añade al estado previo a la segunda transición una corrección aprendida de los rasgos numéricos y de procedencia de los dos argumentos y el resultado. Se ajustó sobre transiciones observadas para anticipar la clase siguiente. La GRU permanece congelada. No se realizó entrenamiento recurrente de extremo a extremo.
* Tras la primera evaluación se añadieron dos pruebas exploratorias. Se promediaron al 50 % las distribuciones conjuntas de atención contextual y T4. También se reemplazaron menciones antiguas redundantes por cantidades del enunciado ausentes, manteniendo las tres primeras entradas y el límite de 13. Retener un valor distinto puede eliminar contexto de una mención repetida.

## Separación de datos

512 respuestas de entrenamiento y 128 de validación del archivo determinista. Se entrenaron tres semillas y se promediaron las distribuciones de atención. El ajuste del selector usa solo ejemplos con ambos valores disponibles. Los 640 casos adicionales tienen índices 1408 a 2047, disjuntos de los anteriores. Se volvió a medir el panel de 384 del experimento T4 sin ajustar pesos. Las últimas posiciones archivadas de los bloques 25 y 27 coincidieron bit a bit en 81.920 y 49.152 posiciones respectivamente. Es un análisis de GSM8K dentro de un único archivo y no establece transferencia a otros dominios.

## Panel adicional de 640 preguntas

494 tenían un primer cierre reconocido por la referencia. El lector local acertó 467 primeros cierres y se activó en 33 de las 146 preguntas sin evento de referencia. De las 328 continuaciones, 232 tenían los dos valores en la memoria original y 246 tras retener valores del enunciado.

| Método | Primera de 328 | Entre 4 | Entre 16 | Dos pasos, entre 16 de 108 |
|---|---:|---:|---:|---:|
| Procedencia T4 | 57 | 117 | 181 | 13 |
| Atención numérica | 45 | 96 | 156 | 3 |
| Claves desplazadas | 31 | 72 | 148 | 0 |
| Atención contextual | 54 | 109 | 163 | 4 |
| Contextual con realimentación | 54 | 109 | 163 | 5 |
| Mezcla | 62 | 123 | 179 | 13 |
| Retención y T4 | 56 | 122 | 188 | 13 |
| Retención y atención | 55 | 112 | 173 | 4 |
| Retención y mezcla | 62 | 129 | 188 | 13 |

Al incluir los inicios fallidos, retención y mezcla recuperó 183/328 entre 16 y 13/108 en dos pasos. En este panel la retención por sí sola alcanza los mismos 188/328 entre 16 con inicio de referencia. La atención contribuye en especial a reordenar las primeras propuestas.

## Segundo análisis del panel de 384 preguntas de T4

| Método | Primera de 220 | Entre 4 | Entre 16 | Dos pasos, entre 16 de 76 |
|---|---:|---:|---:|---:|
| Procedencia T4 | 39 | 74 | 111 | 14 |
| Atención numérica | 30 | 59 | 107 | 4 |
| Claves desplazadas | 19 | 47 | 94 | 1 |
| Atención contextual | 38 | 73 | 113 | 8 |
| Contextual con realimentación | 38 | 73 | 113 | 7 |
| Mezcla | 43 | 80 | 121 | 12 |
| Retención y T4 | 40 | 75 | 114 | 13 |
| Retención y atención | 37 | 75 | 116 | 8 |
| Retención y mezcla | 42 | 81 | 124 | 12 |

En conjunto, 312/548 con retención y mezcla frente a 292/548 con T4 entre 16. La diferencia es de 3,65 puntos porcentuales, intervalo descriptivo del 95 % de 1,5 a 6,0 por remuestreo pareado de preguntas. En primera opción el intervalo incluye cero. En dos pasos se recuperan 25/184 frente a 27/184. La realimentación de la variante contextual da 12/184 con o sin adaptador. Las comparaciones son exploratorias, sin ajuste por selección de variantes. No se ha medido aceleración. Se mantienen los pesos anteriores.

## Reproducción

Desde la raíz, PYTHONPATH=lib/python. Ejecutar mediante `python -B -m colony_world.tools.conceptlm_t5_NOMBRE --name attention01`. Para entrenar de nuevo sin sobrescribir los pesos usar otro nombre. El archivo tx01 es una dependencia. Orden de módulos y artefactos:

1. [capture](lib/python/colony_world/tools/conceptlm_t5_capture.py) en WSL con vLLM determinista. Conserva claves del prompt y estados de prueba.
2. [model](lib/python/colony_world/tools/conceptlm_t5_model.py) y [memoria](lib/python/colony_world/tools/conceptlm_t5_memory.py) para entrenar y seleccionar por pérdida de validación.
3. [eval](lib/python/colony_world/tools/conceptlm_t5_eval.py) y [previous](lib/python/colony_world/tools/conceptlm_t5_previous.py) generan [métricas del panel de 640](runs/spiral-graph/state_traffic_01/predictor/attention01/test.json) y [del panel de 384](runs/spiral-graph/state_traffic_01/predictor/attention01/previous_test.json). Los archivos per_question.json y previous_per_question.json permiten emparejar resultados por pregunta. El intervalo combinado usa 3.000 remuestreos con semilla 413.
4. [second](lib/python/colony_world/tools/conceptlm_t5_second.py) ejecuta el diagnóstico siguiente. [Pruebas de atención, valores repetidos y ramas](lib/python/tests/test_conceptlm_t5.py). Pasaron las 24 pruebas locales de ConceptLM.

## Segundo paso con las primeras propuestas fijas

Se mantuvieron las 16 primeras propuestas de la mezcla con retención y se cambió únicamente la selección de los hijos. El primer paso se ejecuta desde el primer cierre real. Esta prueba está condicionada a que queden al menos dos eventos de referencia y usa ambos paneles ya examinados. La GRU conserva su puntuación de los tres tipos y se excluye el fin en ambos pasos.

El selector específico se ajustó sobre 131 transiciones elegibles y se eligió por pérdida en otras 23. Se añadieron a entrenamiento las 384 preguntas archivadas de índices 640 a 1023, ajenas a ambos paneles de evaluación. Durante el entrenamiento se escribe la primera operación futura de referencia. En prueba se escribe la operación propuesta por cada rama y se calcula su resultado sin leer la continuación. Cada candidato se puntúa según su papel en el primer cierre y en la rama, su procedencia y sus relaciones de orden e igualdad. Para no perder valores, el control con retención rescata cantidades a punto de salir de memoria reemplazando posiciones redundantes. El límite sigue en 13.

| Etapa de la búsqueda | De 108 | De 76 | Total de 184 |
|---|---:|---:|---:|
| Ambos valores iniciales disponibles | 86 | 61 | 147 |
| Primera transformación correcta entre 16 | 61 | 50 | 111 |
| Segundo par disponible después de escribir, sin retención | 50 | 44 | 94 |
| Segundo par disponible con retención | 52 | 45 | 97 |
| Ruta correcta entre los hijos generados por el selector específico | 33 | 28 | 61 |
| Ruta correcta entre las 16 mejores | 18 | 14 | 32 |

De las 97 rutas aún posibles se pierden 36 al seleccionar los 16 hijos de cada padre y 29 adicionales al ordenar globalmente. Se computan hasta 256 rutas antes de aplicar el corte. Aumentar el número retenido no es gratis si luego se siguen expandiendo.

| Selector de segundo paso | Primera | Entre 4 | Entre 16 | Entre 64 | Entre 256 |
|---|---:|---:|---:|---:|---:|
| T4 | 11 | 20 | 28 | 42 | 57 |
| T4 con retención | 11 | 20 | 29 | 43 | 58 |
| Específico con retención | 7 | 22 | 32 | 48 | 61 |

Estas filas comparten el primer paso de la mezcla con retención. Por eso la primera fila difiere del T4 puro. Frente a T4 con retención, el selector específico añade siete rutas y pierde cuatro entre las 16 primeras. La diferencia es +1,63 puntos porcentuales con intervalo descriptivo del 95 % de −1,63 a +4,89 en 3.000 remuestreos pareados, semilla 413. La primera propuesta pierde cuatro aciertos. La evidencia es insuficiente para sustituir el selector anterior. [Recuentos y posiciones por ruta](runs/spiral-graph/state_traffic_01/predictor/attention01/second.json).
