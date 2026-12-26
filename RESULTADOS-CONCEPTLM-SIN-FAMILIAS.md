# ConceptLM · Transformer causal sin familias estáticas

## Qué cambia

T conserva las mismas 6.144 clases de salida, la misma memoria causal de referencias, el mismo enunciado y las mismas fronteras que [Q](RESULTADOS-CONCEPTLM-K.md). Cada pieza global tiene un único vector entrenable independiente, utilizado en la entrada y la salida. El Transformer usa dos capas, ocho cabezas y dimensión 128. T carece de tabla de familias y de asignación de etiquetas. Su inicialización consume la misma secuencia aleatoria que Q para mantener idénticos los tensores comunes. Se comprobaron la igualdad de las 3.776 secuencias de instrucciones y su reconstrucción exacta.

La segmentación heredada de Q usa precios aprendidos previamente con P. Se conservó para aislar el cambio en el Transformer. El entrenamiento de T empieza desde cero y sus predicciones no consultan familias. Los estados de Qwen se usan para representar el enunciado. El Transformer genera la continuación desde su historial sin nuevos estados del huésped.

## Predicción de trazas observadas

Coste en bits por token original en 832 preguntas con 170.385 tokens y 85.233 posiciones de respuesta. El panel se ha usado previamente. Se conservan las respuestas equivocadas y truncadas del huésped. Cada ejecución elige su mejor época por validación.

| Cuatro épocas | Q | T |
|---|---:|---:|
| Semilla 103 | 4,2016 | 4,3333 |
| Semilla 211 | 4,1895 | 4,3192 |
| Semilla 307 | 4,1714 | 4,3179 |
| Media | 4,1875 | 4,3235 |
| GSM8K | 2,6808 | 2,7797 |
| ARC | 6,5575 | 6,7263 |
| CommonsenseQA | 7,5312 | 7,7973 |
| OpenBookQA, dominio reservado | 7,1471 | 7,3509 |

El sobrecoste de T es 0,1360 bits por token, con intervalo descriptivo de 0,1304 a 0,1415 en 3.000 remuestreos pareados por pregunta tras promediar semillas. El intervalo no cubre variación de entrenamiento. Q tiene 2.714.571 parámetros y T 2.583.499. La comparación elimina simultáneamente el vector compartido, su efecto sobre la escala inicial y los gradientes compartidos. No identifica qué parte explica el resultado.

En una réplica desde cero con ocho épocas y semilla 103, T baja a 4,0994 y Q a 4,0221. La diferencia se reduce de 0,1317 a 0,0773. Se usó el mismo calendario durante cuatro épocas, manteniendo después la tasa de la cuarta hasta la séptima y reduciéndola a la mitad en la octava. Las primeras cuatro épocas de las réplicas muestran pequeñas diferencias en validación. La semilla fija no garantiza determinismo numérico en el entrenamiento CUDA.

## Qué aporta el contexto

Sobre 768 preguntas con otra del mismo dominio y longitud, intercambiar los estados del enunciado y mantener intacta la memoria de copia encarece Q en 0,180 y T en 0,158 bits por token de media. Al conservar el enunciado real y restringir la autoatención a la diagonal, el coste sube 1,705 en Q y 1,633 en T. Esta intervención deja disponible la última unidad de entrada y mantiene el puntero al historial. Se aplica solo en evaluación. Indica dependencia del contexto y no demuestra comprensión semántica.

## Qué se puede eliminar de Q

En Q cada pieza i usa la suma de su vector y el de su familia. La suma puede calcularse una sola vez por pieza y guardarse como una tabla independiente en T. El [exportador](lib/python/colony_world/tools/conceptlm_k_fold.py) hace esto con los tres modelos de cuatro épocas y elimina los índices y la tabla auxiliar. Se verificó diferencia máxima de cero en el coste individual de las 832 respuestas por semilla. Los modelos exportados proceden del entrenamiento de Q. Una actualización posterior con gradientes independientes ya no equivale al entrenamiento anterior.

Contando una copia completa del diccionario del decodificador sobre este panel, Q cuesta 5,699 bits por token, T cuesta 5,474 y Q exportado a la arquitectura T cuesta 5,339. La diferencia de diccionario son 61.410 bits. Se excluyen pesos y costes de entrenamiento. La suma de vectores por sí sola no acredita una aceleración medida.

## Generación desde el enunciado

Con cuatro épocas y semilla 103 se generaron las mismas 16 preguntas en tres regímenes, sin leer la continuación. T terminó 4/16 en greedy por componentes, 14/16 en greedy conjunto y 16/16 a temperatura 0,85. Q terminó 3/16, 11/16 y 16/16. En T con muestreo, el primer ejemplo sobre Dakota y Ben empieza «To determine how much scored still hungry Lionel separately separately». La identidad de las entidades y la coherencia siguen fallando. El límite es de 512 tokens. No se midió exactitud de solución.

## Reproducción

Desde general01 con Q y sus tres semillas, usar PYTHONPATH=lib/python y ejecutar los módulos con `python -B -m colony_world.tools.conceptlm_NOMBRE --name general01`. Configurar las variables solo para cada llamada.

1. k_plain, después general_train con CLM_ARMS=T y CLM_SEEDS=103,211,307.
2. general_dream con CLM_ARMS=T, primero por defecto y después con CLM_JOINT=1.
3. k_plain_eval y k_fold. Para el control prolongado ejecutar general_train con CLM_EPOCHS=8, CLM_ARMS=TQ y CLM_SEEDS=103.
4. Para cargar una exportación usar General(None,True), el estado net de Q_folded_net.pt y el codificador T_encoder.pt. Las otras exportaciones incluyen el sufijo de semilla antes de _folded.

Pasaron 35 pruebas de ConceptLM. [Evaluación](runs/spiral-graph/state_traffic_01/predictor/general01/plain_eval.json) · [Equivalencia](runs/spiral-graph/state_traffic_01/predictor/general01/plain_folded.json) · [Generaciones](runs/spiral-graph/state_traffic_01/predictor/general01/T_free.json) · [T prolongado](runs/spiral-graph/state_traffic_01/predictor/general01/T_long_score.json) · [Q prolongado](runs/spiral-graph/state_traffic_01/predictor/general01/Q_long_score.json)
