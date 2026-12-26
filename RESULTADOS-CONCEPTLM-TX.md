# ConceptLM · T1–T4 · Fronteras, parámetros y composición

## T1. ¿Se puede decidir cuándo leer?

En las 28 capas de Qwen se ajustó un lector ridge por capa a partir de 960 expresiones simbólicas, con 320 pares de dos cifras. Cada lector aprendió de la última posición antes de generar la respuesta. Esta ancla sí es conocida durante el entrenamiento. En ejecución se lee desde el primer token y se emite la primera clase cuya ventaja sobre la segunda supera un umbral, sin consultar texto futuro ni la posición final. El estado se normaliza y se proyecta de 1.536 a 192 dimensiones con el mismo procedimiento que en concepts01. Se comprobó un prefijo truncado contra la captura completa.

Se eligieron capa, margen y persistencia en 1.536 variantes verbales de desarrollo maximizando acierto menos 0,05 veces la fracción de prompt consumida. Ganó el bloque de índice 21, margen 0,4 y una posición de persistencia. El conjunto de desarrollo solo contiene positivos. En 2.016 preguntas de las siete plantillas de effects02, con 96 pares de operandos y sin símbolos de las tres clases, se obtuvieron estos resultados.

| Lectura | Aciertos |
|---|---:|
| Último token de la pregunta antes del sufijo | 672/2.016 |
| Primera emisión por margen | 1.507/2.016 |
| Último token del sufijo conocido | 2.011/2.016 |

El lector emitió 1.691 veces. Solo 203 aciertos se produjeron antes del sufijo y 298 antes de la última posición, incluidos esos 203. En otras 288 preguntas de comparación, conteo de cifras o división produjo 24 falsas alarmas. Sigue dependiendo del cierre y los paneles ya se habían explorado en [el experimento anterior](RESULTADOS-CONCEPTLM-TRANSICIONES.md). [Resultados por capa](runs/spiral-graph/state_traffic_01/predictor/tx01/scan_eval.json).

## T2. De expresiones controladas a respuestas naturales

Se utilizaron 512 respuestas de entrenamiento, 128 de validación y 128 de prueba del archivo determinista. Las etiquetas débiles son las ecuaciones explícitas de suma, resta y multiplicación extraídas por la expresión regular existente. Se detectaron 817, 213 y 203 respectivamente. El texto se utiliza para generar etiquetas y para la memoria de números. Los detectores reciben estados de Qwen. Las respuestas pueden contener operaciones implícitas que esta referencia no cubre.

La coincidencia exige tipo correcto, dentro de la ventana y una sola detección por evento. El cierre se acepta desde el operador hasta el igual. La anticipación se acepta entre uno y ocho tokens antes de ver el operador. Los detectores locales son redes de una capa oculta de 96 unidades sobre las proyecciones de los bloques 1, 13 y 26. Se entrenan con tres clases y ausencia de operación. Los umbrales y pausas entre emisiones se seleccionan por F1 en validación.

| Lector en prueba inicial | Emisiones | Aciertos de 203 | F1 |
|---|---:|---:|---:|
| T1 congelado, pausa de 8 tokens | 182 | 1 | 0,5 % |
| T1 con umbral y pausa recalibrados | 648 | 20 | 4,7 % |
| Local entrenado al igual | 203 | 192 | 94,6 % |
| Local anticipado | 227 | 164 | 76,3 % |

Los 192 aciertos de cierre coinciden con el igual. La mediana de anticipación es de cuatro tokens. Estos detectores siguen necesitando la ejecución de Qwen en cada posición. La supervisión local incorpora las fronteras de las ecuaciones. No se descubrieron de forma autónoma. [Métricas](runs/spiral-graph/state_traffic_01/predictor/tx01/natural.json).

## T3. ¿Se pueden recuperar los parámetros?

La memoria conserva las últimas doce cantidades decimales visibles del prompt y del prefijo, con repeticiones. El lector de punteros ajusta una regresión ridge por posición de memoria, condicionada al estado y entrenada sobre detecciones correctas del entrenamiento. La coincidencia exige ambos valores en orden. El cálculo aritmético es externo, con Decimal. La prueba contrasta los operandos con los escritos por Qwen, sin verificar la solución del problema.

Al cierre, copiar los dos últimos valores recuperó los 192 pares de los 192 aciertos del detector. El puntero aprendido solo recuperó 116. Antes del operador, en 148 de los 164 aciertos ya estaban los dos valores en memoria. Copiar recuperó 39 y los punteros aprendidos recuperaron 60. Al evaluar únicamente el resultado numérico de aplicar la operación a los dos valores propuestos hubo 72 coincidencias. Una coincidencia de valor admite conmutaciones y otras ambigüedades. [Datos](runs/spiral-graph/state_traffic_01/predictor/tx01/arguments.json).

## T4. Desde el primer cierre sin consultar más estados de Qwen

Una GRU de 64 unidades se inicializa con el estado del primer cierre. En entrenamiento se usan sufijos desde todos los cierres reales con la clase anterior como entrada. En evaluación la GRU recibe su propia clase anterior. Los números y resultados calculados se conservan aparte. El estado recurrente no se actualiza con el valor de los operandos. Esta separación limita su capacidad de modelar cómo altera el cálculo los pasos futuros.

Se evaluaron dos entradas. Una usa el primer igual real para aislar el predictor. La otra exige haber detectado correctamente ese primer cierre y los valores, y se informa condicionada a ello. En 28 de las 128 preguntas iniciales no había ecuaciones reconocidas. Hubo 7 falsas activaciones en esas 28. En las otras 100 el inicio detectado fue exacto en 94.

Con el primer cierre real, la GRU acertó 51/100 decisiones de siguiente clase o fin. De las 73 continuaciones no vacías anticipó 33 primeras operaciones y 19 secuencias de tipos completas incluido el fin. Sus punteros independientes acertaron cero continuaciones con ambos argumentos en la siguiente operación. El control de solo historial eligió terminar siempre. El fin significa fin de los eventos registrados, que puede deberse al límite de tokens de la captura.

### Búsqueda sin consultar la continuación

Se ensayaron dos alternativas a los punteros independientes. La primera combina las probabilidades de la GRU con frecuencias conjuntas de posiciones. La segunda puntúa parejas de valores únicos según su procedencia, su magnitud, la presencia en el enunciado, el resultado y los operandos anteriores. Se aprendió con 258 transiciones cuyos argumentos estaban en memoria. Se condiciona a que la ruta continúa. El número de pasos se prescribe en este ensayo. Se generan hasta 16 candidatos en el primer paso y hasta 16 hijos por candidato en el segundo, reordenando por producto de probabilidades. La recuperación entre 16 es un diagnóstico con referencia, no un mecanismo para elegir el ganador.

| Método desde primer cierre real | Primera propuesta | Entre 4 | Entre 16 | Dos pasos entre 16 |
|---|---:|---:|---:|---:|
| Frecuencias sin estado | 10/73 | 15/73 | 26/73 | 1/23 |
| GRU y frecuencias conjuntas | 9/73 | 14/73 | 31/73 | 2/23 |
| GRU y procedencia | 12/73 | 27/73 | 43/73 | 2/23 |

En 59 de 73 casos ambos operandos estaban disponibles. Los experimentos de búsqueda se diseñaron después de analizar los errores de este panel. En la pregunta 2077 se observó el prefijo hasta `3 × 50 =`. El cálculo externo produjo 150. La ruta de dos pasos con mayor puntuación reprodujo `50 + 150` y `200 + 200`. La traza del huésped quedó truncada antes de la respuesta final. Este ejemplo no demuestra resolución autónoma del problema.

[GRU](runs/spiral-graph/state_traffic_01/predictor/tx01/rollout.json) · [Frecuencias](runs/spiral-graph/state_traffic_01/predictor/tx01/search.json) · [Procedencia](runs/spiral-graph/state_traffic_01/predictor/tx01/rank.json)

## Confirmación con modelos congelados

Se registraron los hashes de los modelos y umbrales y se reprodujeron 384 respuestas adicionales de los bloques 1024 a 1407, con identificadores disjuntos respecto de los 768 anteriores. Las capas 25 y 27 coincidieron bit a bit con los estados archivados en las últimas 128 posiciones de cada respuesta, 49.152 en total. Se trata de datos reservados para Tx dentro del mismo archivo de GSM8K. No implican transferencia a otros dominios.

* T1 congelado encontró 6 de 630 eventos con 507 emisiones.
* El cierre local detectó 597 de 630 con 642 emisiones. Precisión 93,0 %, cobertura 94,8 %, F1 93,9 %. Todos los aciertos ocurrieron en el igual. Copiar los últimos valores recuperó los 597 pares.
* La anticipación local detectó 504 de 630 con 700 emisiones. Precisión 72,0 %, cobertura 80,0 %, F1 75,8 %. Mediana de cuatro tokens antes del operador. El puntero recuperó 180 pares correctos frente a 91 por copia. El éxito de operación y ambos operandos fue 180/630, un 28,6 % de los eventos.
* De 314 preguntas con algún evento se identificó correctamente el primer cierre en 292. Hubo 14 falsas activaciones entre 70 preguntas sin eventos reconocidos. Con inicio real la GRU acertó 179/314 decisiones de continuar con el tipo correcto o parar. Entre 220 continuaciones no vacías anticipó 116 primeras clases y 64 secuencias completas de clases y fin. Solo 3 de esas 220 coincidieron en todos los parámetros y el fin con punteros independientes.

| Método desde primer cierre real | Primera propuesta | Entre 4 | Entre 16 | Dos pasos, primera | Dos pasos entre 16 |
|---|---:|---:|---:|---:|---:|
| Frecuencias sin estado | 15/220 | 33/220 | 60/220 | 1/76 | 2/76 |
| GRU y frecuencias conjuntas | 18/220 | 33/220 | 70/220 | 1/76 | 1/76 |
| GRU y procedencia | 39/220 | 74/220 | 111/220 | 4/76 | 14/76 |

En 161 de 220 casos se podían recuperar ambos valores de la memoria. Al forzar continuación, la GRU acertó la clase en 133/220 frente a 110/220 por frecuencia. Entre las 209 continuaciones con inicio detectado correctamente, la búsqueda por procedencia encontró 37 primeras propuestas exactas y 105 entre 16. Al contabilizar los inicios perdidos como fallos, el último resultado es 105/220. Las 14 cadenas de dos pasos entre 16 se conservaron con inicio detectado. Estos resultados no miden respuestas finales, aceleración ni utilidad para seleccionar colonias.

[Panel adicional](runs/spiral-graph/state_traffic_01/predictor/tx01/confirmation.json) · [Controles](runs/spiral-graph/state_traffic_01/predictor/tx01/hold_search.json) · [Modelos congelados](runs/spiral-graph/state_traffic_01/predictor/tx01/hold.json)

## Lectura y continuación propuesta

Hay señal en el estado para elegir la operación y un beneficio al representar el origen de los valores. Siguen abiertos el descubrimiento de fronteras sin etiquetas y la composición autónoma. Priorizaría realimentar al predictor con los valores elegidos, su origen y el resultado de cada rama. Ahora la GRU avanza solo con el tipo y el estado recurrente. Dos ramas que difieren únicamente en valores reciben la misma distribución de tipos en el siguiente paso. Para comprobar si importa, conservar fijos los candidatos y el presupuesto de 16 rutas y comparar con el modelo actual sobre nuevas preguntas. Evaluar también la decisión de detenerse.

## Reproducción

Los módulos están en [tools](lib/python/colony_world/tools/). Desde la raíz, con PYTHONPATH=lib/python, usar `python -B -m colony_world.tools.conceptlm_tx_NOMBRE --name tx01`. Para reproducir desde cero elegir un nombre nuevo. Se requieren los datos locales de concepts01 y deterministic_scale01, el modelo local y CUDA. Los dos módulos de captura usan vLLM en WSL. Los demás usan el entorno PyTorch del proyecto. Los módulos de análisis escriben sus resultados en el directorio de ejecución. Para evaluar los pesos existentes basta con ejecutar hold sobre tx01.

1. capture, scan y data.
2. natural, arguments, rollout, search y rank.
3. hold_capture y hold. Las huellas de los pesos se comprueban antes de la evaluación.
4. [Pruebas de causalidad, memoria y fin](lib/python/tests/test_conceptlm_tx.py). Se ejecutaron 19 pruebas de ConceptLM en total.
