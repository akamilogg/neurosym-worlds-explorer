# C3 · Predicción autónoma desde el último concepto cerrado

**Conclusión.** Hay señal útil para una transición. A 32 saltos, incluso la variante que recibe el residual inicial conserva el orden y la identidad de todas las operaciones en solo 46 de 1.969 ventanas positivas. No se demostró razonamiento autónomo largo.

## Qué ve el modelo

La referencia usa las capas 2 y 27 del tráfico determinista de Qwen y el codificador de clasificación ce103 de C2.5. Los cierres los determina el detector de ganancia con signo de C2.7. Usé 896 preguntas para ajustar el predictor, 128 para umbrales y 128 para evaluación (índices 2048–2175). Es el panel de diagnóstico anterior de la GRU, reutilizado para comparar. No es un conjunto ciego nuevo.

- **C32** recibe el último concepto cerrado de 32 dimensiones. Solo la construcción del concepto utiliza el prefijo observado.
- **C416** añade 384 coordenadas de las capas 2 y 27 en el mismo cierre. Esta variante mide el valor de conservar contexto adicional.
- Cada red tiene una celda GRU de 192 unidades y empieza con memoria recurrente nula. Después del primer paso solo consume su vector predicho y su memoria recurrente. La salida incluye el siguiente vector, la distribución de duración de 1 a 8 tokens, la clase y dos índices de operandos. Las cabezas auxiliares no realimentan la red.
- El entrenamiento utiliza ventanas autónomas de 1, 2, 4, 8, 16 y 32, con 1.230 actualizaciones por red. Para C3.1–3 se promedian las salidas de dos redes por variante (semillas 103 y 211), cada una realimentándose por separado. C3.4 mide una red por variante, semilla 103.
- La única memoria de operandos es una lista fija con las ocho últimas menciones numéricas visibles del prompt y la respuesta hasta el ancla. Se usa para resolver los índices predichos. El predictor no lee los valores ni añade nuevos. Una novena opción indica ausencia. Se comprueba coincidencia de valores completos en orden. Valores idénticos en diferentes menciones son indistinguibles.
- Se asigna al salto la operación cuyo signo aparece después del cierre inicial y hasta el siguiente incluido. La referencia reconoce suma, resta y multiplicación en ecuaciones infijas sencillas con resultado y token « =». La categoría vacía significa ausencia de esas operaciones detectables en el intervalo. Puede incluir otras formas de razonamiento. La referencia es la traza de Qwen, no una verificación matemática externa.
- La generación no recibe duración, fronteras, clases ni estados futuros. Se comprobó que alterar el sufijo de una captura no cambia ni el concepto ni el cierre previo y que sustituir las entradas posteriores por NaN deja intacta la generación. El modelo rechaza secuencias como entrada. Las ventanas evaluables se seleccionan por disponibilidad de referencia posterior. No se ha evaluado comenzar desde el enunciado solo.

## C3.1 y C3.2 · Siguiente cierre

6.770 transiciones. Umbral por variante elegido en validación maximizando F1 de operación con tipo correcto. Se computan 64 sumas, 40 restas, 99 multiplicaciones y 6.567 intervalos sin operación detectada. Acertar siempre vacío daría 97,0 % de exactitud global, de ahí la importancia de medir las clases por separado.

| Medida | C32 | C416 |
|---|---:|---:|
| Error cuadrático total medio del concepto unitario | 0,442 | 0,395 |
| Coseno medio | 0,742 | 0,772 |
| Operación y tipo correctos | 141/203 | 162/203 |
| Precisión entre anuncios | 67,5 % | 87,6 % |
| Cobertura de operaciones con tipo correcto | 69,5 % | 79,8 % |
| Falsos anuncios en intervalos vacíos | 66/6.567 | 23/6.567 |
| Exactitud equilibrada entre cuatro clases | 77,3 % | 85,4 % |
| Duración exacta | 41,7 % | 47,8 % |
| Error absoluto medio de duración esperada | 1,96 tokens | 1,59 tokens |
| Ambos valores correctos, sin exigir clase | 104/203 | 115/203 |
| Clase y ambos valores correctos | 78/203 | 102/203 |

Copiar el vector anterior dio 0,749 de error y predecir la media de entrenamiento dio 0,742. Suponer duración cuatro dio 2,47 tokens de error. Los dos valores ya estaban en memoria en 183 de las 203 operaciones. El control de copiar los dos más recientes en orden cronológico solo acertó 9. En las 28 respuestas completas sin operación reconocida hubo 19 anuncios espurios de C32 en 11 preguntas y 9 de C416 en 6 preguntas, sobre 1.435 transiciones.

## C3.3 · Acumulación de error

Se mantienen las mismas 2.802 anclas con al menos 32 saltos posteriores para todos los horizontes. Es un subconjunto más temprano de las respuestas. Las ventanas se solapan y no son observaciones independientes. La columna reinicio sustituye la entrada por el cierre verdadero inmediatamente anterior, solo en una evaluación aparte. El error cuadrático es la suma por vector promediada por ancla. Los horizontes se alinean por ordinal del cierre y la deriva temporal se mide aparte.

| Salto | C32 | C416 | C416 con reinicio | Tokens reales acumulados | Desfase absoluto C416 en tokens |
|---:|---:|---:|---:|---:|---:|
| 1 | 0,459 | 0,414 | 0,414 | 4,3 | 1,6 |
| 2 | 0,503 | 0,473 | 0,406 | 8,5 | 2,5 |
| 4 | 0,568 | 0,540 | 0,402 | 16,6 | 4,0 |
| 8 | 0,632 | 0,611 | 0,385 | 31,5 | 6,7 |
| 16 | 0,682 | 0,672 | 0,375 | 59,5 | 10,3 |
| 32 | 0,715 | 0,716 | 0,365 | 116,7 | 16,2 |

Con el umbral inicial C416 no identifica operaciones correctas en el octavo salto. Una recalibración por horizonte usando validación permite recuperar el 33,8 % con solo 7,1 % de precisión. La precisión media de detección (AP) pasa de 92,2 % en el primer salto a 9,2 % en el octavo y 5,1 % en el 32, frente a prevalencias del 1,2 %, 2,3 % y 4,3 %. Si se revela dónde ocurre la operación, el tipo más probable acierta 86,2 % en el octavo salto. Esa cifra condicionada no representa generación autónoma.

### ¿Se conserva la secuencia completa?

Para cada longitud se calibró en validación un único umbral para todos sus saltos. En ventanas con alguna operación se exige reproducir todas las clases, incluidos los vacíos, o alternativamente solo la lista ordenada de operaciones sin exigir el instante exacto. Aquí no se exigen operandos. La columna negativa mide silencio durante toda la ventana.

| Saltos | Ventanas positivas | C32 exactas | C416 exactas | C416 solo orden y tipo | C416 negativas sin falsas alarmas |
|---:|---:|---:|---:|---:|---:|
| 1 | 35 | 25 | 32 | 32 | 99,6 % |
| 2 | 76 | 37 | 53 | 54 | 99,4 % |
| 4 | 167 | 62 | 77 | 95 | 98,7 % |
| 8 | 407 | 65 | 66 | 98 | 95,2 % |
| 16 | 1.047 | 47 | 49 | 97 | 95,4 % |
| 32 | 1.969 | 10 | 14 | 46 | 82,5 % |

Al preguntar únicamente por la primera operación dentro de los siguientes ocho cierres, la agregación de probabilidades de C416 alcanza 51,2 % de precisión y 73,2 % de cobertura. Es una tarea más sencilla que reproducir la trayectoria.

## C3.4 · Comparación con la GRU original y Qwen

Para comparar representaciones distintas entrené un lector lineal por modelo y horizonte, con el mismo protocolo y cuatro resúmenes temporales. Debe identificar la primera operación de los próximos 16 o 64 tokens reales, o ausencia. Cada modelo genera primero con presupuesto fijo sin acceso a las fronteras futuras. La GRU original parte de ocho estados y el contexto del prompt, C32 y C416 de un cierre. Se usan el residual predicho de salida de la GRU o los vectores y logits generados de C3. Los lectores se ajustaron en 3.171 ventanas, se calibraron en 440 y se evaluaron en 466 de 123 preguntas. Se usan hasta cuatro anclas comunes por pregunta. El panel procede de la evaluación anterior y la GRU original se entrenó con más preguntas. Esta prueba compara la información recuperable mediante los lectores. No equivale a comparar exactitud de respuestas matemáticas finales.

| Presupuesto | GRU original | C32 | C416 |
|---|---:|---:|---:|
| 16 tokens frente a 4 conceptos | 66,0 % | 34,4 % | 62,2 % |
| 64 tokens frente a 16 conceptos | 60,7 % | 33,9 % | 49,2 % |

Exactitud equilibrada entre cuatro clases, incluido vacío. La referencia de Qwen define las etiquetas y coincide por construcción. Se verificó que el huésped determinista reprodujera todos los tokens de los prefijos usados para cronometrar.

| Latencia incremental mediana | Una solicitud | Lote de 16 |
|---|---:|---:|
| Qwen vLLM, 64 tokens | 1.439 ms | 1.500 ms |
| GRU original, 64 estados | 17,16 ms | 20,17 ms |
| C32, 16 cierres | 3,56 ms | 3,84 ms |
| C416, 16 cierres | 3,62 ms | 3,64 ms |

Misma GPU y prefijos. Para vLLM se restó el tiempo de una salida del de 65, cinco repeticiones. Para los predictores se midió el núcleo CUDA con entradas residentes, cuatro calentamientos y quince repeticiones sincronizadas. No se incluye construir el prefijo, resolver índices, traducir a texto ni verificar. La duración estimada por C416 para esos 16 cierres fue 70,6 tokens en el caso individual y 62,2 de media en el lote. El cociente aproximado de 4,7 a 5,5 frente a la GRU describe tiempo de cálculo con presupuestos distintos. No representa aceleración equivalente de Qwen.

## Reproducción

Con los archivos de concepts01–03 y deterministic_scale01, PYTHONPATH=lib/python y GPU CUDA, ejecutar `python -B -m colony_world.tools.MODULO --name concepts05` con un nombre nuevo. Se usó concepts04 para esta ejecución.

1. [closed_data](lib/python/colony_world/tools/closed_data.py), [closed_fit](lib/python/colony_world/tools/closed_fit.py) y [closed_eval](lib/python/colony_world/tools/closed_eval.py).
2. [closed_calibration](lib/python/colony_world/tools/closed_calibration.py) y [closed_intervals](lib/python/colony_world/tools/closed_intervals.py).
3. [closed_host](lib/python/colony_world/tools/closed_host.py) en WSL con vLLM y luego [closed_compare](lib/python/colony_world/tools/closed_compare.py) en el entorno de PyTorch CUDA.
4. [Pruebas de autonomía y etiquetas](lib/python/tests/test_closed_predictor.py).

Resultados de [transiciones](runs/spiral-graph/state_traffic_01/predictor/concepts04/closed.json), [calibración](runs/spiral-graph/state_traffic_01/predictor/concepts04/calibration.json), [trayectorias](runs/spiral-graph/state_traffic_01/predictor/concepts04/intervals.json), [huésped](runs/spiral-graph/state_traffic_01/predictor/concepts04/host.json) y [comparación](runs/spiral-graph/state_traffic_01/predictor/concepts04/compare.json).
