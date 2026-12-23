# Predictor independiente · Capacidad, presupuesto y futuros reales

Datos en [capacity01](runs/spiral-graph/state_traffic_01/predictor/capacity01/plan.json). El estudio usa exclusivamente el predictor de estados. El huésped Qwen interviene para obtener observaciones de contraste. Ningún ajuste recibe tokens, claves, conceptos de recompensa ni intervenciones.

## Diseño

- Mismo archivo de tráfico greedy de [scale02](RESULTADOS-PREDICTOR-ESCALA.md), mismos 128 enunciados de evaluación sin entrenamiento. Es un panel de diagnóstico reutilizado. La reserva final continúa intacta.
- Ocho estados observados, reloj y residuales del enunciado. Cada estado contiene 17.408 coordenadas. Se conserva la normalización del piloto, calculada con sus primeras 32 preguntas. Cada previsión continúa sin observaciones reales hasta 64 posiciones. Se evalúan cuatro arranques por pregunta y se promedian antes de comparar. No se evalúa generación desde cero ni parada.
- Dos semillas (103 y 211), lotes de 16, AdamW a 0,001, recorte de gradiente a 1 y pesos finales. Currículo de 1, 2, 4, 8, 16, 32 y 64 pasos, con reinicio del optimizador tras 8. El criterio principal es el error cuadrático normalizado del residual de salida a 32 pasos. Menor es mejor.
- Los intervalos descriptivos del 95 % remuestrean 10.000 veces preguntas completas emparejadas tras promediar semillas. No reflejan la incertidumbre entre inicializaciones ni corrigen comparaciones múltiples. Las correlaciones y la dispersión se calculan centrando entre preguntas en cada punto de arranque. La dispersión es el cociente de normas centradas predicha y real.
- Se reutilizaron los dos pesos de 192 unidades y 700 actualizaciones sobre 2.048 preguntas de scale02. Se repitieron sus previsiones y se cotejaron los errores por pregunta y horizonte. Las demás configuraciones se ajustaron desde cero. Para la comparación de capacidad se reproducen los mismos índices y posiciones por semilla. Cada anchura cambia tanto la GRU como sus proyecciones de entrada y salida.

## 1. Capacidad

Se fijaron 2.048 preguntas, 700 actualizaciones (100 por etapa) y un total de 11.200 ventanas por semilla. Los tiempos son de ajuste por semilla, promediados, con una RTX 4060 Laptop. Para 192 se suman los tiempos de las dos fases de scale02. Se excluye la carga del archivo.

| Unidades | Parámetros | Segundos | MSE 1 | MSE 8 | MSE 32 | MSE 64 | Correlación 64 | Dispersión 64 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 192 | 7,52 M | 22,9 | 0,7551 | 0,9106 | 0,9621 | 1,0274 | 0,100 | 12,0 % |
| 384 | 15,46 M | 26,0 | **0,7363** | **0,9102** | 0,9615 | 1,0272 | 0,109 | 12,5 % |
| 768 | 32,66 M | 38,2 | 0,7432 | 0,9127 | **0,9614** | **1,0263** | 0,107 | 12,6 % |
| 1.536 | 72,39 M | 83,3 | 0,7873 | 0,9345 | 0,9698 | 1,0311 | 0,093 | 10,2 % |
| Media de ajuste | — | — | 1,0184 | 0,9716 | 0,9792 | 1,0376 | — | 0 % |

A 32 pasos la reducción de error frente a 192 es de 0,00065 [−0,00035, 0,00162] para 384 y de 0,00073 [−0,00062, 0,00211] para 768. Para 1.536 es −0,00768 [−0,00997, −0,00535]. En KV a 32 pasos los errores son 0,9325, 0,9262, 0,9255 y 0,9407 respectivamente. La capacidad extra puede ayudar a corto plazo. No se observó una recuperación importante de la variación entre preguntas a largo plazo. Se mantuvo una única tasa de aprendizaje y presupuesto por anchura, por lo que estos resultados no establecen el techo de cada modelo.

## 2. Presupuesto y cantidad de preguntas

Se fija la GRU en 192 unidades y se comparan 100 y 400 actualizaciones por etapa. Se conserva el primer bloque de ejemplos de cada etapa para el presupuesto ampliado y se añaden tres bloques con otras semillas de ventanas. Las cantidades de exposiciones son promedios. El número de ventanas vistas por ajuste pasa de 11.200 a 44.800.

| Preguntas | Actualizaciones | Ventanas por pregunta | MSE 1 | MSE 8 | MSE 32 | MSE 64 | Correlación 64 | Dispersión 64 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 700 | 21,88 | 0,7557 | 0,9091 | 0,9627 | 1,0289 | 0,100 | 14,2 % |
| 2.048 | 700 | 5,47 | 0,7551 | 0,9106 | 0,9621 | 1,0274 | 0,100 | 12,0 % |
| 512 | 2.800 | 87,50 | 0,6645 | 0,8906 | 0,9566 | 1,0241 | 0,117 | 15,8 % |
| 2.048 | 2.800 | 21,88 | **0,6591** | **0,8808** | **0,9528** | **1,0218** | 0,124 | 14,6 % |

Con 2.048 preguntas, cuadruplicar las actualizaciones reduce el error a 32 pasos en 0,00938 [0,00659, 0,01229]. Con 2.800 actualizaciones, ampliar de 512 a 2.048 preguntas lo reduce en 0,00387 [0,00118, 0,00653]. A igual promedio de exposiciones la diferencia es de 0,00997 [0,00716, 0,01278], aunque esa comparación cambia simultáneamente datos y cómputo. En el mejor ajuste el MSE de KV a 64 pasos fue 0,9395. La reducción del error de salida respecto a la media de entrenamiento a 64 pasos es solo del 1,5 %.

## 3. Cuánto divergen los futuros desde un estado idéntico

La tasa de muestreo usada en Qwen es temperatura 0,75, top-p 0,95 limitado a 256 candidatos. En las primeras 64 preguntas del panel se regeneraron 96 tokens greedy. Desde una copia verificada del mismo estado, posiciones, máscara y KV de cada pregunta se lanzaron ocho continuaciones con semillas independientes. Todas llegaron a 64 posiciones sin cierre anticipado. La novena continuación greedy reprodujo exactamente la secuencia original de cada pregunta. Se guardó la historia de ocho estados inmediatamente anterior a la bifurcación, incluido el estado 96.

Se usaron los predictores de 192 unidades de scale02, congelados y ajustados con tráfico greedy. La comparación principal mantiene su entrada de temperatura en cero, el único valor del entrenamiento. También se ensayó 0,75 como extrapolación. La rama larga sirve como predictor puntual de referencia. Se compara la rama probabilística de ruido aditivo de rango 32 con el control determinista de la misma familia de pérdidas. No se ajustó ningún peso sobre estos futuros.

El piso por muestreo se estima como varianza muestral con denominador 7 del residual de salida entre las ocho continuaciones, promediada por coordenada y pregunta. Aproxima el error irreducible de predecir una realización aleatoria sin conocer la semilla pero con todo el estado del huésped. Para el predictor puntual, el error medio menos ese piso estima la distancia cuadrática a la media condicional. Ese resto incluye pérdida de historial, diferencias de régimen, capacidad y error de entrenamiento. No puede atribuirse por completo a una causa.

La energía suma distancias euclídeas normalizadas de residuales y de KV entre predicción y huésped, y resta la mitad de la distancia entre muestras distintas del predictor. Menor es mejor. La referencia de Qwen es la mitad de la distancia entre sus propias muestras independientes. Se evalúan distribuciones en cada horizonte por separado. Estas medidas no demuestran que la distribución conjunta o la coherencia de las secuencias sea correcta.


| Pasos | Futuros distintos de 8, media | Preguntas con un único futuro observado | MSE puntual GRU larga | Varianza Qwen | MSE restante estimado | Varianza del predictor aleatorio |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,19 | 55/64 | 0,7476 | 0,0361 | 0,7115 | 0,2054 |
| 2 | 1,31 | 49/64 | 0,7746 | 0,0626 | 0,7120 | 0,4664 |
| 4 | 1,53 | 43/64 | 0,8485 | 0,1013 | 0,7472 | 0,6420 |
| 8 | 2,03 | 29/64 | 1,0661 | 0,2134 | 0,8528 | 0,7300 |
| 16 | 2,89 | 20/64 | 0,9785 | 0,3294 | 0,6491 | 0,7581 |
| 32 | 4,56 | 8/64 | 0,9373 | 0,4678 | 0,4695 | 0,7688 |
| 64 | 6,48 | 4/64 | 0,9735 | 0,7242 | 0,2493 | 0,7667 |

Se cuentan secuencias de tokens distintas hasta el horizonte indicado, independientemente de que conduzcan a soluciones equivalentes. Ocho muestras iguales no prueban determinismo. La fracción del error atribuible a la varianza del muestreo se estima en el 4,8 % al primer paso, 20,0 % al octavo y 74,4 % al paso 64. Esta fracción solo describe la prueba muestreada a temperatura 0,75. La divergencia en las pruebas greedy anteriores no se explica por este azar.

| Pasos | Energía Qwen | Control por distancia | Probabilístico | MSE de una muestra probabilística | MSE de la media de ocho |
|---|---:|---:|---:|---:|---:|
| 1 | 0,0623 | 1,6024 | 1,2712 | 0,9724 | 0,7926 |
| 8 | 0,3208 | 1,9812 | 1,4268 | 1,8383 | 1,1995 |
| 32 | 0,7371 | 2,0412 | 1,4059 | 1,7338 | 1,0611 |
| 64 | 1,0455 | 2,1964 | 1,4291 | 1,7616 | 1,0908 |

La energía mejora frente al control determinista. A 64 pasos la reducción es 0,7674 [0,7481, 0,7865]. La varianza real a ese horizonte se estima en 0,7242 [0,6446, 0,8002]. La varianza del predictor es parecida en promedio a 64, pero excede la observada en un factor de 5,7 al primer paso y de 3,4 al octavo. A 64, la energía todavía supera la de la referencia Qwen y el error del promedio de ocho excede al de la GRU larga. La dispersión agregada por sí sola no indica calibración. Al cambiar la temperatura de entrada del predictor congelado de 0 a 0,75, el MSE de la GRU larga se mantiene en 0,9735 a 64 y la energía probabilística cambia de 1,4291 a 1,4294.

**Comprobación adicional con el predictor de 2.800 actualizaciones.** Manteniendo los mismos futuros, su MSE puntual a 1, 8, 32 y 64 pasos fue 0,6396, 1,0269, 0,9268 y 0,9672. La ganancia a 64 sobre el predictor de 700 fue 0,00637 [0,00292, 0,00993]. La fracción estimada de error por muestreo pasa del 5,6 % al primer paso al 74,9 % en el paso 64. Esta rama se añadió tras ver la comparación de presupuesto.

## Decisión

Mantener como referencia la GRU de 192 unidades con 2.048 preguntas y 2.800 actualizaciones. El siguiente ensayo que separaría las causas es aprender con varios futuros del mismo prefijo en preguntas de entrenamiento nuevas, estimando la media y una dispersión que dependa del estado y del horizonte. Comparar contra la media condicional de futuros independientes y conservar una evaluación greedy separada para medir deriva sin azar. Las continuaciones usadas aquí para diagnóstico deben quedar fuera del ajuste.

## Reproducción

Desde la raíz, en el entorno WSL de PyTorch con CUDA y con los archivos locales de scale02. Para crear otra ejecución usar un nombre nuevo. Se pueden repetir el resumen y las pruebas con CPU. Los tiempos de los ensayos de presupuesto incluyen tramos de GPU compartida con evaluación y captura. El análisis del presupuesto usa actualizaciones y exposiciones.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -B lib/python/tests/test_vector_capacity.py
python -B -m colony_world.tools.vector_capacity --name capacity02
python -B -m colony_world.tools.vector_capacity_eval --name capacity02
python -B -m colony_world.tools.vector_forks --name capacity02
python -B -m colony_world.tools.vector_forks_eval --name capacity02
python -B -m colony_world.tools.vector_capacity_summary --name capacity02
```

[Entrenamiento](lib/python/colony_world/tools/vector_capacity.py) · [Evaluación](lib/python/colony_world/tools/vector_capacity_eval.py) · [Captura de futuros](lib/python/colony_world/tools/vector_forks.py) · [Comparación de distribuciones](lib/python/colony_world/tools/vector_forks_eval.py) · [Pruebas](lib/python/tests/test_vector_capacity.py) · [Resumen local](runs/spiral-graph/state_traffic_01/predictor/capacity01/summary.json) · [Distribuciones](runs/spiral-graph/state_traffic_01/predictor/capacity01/fork_summary.json)
