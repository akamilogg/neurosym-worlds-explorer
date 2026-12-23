# Predictor GRU de ocho estados · Escala, horizonte y distribución

Experimento independiente `scale02` sobre tráfico simulado de Qwen, GSM8K train. El único uso del huésped es producir una respuesta greedy por enunciado y registrar estados de la misma pasada. El predictor recibe vectores, posiciones, reloj, temperatura cero y residuales del enunciado. Ninguna clave de respuesta, acción externa o token futuro interviene en la predicción.

## Protocolo común

- Se excluyeron los paneles anteriores de evaluación y las coincidencias ya identificadas en el protocolo de tráfico. Se conservó la misma lista inicial de 32 preguntas de ajuste, se ampliaron los grupos por prefijos anidados y se apartaron 128 enunciados nuevos. La deduplicación por plantilla normalizada no garantiza novedad semántica. El panel final anterior sigue reservado.
- El archivo bruto de cinco respuestas completas por pregunta habría excedido el espacio disponible. Se regeneró también el control de 32 preguntas con una respuesta por pregunta, lotes de 64 y hasta 224 tokens. Se conservan los últimos 128 estados disponibles en BF16, incluyendo el cierre si lo hubo. Se descartan posiciones de relleno al puntuar. Esta selección da más peso a zonas finales de respuestas cortas. Los valores absolutos no son directamente comparables con history01.
- En la primera captura se detectó una colisión de nombres temporales. Se reinició en una carpeta nueva. Como comprobación, al comparar las primeras 32 preguntas con el archivo antiguo de lotes de 20, 15 reprodujeron los mismos tokens hasta el corte. En ellas el máximo error relativo de Frobenius de los estados fue 0,0043. Los cuatro tamaños usan la misma captura nueva, sin mezclar versiones.
- Cada estado contiene 17.408 coordenadas, con 1.536 de entrada a capa 26, 1.536 de salida y 14.336 entradas KV. La media y la escala se fijan con las primeras 32 preguntas de entrenamiento. Se recorta a ±10 desviaciones. Se usa una GRU de 192 unidades y una ventana de ocho estados. El predictor ve el historial una sola vez. No se corrige durante los 64 pasos siguientes.
- Cada tamaño usa ciclos de permutaciones de preguntas y un punto inicial aleatorio con espacio para 64 pasos cuando existen. Las respuestas cortas se enmascaran. Dos semillas, 103 y 211, y pesos finales. Se mantiene la misma cantidad de actualizaciones y ejemplos vistos. Más preguntas implican menos repeticiones por pregunta. El experimento mide el valor de aumentar la diversidad a presupuesto fijo.
- Prueba sobre cuatro posiciones de cada tramo, índices 7, 23, 39 y 55, contando desde cero. Se promedian los errores dentro de cada pregunta, luego entre preguntas y semillas. Los intervalos descriptivos del 95 % remuestrean 10.000 veces preguntas completas emparejadas. No recogen toda la variabilidad entre ajustes ni corrigen comparaciones múltiples. El indicador central de escala es el error cuadrático normalizado del residual de salida a ocho pasos. Menor es mejor.

**Datos verificados.** Las 34 tandas ocuparon 9.714.791.746 bytes y tardaron 371 s en generarse y guardarse, sin contar la carga inicial. Se registraron 444.925 tokens en ajuste y 27.879 en prueba. De 2.176 respuestas, 470 llegaron a EOS y 1.706 alcanzaron el límite. La evaluación estudia predicción local de estados. No establece calidad de soluciones completas. Todas las respuestas de prueba tienen al menos 128 estados. Cada horizonte se midió en 512 ventanas de 128 preguntas distintas. Los 16 ajustes sumaron 102,3 s de bucle de entrenamiento, sin carga de archivos ni evaluación.

## 1. Escala con GRU de ocho estados

400 actualizaciones de 16 ventanas. Etapas de 100 actualizaciones con 1, 2, 4 y 8 pasos autónomos. AdamW y tasa 0,001, sin selección posterior. Cada pregunta aparece al menos tres veces. Se indican los errores de salida. La media global predice el cero normalizado de entrenamiento.

| Preguntas | Exposiciones por pregunta | 1 paso | 8 pasos | 32 pasos | 64 pasos |
|---|---:|---:|---:|---:|---:|
| 32 | 200 | 0,7761 | 0,9946 | 1,0922 | 1,2032 |
| 128 | 50 | 0,7651 | 0,9455 | 1,0329 | 1,1228 |
| 512 | 12 o 13 | 0,7653 | **0,9381** | 1,0189 | 1,1035 |
| 2.048 | 3 o 4 | 0,7663 | 0,9417 | 1,0248 | 1,1167 |
| Media global | — | 1,0184 | 0,9716 | 0,9792 | 1,0376 |

A ocho pasos, de 32 a 128 preguntas se reduce el error en 0,0491 [0,0394, 0,0588] y de 128 a 512 en 0,0074 [0,0019, 0,0129]. De 512 a 2.048 la reducción fue −0,0037 [−0,0078, 0,0002]. No se demuestra una ventaja de ampliar a 2.048 con 400 actualizaciones. La prueba deja abierta la posibilidad de que 2.048 se beneficie de más optimización. Cada tamaño corresponde a un único subconjunto anidado.

## 2. Cuánto ayuda entrenar a mayor horizonte

Ambas ramas parten de los mismos pesos de 2.048 por semilla. Se reinicia AdamW y se añaden 300 actualizaciones con idénticas ventanas iniciales. El control continúa a ocho pasos. La rama larga pasa 100 actualizaciones en cada horizonte de 16, 32 y 64. Procesa 4,67 veces más posiciones objetivo y tarda 18,5 s por semilla frente a 5,2 s. Se compara a igualdad de actualizaciones, sin igualar FLOP ni tiempo.

| Pasos | Media global | Control 8 | Rama larga | Correlación larga | Dispersión larga |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,0184 | 0,7402 | 0,7551 | 0,510 | 45,5 % |
| 2 | 0,9952 | 0,8075 | 0,8189 | 0,423 | 36,6 % |
| 4 | 0,9821 | 0,8742 | 0,8724 | 0,333 | 30,9 % |
| 8 | 0,9716 | 0,9260 | 0,9106 | 0,246 | 24,2 % |
| 16 | 0,9827 | 0,9807 | 0,9482 | 0,183 | 17,9 % |
| 32 | 0,9792 | 1,0190 | **0,9621** | 0,130 | 12,6 % |
| 64 | 1,0376 | 1,1122 | **1,0274** | 0,100 | 12,0 % |

A 32 pasos, medida principal del horizonte, la rama larga reduce el error frente al control en 0,0569 [0,0515, 0,0625]. Frente a la media reduce 0,0170 [0,0141, 0,0200]. A 64 pasos la reducción frente a la media es 0,0102 [0,0075, 0,0130], apenas un 0,98 %. El error KV a 64 pasos es 0,9608 frente a 1,3420 del control y 1,0115 de la media. En capa 26 es 1,0331 frente a 1,1271 y 1,0425.

**Comprobación de identidad de la trayectoria.** Se volvieron a generar las predicciones, se cotejaron los errores por pregunta y se centraron los vectores entre preguntas en cada punto de partida. La correlación es el coseno conjunto tras centrar y la dispersión es el cociente de normas centradas. A 64 pasos el control obtiene 0,042 y 24,7 %. La rama larga presenta mejor dirección media y menor dispersión. Intercambiar sus predicciones entre preguntas por rotación aumenta el error en 0,0261. Queda señal específica, pero se pierde gran parte de la variación real. No se ha validado una reproducción fiel de secuencias largas.

## 3. Variante probabilística

Desde el ajuste de 2.048 se entrenan otras dos ramas durante 300 actualizaciones a ocho pasos con los mismos prefijos. Una minimiza una distancia determinista y la otra añade perturbaciones gaussianas independientes de rango 32 en la salida de cada paso, con una proyección aprendida común. La predicción perturbada vuelve a entrar en la GRU. Se usan dos muestras por ventana durante el ajuste aleatorio y ocho al evaluar, sin escoger la mejor.

La puntuación de energía estima la distancia media al objetivo menos la mitad de la distancia media entre muestras distintas. La distancia suma normas euclídeas de residuales y KV divididas por la raíz de la dimensión de cada grupo. Para una predicción determinista el segundo término es cero. Se evalúan distribuciones marginales por paso, sin verificar la distribución conjunta de trayectorias. Solo se dispone de una continuación greedy por prefijo y no se puede certificar calibración condicional.

| Rama a 8 pasos | Energía ↓ | MSE de salida de la predicción media ↓ | MSE de salida por muestra ↓ |
|---|---:|---:|---:|
| Determinista, ajuste MSE | 1,8800 | 0,9260 | 0,9260 |
| Determinista, ajuste por distancia | 1,8838 | 0,9309 | 0,9309 |
| Probabilística | **1,3607** | 1,0213 | 1,6483 |

La mejora en energía frente al control por distancia es 0,5231 [0,5143, 0,5316]. Hay más diversidad y empeora el error puntual incluso promediando ocho muestras. La puntuación de energía por sí sola no acredita que una secuencia individual siga la dinámica del huésped. Esta prueba solo evalúa una parametrización de ruido aditivo.

## Decisión

Mantener el predictor aislado. Usar la rama larga determinista como referencia para el siguiente ensayo. Comparar 512 y 2.048 con el mismo currículo largo, incluir un control de igual tiempo de GPU y medir también la variación entre preguntas. Antes de concluir que el modelo probabilístico aprende bifurcaciones reales, contrastar varias continuaciones muestreadas del huésped desde el mismo estado.

## Reproducción

Los comandos parten de la raíz, en el entorno WSL de PyTorch con CUDA para la captura, ajuste y evaluación. El resumen solo necesita CPU y NumPy. Para recalcular el resumen de esta ejecución sustituir scale03 por scale02 y usar solo el último comando.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -B lib/python/tests/test_vector_scale.py
python -B -m colony_world.tools.vector_scale_capture --name scale03
python -B -m colony_world.tools.vector_scale_fit --name scale03
python -B -m colony_world.tools.vector_scale_eval --name scale03
python -B -m colony_world.tools.vector_scale_audit --name scale03
python -B -m colony_world.tools.vector_scale_summary --name scale03
```

[Captura](lib/python/colony_world/tools/vector_scale_capture.py) · [Ajuste y pérdida](lib/python/colony_world/tools/vector_scale_fit.py) · [Evaluación](lib/python/colony_world/tools/vector_scale_eval.py) · [Intervalos](lib/python/colony_world/tools/vector_scale_summary.py) · [Pruebas](lib/python/tests/test_vector_scale.py) · [Manifiesto local](runs/spiral-graph/state_traffic_01/predictor/scale02/training.json) · [Errores por pregunta](runs/spiral-graph/state_traffic_01/predictor/scale02/test.json) · [Auditoría](runs/spiral-graph/state_traffic_01/predictor/scale02/audit.json) · [Resumen](runs/spiral-graph/state_traffic_01/predictor/scale02/summary.json)
