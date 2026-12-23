# GRU de 192 unidades sobre tráfico determinista de vLLM

**Resultado principal.** Regenerar el tráfico con vLLM permitió comprobar la reproducibilidad de la captura. No se detectó una mejora del predictor a 32 pasos sobre los mismos objetivos. A 64 pasos la nueva GRU tuvo un error ligeramente superior en ambos archivos. Se mantienen los dos juegos de pesos y sus normalizaciones separados.

## Comparación cruzada

MSE del residual de salida. Menor es mejor. Cada columna de evaluación usa la normalización de su archivo. Para comparar predictores se debe mantener fijo el archivo de evaluación.

| Tráfico de ajuste | Tráfico de evaluación | 1 paso | 8 pasos | 16 pasos | 32 pasos | 64 pasos |
|---|---|---:|---:|---:|---:|---:|
| PyTorch | PyTorch | 0,6591 | 0,8808 | 0,9308 | 0,9528 | 1,0218 |
| vLLM | PyTorch | 0,6589 | 0,8831 | 0,9325 | 0,9542 | 1,0245 |
| PyTorch | vLLM | 0,6508 | 0,8656 | 0,9687 | 0,9906 | 1,0281 |
| vLLM | vLLM | 0,6504 | 0,8679 | 0,9702 | 0,9909 | 1,0300 |

El evaluador reprodujo los resultados de capacity01 por pregunta y semilla dentro de la tolerancia numérica. A 32 pasos, sobre vLLM, el incremento de error de la nueva GRU fue 0,00021 [−0,00161, 0,00208]. Sobre PyTorch fue 0,00147 [−0,00038, 0,00337]. A 64 pasos los incrementos fueron 0,00193 [0,00032, 0,00352] y 0,00266 [0,00110, 0,00420] respectivamente. En el JSON se expresa la ganancia con el signo opuesto, anterior menos nueva.

El resultado a 32 pasos de cada GRU sobre su propio archivo pasó de 0,9528 a 0,9909. El aumento fue de 0,00242 [−0,00042, 0,00537] en las 65 preguntas con tokens idénticos y de 0,07491 [0,01598, 0,13751] en las 63 con secuencias diferentes. En cambio, al fijar los objetivos de vLLM, el cambio de predictor aumentó el MSE en 0,00029 y 0,00014 respectivamente. Esta separación es exploratoria. Los dos motores pueden generar continuaciones distintas y, en 18 preguntas de evaluación, la ventana almacenada comienza en distinta posición absoluta.

## Fidelidad sobre vLLM

| Pasos | MSE de la media | MSE de la nueva GRU | Correlación | Dispersión |
|---:|---:|---:|---:|---:|
| 1 | 1,0112 | 0,6504 | 0,597 | 56,9 % |
| 2 | 0,9972 | 0,7369 | 0,510 | 47,5 % |
| 4 | 1,0001 | 0,8273 | 0,415 | 38,2 % |
| 8 | 0,9576 | 0,8679 | 0,303 | 29,6 % |
| 16 | 1,0197 | 0,9702 | 0,216 | 21,1 % |
| 32 | 1,0156 | 0,9909 | 0,150 | 16,1 % |
| 64 | 1,0434 | 1,0300 | 0,114 | 14,2 % |

A 64 pasos la GRU mejora un 1,28 % frente a la media de entrenamiento. La dispersión previa sobre PyTorch era 14,6 %. El régimen determinista mantiene la pérdida de diferencias entre preguntas. A 32 pasos la diferencia de MSE en KV al cambiar de predictor sobre los mismos datos vLLM fue −0,00077 [−0,00257, 0,00108]. En la capa 26 fue −0,00005 [−0,00206, 0,00204].

## Tráfico

| Fuente | Tokens de ajuste | Tokens de evaluación | Cierres en total | Respuestas al límite |
|---|---:|---:|---:|---:|
| PyTorch anterior | 444.925 | 27.879 | 470 | 1.706 |
| vLLM determinista | 444.714 | 27.886 | 469 | 1.707 |

Coincidieron los tokens completos hasta el corte en 1.040 de 2.048 preguntas de ajuste y 65 de 128 de evaluación. Coincidieron los primeros 96 tokens en 1.363 y 85 respectivamente. Los 34 archivos de estados nuevos ocupan 9.714.791.746 bytes. La suma de captura y escritura fue 356,7 s, excluido el arranque. Los bucles de entrenamiento tardaron 114,6 y 117,8 s. Estas mediciones no estiman rendimiento de producción.

## Protocolo y controles

- Se reutilizaron los identificadores y tokens de entrada de scale02 en el mismo orden, con 2.048 enunciados de ajuste y 128 de evaluación de GSM8K. El panel de evaluación ya se había usado para diagnóstico en [capacity01](RESULTADOS-PREDICTOR-CAPACIDAD.md). No se empleó para entrenar ni para elegir pesos. El panel de reserva anterior se conservó.
- Qwen local, misma huella de pesos, vLLM 0.14.1 con invariancia de lotes, FlashAttention, BF16, modo eager, proceso único, temperatura cero, semilla 103 y caché de prefijos desactivada. El motor de captura se ejecutó en un proceso separado del entrenamiento para no trasladar a PyTorch las modificaciones de vLLM. La comparación cambia el motor completo. La contribución específica de la invariancia requeriría comparar dos ajustes sobre vLLM con esa opción activada y desactivada.
- Lotes de 64. Para medir el estado posterior al token 224, vLLM debe consumirlo y emitir un token adicional, que se descarta. Se ignora la parada durante la generación en lote y se corta cada fila en el primer EOS, incluido ese token, o en 224. Se guardan los últimos 128 estados disponibles, el residual del enunciado y los metadatos. Cada posición contiene los dos residuales y las entradas KV de 28 capas, en total 17.408 coordenadas. Se verificó el orden de entrada y decodificación de cada lote y la huella de cada archivo.
- Las primeras 16 preguntas del panel reprodujeron en un lote de 64 los 97 tokens y los 97 estados BF16 bit a bit de la [auditoría independiente en lote de 16](RESULTADOS-PREDICTOR-VLLM.md). Es una comprobación acotada de reproducibilidad del motor. El ajuste de la GRU no tiene una garantía de igualdad bit a bit entre ejecuciones.
- Se usó el mismo código de entrenamiento y las semillas 103 y 211, con inicialización desde cero. GRU de 192 unidades y una ventana de 8 estados, AdamW a 0,001, lotes de 16 y recorte de gradiente a 1. Siete etapas de 400 actualizaciones con horizontes 1, 2, 4, 8, 16, 32 y 64, reiniciando el optimizador tras 8. Son 2.800 actualizaciones y 44.800 ventanas por semilla. Cada pregunta aparece entre 20 y 24 veces. Se verificaron los recuentos contra los del experimento anterior. Se conserva la regla de muestreo de posiciones según la longitud de cada respuesta. Si las respuestas difieren, un mismo índice de ventana puede corresponder a distinto contenido o posición absoluta.
- Cada modelo normaliza sus entradas con las primeras 32 preguntas de su propio ajuste. Se utiliza el mismo recorte de objetivos a ±10 desviaciones. Al hacer la evaluación cruzada se transforma la salida ya generada a las unidades de la prueba, sin cambiar la realimentación. El contraste más directo es entre ambas GRU sobre un único archivo, pues la comparación de cada una en su propio motor cambia a la vez la distribución de objetivos y su escala.
- Se miden 64 pasos autónomos desde cuatro posiciones por pregunta (7, 23, 39 y 55, contando desde cero dentro del tramo). No se inyectan estados reales durante esos pasos. La medida primaria es el MSE normalizado del residual de salida a 32 pasos. Menor es mejor. Se promedian arranques y semillas antes de remuestrear las 128 preguntas completas en 10.000 réplicas emparejadas. Los intervalos del 95 % son descriptivos y no recogen toda la variabilidad entre ajustes. La correlación y la dispersión se calculan centrando entre preguntas. La dispersión es el cociente de normas predicha y real.

## Decisión

Mantener vLLM determinista como referencia para capturas reproducibles. Conservar el predictor anterior como control. La prueba ya permite investigar la deriva sin variar el lote ni la semilla del huésped. No demuestra que la ventana de ocho estados contenga todo el historial que necesita la atención. Una comprobación posterior útil sería medir en el mismo archivo el error al reintroducir periódicamente el estado real y el de la previsión totalmente autónoma.

## Reproducción

Desde la raíz, en WSL con el entorno local de vLLM 0.14.1 y los archivos previos scale02, capacity01 y determinism02. Se ejecuta cada módulo en un proceso separado. Para repetir todo usar un nombre nuevo. Para recalcular solo los intervalos usar deterministic_scale01 en el último comando.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -B lib/python/tests/test_vector_vllm.py
python -B -m colony_world.tools.vector_vllm_capture --name deterministic_scale02
python -B -m colony_world.tools.vector_vllm_train --name deterministic_scale02
python -B -m colony_world.tools.vector_vllm_eval --name deterministic_scale02
python -B -m colony_world.tools.vector_vllm_summary --name deterministic_scale02
```

[Captura](lib/python/colony_world/tools/vector_vllm_capture.py) · [Entrenamiento](lib/python/colony_world/tools/vector_vllm_train.py) · [Evaluación cruzada](lib/python/colony_world/tools/vector_vllm_eval.py) · [Comparador](lib/python/colony_world/tools/vector_vllm_summary.py) · [Pruebas](lib/python/tests/test_vector_vllm.py)

[Manifiesto local](runs/spiral-graph/state_traffic_01/predictor/deterministic_scale01/training.json) · [Resultados por pregunta](runs/spiral-graph/state_traffic_01/predictor/deterministic_scale01/test.json) · [Intervalos y resumen](runs/spiral-graph/state_traffic_01/predictor/deterministic_scale01/summary.json) · [Pesos 103](runs/spiral-graph/state_traffic_01/predictor/deterministic_scale01/h192_n2048_b4_103.pt) · [Pesos 211](runs/spiral-graph/state_traffic_01/predictor/deterministic_scale01/h192_n2048_b4_211.pt) · [Normalización](runs/spiral-graph/state_traffic_01/predictor/deterministic_scale01/stats.pt)
