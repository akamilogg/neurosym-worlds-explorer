# Qué pierde el predictor al generar sus propios estados

Solo predictor independiente. Referencia Qwen de 1,5B con vLLM determinista. [Medición anterior](RESULTADOS-PREDICTOR-VLLM-ESCALA.md) y [datos del diagnóstico](runs/spiral-graph/state_traffic_01/predictor/dynamics01/summary.json).

## Cuánto cuesta realimentar las predicciones

Congelé la GRU de 192 unidades y ventana de 8 entrenada con 2.048 preguntas GSM8K y 2.800 actualizaciones. Para cada inicio generé dos trayectorias con los mismos pesos. En la primera reintroduje cada predicción. En la segunda medí el error de cada predicción antes de sustituirla por el estado registrado de Qwen para el siguiente paso. Se conserva la memoria recurrente.

| Paso | Libre | Estado previo real | Diferencia |
|---:|---:|---:|---:|
| 1 | 0,6504 | 0,6504 | 0 |
| 2 | 0,7369 | 0,6378 | 0,0991 |
| 4 | 0,8273 | 0,6299 | 0,1974 |
| 8 | 0,8679 | 0,6083 | 0,2596 |
| 16 | 0,9702 | 0,6601 | 0,3101 |
| 32 | 0,9909 | 0,6463 | 0,3446 |
| 64 | 1,0300 | 0,6571 | 0,3729 |
| Media de los 64 | 0,9454 | 0,6340 | 0,3115 |

MSE del residual de salida estandarizado y recortado, menor es mejor. Diferencias antes de redondear. La intervención reduce el error medio un 32,9 % y el del paso 64 un 36,2 %. IC descriptivo del 95 % para la diferencia media [0,2992, 0,3239] y en el paso 64 [0,3460, 0,4019]. El 0,6340 restante incluye limitaciones del predictor, del entrenamiento y de las observaciones disponibles. No permite estimar un límite irreducible.

Se reutilizaron 128 preguntas de diagnóstico, cuatro inicios por pregunta (7, 23, 39 y 55 dentro de los últimos 128 estados) y dos semillas (103, 211). Los intervalos usan 10.000 remuestreos pareados por pregunta tras promediar semillas e inicios, sin ajuste por comparaciones múltiples. Son continuaciones desde prefijos reales. Falta validar en preguntas nuevas y arrancando solo desde el enunciado.

## Dónde intervenir

Cada posición contiene 17.408 coordenadas. Dos residuales de 1.536 y 14.336 coordenadas de claves y valores de esa posición. El estado registrado omite la caché completa del prefijo. La GRU también recibe información del prompt y de posición.

| Parte real reinyectada en cada paso | MSE salida | MSE capa 26 | MSE KV |
|---|---:|---:|---:|
| Ninguna | 0,9454 | 0,9543 | 0,8848 |
| KV de las primeras cuatro capas | 0,9285 | 0,9364 | 0,8636 |
| Residual capa 26 | 0,7918 | 0,7343 | 0,8215 |
| Residual final | 0,7561 | 0,8194 | 0,7619 |
| KV de todas las capas | 0,7409 | 0,7286 | 0,5715 |
| Ambos residuales | 0,6717 | 0,6589 | 0,6802 |
| Todo | 0,6340 | 0,6158 | 0,5347 |

Los dos residuales recuperan el 87,9 % de la mejora de salida al sustituir todo. Para predecir KV importa más recuperar las KV. Estas intervenciones mezclan estados reales y sintéticos que pueden ser incompatibles. Sus efectos se solapan. El resultado orienta qué comprimir primero, pero eliminar las KV del modelo requiere un entrenamiento de control.

| Frecuencia de corrección | Un estado real | Reinicio con 8 reales |
|---|---:|---:|
| Cada paso | 0,6340 | 0,6351 |
| Cada 2 | 0,6950 | 0,6817 |
| Cada 4 | 0,7878 | 0,7487 |
| Cada 8 | 0,8636 | 0,8190 |
| Cada 16 | 0,9086 | 0,8751 |
| Cada 32 | 0,9328 | 0,9177 |

La memoria recurrente conserva parte de la deriva. Reiniciar cada ocho mejora 0,0446 frente a sustituir una posición cada ocho. Son controles con datos archivados. Obtener esos estados en vivo exigiría calcular el prefijo correspondiente.

## Qué información merece conservarse

En generación greedy el estado final real permite calcular el token entrante con la normalización y el cabezal congelados de Qwen. Coincidieron 512 de 512 decisiones iniciales, incluso invirtiendo la normalización del estado recortado. Hacer explícita esa decisión facilita la tarea a un modelo pequeño aunque sea una función de lo que ya observa.

* [Medias por token](runs/spiral-graph/state_traffic_01/predictor/dynamics01/prototypes.json). La media global normalizada da 1,0112 a un paso. La media del token anterior da 1,2180 y la del token que entra da 0,7232. Se calcularon con entrenamiento y se usó cero para los tokens fuera de los 2.048 frecuentes. Este último control usa el ID archivado, comprobado contra el cabezal en los mismos inicios.
* Al aplicar el cabezal real a la salida de la GRU original tras 1, 2, 4 y 8 estados sintéticos, la coincidencia puntual con los tokens 2, 3, 5 y 9 cae a 41,4 %, 31,7 %, 17,8 % y 10,6 %. El MSE trata igual direcciones que afectan de forma muy distinta al ganador entre dos logits.
* Una vez elegido el token, Qwen consulta claves y valores de posiciones anteriores. Dos prefijos con historias locales parecidas pueden necesitar operandos distintos. Aún falta aislar el valor de una memoria contextual con posición y orden.

## Cinco variantes entrenadas desde cero

Inspiradas en [EAGLE](https://arxiv.org/abs/2401.15077) y [EAGLE-3](https://arxiv.org/abs/2503.01840). Cada una usa GRU de 192, ocho observaciones, dos semillas y 1.024 actualizaciones con horizontes de 1, 2, 4 y 8. Todas predicen estados y tienen una pérdida auxiliar de clasificación. El primer token se lee del estado real y los siguientes se eligen con un cabezal reducido a 2.048 tokens (cobertura puntual del 92 al 95 %). El control continuo ignora las decisiones. La memoria consulta proyecciones de embeddings del prompt y prefijo visible al arrancar, sin orden explícito. El bucle repite tres veces el mismo bloque entrenable del predictor, inspirado en [Geiping et al.](https://arxiv.org/abs/2502.05171). Queda sin probar la reutilización de capas reales de Qwen.

| Variante | Paso 1 | Paso 8 | Media de 64 |
|---|---:|---:|---:|
| Continua | 0,7122 | 0,9352 | 1,0082 |
| Con token | 0,6828 | 0,9364 | 1,0091 |
| Token y bucle | 0,6895 | 0,9352 | 1,0060 |
| Token y memoria | 0,6793 | 0,9231 | 0,9929 |
| Token, memoria y bucle | 0,6822 | 0,9384 | 1,0157 |
| Control con token real en cada paso | 0,6828 | 0,8308 | 0,9019 |
| Control completo con token real en cada paso | 0,6822 | 0,8152 | 0,8863 |

La señal del token mejora 0,0294 a un paso [0,0238, 0,0353]. A ocho se pierde la ventaja. En los 572 de 1.024 casos en que la variante con token falló la segunda decisión, corregirla redujo el error del segundo estado de 0,8922 a 0,8115. En los 452 aciertos ambas ejecuciones dieron 0,6774. La diferencia restante entre grupos puede reflejar dificultad distinta.

Intercambiar memorias entre preguntas empeoró el paso 8 en 0,0141 [0,0085, 0,0201]. Con memoria, el segundo token acertó el 44,5 % y el prefijo exacto medio duró 1,89 tokens contando el primero conocido. Ninguna variante autónoma superó a la GRU anterior. La comparación con la GRU larga mezcla arquitectura, presupuesto y horizonte. Los pasos posteriores a ocho son extrapolación en estas variantes.

## Acelerar directamente el huésped

Probé [especulación por n-gramas en vLLM](https://docs.vllm.ai/en/v0.14.1/features/spec_decode/) con coincidencias de 2 a 4 tokens y hasta cinco propuestas. Se buscan repeticiones locales. [REST](https://arxiv.org/abs/2311.08252) explora la alternativa de consultar un corpus externo.

| Lote | [Base](runs/spiral-graph/state_traffic_01/predictor/dynamics01/ngram0.json) tok/s | [N-gramas](runs/spiral-graph/state_traffic_01/predictor/dynamics01/ngram5.json) tok/s | Mejora | Secuencias idénticas al archivo |
|---|---:|---:|---:|---:|
| 1 | 45,13 | 56,49 | 25,2 % | 4/4 |
| 16 | 659,96 | 709,58 | 7,5 % | 64/64 |

RTX 4060 Laptop, BF16, vLLM 0.14.1, VLLM_BATCH_INVARIANT=1, FlashAttention eager, sin caché de prefijo. Cuatro llamadas por tamaño tras calentar, 128 tokens greedy por solicitud ignorando EOS. Rendimiento agregado con prefill, sin carga, detokenización ni captura interna. Las cuatro preguntas individuales también están en el lote grande. Es una medición corta en procesos separados. Falta comprobar igualdad de estados y velocidad con captura activa.

## Experimento que priorizaría

Separar la decisión de la evolución continua. Conservar congelados el cabezal y los embeddings. Predecir la desviación respecto al vector medio del token entrante. Dar acceso a una memoria ordenada de claves y valores comprimidos del prefijo. Entrenar con el mismo presupuesto de la GRU larga y aislar cada cambio. Medir tanto MSE como conservación del margen del token elegido frente a sus competidores.

Comparar después con un bloque pequeño recurrente que consulte esa memoria y proponga varias ramas cuando el margen sea pequeño. Verificar en paralelo con Qwen y comparar contra n-gramas solos. Contabilizar propuestas rechazadas, verificación, captura y memoria. Para decidir si sirve como predictor autónomo, evaluar aparte sin verificaciones intermedias desde el enunciado en preguntas nuevas. Una mejora de velocidad con verificación por sí sola no acredita fidelidad autónoma.

## Reproducción

Con el entorno CUDA del proyecto, PYTHONPATH=lib/python y el archivo deterministic_scale01 intacto, ejecutar python -B -m colony_world.tools.MODULO --name dynamics02 para cada módulo en este orden. Usar un nombre nuevo para preservar resultados.

1. [vector_feedback](lib/python/colony_world/tools/vector_feedback.py)
2. [vector_draft](lib/python/colony_world/tools/vector_draft.py)
3. [vector_draft_eval](lib/python/colony_world/tools/vector_draft_eval.py)
4. [vector_prototypes](lib/python/colony_world/tools/vector_prototypes.py)
5. [vector_dynamics_summary](lib/python/colony_world/tools/vector_dynamics_summary.py)
6. [vector_ngram](lib/python/colony_world/tools/vector_ngram.py) dos veces con --draft 0 y --draft 5 respectivamente.

[Pruebas directas con CUDA](lib/python/tests/test_vector_dynamics.py) para la causalidad, la equivalencia del recorrido libre, el índice de los tokens y el enmascaramiento del futuro.
