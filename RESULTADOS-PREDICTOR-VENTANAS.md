# Predictor independiente · Ventanas y arquitectura

**Conclusión.** Ocho estados de historial mejoran la predicción a ocho pasos frente a uno en el análisis ampliado. Pasar a 32 o 128 no aporta una ventaja consistente en ese horizonte. La GRU con ocho estados es una referencia razonable para el siguiente experimento. La evidencia sigue siendo insuficiente para elegir una arquitectura definitiva o validar trayectorias largas.

## Diseño

Ejecución local [history01](runs/spiral-graph/state_traffic_01/predictor/history01/grid.json), solo tensores de tráfico simulado archivado. No se cargan pesos del huésped ni se usan respuestas, veredictos o colonias. Cada vector tiene 17.408 coordenadas con dos residuales y nuevas entradas KV. Las cuatro ventanas terminan en la misma posición y contienen estados consecutivos de la respuesta. Todas las variantes tienen además los residuales del enunciado, temperatura y reloj. Tras el arranque solo se realimentan predicciones. La ventana indica cuántas observaciones reales recibe el modelo al inicio. La memoria propia sigue creciendo durante la previsión. No se evalúa generación desde el enunciado vacío de respuesta ni predicción de parada.

- 32 preguntas de ajuste, cinco solicitudes por pregunta. Se admitieron 157 de 160 trayectorias con al menos 136 posiciones. Se usaron prefijos comunes a todas las ventanas, normalización sobre entrenamiento y recorte a ±10. Se eligieron filas y posiciones aleatorias emparejadas por semilla. Cada modelo tuvo 400 actualizaciones con lotes de 16 y etapas de 100 actualizaciones con 1, 2, 4 y 8 pasos autónomos. Pérdida igual a la suma de MSE de residuales y KV. Los horizontes 16 y 32 extrapolan el ajuste.
- GRU de una capa de 192 unidades y Transformer causal de una capa, cuatro cabezas, dimensión 192 y capa interna 384. Comparten el diseño de entrada y salida, con 7.515.396 y 7.590.468 parámetros respectivamente. El Transformer usa posición escalar y máscara causal. Se recalcula su prefijo en cada paso. Este ensayo no compara velocidad de inferencia optimizada.
- Semillas 103 y 211, pesos finales. Misma cantidad de ejemplos y actualizaciones, con coste de cómputo variable. Los 16 entrenamientos sumaron 58,8 s en una RTX 4060 Laptop, excluyendo carga y evaluación. Cada semilla cambia inicialización y ventanas, compartidas entre variantes.
- Se registró como medida primaria el MSE normalizado del residual de salida a ocho pasos desde la posición 128, trayectoria greedy. Menor es mejor. Se incluyeron trayectorias con 32 posiciones posteriores disponibles para mantener el mismo grupo a todos los horizontes. Los paneles ya se habían usado en estudios previos. La reserva final permaneció intacta.

## Resultado primario y comprobación ampliada

Después de observar cambios de orden entre paneles se añadió una medición exploratoria cada cuatro posiciones desde 128 hasta 288, siempre con 32 posiciones futuras reales para evaluar. Hubo 307 ventanas de 11 preguntas de desarrollo y 367 de 12 preguntas de diagnóstico. Se promediaron ventanas dentro de cada pregunta y luego preguntas con igual peso, promediando los errores de las dos semillas. No son 674 preguntas independientes.

| Modelo | Historial | Fijo desarrollo | Fijo diagnóstico | Ampliado desarrollo | Ampliado diagnóstico |
|---|---:|---:|---:|---:|---:|
| GRU | 1 | 0,9283 | 1,2508 | 1,0567 | 1,0387 |
| GRU | 8 | 0,9240 | 1,2360 | **1,0278** | **1,0141** |
| GRU | 32 | 0,9178 | 1,2632 | 1,0362 | 1,0152 |
| GRU | 128 | **0,9170** | 1,2659 | 1,0393 | 1,0178 |
| Transformer | 1 | 0,9354 | 1,2579 | 1,0502 | 1,0339 |
| Transformer | 8 | 0,9386 | **1,2158** | 1,0389 | 1,0221 |
| Transformer | 32 | 0,9241 | 1,2457 | 1,0450 | 1,0319 |
| Transformer | 128 | 0,9513 | 1,2349 | 1,0517 | 1,0340 |
| Media global de entrenamiento | — | 0,9500 | 1,2593 | 1,0664 | 1,0451 |
| Media de entrenamiento por posición | — | 0,9727 | 1,2804 | 1,1040 | 1,0882 |

En el arranque fijo, la ventaja del Transformer de 8 sobre GRU de 8 en diagnóstico fue 0,0203 con intervalo del 95 % [−0,0746, 0,1167]. El modelo elegido por desarrollo, GRU de 128, tampoco superó la media global en el diagnóstico fijo. En ese arranque intercambiar el historial anterior entre preguntas manteniendo el último vector aumentó el error de la GRU de 8 en 0,0671 [0,0387, 0,0977] al primer paso y 0,0171 [−0,0399, 0,0634] al octavo. Este control crea historiales artificiales y mide sensibilidad al contexto.

En el análisis ampliado de diagnóstico, con 10.000 remuestreos emparejados de preguntas completas, la reducción de error a ocho pasos fue la siguiente.

| Comparación | Reducción | Intervalo descriptivo del 95 % |
|---|---:|---:|
| GRU 8 frente a GRU 1 | 0,0246 | [0,0178, 0,0316] |
| Transformer 8 frente a Transformer 1 | 0,0118 | [0,0056, 0,0194] |
| GRU 8 frente a Transformer 8 | 0,0080 | [−0,0018, 0,0185] |
| GRU 8 frente a GRU 128 | 0,0037 | [−0,0010, 0,0100] |

Las dos semillas de GRU 8 obtuvieron 1,0135 y 1,0147, frente a 1,0404 y 1,0370 con un estado. Los intervalos describen variación por preguntas, sin corregir comparaciones múltiples ni estimar toda la incertidumbre de entrenamiento.

## Cuándo se pierde la ventaja

Diagnóstico ampliado, residual de salida. Las filas corresponden a objetivos diferentes según el horizonte. Para interpretar la deriva conviene comparar con la media en cada fila.

| Pasos | GRU 1 | GRU 8 | Transformer 8 | Media global |
|---:|---:|---:|---:|---:|
| 1 | 0,7562 | 0,7671 | 0,7592 | 1,0140 |
| 2 | 0,8987 | 0,9074 | 0,9107 | 1,0589 |
| 4 | 0,9615 | 0,9543 | 0,9651 | 1,0279 |
| 8 | 1,0387 | 1,0141 | 1,0221 | 1,0451 |
| 16 | 1,0790 | 1,0237 | 1,0225 | 1,0219 |
| 32 | 1,1917 | 1,1028 | 1,0821 | 1,0581 |

La GRU 8 reduce el error frente a la media global en 24,3 % al primer paso y 3,0 % al octavo. A 16 pasos la reducción es −0,0018 [−0,0126, 0,0101] en unidades de MSE. A 32 es −0,0447 [−0,0607, −0,0287]. Ninguna de las ocho configuraciones mejora la media global a 32 pasos en diagnóstico ampliado. A ocho pasos la GRU 8 también reduce el error de KV hasta 0,8920 frente a 0,9384 con un estado, y el de capa 26 hasta 1,0071 frente a 1,0318. En el arranque fijo conserva solo el 25,1 % de la dispersión de salida entre preguntas, con correlación centrada 0,168.

La siguiente comparación debería mantener la GRU 8 como referencia y variar por separado la duración del entrenamiento autónomo y la diversidad de enunciados. Validar en preguntas inéditas. Un historial más largo por sí solo no ha evitado la pérdida de diferencias entre preguntas.

## Reproducción

Desde la raíz en WSL con PyTorch y los tensores de state_traffic_01. Para repetir solo las mediciones usar history01 y omitir el ajuste. Los resúmenes necesitan NumPy.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -B lib/python/tests/test_vector_history.py
python -B -m colony_world.tools.vector_grid --name history02
python -B -m colony_world.tools.vector_grid_eval --name history02
python -B -m colony_world.tools.vector_grid_summary --name history02
python -B -m colony_world.tools.vector_grid_dense --name history02
python -B -m colony_world.tools.vector_dense_summary --name history02
```

[Implementación](lib/python/colony_world/v3/vector_history.py) · [Pruebas de causalidad](lib/python/tests/test_vector_history.py) · [Resultados fijos y secundarios](runs/spiral-graph/state_traffic_01/predictor/history01/diagnostic_summary.json) · [Resultados ampliados](runs/spiral-graph/state_traffic_01/predictor/history01/diagnostic_dense_summary.json) · [Desarrollo ampliado](runs/spiral-graph/state_traffic_01/predictor/history01/dev_dense_summary.json)
