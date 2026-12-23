# Predicción autónoma de estados internos · vector01

**Decisión.** Mantener el trabajo en el predictor aislado. Hay señal predictiva local y se pierde gran parte de la variación específica de cada pregunta al encadenar estados. Ninguna variante queda validada para secuencias largas.

## Qué se tomó de Coconut

[Hao y colaboradores, sección 3 y figura 2](https://arxiv.org/pdf/2412.06769#page=4) reutilizan el estado oculto final normalizado como entrada continua del mismo LLM. Aumentan gradualmente los pasos latentes, con gradiente a través de la cadena. Supervisan el texto restante y dejan libertad para que el modelo elija una representación útil. Sus resultados sobre razonamiento no demuestran que un predictor pequeño pueda reconstruir las activaciones de un huésped congelado.

Aquí se prueban la realimentación diferenciable y el aumento gradual de pasos autónomos. El objetivo sigue siendo reproducir los vectores observados. No se carga el huésped, se decodifican tokens ni se usan etiquetas de solución. Se comparan horizontes fijos y se deja fuera la predicción de parada.

## Diseño

- Mismos archivos de tráfico simulado de Qwen en GSM8K. 32 preguntas de ajuste, 12 de desarrollo y 12 de diagnóstico, con una trayectoria greedy y cuatro muestreadas por pregunta. El panel de diagnóstico ya se había observado en el piloto anterior. El panel final sigue intacto.
- Una posición contiene 17.408 coordenadas, con dos residuales y las entradas KV nuevas de las 28 capas. El archivo conserva la secuencia de entradas KV. Para arrancar solo se entrega una posición y los residuales del enunciado, con posición, edad y temperatura. La memoria propia se inicializa vacía. La información que falta del historial es una hipótesis a comprobar.
- Dos GRU idénticas de 384 unidades, misma semilla, mismas ventanas de ocho posiciones, 600 actualizaciones de 32 ventanas. Cuatro ventanas por lote arrancan al terminar el enunciado. La variante dirigida recibe el vector observado anterior en cada paso del ajuste. La progresiva lo recibe cada 1, 2, 4 y 8 pasos, 150 actualizaciones por etapa. Se conserva el optimizador. Se usan los pesos finales. La pérdida suma MSE de residuales y KV normalizados, con máscara de fin y recorte de objetivos a ±10. Se mantiene la memoria recurrente dentro de la ventana.
- En evaluación ambas realimentan sus propias predicciones desde el inicio. El predictor anterior produce segmentos de 15 estados y realimenta el último entre segmentos. Su ajuste anterior incluía pérdida de parada y excluía el arranque desde el enunciado. Es un control histórico. Solo la pareja de GRU nuevas aísla el currículo.
- El control por posición usa la media de entrenamiento de la misma posición y régimen. El control de reinicio permite observar el estado real justo antes de cada objetivo y reinicia la memoria. Se calcula por separado. Los resultados principales son greedy para eliminar el azar de muestreo. Las demás trayectorias se informan aparte en los JSON. Solo entran ventanas que alcanzan 32 pasos.

## Diagnóstico sin ayuda del huésped

Error cuadrático normalizado del residual de salida, menor es mejor. Cada pregunta pesa igual. Se promedian arranques desde 32, 64 y 96 posiciones de la respuesta observada. Las últimas columnas son del progresivo. Se centra cada conjunto de vectores entre preguntas y se calcula su coseno conjunto y el cociente de normas predicha y real.

| Pasos | Anterior | Dirigida | Progresiva | Media por posición | Correlación | Dispersión |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,714 | 0,583 | 0,647 | 1,001 | 0,579 | 55 % |
| 2 | 0,899 | 0,823 | 0,842 | 1,094 | 0,471 | 40 % |
| 4 | 1,011 | 1,091 | 1,017 | 1,152 | 0,304 | 32 % |
| 8 | 0,937 | 1,028 | 0,973 | 1,013 | 0,141 | 21 % |
| 16 | 1,061 | 1,274 | 1,103 | 1,110 | 0,092 | 16 % |
| 32 | 1,044 | 1,279 | 1,053 | 1,057 | 0,080 | 15 % |

A ocho pasos la variante dirigida obtiene 0,570 con reinicio y 1,028 en autonomía. La progresiva reduce la deriva respecto a la dirigida, especialmente en KV (0,923 frente a 1,310). En ese horizonte el anterior aún da menos error en KV (0,887) y en salida. La media global de salida obtiene 0,992. A 32 pasos obtiene 1,023 y supera las tres variantes.

**Desde el enunciado**, a 1, 8 y 32 pasos, la progresiva obtiene 0,282 / 0,747 / 0,755 frente a 0,228 / 0,711 / 0,725 para la media por posición. En desarrollo a un paso sí mejora la media (0,379 frente a 0,441). El arranque depende del panel. Es prematuro darlo por resuelto.

Intervalos descriptivos del 95 % con 10.000 remuestreos emparejados de preguntas completas, agrupando los tres arranques. A ocho pasos interiores la reducción de error del progresivo frente a la media por posición es 0,040 [0,027, 0,054]. Frente al anterior es −0,036 [−0,074, −0,006]. A 32 pasos frente a la media por posición es 0,004 [−0,012, 0,018]. Solo se midió una semilla de entrenamiento. Estos intervalos no capturan variación entre ajustes.

## Siguiente prueba aislada

Comparar arranque con un único estado y con 8 o 32 estados previos reales de un mismo prefijo. Congelar el acceso a observaciones al iniciar la previsión. Para medir contexto desde el enunciado hará falta capturar también su secuencia interna completa. Separar esa prueba de aumentar las preguntas de entrenamiento. Medir autonomía, dispersión, error frente a media por posición y comparación con el anterior. El error pequeño al reiniciar cada paso no demuestra estabilidad autónoma.

## Reproducción

Desde la raíz con el entorno WSL de PyTorch y los archivos de tráfico anteriores. El ajuste requiere un nombre nuevo. Para repetir solo la evaluación de los pesos guardados, usar vector01 y omitir el ajuste.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3
python -B lib/python/tests/test_vector_sequence.py
python -B -m colony_world.tools.vector_fit --name vector02
python -B -m colony_world.tools.vector_eval --name vector02
python -B -m colony_world.tools.vector_summary --name vector02
```

[Modelo](lib/python/colony_world/v3/vector_sequence.py) · [Ajuste](lib/python/colony_world/tools/vector_fit.py) · [Evaluación](lib/python/colony_world/tools/vector_eval.py) · [Intervalos](lib/python/colony_world/tools/vector_summary.py) · [Diagnóstico](runs/spiral-graph/state_traffic_01/predictor/vector01/diagnostic_summary.json) · [Desarrollo](runs/spiral-graph/state_traffic_01/predictor/vector01/dev_summary.json)
