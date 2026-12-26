# ConceptLM como sueño: ¿aprende una colonia una estrategia que mejore al huésped real?

## Conclusión

**No.** El ConceptLM entrenado (C2_big) no simula lo bastante bien cómo responde el huésped a una acción. No ordena las acciones como el huésped real: la correlación es negativa. La ES mejora la recompensa del sueño en las preguntas con las que aprende, pero no en las reservadas, y el vector que encuentra empeora a Qwen tanto como uno aleatorio.

## Diseño

[conceptlm_dream_es.py](lib/python/colony_world/tools/conceptlm_dream_es.py), panel con [conceptlm_dream_panel.py](lib/python/colony_world/tools/conceptlm_dream_panel.py). Datos en `runs/spiral-graph/state_traffic_01/predictor/dream01/`.

- **Acción:** un vector de escritura sumado a la salida del bloque 13 de Qwen en todas las posiciones, como la escritura de las colonias del Modo 1. Es ES sobre un único vector, no el motor de colonias móviles: es la prueba mínima de transferencia.
- **Sueño:** Qwen solo lee el enunciado con el vector puesto, sin generar. El ConceptLM recibe esos estados y puntúa las 4 respuestas archivadas del huésped. Recompensa: por pregunta con intentos correctos y erróneos, bits/token de los erróneos menos los de los correctos. Son 512 preguntas que el ConceptLM nunca vio en entrenamiento: 134 mixtas, 67 para la ES y 67 reservadas.
- **Real:** generación greedy de 512 tokens con el vector puesto, GSM8K test (nunca usado por el ConceptLM), comparado con la solución de referencia.
- El residual del bloque 13 mide ≈ 159 de media. El tamaño del vector se expresa como fracción de esa norma.

## Resultados

**Dosis** (400 preguntas de GSM8K test, dos vectores aleatorios por tamaño):

| Tamaño | Acierto real | Recompensa del sueño |
|---|---:|---:|
| 0 | 73,3 % | 0,131 |
| 0,05 | 69,5 / 68,8 % | 0,133 / 0,133 |
| 0,1 | 40,5 / 50,8 % | 0,134 / 0,137 |
| 0,2 | 1,0 / 3,8 % | 0,131 / 0,135 |
| 0,8 | 0 / 0 % | 0,151 / 0,128 |

El sueño no ve que la acción destruye al huésped.

**Correlación** (24 vectores aleatorios de tamaño 0,05, 400 preguntas): todos empeoran al huésped (de −3 a −33 aciertos). Spearman entre la recompensa del sueño y el cambio real: **−0,39 (p = 0,057)**. Con los bits del sueño: −0,23 (p = 0,27). La recompensa varía ±0,002 sobre 0,131.

**ES** (30 generaciones, 8 pares antitéticos, norma limitada a 0,05): la recompensa sube de 0,091 a 0,116 en las preguntas de la ES. En las reservadas oscila entre −0,0017 y +0,0027, del orden de la variación de un vector aleatorio.

**Validación** (GSM8K test completo, 1.319 preguntas):

| Acción | Correctas | Rescates | Pérdidas | Tokens medios |
|---|---:|---:|---:|---:|
| Huésped | 965 (73,2 %) | | | 301 |
| Vector de la ES | 904 | 89 | 150 | 279 |
| Aleatorio 201 | 882 | 90 | 173 | 300 |
| Aleatorio 202 | 925 | 92 | 132 | 258 |
| Aleatorio 203 | 910 | 94 | 149 | 281 |

El vector de la ES (−61) cae dentro del rango de los aleatorios (−40 a −83).

## Por qué falla

1. **El ConceptLM solo ve el enunciado.** Recibe los estados de Qwen al leer la pregunta. La acción actúa sobre todo mientras Qwen genera, y eso el sueño no lo ve. Con dosis destructivas, los estados del enunciado apenas cambian lo que el ConceptLM predice.
2. **Nunca vio al huésped bajo una acción.** Se entrenó con trazas del huésped intacto, así que no ha aprendido cómo cambian las trazas cuando se empuja al huésped. Puntúa trazas fijas, no las que el huésped empujado escribiría.

Para que la fase de sueño funcione con este tipo de modelo, el simulador tiene que aprender el efecto de las acciones: entrenarse con pares (acción, trazas del huésped con esa acción) y medirse por la correlación con el huésped real antes de hacer ES. Es la misma «señal» que se medía con el huésped aligerado (0,86–0,94); aquí es −0,39.
