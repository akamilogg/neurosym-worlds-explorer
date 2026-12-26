# ConceptLM · Más datos, herencia, copia por contenido y calculadora: ¿resuelve problemas?

## Conclusión

**No.** Con 11 veces más datos, el predictor anticipa mucho mejor las trazas de Qwen (GSM8K: de 2,46 a 1,54 bits por token), pero en generación libre resuelve los mismos problemas que antes: alrededor del 2 %. Es el nivel de copiar una cifra del enunciado (en 18 de 384 preguntas la respuesta aparece en él). Qwen resuelve el 86,5 %. Sin preentrenamiento, aprende el estilo de las trazas pero no a razonar.

## Qué se hizo

- **Medida de acierto** ([conceptlm_solve.py](lib/python/colony_world/tools/conceptlm_solve.py)): las 384 preguntas de prueba de GSM8K de general01. Generación libre desde el enunciado: una greedy y cuatro a T=0,85. La respuesta se lee del último `\boxed{}` (si no hay, el último número) y se compara con la solución de referencia. A Qwen se le aplica el mismo extractor sobre sus respuestas archivadas.
- **Techo:** Qwen paga 0,27 bits por token en las respuestas de prueba (0,11 en GSM8K). Son en su mayoría sus propias respuestas greedy.
- **Datos** ([conceptlm_big_traffic.py](lib/python/colony_world/tools/conceptlm_big_traffic.py), [conceptlm_big.py](lib/python/colony_world/tools/conceptlm_big.py)): 4.892 preguntas nuevas de GSM8K (todas las que no estaban en concept_lm_01), con 4 respuestas cada una, unos 39 min de vLLM. A eso se suman las 3 respuestas muestreadas ya existentes por pregunta de entrenamiento. En total, 8,03 M tokens de entrenamiento frente a 0,73 M. Mismo vocabulario V, misma validación y misma prueba.
- **Herencia de Qwen** ([conceptlm_inherit.py](lib/python/colony_world/tools/conceptlm_inherit.py)): 4.381 piezas empiezan desde la media del estado de Qwen al terminar la pieza.
- **Copia por contenido** ([conceptlm_copy2.py](lib/python/colony_world/tools/conceptlm_copy2.py)): pérdida marginal sobre las direcciones equivalentes (un 30 % de las copias tiene más de una), claves del enunciado con el estado contextual de Qwen y longitud condicionada a la dirección.
- **Calculadora:** al generar, si el texto termina en una operación seguida de «=», el resultado exacto se fuerza como siguientes piezas.

## Cifras

Bits por token en la prueba (832 respuestas). Una sola semilla; parada por validación.

| Modelo | Datos | Mejor época | Todo | GSM8K | ARC | CSQA | OpenBookQA |
|---|---:|---:|---:|---:|---:|---:|---:|
| V, fase 0 | 0,73 M | 12 | 3,997 | 2,455 | 6,454 | 7,341 | 7,047 |
| V | 8,03 M | 17 | 3,289 | 1,583 | 6,043 | 6,869 | 6,695 |
| V con herencia de Qwen | 8,03 M | 10 | 3,286 | 1,625 | 5,970 | 6,801 | 6,584 |
| Copia por contenido | 8,03 M | 14 | **3,243** | **1,538** | 5,975 | 6,870 | 6,634 |

- Los datos nuevos ahorran 0,71 bits en total y 0,92 en GSM8K. Por duplicación son unos 0,2 bits, menos que los 0,37 de la fase 0; los datos nuevos son solo de GSM8K.
- La herencia llega al mismo nivel en 10 épocas en vez de 17, pero el resultado final es igual. Acelera, no mejora.
- La copia por contenido ahorra 0,046 bits frente a V con los mismos datos.

Acierto en las 384 preguntas de GSM8K:

| Modelo | Greedy | Muestreo (1.536) | Alguna de 5 | Nombres ajenos por respuesta (greedy) |
|---|---:|---:|---:|---:|
| Qwen (huésped) | 86,5 % | 83,9 % | 95,1 % (de 4) | |
| V, fase 0 | 2,3 % | 2,2 % | 8,6 % | 1,9 |
| V, 8 M | 1,6 % | 1,7 % | 7,6 % | 2,6 |
| Copia por contenido | 2,1 % | 2,1 % | 9,4 % | 2,5 |
| Copia por contenido + calculadora | 1,6 % | 2,5 % | 9,4 % | 2,7 |

La calculadora se activó 1.574 veces, en 776 de 1.920 generaciones, y no cambia el resultado. Los textos tienen forma de solución (listas, «Total cost», `\boxed{}` en el 85 % de las muestras), pero las operaciones usan cantidades sin relación con el problema.

## Decisión

Los bits y el acierto se han separado: mejorar la predicción de trazas no produce razonamiento en un modelo de 2,6 M entrenado desde cero. Falta la fase de preentrenamiento. La vía propuesta es heredar uno: Qwen2.5-0.5B (local, mismo tokenizador) con embeddings de piezas construidos desde los de sus tokens, alineado después con estas trazas, y comparado con el mismo modelo usando tokens.
