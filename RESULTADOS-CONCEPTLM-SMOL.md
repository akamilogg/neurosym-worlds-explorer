# ConceptLM sobre SmolLM2-135M-Instruct: imitar cadenas y estados de Qwen

Código: `lib/python/colony_world/tools/conceptlm_smol.py` (vocabulario: `conceptlm_q05_vocab.py`).
Datos: `runs/spiral-graph/state_traffic_01/predictor/smol/` y `.../q05/`.

## Qué se hizo
- **Vocabulario de piezas:** BPE sobre los ids de Qwen de las 28.400 respuestas de entrenamiento de big01 (8,03 M tokens). Los dígitos no se fusionan. En las respuestas no vistas, el tamaño se eligió por compresión:

| Fusiones | Tokens por posición (no vistas) | Piezas usadas ≥50 veces |
|---:|---:|---:|
| 1.000 | 1,42 | 984 |
| 4.000 (elegido) | 1,56 | 3.875 |
| 16.000 | 1,70 | 6.001 de 16.000 |

- **SmolLM2-135M-Instruct** (descargado, 269 MB). Lee el enunciado como texto con su propia plantilla de chat.
  - Brazo **pc:** 4.000 piezas añadidas a su vocabulario, con la fila inicial igual a la media de los embeddings de SmolLM para su texto.
  - Brazo **tok:** solo sus tokens.
- **Estados de Qwen 1.5B:** bloques 13 y 26, capturados en 4,33 M puntos donde coinciden las fronteras de los dos brazos. Se normalizaron y se proyectaron a 128 dimensiones. La captura tardó 19 min.
- **Entrenamiento:** ajuste completo, una pasada. La pérdida es la siguiente unidad + (1 − cos) entre un mapa lineal de las capas 14 y 28 de SmolLM y los estados 13 y 26 de Qwen.
- **Coste:** pc 13,3 min, tok 20,8 min. Se usó recálculo de activaciones; sin él, la GPU se llenaba y bajaba a ~200 tokens/s.

## Resultados (test general01, 832 respuestas; GSM8K oficial, 1.319)

| | Bits por token de Qwen (test) | cos bloque 13 | cos bloque 26 | GSM8K 1.319 | GSM8K general01 (384) | Posiciones generadas |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM sin entrenar | — | — | — | 13 (1,0 %) | 5 (1,3 %) | 417 |
| **pc** (piezas) | 1,176 | 0,864 | 0,905 | 44 (3,3 %) | 10 (2,6 %) | 336 |
| **tok** (tokens) | **0,857** | **0,882** | **0,911** | **110 (8,3 %)** | **24 (6,3 %)** | 306 |
| Referencia: estado medio de Qwen | — | 0,647 | 0,815 | — | — | — |
| ConceptLM C2_big anterior (2,6 M) | 3,243 | — | — | — | 8 (2,1 %) | — |
| Qwen 1.5B (huésped) | 0,27 | 1 | 1 | — | 86,5 % | — |

Notas:
- La referencia es predecir siempre el estado medio de Qwen. El coseno de SmolLM la supera mucho en el bloque 13 (+0,22 a +0,24) y menos en el 26 (+0,09).
- Generación: greedy, 512 tokens de Qwen como máximo.

## Conclusiones
1. **El cuerpo preentrenado es el gran salto.** Bits por token: 3,24 → 0,86. Acierto: ~2 % → 8,3 %. El mismo corpus, en una pasada de 21 minutos.
2. **Con los mismos datos y una sola pasada, las piezas pierden frente a los tokens** (1,18 vs 0,86 bits; 3,3 % vs 8,3 %). En entrenamiento usan un 46 % menos de posiciones, pero al generar entran en bucles de repetición y acaban usando más posiciones (336 vs 306). Las 4.000 filas nuevas parten de una media y una pasada no basta para que aprendan.
3. **SmolLM puede representar internamente los estados de Qwen en buena parte**, sobre todo en el bloque 13 (el de la acción del sueño). Ese parecido es lo que necesita la fase 1 del sueño (ver la aclaración de abajo).
4. El razonamiento sigue lejos del huésped (8 % vs 86 %). Las cadenas tienen la forma de Qwen, pero las cuentas fallan.

## Aclaración del usuario (25/12)
La condición "SmolLM debe reaccionar a las acciones como Qwen" era una conjetura y se descarta. Las colonias aprenden metaestrategias sobre un sustrato transformer cualquiera: moverse, leer, escribir y apagar capas. Se presume que se adaptan rápido a un modelo mayor de otra familia y que la calibración termina el ajuste sobre el huésped real.

La fase 1 del sueño necesita solo que SmolLM imite las trazas y tenga vectores parecidos a los de Qwen. La recompensa es maximizar ese parecido mediante la acción de la colonia **con el mayor número posible de capas apagadas**. Así la colonia aprende a concentrar sus escrituras en las capas ligadas a la tarea, y el LoRA posterior no toca las capas apagadas.

Las piezas son un experimento propio: ¿puede un modelo aprender a usar abstracciones añadidas? No son requisito de la espiral.

## Piezas con más pasadas (pc4: desde cero, 4 pasadas, 53,5 min)

| Pasada | Bits val | cos 13 / 26 (val) | GSM8K 1.319 | general01 (384) | Posiciones generadas | Parte que son piezas | Respuestas que terminan |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1,065 | 0,868 / 0,908 | 41 (3,1 %) | 14 | 367 | 27,0 % | 45 % |
| 2 | **1,011** | 0,872 / 0,909 | 89 (6,7 %) | 37 | 230 | 29,9 % | 81 % |
| 3 | 1,014 | 0,874 / 0,910 | **148 (11,2 %)** | 35 | 199 | 30,2 % | 89 % |
| 4 | 1,026 | 0,874 / 0,910 | 141 (10,7 %) | 36 | 204 | 30,8 % | 88 % |
| tok, 1 pasada (control incompleto) | 0,805 | 0,878 / 0,911 | 110 (8,3 %) | 24 | 306 | — | — |

En las respuestas de Qwen codificadas con piezas, el 26,4 % de las posiciones son piezas.

- **El modelo aprende a usar las piezas:** las genera en el 30 % de las posiciones (Qwen: 26 %). Los bucles casi desaparecen: el 89 % de las respuestas terminan, frente al 45 % tras la 1.ª pasada.
- **Con 3 pasadas resuelve el 11,2 %**, más que tokens con 1 pasada (8,3 %), y usa un 35 % menos de posiciones (199 vs 306).
- Los bits de validación tocan fondo en la 2.ª pasada y luego suben un poco (sobreajuste leve), pero el acierto sigue subiendo hasta la 3.ª.
- **Falta el control justo:** tokens con 3 pasadas. Sin él no se puede afirmar que las piezas superen a los tokens; solo que el modelo aprende a usarlas.

## Control justo: tokens con 3 pasadas (tok3, 62,6 min)

| Pasada | Bits val | cos 13 / 26 (val) | GSM8K 1.319 | general01 (384) | Posiciones | Terminan |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,808 | 0,884 / 0,914 | 120 (9,1 %) | 24 | 338 | 82 % |
| 2 | **0,790** | 0,890 / 0,917 | 187 (14,2 %) | **53** | 283 | 95 % |
| 3 | 0,804 | 0,891 / 0,918 | **203 (15,4 %)** | 49 | 303 | 93 % |

**Comparación a 3 pasadas:**

| | Piezas | Tokens |
|---|---:|---:|
| GSM8K | 148 (11,2 %) | **203 (15,4 %)** |
| Posiciones por respuesta | **199** | 303 |
| Segundos de generación por acierto | **0,28** | 0,31 |
| Minutos de entrenamiento | **40** | 63 |

- **Los tokens resuelven más.** La diferencia es de +55 problemas, con z ≈ 3,2 en una estimación no apareada (la evaluación no guardó el acierto por pregunta).
- Con el mismo tiempo de entrenamiento también ganan los tokens: 2 pasadas de tokens (42 min) dan 14,2 %, frente al 11,2 % de 3 pasadas de piezas (40 min).
- **Las piezas** necesitan un 34 % menos de posiciones y su coste por acierto en generación es parecido.
- **Conclusión del experimento de piezas:** un modelo preentrenado aprende a usar las abstracciones añadidas, en la misma proporción que en las trazas de Qwen, pero con estos datos pierde acierto. La explicación más probable, sin comprobar, es que las 4.000 filas nuevas no tienen el preentrenamiento del resto del vocabulario.
- **Para la fase 1 del sueño, el mejor sustrato hoy es tok3_e3** (o e2): imita mejor a Qwen y sus estados se parecen más a los de Qwen (0,891 / 0,918).
