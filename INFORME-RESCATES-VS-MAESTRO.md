# INFORME · ¿Un maestro mejor le da a la colonia una dirección mejor? Rescates propios frente a trazas de Qwen2.5-7B

**Fecha:** 12/12/2026 (pruebas del 11 y el 12/12; §6 y §7 añadidos después de la primera versión) · **Huésped:** `Qwen2.5-1.5B-Instruct` congelado · **Maestros:** `Qwen2.5-3B-Instruct` y
`Qwen2.5-7B-Instruct-AWQ` (4 bits) · `β = 0.04`, `stack_budget sqrt`, `stack_cap_max 3.0`.

Entorno: WSL Ubuntu, torch 2.9.1+cu128, transformers 4.57.6, vLLM 0.14.1, RTX 4060 Laptop 8 GB.

**Cómo se mide.** gsm8k test completo (1319 preguntas), prompt conciso, 192 tokens, greedy, media de 4 pasadas (vLLM en bf16 no es
reproducible bit a bit: ~5 % de veredictos cambian entre pasadas con y sin caché de prefijos). Las comparaciones son pareadas, con McNemar
exacto; una pregunta cuenta como acertada si lo está en ≥ 3 de las 4 pasadas. McNemar compara **esas colonias concretas**: no dice nada
de la varianza entre colonias entrenadas con otra semilla, que aquí es grande (§4). Datos por pregunta en `resultados/rescates-vs-maestro/`.
§6 y §7 tienen su propio protocolo, que se indica allí.

> **Actualización.** Este informe no incluía un control importante: el huésped **sin colonia** con «Show your calculations.» en el mismo prompt, que da
> 65.8 %, más que A100d a dosis 3 (§6). La lectura conjunta con los demás informes está en [HALLAZGOS-COLONIAS.md](HALLAZGOS-COLONIAS.md).

---

## 0. Resumen

1. **Con las pilas de 8 colonias como partida, ningún maestro sube gsm8k.** Tres continuaciones (3B hybrid, 7B hybrid, 7B project) acaban en
   50.2, 49.5 y 48.9 %, frente a 49.2 % de R8 (p ≥ 0.35).
2. **Colonia nueva, una noche, entrenada solo con rescates** (`--discovered-only`): con rescates propios del huésped llega a **50.2 y 43.1 %**
   (semillas 100 y 101); con trazas del 7B se queda en **36.3 y 37.8 %**. El huésped sin colonia da 35.9 %.
3. **Con los aciertos a la primera dentro** (comportamiento por defecto), propios y maestro empatan: 38.7/36.5 frente a 38.6/36.5 %. Esos
   aciertos eran el ~56 % de las trazas y tapaban la diferencia.
4. **La mejor de esas colonias iguala ella sola a la pila R13** (50.2 frente a 50.2 %, p = 0.91). La otra semilla no (43.1 %, p = 2·10⁻⁷).
5. **Cuando el vector aprendido sube el acierto, el huésped escribe más pasos**, y casi toda la ganancia neta está en las preguntas donde la
   respuesta se alarga (§5). Pero **alargar no basta**: un vector aleatorio que alarga lo mismo no mejora nada (§7).
6. **La ganancia depende del prompt** (§6). La colonia suma 14.3 puntos con el prompt conciso, 3.3 si solo se quita «Be concise» y nada claro
   con el estándar o con la pregunta sola. El techo del huésped, en torno al 74 %, no sube.
7. **La colonia escribe más flojo de lo que conviene** (§7). Su vector medio a **dosis 3** (el triple de fuerza), sin reentrenar, lleva el prompt
   conciso de 47.8 a **58.8 %** (semilla 100) y de 44.7 a **52.4 %** (101), con 97–99 tokens. El huésped da 37.5 % y un vector aleatorio de la
   misma fuerza, 37.5 %. **La colonia en vivo en vLLM**, donde está el router, lo confirma: **61.3 y 51.8 %**. A dosis 3 no se ve daño significativo en otras tareas; a dosis 6 sí.
8. **Corrección a la primera versión.** §4 compara las colonias a su fuerza original, y las del 7B escriben entre 2.3 y 4.7 veces más flojo. Una
   de ellas sí tenía una dirección útil: a dosis 12 llega al 48.3 %. Los rescates propios siguen ganando a igual fuerza y con cada
   colonia a su mejor dosis: las trazas del 7B dan una dirección **peor y más débil**, no una que no enseña nada.

## 1. El 7B como maestro

Mismas preguntas, mismos tokens de prompt, mismos parámetros:

| | gsm8k test (1319) | tokens | rebanadas de vida (2040) |
|---|---|---|---|
| 1.5B | 35.86 % | 50 | – |
| 3B | 51.27 % | 45 | 58.5 % |
| 7B AWQ | 63.46 % | 52 | 70.7 % (+463/−215, p = 8·10⁻²²) |

El 7B supera al 3B con las mismas restricciones (test: +324/−147, p = 2·10⁻¹⁶), así que hay margen que destilar. En `linear_cot` es peor
maestro que el 3B (18.0 frente a 86.4 %): con «Be concise» se salta el cálculo.

## 2. Continuar la pila R8 con cada maestro

Seis noches en 4 tareas desde R8 (`v2-joint-multidomain-6n-q15` + `v2-joint-resume-teacher3b-6n-q15`). En los tres runs se aceptaron 5 colonias.

| prefijo | 3B hybrid | 7B hybrid | 7B project + steps |
|---|---|---|---|
| R8 | 49.15 | 49.15 | 49.15 |
| R9 | 47.88 | 47.69 | 47.69 |
| R10 | 44.64 | 46.78 | 48.37 |
| R11 | 50.09 | 44.28 | 48.10 |
| R12 | 49.28 | 46.72 | 47.84 |
| **R13** | **50.21** | **49.47** | **48.86** |
| R8 → R13 | +105/−91, p = 0.35 | +117/−107, p = 0.55 | +62/−66, p = 0.79 |
| trazas de gsm8k que pone el maestro | 1.0 % | 2.1 % | 36.8 % |

- En los dos runs `hybrid` el maestro casi no entra: solo se usa si el muestreo propio (8 muestras, T = 0.6) no resuelve la pregunta.
- En `project` pone todos los rescates, y tampoco sube. El Judge final de las demás tareas se mantiene (linear_cot 94.7 %, zero-shot +0.4).
- Consolidate aceptó las 15 colonias por subidas en un holdout de 80 preguntas por tarea. En el test completo no se ven: **ese holdout no
  distingue mejoras de 1–3 puntos en gsm8k**. Tampoco el Judge de 150 (en §4 da 39.3 % a una colonia que saca 43.1 %).

Hubo además un run con trazas del 7B sin reescribir (`--teacher-mode raw`), parado tras el Day 1: solo pasaban el filtro 7 de gsm8k.

## 3. Por qué el maestro casi no entraba

**Alcanzabilidad** (`tools/teacher_reach.py`): trazas correctas en las preguntas que la pila R8 falla, con el filtro del Day (≤ 10 bifurcaciones,
peor margen ≥ −6). gsm8k, rebanada del Day 1:

| origen | trazas | tokens | pasan |
|---|---|---|---|
| muestras propias | 225 | 84 | 96 % |
| 7B sin reescribir | 75 | 57 | 24 % |
| 7B reescrito por el huésped, `concise` | 122 | 26 | 62 % |
| 7B reescrito por el huésped, `steps` | 205 | 60 | 39 % |

Se encontraron dos defectos, los dos ya resueltos:

- **Proyecciones sin cálculo.** Con la instrucción de siempre, el huésped copiaba la respuesta que veía en la solución de referencia: 101 de 156
  proyecciones eran solo «Answer: N». Con `--proj-prompt steps` son 13 de 155 (`tools/projection_inspect.py`).
- **Índice del maestro** en `sample_day_traces_adaptive` (desde `34843a0`, 9/12): las filas del maestro llevan el índice de la rebanada entera y se
  buscaban con el del bloque, así que **a partir del segundo bloque de 120 preguntas no casaba ninguna**. Afectó a todos los runs con maestro
  anteriores a `project`, incluido el que aportó R5–R8. En gsm8k casi no influye, porque esos runs solo gastaban un bloque; sí en
  commonsense_qa, openbookqa y linear_cot. Lo cubre `tests/test_day_adaptive.py`, que falla con el código antiguo.

## 4. A/B: una colonia nueva, sin pila, solo gsm8k, una noche

Mismas rebanadas y semillas. **A** = rescates propios. **B** = 7B en `project` + `steps`, filtro relajado solo para el maestro (≤ 15, ≥ −10) y sin
respuestas peladas. Se hizo dos veces: con todas las trazas y con `--discovered-only` (sin los aciertos a la primera).

| | semilla 100 | semilla 101 | media |
|---|---|---|---|
| huésped | 35.86 | 35.86 | 35.9 |
| A, todas las trazas (93 / 94) | 38.74 | 36.45 | 37.6 |
| B, todas las trazas (90 / 91) | 38.63 | 36.52 | 37.6 |
| **A, solo rescates (41 / 43)** | **50.19** | **43.12** | **46.7** |
| B, solo rescates (40 / 39) | 36.26 | 37.77 | 37.0 |

| comparación | semilla 100 | semilla 101 |
|---|---|---|
| todas: A → B | +86/−71, p = 0.26 | +66/−70, p = 0.80 |
| **solo rescates: A → B** | **+91/−265, p = 8·10⁻²¹** | **+77/−149, p = 2·10⁻⁶** |
| A: todas → solo rescates | +258/−98, p = 10⁻¹⁷ | +168/−80, p = 2·10⁻⁸ |
| B: todas → solo rescates | +53/−82, p = 0.016 | +63/−43, p = 0.064 |

- **Quitar los aciertos a la primera ayuda mucho con trazas propias** y nada claro con las del 7B (una semilla baja y la otra sube).
- **svamp** (no entrenado, Judge de 150): +18 preguntas en A solo rescates con la semilla 100 (p = 0.002) y **0 con la 101**. No es un efecto
  establecido. C, arc_easy y arc_challenge no se mueven en ningún brazo.
- **Son dos colonias por brazo.** Las dos de A superan a las dos de B, pero entre las dos A hay 7 puntos. El sentido de la diferencia se repite;
  su tamaño está mal medido.
- **Parte de la diferencia entre A y B es de fuerza**, no solo de dirección: los vectores de B son mucho más pequeños. §7 los compara a igual fuerza.

## 5. De dónde sale la ganancia: respuestas que desarrollan el cálculo

Cambios frente al huésped, separados por cuánto cambia la longitud de la respuesta a cada pregunta:

| | gsm8k | tokens | se alarga > 10 | ± 10 | se acorta > 10 |
|---|---|---|---|---|---|
| huésped | 35.9 | 50 | | | |
| R8 | 49.2 | 69 | 656: +208/−35 | 597: +48/−24 | 66: +5/−12 |
| R13 (3B hybrid) | 50.2 | 77 | 832: +250/−40 | 435: +31/−29 | 52: +2/−10 |
| A solo rescates, s100 | 50.2 | 75 | 780: +242/−42 | 470: +33/−32 | 69: +9/−9 |
| A solo rescates, s101 | 43.1 | 62 | 485: +133/−17 | 761: +44/−34 | 73: +5/−16 |
| B solo rescates, s100 | 36.3 | 50 | 81: +23/−1 | 1169: +15/−8 | 69: +6/−8 |
| B solo rescates, s101 | 37.8 | 53 | 142: +39/−8 | 1121: +24/−13 | 56: +5/−4 |

- Donde la respuesta no cambia de longitud, el saldo es pequeño o nulo. Donde se alarga, es muy positivo en todos los casos.
- En las 25 configuraciones del huésped (pilas y colonias), r(tokens, acierto) = **0.98**. Los prefijos de una misma pila no son
  independientes, así que vale como descripción, no como prueba. Entre modelos no se cumple: el 7B saca 63 % con 52 tokens. **Tampoco con
  vectores que no son de una colonia**: uno aleatorio alarga la respuesta sin subir el acierto (§7).
- El huésped ya falla con respuestas más cortas (46 tokens) que cuando acierta (57).
- Encaja con §6 y con INFORME-VECTOR-DIRECCION-COLONIAS §1: con el prompt estándar, que deja razonar, el huésped solo ya da 73.9 % y la pila de 12
  noches añade +0.8 (p = 0.45). La colonia recupera parte de lo que quita el prompt conciso.

**Lo que no explica por qué B no aprende a alargar.** La longitud de las trazas de entrenamiento no basta: repitiendo el Day con los mismos
argumentos (`tools/day_trace_lengths.py`), los rescates de A miden 62.5 y 60.1 tokens y los de B 53.7 y 59.2. En los dos brazos son más largos que la
respuesta greedy a esas mismas preguntas (35–45). Con la semilla 101 miden casi lo mismo y A sigue ganando por 5 puntos. Las trazas de B
están más lejos del huésped (332–339 bifurcaciones en Trace frente a 129–174 de A), pero no se ha probado que esa sea la causa.

**Diferencias entre A y B que este diseño no separa:** quién escribe la traza, el filtro más laxo de B, que en B un 26–43 % de las trazas son del 7B
sin reescribir, y que cada brazo rescata preguntas distintas.

## 6. ¿Depende la ganancia del prompt?

La pregunta era si la colonia solo deshace el «Be concise» o si lleva al huésped a su máximo con cualquier prompt. Test completo, colonia en vivo en
vLLM, 2 pasadas, hasta 768 tokens salvo en el conciso (192). `A100d` es el brazo A de solo rescates con semilla 100.

| prompt | huésped | A100d | dif. | tokens | p (pasada 1 / 2) |
|---|---|---|---|---|---|
| conciso (el del bucle) | 35.9 | 50.2 | **+14.3** | 50 → 75 | 6·10⁻²³ / 2·10⁻²⁴ |
| libre (el mismo sin «Be concise…») | 68.1 | 71.4 | **+3.3** | 227 → 234 | 0.003 / 0.001 |
| solo la pregunta | 72.5 | 72.1 | −0.3 | 293 → 294 | 0.49 / 1 |
| estándar de Qwen (`\boxed{}`) | 73.8 | 75.1 | +1.3 | 305 → 304 | 0.44 / 0.032 |

A101d con el prompt estándar: 74.1 % (p = 0.44 / 0.20).

- **No solo deshace «Be concise»:** al quitarlo quedan 3.3 puntos, con casi la misma longitud.
- **Sigue dependiendo del prompt, aunque menos:** la distancia entre el peor y el mejor prompt baja de 38 a 25 puntos.
- **No sube el techo:** con los prompts que dejan razonar no hay una mejora clara, y tampoco daño.

**Añadido: pedir el cálculo sin quitar «Be concise».** La [revisión externa](INFORME-AMPLIFICACION-VECTOR-2026-12-12.md) vio que basta anteponer «Show your
calculations.» al prompt conciso. Aquí, con las colonias en vivo, vLLM, 2 pasadas, hasta 512 tokens y el verificador del bucle:

| conciso + «Show your calculations.» | acierto | tokens | frente al huésped, p (pasada 1 / 2) |
|---|---|---|---|
| huésped | 65.8 | 103 | |
| A100d, dosis 1 | 69.4 | 119 | 0.002 / 7·10⁻⁴ |
| **A100d, dosis 2** | **71.4** | 136 | 10⁻⁵ / 3·10⁻⁶ |
| A100d, dosis 3 | 71.9 | 151 | 10⁻⁶ / 10⁻⁵ |
| A101d, dosis 1 | 67.8 | 122 | 0.08 / 0.07 |
| A101d, dosis 2 | 67.0 | 145 | 0.31 / 0.46 |
| A101d, dosis 3 | 65.3 | 174 | 1 / 0.44 |

- **La frase sola supera a la colonia sola**, también a dosis 3 (61.3 %, p ≤ 0.001), con los mismos tokens.
- **A100d suma sobre la frase, A101d no claramente.** Con un límite de 192 tokens esa ganancia desaparece (63.1 el huésped, 63.0 A100d a dosis 2).

Las respuestas se leen aquí con un lector corregido: la regla de respaldo del verificador del bucle (último número del texto) no reconoce un número que
cierra frase con punto («is $694.»). Cambia 1.1–1.3 puntos con la pregunta sola, 0.4–0.5 con el prompt libre y ≤ 0.15 con los demás. **El bucle no se
ha tocado**; los resultados de §1–§5 usan el verificador original.

## 7. Dosis: ¿cuánto da de sí la dirección aprendida?

Se sustituye la colonia por su **vector medio fijo** por capa (`stack_vector.calibrate_stack_vector`, con 64 preguntas de entrenamiento) y se multiplica
por una dosis: 0 es el huésped solo y 1 la fuerza con que escribe la colonia. El límite por capa de la colonia no se aplica, así que puede saturarse.
HF, greedy, 1 pasada, hasta 512 tokens en gsm8k. Control: una dirección aleatoria en las mismas neuronas con la misma norma por capa.

El barrido usa 400 preguntas **de entrenamiento** de gsm8k que ninguna de estas colonias vio (7040–7439). Al huésped le resultan más fáciles que el test
(45.8 % frente a 37.5 %). La dosis se eligió ahí y se confirmó en el test completo.

### Barrido (gsm8k conciso, A100d)

| dosis | escritura (% de \|h\|) | acierto | tokens | cálculos por respuesta | cálculos correctos | en bucle |
|---|---|---|---|---|---|---|
| −2 | −5.7 | 14.5 | 8 | 0.01 | – | 0 |
| −0.5 | −1.4 | 29.2 | 31 | 0.59 | 88 % | 0 |
| 0 (huésped) | 0 | 45.8 | 49 | 0.99 | 90 % | 0 |
| 0.5 | 1.4 | 54.8 | 62 | 1.23 | 89 % | 0 |
| 1 | 2.9 | 60.5 | 73 | 1.46 | 91 % | 0 |
| 2 | 5.7 | 68.0 | 86 | 1.63 | 93 % | 0 |
| **3** | **8.6** | **71.5** | 97 | 1.79 | 93 % | 0 |
| 4 | 11.5 | 70.8 | 107 | 1.98 | 96 % | 0 |
| 6 | 17.2 | 68.5 | 131 | 2.11 | 97 % | 4 |
| 8 | 23.0 | 57.0 | 156 | 2.44 | 88 % | 18 |
| 12 | 34.4 | 10.8 | 400 | 4.17 | 71 % | 273 |

- **El efecto es gradual y va en los dos sentidos.** En negativo el huésped deja de calcular y suelta un número; en positivo desarrolla los pasos.
- **Meseta entre 2 y 6** (3 → 6: +43/−55, p = 0.27); a partir de 8 se satura: repite el enunciado y entra en bucle.
- A101d tiene la misma curva: 53.8 % a dosis 1, 68.0 % a 3 y 57.8 % a 6.
- **El vector fijo se parece a la colonia en vivo:** 60.5 frente a 61.8 % en A100d (p = 0.44) y 53.8 frente a 50.8 % en A101d (p = 0.036, a favor del fijo).

La misma pregunta del test (60 chicas, el doble de chicos, 5 alumnos por profesor; respuesta: 36):

| | respuesta |
|---|---|
| huésped | There are 30 boys. 5 students per teacher, so 60 girls / 5 = 12 teachers. Answer: 12. |
| aleatorio, dosis 3 | Answer: 6 |
| A100d, dosis 1 | There are 60 girls, so there are 2 * 60 = 120 boys. Total students are 60 + 120 = 180. 5 students per teacher, so 180 / 5 = 36 teachers. Answer: 36. |
| A100d, dosis 3 | There are 60 girls, twice as many boys as girls, so 120 boys. 180 students total. 5 students per teacher, so 180/5 = 36 teachers. Answer: 36. |

### Confirmación en el test completo (1319)

| | acierto | tokens | cálculos correctos | frente al huésped |
|---|---|---|---|---|
| huésped | 37.5 | 50 | 85 % | |
| aleatorio, dosis 3 | 37.5 | 55 | 85 % | +125/−124, p = 1 |
| A100d, dosis 1 | 47.8 | 73 | 89 % | +235/−98, p = 4·10⁻¹⁴ |
| **A100d, dosis 3** | **58.8** | 99 | 93 % | +365/−83, p = 3·10⁻⁴³ |
| A101d, dosis 1 | 44.7 | 65 | 87 % | +167/−72, p = 7·10⁻¹⁰ |
| **A101d, dosis 3** | **52.4** | 97 | 91 % | +288/−91, p = 6·10⁻²⁵ |
| B101d, dosis 12 | 48.3 | 82 | 90 % | +266/−123, p = 3·10⁻¹³ |
| *prompt estándar:* huésped | 73.9 | 305 | 96 % | |
| *prompt estándar:* A100d, dosis 3 | 73.6 | 301 | 96 % | +91/−95, p = 0.83 |

- **De dosis 1 a 3:** +252/−107 en A100d (p = 10⁻¹⁴) y +214/−112 en A101d (p = 2·10⁻⁸). Con el límite de 192 tokens del bucle, la dosis 3 da 57.5 y 49.8 %.
- **La semilla sigue pesando:** a dosis 3, A100d queda 6.4 puntos por encima de A101d (p = 8·10⁻⁶).
- La distancia entre el prompt conciso y el estándar baja de 36 a 15 puntos, con un tercio de los tokens. El techo no se mueve.
- El huésped da aquí 37.5 % y en §1–§6 35.9 %. El motor es otro (HF frente a vLLM); no se ha comprobado que esa sea la causa. Solo se compara
  dentro de cada prueba.

### La colonia en vivo, en vLLM

El motor ya admitía la dosis por petición (`f_scale`, que el router puede fijar por colonia), y la aplica **después** del límite por capa, así que ese
límite no la recorta. Mismo test, prompt conciso, hasta 512 tokens, 1 pasada, desde los archivos versionados en `colonias/`:

| | dosis | acierto | tokens | |
|---|---|---|---|---|
| huésped | – | 36.2 | 51 | |
| A100d | 1 | 50.6 | 76 | |
| A100d | 2 | 56.4 | 93 | |
| **A100d** | **3** | **61.3** | 105 | 1 → 3: +239/−97, p = 6·10⁻¹⁵ |
| A100d | 4 | 62.4 | 122 | 3 → 4: +118/−104, p = 0.38 |
| A101d | 1 | 43.4 | 63 | |
| **A101d** | **3** | **51.8** | 93 | 1 → 3: +213/−103, p = 6·10⁻¹⁰ |
| B100d | 1 | 35.9 | 51 | |
| B100d | 12 | 34.7 | 51 | frente al huésped: +111/−131, p = 0.22 |
| B101d | 1 | 38.3 | 53 | |
| B101d | 12 | 46.9 | 80 | frente a A101d a dosis 3: −4.9 puntos, p = 0.002 |

- Las conclusiones del vector fijo se repiten con la colonia en vivo, también entre rescates propios y trazas del 7B.
- **Repetibilidad:** una medida anterior con los checkpoints originales dio 61.2 % (A100d) y 52.9 % (A101d) a dosis 3. vLLM en bf16 no repite los textos
  exactos: entre pasadas cambia hasta un 6 % de los veredictos, sin diferencias significativas en el total.
- vLLM tarda ~1 min por medida con el prompt conciso; HF, unos 6.

### Dirección, longitud y fuerza

- **Alargar no basta.** En el barrido, el vector aleatorio a dosis 6 da respuestas de 71 tokens y 46.5 %; A100d a dosis 1, 73 tokens y 60.5 %
  (+85/−29, p = 10⁻⁷). Es un solo vector aleatorio.
- **No hay una dirección única.** Lo que A100d y A101d escriben en el residual es casi perpendicular (coseno medio por capa 0.01; sumando las
  capas, 0.04) y las dos mejoran. Son vectores de otras neuronas, así que no se descarta que converjan en capas posteriores.
- **El 7B, a igual fuerza.** La escritura media a dosis 1 es 2.9 y 3.3 % de \|h\| en A100d y A101d, y 0.7 y 1.2 % en B100d y B101d (barrido):

| fuerza parecida | rescates propios | trazas del 7B | |
|---|---|---|---|
| semilla 100, 8.6 % de \|h\| | 71.5 (dosis 3) | 40.2 (dosis 12) | +22/−147, p = 7·10⁻²⁴ |
| semilla 101, ~10 % de \|h\| | 68.0 (dosis 3) | 55.2 (dosis 8) | +40/−91, p = 10⁻⁵ |

  B100d no mejora a ninguna dosis y acaba empeorando (36.0 % a 16). B101d sí mejora: 57.5 % a dosis 12 en el barrido, 48.3 % en el test, por debajo de
  A101d (p = 0.007) y A100d a dosis 3.

### Otras tareas (A100d; 400 preguntas, 300 en svamp)

Las de svamp, openbookqa y arc_challenge son del **test**; las de commonsense_qa, de **validación**, y las de gsm8k, de entrenamiento. La primera versión
decía que todas eran de entrenamiento (`vector_dose.py` solo distingue particiones en gsm8k). La dosis 3 se eligió con gsm8k, no con ellas.

| | huésped | dosis 1 | dosis 3 | dosis 6 | aleatorio, dosis 3 |
|---|---|---|---|---|---|
| svamp | 65.3 | 72.0 | **76.0** (p = 6·10⁻⁴) | 76.3 | 66.3 |
| gsm8k, prompt estándar | 86.2 | 86.0 | 86.8 | **76.0** (p = 3·10⁻⁷) | 82.5 |
| commonsense_qa | 69.5 | 70.8 | 71.8 | 69.5 | 67.5 |
| openbookqa | 73.0 | 72.8 | 70.2 (p = 0.19) | **66.0** (p = 0.003) | 71.2 |
| arc_challenge | 75.5 | 74.0 | 73.2 (p = 0.31) | **68.5** (p = 0.005) | 72.5 |

La mejora se queda en la aritmética con respuesta breve. Con 400 preguntas no se puede descartar que la dosis 3 quite 2–3 puntos en opción múltiple.
Los datos de entrenamiento de gsm8k con el prompt estándar dan 86 % al huésped, 12 puntos más que el test: ahí no sirven como cifra absoluta.

## 8. Qué se puede concluir y qué falta

- **Se sostiene:** con este método, las trazas del 7B, tal como se han filtrado y reescrito aquí, no dan una dirección mejor que los rescates propios,
  tampoco a igual fuerza. Los rescates propios, sin aciertos a la primera, son la mejor señal encontrada.
- **No se sostiene** «un maestro más grande no sirve»: el 7B respondió con el prompt conciso, en ~52 tokens, y una de sus dos colonias sí aprendió algo
  útil. No se ha probado un maestro que desarrolle el cálculo.
- **La hipótesis de partida** (la colonia orienta lo que el huésped ya tiene latente) sale reforzada: la dirección aprendida hace que calcule paso a paso
  donde se lo saltaba, una aleatoria no, y el límite es lo que el huésped ya sabe hacer con un buen prompt.
- **Uso práctico:** si se puede tocar el prompt, pedir el cálculo da más que la colonia sola (65.8 % con 103 tokens). Las dos cosas juntas, 71.4 % con 136,
  frente a 73.8 % con 305 del prompt estándar. Como el efecto es propio de la tarea, encaja con un router que aplique la dosis solo donde toca; esa
  combinación no se ha medido.
- **Sesgo contra el 7B:** sus trazas se admiten con hasta 15 bifurcaciones y Sleep recibe como mucho 12 pasos. Las que pasan de 12 pueden contar como
  reparadas sin estarlo. Además, las 31 colonias se entrenaron con un fallo en `prefix_credit`, ya corregido (ver HALLAZGOS §5).

Pruebas siguientes, por orden:

1. **Dosis con el router:** fijar la dosis de cada colonia especializada y medir el conjunto en varias tareas. Con una sola colonia ya está medido (§7).
2. **Más semillas** de A y B solo rescates (≥ 5 por brazo) y varios vectores aleatorios, comparando siempre por curva de dosis.
3. **Maestro sin «Be concise»**, con trazas de longitud parecida a los rescates propios.
4. Run de 6 noches en 4 tareas desde cero con `--discovered-only`. En la pila original solo el 23 % de las trazas eran rescates (37 % en gsm8k).
   Hay que vigilar las tareas de opción múltiple: los aciertos a la primera estaban para no dañarlas.

## 9. Código y cómo repetirlo

**Para verificarlo en otro equipo**, paso a paso y con las cifras que deben salir: `resultados/rescates-vs-maestro/VERIFICAR.md`.

**Las colonias están en el repo**, porque el resultado depende de la semilla y volver a entrenar no garantiza obtener la misma. En
`resultados/rescates-vs-maestro/colonias/`:

| archivo | qué es |
|---|---|
| `A100d/`, `A101d/`, `B100d/`, `B101d/` `round1_champion.pt` | las cuatro colonias de §4 (solo rescates), §6 y §7 |
| `vector_<colonia>.pt` | su vector medio fijo, el que usa el barrido de §7 |
| `A100/`, `A101/`, `B100/`, `B101/` | las cuatro de §4 con todas las trazas |
| `pilas/v2-joint-multidomain-6n-q15/`, `pilas/v2-joint-resume-teacher3b-6n-q15/` | R1–R4 y R5–R8, la pila de partida de §2 |
| `pilas/v2-joint-resume-vllm-6n-q15/`, `…-night6/` | R9–R12 y R13 de la columna «3B hybrid» |
| `pilas/v2-joint-resume-teacher7b-6n-q15/`, `pilas/v2-joint-resume-teacher7b-proj-6n-q15/` | R9–R13 de las columnas «7B hybrid» y «7B project» |

Son 31 colonias: el checkpoint original reducido a su mundo campeón (de 37 a 2.5 MB) con `tools/slim_champion.py`, que comprueba que los tensores que carga vLLM son
idénticos bit a bit. Los leen igual el bucle, los evaluadores y el exportador `.colony`. Lo que no se puede es continuar la evolución de la noche: faltan
los otros 11 mundos. Para repetir la tabla de vLLM de §7 (~15 min en una RTX 4060), desde la raíz del repo, con Qwen2.5-1.5B-Instruct en `runs/.models/qwen15`:

```bash
PY=python bash lib/python/colony_world/tools/prompt_dose_tests.sh vllm
```

La fase `calc` mide la tabla añadida en §6 (~25 min). Las fases `prompts`, `sweep` y `confirm` del mismo script repiten el resto de §6 y §7, y `stacks` mide una pasada de R8, los tres R13 de §2 y las
colonias de §4 con todas las trazas.
Medidas así desde el repo, las pilas dan 48.8 (R8), 49.7, 49.3 y 49.1 % (los R13), a menos de 0.6 puntos de §2.

Opciones nuevas de `tools/benchmark_loop.py`; sin ellas el bucle se comporta como antes, salvo la corrección del índice:

| opción | efecto |
|---|---|
| `--proj-prompt {concise,steps}` | instrucción con la que el huésped reescribe la solución del maestro |
| `--teacher-max-bifs`, `--teacher-min-margin` | filtro de alcanzabilidad solo para trazas del maestro |
| `--drop-bare-teacher` | descarta trazas del maestro sin texto antes de «Answer:» (tareas numéricas) |
| `--discovered-only` | Sleep solo ve rescates |

| script (`lib/python/colony_world/tools/`) | para qué |
|---|---|
| `ab_gsm8k.sh` | el A/B entero: 2 brazos × semillas y evaluación. `DISC=1` para solo rescates |
| `gsm8k_prefix_eval.py` | test completo de gsm8k por prefijo de pila y por maestro (4 pasadas); `PROTOCOL` elige el prompt, `PASSES` las pasadas y `DOSES` la dosis |
| `gsm8k_ab_report.py` | tablas de §2, §4 y §5: acierto, longitud, McNemar y reparto por cambio de longitud |
| `day_trace_lengths.py` | longitud de las trazas que entrenan cada brazo |
| `teacher_reach.py` | alcanzabilidad de trazas propias, del maestro y reescritas |
| `teacher_slices.py` | 7B frente a 3B en las rebanadas de vida |
| `projection_inspect.py` | cuántas proyecciones conservan el cálculo |
| `vector_dose.py` | barrido de dosis del vector medio de cada colonia, con control aleatorio (§7) |
| `prompt_dose_tests.sh` | §6 y §7 enteros: `vllm`, `calc`, `prompts`, `sweep` y `confirm`; `stacks` para §2 y §4 |
| `slim_champion.py` | reduce un checkpoint a su mundo campeón y comprueba que es la misma colonia |
| `prompt_dose_report.py` | tablas de §6 y §7 y cosenos entre vectores |

Las tablas se rehacen sin GPU:

```bash
cd lib/python
python -m colony_world.tools.gsm8k_ab_report --load ../../resultados/rescates-vs-maestro/ab_per_question.json --pairs A100d:B100d,A101d:B101d
python -m colony_world.tools.gsm8k_ab_report --load ../../resultados/rescates-vs-maestro/pilas_per_question.json --pairs R8:R13-7Bp
python -m colony_world.tools.prompt_dose_report --data ../../resultados/rescates-vs-maestro
python -m colony_world.tools.gsm8k_ab_report --load ../../resultados/rescates-vs-maestro/dosis_vllm_per_question.json --pairs A100d@1:A100d@3
```

En `ab_per_question.json`, `A100d` es el brazo A con semilla 100 y solo rescates; sin la `d`, con todas las trazas. En `pilas_per_question.json`, los
sufijos `3B`, `7Bh` y `7Bp` son los runs 3B hybrid, 7B hybrid y 7B project. La salida completa de `prompt_dose_report`, con todas las
dosis, está en `prompts_dosis_tablas.md`, la tabla de vLLM en `dosis_vllm_summary.md` y la de la frase en `prompt_calc_summary.md`. Las respuestas completas se quedan en `runs/`, que no se
versiona.
