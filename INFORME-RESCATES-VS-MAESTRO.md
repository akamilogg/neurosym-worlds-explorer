# INFORME · ¿Un maestro mejor le da a la colonia una dirección mejor? Rescates propios frente a trazas de Qwen2.5-7B

**Fecha:** 12/12/2026 (pruebas del 11/12) · **Huésped:** `Qwen2.5-1.5B-Instruct` congelado · **Maestros:** `Qwen2.5-3B-Instruct` y
`Qwen2.5-7B-Instruct-AWQ` (4 bits) · `β = 0.04`, `stack_budget sqrt`, `stack_cap_max 3.0`.

Entorno: WSL Ubuntu, torch 2.9.1+cu128, transformers 4.57.6, vLLM 0.14.1, RTX 4060 Laptop 8 GB.

**Cómo se mide.** gsm8k test completo (1319 preguntas), prompt conciso, 192 tokens, greedy, media de 4 pasadas (vLLM en bf16 no es
reproducible bit a bit: ~5 % de veredictos cambian entre pasadas con y sin caché de prefijos). Las comparaciones son pareadas, con McNemar
exacto; una pregunta cuenta como acertada si lo está en ≥ 3 de las 4 pasadas. McNemar compara **esas colonias concretas**: no dice nada
de la varianza entre colonias entrenadas con otra semilla, que aquí es grande (§4). Datos por pregunta en `resultados/rescates-vs-maestro/`.

---

## 0. Resumen

1. **Con las pilas de 8 colonias como partida, ningún maestro sube gsm8k.** Tres continuaciones (3B hybrid, 7B hybrid, 7B project) acaban en
   50.2, 49.5 y 48.9 %, frente a 49.2 % de R8 (p ≥ 0.35).
2. **Colonia nueva, una noche, entrenada solo con rescates** (`--discovered-only`): con rescates propios del huésped llega a **50.2 y 43.1 %**
   (semillas 100 y 101); con trazas del 7B se queda en **36.3 y 37.8 %**. El huésped sin colonia da 35.9 %.
3. **Con los aciertos a la primera dentro** (comportamiento por defecto), propios y maestro empatan: 38.7/36.5 frente a 38.6/36.5 %. Esos
   aciertos eran el ~56 % de las trazas y tapaban la diferencia.
4. **La mejor de esas colonias iguala ella sola a la pila R13** (50.2 frente a 50.2 %, p = 0.91). La otra semilla no (43.1 %, p = 2·10⁻⁷).
5. **La ganancia va con la longitud de la respuesta.** En las 25 configuraciones del huésped medidas, el acierto sigue a los tokens medios con
   r = 0.98, y casi toda la ganancia neta está en las preguntas donde la respuesta se alarga. La lectura más sencilla es que la colonia
   enseña al huésped a **escribir el cálculo en vez de saltárselo**, no estrategias nuevas.
6. Quedan por hacer más semillas, y medir si la colonia de rescates aporta algo con el prompt estándar (§6).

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

## 5. De dónde sale la ganancia: respuestas más largas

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
  independientes, así que vale como descripción, no como prueba. Entre modelos no se cumple: el 7B saca 63 % con 52 tokens.
- El huésped ya falla con respuestas más cortas (46 tokens) que cuando acierta (57).
- Encaja con INFORME-VECTOR-DIRECCION-COLONIAS §1: con el prompt estándar, que deja razonar, el huésped solo ya da 73.9 % y la pila de 12
  noches añade +0.8 (p = 0.45). La colonia recupera parte de lo que quita el prompt conciso.

**Lo que no explica por qué B no aprende a alargar.** La longitud de las trazas de entrenamiento no basta: repitiendo el Day con los mismos
argumentos (`tools/day_trace_lengths.py`), los rescates de A miden 62.5 y 60.1 tokens y los de B 53.7 y 59.2. En los dos brazos son más largos que la
respuesta greedy a esas mismas preguntas (35–45). Con la semilla 101 miden casi lo mismo y A sigue ganando por 5 puntos. Las trazas de B
están más lejos del huésped (332–339 bifurcaciones en Trace frente a 129–174 de A), pero no se ha probado que esa sea la causa.

**Diferencias entre A y B que este diseño no separa:** quién escribe la traza, el filtro más laxo de B, que en B un 26–43 % de las trazas son del 7B
sin reescribir, y que cada brazo rescata preguntas distintas.

## 6. Qué se puede concluir y qué falta

- **Se sostiene:** con este método, las trazas del 7B, tal como se han filtrado y reescrito aquí, no dan una dirección mejor que los rescates propios.
  Los rescates propios, sin aciertos a la primera, son la mejor señal encontrada.
- **No se sostiene** «un maestro más grande no sirve»: el 7B respondió con el prompt conciso, en ~52 tokens, y la ganancia observada va con
  escribir más. No se ha probado un maestro que desarrolle el cálculo.
- **La hipótesis de partida** (la colonia orienta lo que el huésped ya tiene latente) es compatible con todo lo anterior: lo que se activa aquí parece
  ser el hábito de calcular paso a paso, que el huésped ya muestra con el prompt estándar.

Pruebas siguientes, por orden:

1. **Prompt estándar** (`tools/gsm8k_standard_eval.py`) sobre la colonia A solo rescates s100. Si no suma, la ganancia es solo recuperar el
   razonamiento que quita el prompt conciso.
2. **Más semillas** de A y B solo rescates (≥ 5 por brazo), para medir el tamaño del efecto.
3. **Maestro sin «Be concise»**, con trazas de longitud parecida a los rescates propios.
4. Run de 6 noches en 4 tareas desde cero con `--discovered-only`. En la pila original solo el 23 % de las trazas eran rescates (37 % en gsm8k).
   Hay que vigilar las tareas de opción múltiple: los aciertos a la primera estaban para no dañarlas.

## 7. Código y cómo repetirlo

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
| `gsm8k_prefix_eval.py` | test completo de gsm8k por prefijo de pila y por maestro (4 pasadas) |
| `gsm8k_ab_report.py` | tablas de §2, §4 y §5: acierto, longitud, McNemar y reparto por cambio de longitud |
| `day_trace_lengths.py` | longitud de las trazas que entrenan cada brazo |
| `teacher_reach.py` | alcanzabilidad de trazas propias, del maestro y reescritas |
| `teacher_slices.py` | 7B frente a 3B en las rebanadas de vida |
| `projection_inspect.py` | cuántas proyecciones conservan el cálculo |

Las tablas se rehacen sin GPU:

```bash
cd lib/python
python -m colony_world.tools.gsm8k_ab_report --load ../../resultados/rescates-vs-maestro/ab_per_question.json --pairs A100d:B100d,A101d:B101d
python -m colony_world.tools.gsm8k_ab_report --load ../../resultados/rescates-vs-maestro/pilas_per_question.json --pairs R8:R13-7Bp
```

En `ab_per_question.json`, `A100d` es el brazo A con semilla 100 y solo rescates; sin la `d`, con todas las trazas. En `pilas_per_question.json`, los
sufijos `3B`, `7Bh` y `7Bp` son los runs 3B hybrid, 7B hybrid y 7B project. Los checkpoints y las respuestas completas se quedan en `runs/`, que no se versiona.
