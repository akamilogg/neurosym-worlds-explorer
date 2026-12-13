# INFORME · Qué escribe la pila de colonias: un vector de dirección autoaprendido (y por qué no es CAA ni lo encuentra el gradiente)

**Fecha:** 10/12/2026 · **Huésped:** `Qwen2.5-1.5B-Instruct` congelado (`28L × 8960`, bf16) · **Pila evaluada:** la de 12 noches de
SPEC-FORMALIZACION-ESCALADO-COLONIAS §7 (R=8: `v2-joint-multidomain-6n-q15` rondas 1,2,5,6 + `v2-joint-resume-teacher3b-6n-q15` rondas 1,4,5,6),
`β = 0.04`, `layer_cap = 1.0`, `eff_stack_cap = min(√8, 3) = 2.83`.

Entorno: WSL Ubuntu, venv `/home/camilo/.venv-colony-vllm` (torch 2.9.1+cu128, triton 3.5.1), RTX 4060 Laptop 8 GB.
Todas las comparaciones son **pareadas** (mismas preguntas, mismo troceado en lotes de 48 ordenados por longitud: con bf16 el relleno cambia
la salida greedy) y se contrastan con **McNemar exacto**. Los datos por pregunta están en `resultados/vector-direccion-12n/`.

> **Lectura conjunta con los informes posteriores:** [HALLAZGOS-COLONIAS.md](HALLAZGOS-COLONIAS.md). Matiza el punto 7: aquí cambian a la vez los datos, el
> objetivo, la fuerza y la selección, así que la ventaja sobre el gradiente no prueba por sí sola que la dé la búsqueda evolutiva.

---

## 0. Resumen en ocho puntos

1. La pila escribe en cada capa `‖Δh‖/‖h‖ ≈ 5.7 %` (p99 7.8 %, nunca toca el techo de 11.3 %) y **en una dirección casi constante**:
   coseno de cada token con la dirección media 0.93–0.99, igual en todas las tareas (coseno entre tareas ≥ 0.93).
2. **Sustituir la pila por esa dirección media fija** (un vector por capa sobre la unión de neuronas, ~13.900 valores en total, sin estado,
   sin colonias) da **gsm8k 50.49 %** frente a 48.75 % de la pila y 37.38 % del huésped (+13.1 pts, p = 1·10⁻²¹).
   Una dirección aleatoria con la misma norma no hace nada (36.16 %).
3. Ese vector **no es CAA**: su coseno con la diferencia media «acierto − fallo» del propio huésped es |cos| ≤ 0.08 en las 28 capas.
4. **Ninguna variante de CAA mejora gsm8k**, ni en el mismo sitio (neuronas de la pila, 8 multiplicadores elegidos en holdout) ni en el flujo
   residual (8 capas × 15 fuerzas elegidas en holdout). El vector aprendido les gana por 14.6–18.3 pts (p ≤ 10⁻²⁴).
5. Fuera de lo entrenado el vector aprendido es neutro (C, svamp, gsm8k estándar), **transfiere a arc_easy** (+1.2, p = 0.0002) y cuesta
   1.45 pts en arc_challenge (p = 0.012). CAA paga un coste parecido, pero **no es genérico**: el vector entrenado por gradiente, con la
   misma forma y norma, no lo paga (§7).
6. **Con los mismos datos** (las trazas Day de las 12 noches) **LoRA** (peft, r=16, 18.5 M parámetros) da gsm8k 40.49 % y el **mismo vector
   entrenado por gradiente** 41.17 %: el vector evolucionado les gana por 10.0 y 9.3 pts (p ≤ 2·10⁻¹¹) y también en linear_cot (+3–4 pts).
   LoRA gana algo en las MCQ entrenadas (CSQA +1.5, OBQA +1.4, n.s.) y no paga el coste de arc_challenge (+2.7 sobre el evolucionado).
7. La dirección evolucionada y la de gradiente son **ortogonales** (|cos| ≤ 0.10 en las 28 capas): la ganancia en razonamiento no la dan ni
   los datos ni la parametrización, sino la búsqueda evolutiva con verificador.
8. El estado de la pila no aporta en inferencia: anular la recurrencia *top-down* no cambia ninguna tarea (p ≥ 0.23), y cortar todo el
   bus solo resta en linear_cot y commonsense_qa (−0.8, n.s.) y deja gsm8k igual que el vector fijo (§4).

---

## 1. Protocolo estándar vs conciso (prueba pendiente de SPEC §8)

`gsm8k` test completo (1319), `tools/gsm8k_standard_eval.py`.

| protocolo | huésped | pila 12n | Δ | McNemar |
|---|---|---|---|---|
| conciso (192 tok, «Be concise… Answer: <n>») | 493 = 37.38 % | 643 = 48.75 % | **+11.37** | +237/−87, p = 3·10⁻¹⁷ |
| estándar (768 tok, «reason step by step… \boxed{}») | 975 = 73.92 % | 986 = 74.75 % | +0.83 | +92/−81, p = 0.45 |

La pila recupera en el protocolo conciso parte de lo que el formato corto le quita al huésped; con el protocolo estándar no añade nada
(ni quita). Longitud media conciso: 50.3 → 69.2 tokens.

## 2. Magnitud efectiva del escrito (`tools/write_magnitude_probe.py`)

200 preguntas gsm8k, ganchos antes/después del de la pila en `down_proj`, todas las capas.

| protocolo | prefill media / p99 | generación media / p99 | máx | tokens en el techo |
|---|---|---|---|---|
| estándar | 5.76 % / 8.21 % | 5.71 % / 7.81 % | 8.9 % | 0 % |
| conciso | 5.78 % / 8.26 % | 5.72 % / 7.83 % | 8.9 % | 0 % |

`β = 0.04` no es «el delta máximo»: la cota es `β · eff_stack_cap = 11.3 %` de `‖h‖` sobre la entrada de `down_proj`, y en la práctica la
pila usa la mitad. No se modifican pesos: es una modulación de la activación.

## 3. Dirección del escrito (`tools/write_direction_probe.py`)

96 preguntas por tarea (reserved), 9 tareas, capas 0,3,…,27, sumidero de solo lectura en `MultiColonySinglePassHook` (`sink`).

- Consistencia (coseno token ↔ dirección media de su tarea): 0.98–0.99 en capa 0; 0.93–0.97 en las capas medias.
- Coseno entre las direcciones medias de tareas distintas: mínimo 0.93 (capa 15), media 0.97–0.99. **Una sola dirección para todas las
  tareas**, entrenadas o no, también en C.
- Por colonia: el reparto entre los 8 miembros es estable entre tareas (m0 ≈ 22 %, m1 ≈ 15 %); sólo m0 (24–28 %) y m3 (19–54 %) llegan a
  menudo a su `layer_cap`. La hipótesis previa «todos saturados» era falsa.

## 4. Prueba causal: dirección constante vs pila (`tools/constant_direction_ablation.py`)

Vector por capa `v_l = media(d) · (media‖d‖ / ‖media d‖)` calibrado en *life* (48 qs × 4 tareas entrenadas) y aplicado como
`Δh = β‖h‖·v_l` sobre la unión, sin estado ni bus. gsm8k test (1319), protocolo conciso.

| variante | aciertos | vs huésped | vs pila 12n |
|---|---|---|---|
| huésped | 493 = 37.38 % | — | — |
| pila 12n | 643 = 48.75 % | +237/−87, p = 3·10⁻¹⁷ | — |
| **dirección constante aprendida** | **666 = 50.49 %** | +256/−83, p = 1.2·10⁻²¹ | **+67/−44, p = 0.036** |
| dirección aleatoria (misma norma) | 477 = 36.16 % | +98/−114, p = 0.30 | +73/−239, p = 10⁻²¹ |

La parte dependiente del estado (bus, colonias, top-down) no aporta en gsm8k: la media fija iguala o supera a la pila.

**Ablación directa del estado** (`constant_direction_transfer.py --variants stack_notd,stack_cut`, test completo, mismo troceado). Los
mismos 8 miembros y pesos, cambiando solo en inferencia:
- **sin *top-down***: `step_decay = 0`. Se quita la recurrencia entre tokens (`td ← ρ·(td + S_end)`, que lleva el resumen del bus de la
  última capa en *t−1* a todas las capas en *t*). Se mantiene el bus entre capas dentro de cada token.
- **bus cortado**: ninguna compuerta lee el bus (s = 0) y nadie emite. Tampoco hay, por tanto, recurrencia.

| tarea (n) | pila | sin top-down | bus cortado | vector fijo | sin top-down vs pila | bus cortado vs pila |
|---|---|---|---|---|---|---|
| gsm8k conciso (1319) | 48.75 | 49.20 | 50.49 | 50.49 | +57/−51, 0.63 | +116/−93, 0.13 |
| linear_cot (1000) | 94.70 | 95.10 | 93.90 | 94.90 | +7/−3, 0.34 | +10/−18, 0.19 |
| commonsense_qa (1221) | 72.48 | 72.48 | 71.66 | 72.32 | +3/−3, 1.0 | +7/−17, 0.064 |
| openbookqa (500) | 73.80 | 73.60 | 73.20 | 73.80 | +1/−2, 1.0 | +2/−5, 0.45 |
| C (500) | 99.60 | 99.60 | 99.60 | 99.60 | +0/−0 | +0/−0 |
| arc_challenge (1172) | 75.00 | 74.57 | 74.66 | 74.40 | +3/−8, 0.23 | +9/−13, 0.52 |
| svamp (300) | 68.33 | 68.67 | 69.67 | 66.33 | +9/−8, 1.0 | +16/−12, 0.57 |
| arc_easy (2376) | 89.81 | 89.81 | 89.65 | 90.19 | +4/−4, 1.0 | +12/−16, 0.57 |

- **La recurrencia *top-down* no tiene efecto medible en ninguna tarea.** Fuera de gsm8k cambia como mucho 11 respuestas de cada
  500–2376, sin dirección consistente, y en gsm8k p = 0.63. Tampoco explica el alargamiento de las respuestas: en gsm8k da 69.8 tokens
  de media sin *top-down* frente a 69.2 con él; con el bus cortado, 77.6.
- **El bus dentro de cada token aporta poco y solo en algunas tareas.** Sin *top-down*, frente al bus cortado: linear_cot +15/−3
  (p = 0.0075) y commonsense_qa +17/−7 (p = 0.064). En gsm8k va al revés (−1.3, n.s.). Con el bus cortado, gsm8k coincide exactamente con
  el vector fijo (666 aciertos, +90/−90).
- Alcance: es una ablación en inferencia de colonias **entrenadas** con *top-down*. Muestra que el estado que usan al generar no lleva
  información que cambie los aciertos. No descarta que el *top-down* influya durante el entrenamiento, al guiar qué miembros selecciona la
  evolución. Esa comparación (entrenar con y sin él) solo existe en el A/B M1 (Qwen-0.5B, una noche). Allí, en linear_cot la media de
  los 8 mundos fue +24.6 ± 14.2 con *top-down* frente a +8.9 ± 11.8 sin él (diferencia de ~1 error típico), y en gsm8k + C la ventaja del
  campeón (+20 frente a +5) vino de C (gsm8k −3.75 frente a −2.5 de media). En el 1.5B, C está al 99.8 %. El Teorema 2 de
  SPEC-FORMALIZACION-ESCALADO-COLONIAS (separación de expresividad) sigue siendo cierto como propiedad de la clase de funciones, pero
  en esta pila no se traduce en aciertos.

## 5. Transferencia del vector aprendido y comparación con CAA (test completo)

`tools/constant_direction_transfer.py`. Variantes:
- **CAA pila** (`tools/caa_vectors.py`): diferencia media acierto − fallo de `h[unión]` en las respuestas greedy del huésped (*life*, 200/tarea,
  4 tareas), reescalada a la norma del vector aprendido.
- **CAA pila ajustada** (`tools/caa_sweep.py`): multiplicador elegido en holdout (150/tarea tras 200 de *life*) entre
  {−2,−1,−0.5,−0.25,0.25,0.5,1,2}: mejor media ×0.25; mejor gsm8k ×−0.5.
- **CAA residual** (`tools/caa_residual.py`): `s · media‖r_l‖ · unit(diff_l)` sumado al flujo residual de una capa. Etapa 1: capas
  {3,…,24} × s ∈ {±0.05, ±0.1} (60/tarea); etapa 2: las 2 mejores capas (24, 15) × 8 fuerzas (150/tarea); ampliación: capa 24 con
  s ∈ {0.2, 0.3, 0.4, 0.6}. Elegida **L24, s = +0.2** (media holdout 68.66 vs huésped 66.83; 0.3 → 67.84, 0.4 → 65.50, 0.6 → 57.00).

| tarea (n) | huésped | pila 12n | **aprendido** | CAA pila ×1 | CAA pila ×0.25 | CAA pila ×−0.5 | CAA residual |
|---|---|---|---|---|---|---|---|
| gsm8k conciso (1319) | 37.38 | 48.75 | **50.49** | 32.22 | 35.86 | 35.33 | 35.78 |
| gsm8k estándar (1319) | 73.92 | 74.75 | 73.92 | 74.45 | 74.91 | — | 73.16 |
| C (500) | 99.8 | 99.6 | 99.6 | 99.6 | 99.8 | — | 99.8 |
| svamp 0-shot (300) | 65.33 | 68.33 | 66.33 | 62.67 | 64.33 | — | 68.33 |
| arc_easy 0-shot (2376) | 89.02 | 89.81 | **90.19** | 88.76 | 89.06 | — | 88.76 |
| arc_challenge 0-shot (1172) | 75.85 | 75.00 | 74.40 | 74.74 | 75.43 | — | 74.57 |

McNemar relevantes (formato: +solo primero / −solo segundo):

| comparación | gsm8k | arc_easy | arc_challenge | svamp | gsm8k est. |
|---|---|---|---|---|---|
| aprendido vs huésped | +256/−83, 10⁻²¹ | +42/−14, 0.0002 | +12/−29, **0.012** | +26/−23, 0.78 | +90/−90, 1.0 |
| CAA ×1 vs aprendido | +68/−309, 8·10⁻³⁸ | +23/−57, 0.0002 | +28/−24, 0.68 | +28/−39, 0.22 | +98/−91, 0.66 |
| CAA ×0.25 vs aprendido | +77/−270, 3·10⁻²⁶ | +16/−43, 0.0006 | +26/−14, 0.08 | +23/−29, 0.49 | +88/−75, 0.35 |
| CAA ×−0.5 vs aprendido | +73/−273, 3·10⁻²⁸ | — | — | — | — |
| CAA residual vs aprendido | +90/−284, 2·10⁻²⁴ | +25/−59, 0.0003 | +39/−37, 0.91 | +31/−25, 0.50 | +102/−112, 0.54 |
| CAA ×1 vs huésped | +62/−130, 10⁻⁶ | +20/−26, 0.46 | +11/−24, 0.041 | +19/−27, 0.30 | +89/−82, 0.65 |
| CAA residual vs huésped | +106/−127, 0.19 | +28/−34, 0.53 | +24/−39, 0.077 | +25/−16, 0.21 | +98/−108, 0.53 |

Notas:
- La pequeña ganancia de CAA residual en holdout (gsm8k 46.0 vs 40.0, n=150) **no se sostiene en test** (35.78 vs 37.38).
- arc_challenge: el vector aprendido pierde 1.45 pts (p = 0.012), CAA ×1 pierde 0.9 (p = 0.041) y CAA residual 1.3 (p = 0.077). Corrige
  SPEC §7: «arc_challenge[ZS] +1» no se sostiene en test completo. **No es un coste genérico de perturbar**: el vector entrenado por
  gradiente (misma forma, norma igual o mayor) queda en 76.28 % (p = 0.62 vs huésped) y LoRA en 77.13 % (§7).
- Coseno vector aprendido ↔ CAA pila por capa: |cos| ≤ 0.08 en las 28 capas (también por tarea). Son direcciones distintas.

## 6. Interpretación

- Con los pesos congelados, la evolución con verificador (self-play Day/Night) encontró **una dirección por capa** que, aplicada fija,
  explica todo el efecto de la pila en gsm8k y no degrada lo no entrenado salvo arc_challenge (−1.45, propio de esta dirección: §7).
- Esa dirección **no se obtiene** de las propias activaciones del modelo por contraste acierto/fallo (CAA), en ningún sitio ni escala probados,
  **ni por gradiente** sobre las mismas trazas, con la misma parametrización o con LoRA (§7).
- Entrenada de forma **conjunta**, la pila aprende un vector general (igual en todas las tareas), no uno por tarea. El Hito M0
  (SPEC-SERVING-COLONIAS-VLLM §5) ya mostró que colonias entrenadas **por tarea** sí son distintas y que el router las recupera con 99 % de
  acierto en < 1 ms. La conexión natural: guardar fuera del modelo, por dominio, `clave semántica (firma .colony) → vector de dirección`, y
  recuperarlo por similitud con el prompt.

## 7. Comparación con métodos de gradiente sobre los mismos datos (LoRA y vector por SFT)

**Datos** (`tools/lora_day_pool.py`): la fase Day de las 12 noches reproducida con el mismo código (`sample_day_traces_adaptive`), las mismas
porciones de *life*, trozos adaptativos, semillas, muestreo (8 muestras, T = 0.6) y filas del profesor Qwen-3B en caché, pero **sin pila**
(la pila vio las rondas 2+ con su propia pila activa; los métodos de gradiente parten del huésped). La ronda 1 es la misma caché que usó la
pila. Resultado: **5172 trazas verificadas** (linear_cot 1562, CSQA 1223, OBQA 1238, gsm8k 1149) + 160 de la salvaguarda C, como el
ensayo de C de cada ronda. Pérdida: entropía cruzada solo sobre los tokens objetivo, con la plantilla de chat de los benchmarks.

**Métodos** (`tools/lora_train.py`):
- **LoRA**: `peft` 0.22, r = 16, α = 32, sin dropout, en q,k,v,o,gate,up,down de las 28 capas (18 464 768 parámetros); AdamW lr 2·10⁻⁴,
  coseno con 20 pasos de calentamiento, lote efectivo 16, 3 épocas.
- **Vector por gradiente**: la parametrización de las colonias (un vector por capa sobre la unión, `Δh = β‖h‖·v_l`, 13 938 valores),
  inicializado a 0; lr 10⁻², mismo resto.
- Época elegida en un conjunto de selección disjunto de todo el entrenamiento (150/tarea: *life* ≥ 5000 en gsm8k, CSQA y linear_cot;
  validación de OBQA): LoRA época 3 (73.17 % vs huésped 68.83 %), vector época 2 (72.17 %).
- Comprobaciones (`tools/lora_parity_check.py`): el vector entrenable inicializado con el vector evolucionado reproduce
  `ConstantWriteHook` (96/96 textos idénticos); un LoRA nuevo (B = 0) deja al huésped idéntico (96/96). Fusionar LoRA en pesos bf16 **no**
  es exacto (acuerdo top-1 92 %), así que LoRA se evalúa **sin fusionar**, con la misma pasada con que se entrena y selecciona.

**Test completo** (pareado, mismo troceado; % de aciertos):

| tarea (n) | huésped | LoRA | vector gradiente | pila 12n | **vector evolucionado** |
|---|---|---|---|---|---|
| gsm8k conciso (1319) | 37.38 | 40.49 | 41.17 | 48.75 | **50.49** |
| linear_cot (1000) | 81.70 | 90.80 | 91.80 | 94.70 | **94.90** |
| commonsense_qa (1221) | 69.78 | **73.79** | 72.24 | 72.48 | 72.32 |
| openbookqa (500) | 72.60 | **75.20** | 73.80 | 73.80 | 73.80 |
| C (500) | 99.80 | 99.00 | 99.60 | 99.60 | 99.60 |
| svamp 0-shot (300) | 65.33 | 67.33 | 66.33 | 68.33 | 66.33 |
| arc_easy 0-shot (2376) | 89.02 | 89.73 | 89.39 | 89.81 | **90.19** |
| arc_challenge 0-shot (1172) | 75.85 | **77.13** | 76.28 | 75.00 | 74.40 |
| gsm8k estándar (1319) | 73.92 | 74.83 | 73.01 | 74.75 | 73.92 |

McNemar (+solo primero / −solo segundo, p):

| tarea | evolucionado vs LoRA | evolucionado vs gradiente | LoRA vs huésped | gradiente vs huésped | LoRA vs gradiente |
|---|---|---|---|---|---|
| gsm8k | +231/−99, 3·10⁻¹³ | +229/−106, 2·10⁻¹¹ | +145/−104, 0.011 | +149/−99, 0.002 | +115/−124, 0.61 |
| linear_cot | +64/−23, 1·10⁻⁵ | +57/−26, 0.0009 | +105/−14, 2·10⁻¹⁸ | +112/−11, 3·10⁻²² | +21/−31, 0.21 |
| commonsense_qa | +31/−49, 0.057 | +37/−36, 1.0 | +63/−14, 10⁻⁸ | +56/−26, 0.001 | +53/−34, 0.053 |
| openbookqa | +11/−18, 0.27 | +15/−15, 1.0 | +23/−10, 0.035 | +16/−10, 0.33 | +23/−16, 0.34 |
| C | +3/−0, 0.25 | +1/−1, 1.0 | +0/−4, 0.13 | +0/−1, 1.0 | +1/−4, 0.38 |
| svamp | +25/−28, 0.78 | +21/−21, 1.0 | +29/−23, 0.49 | +27/−24, 0.78 | +23/−20, 0.76 |
| arc_easy | +41/−30, 0.24 | +48/−29, 0.040 | +39/−22, 0.040 | +40/−31, 0.34 | +39/−31, 0.40 |
| arc_challenge | +12/−44, 2·10⁻⁵ | +20/−42, 0.007 | +36/−21, 0.063 | +35/−30, 0.62 | +30/−20, 0.20 |
| gsm8k estándar | +94/−106, 0.44 | +103/−91, 0.43 | +97/−85, 0.42 | +99/−111, 0.45 | +109/−85, 0.098 |

La pila y el vector evolucionado coinciden también en las tres tareas entrenadas que faltaban (linear_cot 947 vs 949, CSQA 885 vs 883,
OBQA 369 vs 369 de aciertos).

**Lectura**
- En las tareas de **razonamiento entrenadas** (gsm8k, linear_cot) la dirección evolucionada supera con claridad a LoRA y al vector por
  gradiente, que entre sí empatan: ni 1300× más parámetros (LoRA) ni la misma parametrización (vector) la alcanzan con los mismos datos.
- Coseno vector evolucionado ↔ vector por gradiente: |cos| ≤ 0.10 en las 28 capas, y la norma del de gradiente es mayor (1.8–2.7 frente a 0.9–1.9 del evolucionado, muestreando cada 4 capas). El
  gradiente sobre las trazas (imitarlas) y la evolución con verificador (maximizar el acierto en Sleep/Consolidate) llegan a direcciones
  distintas; la diferencia es el método de búsqueda.
- En las **MCQ entrenadas** LoRA queda algo por delante (CSQA +1.5, OBQA +1.4, n.s.); en **arc_challenge** LoRA y el vector por gradiente no
  pagan el coste que sí paga el evolucionado (−1.45). En C, LoRA pierde 4 preguntas (n.s.); los demás, 1.
- Matiz: los métodos de gradiente se entrenan una vez sobre trazas del huésped; la pila las generó *on-policy* noche a noche. Un RFT
  iterado (regenerar trazas con el modelo ya ajustado en cada ronda) sería la comparación aún más estricta.

## 8. Conclusión consolidada

**Qué se sostiene** (Qwen2.5-1.5B congelado, test completo, pareado):
1. **Razonamiento multi-paso entrenado (gsm8k, linear_cot): ventaja clara y robusta** frente a todos los métodos comparados con los mismos
   datos o la misma información. Ventaja del vector evolucionado en gsm8k / linear_cot: +10.0 / +4.1 pts sobre LoRA r=16, +9.3 / +3.1
   sobre el mismo vector entrenado por gradiente, y +14.6 a +18.3 en gsm8k sobre CAA (en el sitio de la pila, ajustado y en el flujo
   residual). Todos con p ≤ 10⁻³, la mayoría ≤ 10⁻¹⁰.
2. **MCQ entrenadas (CSQA, OBQA): empate**; LoRA ligeramente por delante (+1.5, +1.4; n.s.).
3. **Fuera de lo entrenado: sin olvido** en C, svamp y gsm8k estándar; mejora en arc_easy (+1.2, p = 0.0002); **pérdida en arc_challenge**
   (−1.45, p = 0.012) que LoRA no tiene (+1.3): es la única desventaja medida y es propia de la dirección evolucionada.
4. **Coste**: ~13.900 valores (1.300× menos que LoRA r=16), pesos intactos, un vector por capa que se puede guardar fuera del modelo.
5. **Mecanismo**: la ganancia no viene de los datos ni de la parametrización sino de la búsqueda (evolución con verificador): el gradiente
   sobre las mismas trazas encuentra una dirección ortogonal y peor.
6. **Lo que se usa en inferencia es la dirección, no el estado**: la recurrencia *top-down* y el bus no cambian los aciertos de la pila
   entrenada (§4). El argumento de expresividad frente a PEFT/steering estático (Teorema 2) no es, en esta pila, la fuente de la ventaja.

**Qué no se puede afirmar todavía**
- Un solo huésped (1.5B) y una sola semilla por método. LoRA con un único rango y lr (solo se eligió la época): un barrido de LoRA es la
  objeción más previsible.
- La ganancia en gsm8k existe **en el protocolo conciso** (192 tokens, respuesta corta); con el protocolo estándar ningún método añade nada
  (todos 73–75 %). El método mejora el régimen de respuesta corta, no el techo de razonamiento con cadena larga.
- Los «steering vectors» comparados son la familia CAA. El pariente más cercano es **ReFT/LoReFT** (intervenciones aprendidas por gradiente
  sobre representaciones); el vector por gradiente de §7 es su forma más simple (solo sesgo), pero no es LoReFT.
- Datos: los métodos de gradiente usan trazas fijas del huésped; la pila las generó *on-policy* cada noche. RFT iterado no se ha probado.

**Coste de cómputo** (mismo portátil, RTX 4060 8 GB). Las 12 noches de la pila: 15 892 s (4.4 h) en total, de los que Day 2786 s, Trace
1659 s, **Sleep 1634 s** (el aprendizaje propiamente dicho), Consolidate 4836 s (selección en holdout) y el resto la evaluación completa de
8 benchmarks tras cada noche (informe, no entrenamiento). La línea base de gradiente: Day sin pila 2604 s + entrenamiento LoRA 3 épocas con
4 evaluaciones de selección 2085 s (1.3 h). El paso de aprendizaje es del mismo orden (Sleep 27 min frente a ~25 min de gradiente); la
pila es más cara por Trace y Consolidate, no por Sleep. En inferencia (gsm8k conciso, mismo troceado) la pila completa tarda 2.4× lo
que el huésped; el vector fijo, ~1.2× por token generado (337.5 s / 72.3 tokens de media frente a 195.4 s / 50.3), con ganchos en Python
que podrían fundirse en el kernel.

**¿Está saturada la pila?** No hay señal clara de saturación, pero sí rendimientos decrecientes y ruidosos:
- media *reserved* (150/tarea) tras cada noche aceptada: 73.87 → 75.06 → 75.20 → 76.19 → 75.79 → 75.92 → 77.78 → 77.87; gsm8k reserved
  38.0 → 44.0 (6 noches) → 51.3 (12 noches): la segunda mitad (con profesor 3B) aportó tanto como la primera;
- la última noche aún mejoró el holdout de gsm8k (60.0 → 63.8), aunque con escala reducida (s* = 0.5);
- 4 de 12 noches fueron rechazadas por Consolidate (ninguna candidata mejoró el holdout);
- el techo de la pila no limita: el escrito usa el 5.7 % de ‖h‖ frente a una cota de 11.3 %; pero `eff_stack_cap = √R` llega a
  `stack_cap_max = 3` en R = 9, y como el efecto es casi una sola dirección, más miembros refinan ese vector más que añadir capacidad.
Es plausible que más noches, más trazas, un profesor mayor (en las noches con profesor solo 1–16 trazas por tarea vinieron de él) y más
familias de tareas den más ganancia, pero es una hipótesis: se prueba con las mismas comparaciones pareadas.

## 9. Siguientes pasos

1. Router M0 con especialistas por tarea frente a la pila 12n y al vector conjunto, en test completo con McNemar pareado (otro equipo).
2. Variante «vector como memoria»: cada especialista sustituido por su dirección constante, recuperada con la firma del `.colony`.
3. Robustez de la comparación: barrido de LoRA (r ∈ {8, 16, 64}, lr ∈ {5·10⁻⁵, 2·10⁻⁴, 5·10⁻⁴}), LoReFT, una segunda semilla, y RFT
   iterado como cota superior de los métodos de gradiente.
4. Escalado: más noches, profesor mayor y más familias de tareas, con la misma evaluación.

## 10. Reproducción

```bash
cd /mnt/d/AntigravityWorkspace/neurosym-worlds-explorer && export PYTHONPATH=lib/python
PY=/home/camilo/.venv-colony-vllm/bin/python
STACK=runs/v2-joint-multidomain-6n-q15,runs/v2-joint-resume-teacher3b-6n-q15
$PY lib/python/colony_world/tools/gsm8k_standard_eval.py runs/gsm8k-standard --stack $STACK --tag stack12n
$PY lib/python/colony_world/tools/write_magnitude_probe.py runs/write-magnitude --stack $STACK
$PY lib/python/colony_world/tools/write_direction_probe.py runs/write-direction --stack $STACK
$PY lib/python/colony_world/tools/constant_direction_ablation.py runs/constant-direction --stack $STACK
$PY lib/python/colony_world/tools/constant_direction_transfer.py runs/topdown-ablation --stack $STACK     --tasks gsm8k:1319,linear_cot:1000,commonsense_qa:1221,openbookqa:500,C:500,arc_challenge:1172,svamp:300,arc_easy:2376     --variants host,stack,stack_notd,stack_cut     --ref-json runs/constant-transfer/constant_transfer_stack12n.json,runs/lora-baseline/constant_transfer_trained3.json
$PY lib/python/colony_world/tools/constant_direction_transfer.py runs/constant-transfer --stack $STACK \
    --tasks C:500,svamp:300,arc_challenge:1172,arc_easy:2376,gsm8k_std:1319
$PY lib/python/colony_world/tools/caa_vectors.py runs/caa
$PY lib/python/colony_world/tools/caa_sweep.py runs/caa-sweep
$PY lib/python/colony_world/tools/caa_residual.py runs/caa-residual
# ampliación de fuerzas en la capa 24 (reutiliza caa_residual_diff_stack12n.pt copiado al directorio)
$PY lib/python/colony_world/tools/caa_residual.py runs/caa-residual-ext --layers 24 --top 1 --strengths1=0.2 --n1 6 \
    --strengths2=0.2,0.3,0.4,0.6 --n2 150
$PY lib/python/colony_world/tools/constant_direction_transfer.py runs/caa-residual --stack $STACK \
    --vectors runs/caa-residual/caa_residual_tuned_stack12n.pt \
    --tasks gsm8k:1319,C:500,svamp:300,arc_challenge:1172,arc_easy:2376,gsm8k_std:1319 \
    --variants constant --label caa_res --tag tuned \
    --ref-json runs/constant-transfer/constant_transfer_stack12n.json,runs/caa/constant_transfer_stack12n.json,runs/caa-sweep/constant_transfer_tuned.json
# §7: trazas Day sin pila, comprobaciones, entrenamiento y test (el script encadena entrenamiento, selección y los 9 tests)
$PY lib/python/colony_world/tools/lora_day_pool.py runs/lora-baseline --runs runs/v2-joint-multidomain-6n-q15,runs/v2-joint-resume-teacher3b-6n-q15
$PY lib/python/colony_world/tools/lora_parity_check.py --n 96
bash resultados/vector-direccion-12n/lora_run.sh
```

Cada herramienta documenta sus opciones con `--help`. `runs/` no se versiona; los JSON de resultados (con el vector de aciertos por
pregunta, que permite rehacer cualquier McNemar) y los vectores (`.pt`, < 250 KB cada uno) están copiados en
`resultados/vector-direccion-12n/`. Para §7 también: `day_pool.pt` (las 5172 trazas), la configuración del adaptador LoRA elegido (`lora_e3_adapter_config.json`; los pesos, 71 MB, no se versionan y se regeneran con `lora_run.sh`), el vector por
gradiente elegido (`vector_e2.pt`) y los registros de entrenamiento (`train_lora.json`, `train_vector.json`).
