# SPEC · MoLE con colonia selectora: arquitectura, entrenamiento y por qué

**Estado (20/12/2026).**
- Arquitectura y fases Día y REM implementadas y medidas.
- Evaluación de las 3 semillas en 3 pasadas terminada.
- Primer sueño profundo hecho y medido: no mejora el MoLE (sección 6.6).
- Diagnóstico del router hecho (6.7). La propuesta de entrenar su capa final (sección 8) se implementó y da +34 sobre la entregada sin GPU (p = 0,06), sin evaluación en vivo (9.1).
- **20/12: cambio de rumbo.** El router y el experto nulo salen de la arquitectura. Se trabajará en la retina y el selector de la colonia (sección 9).

**Punto de partida:**
- MoLE entregado en `6d0aa97` ([SPEC-NULL-EXPERT-MOLE-CONCEPTUAL.md](SPEC-NULL-EXPERT-MOLE-CONCEPTUAL.md)).
- Colonia E1 entregada (`runs/v3-e1-retina/symbiont_e1_univ7_pruned3.colony`).
- El código entregado no se modifica. Todo lo nuevo está en herramientas aparte.

---

## 1. Resumen

El MoLE entregado tiene buenos expertos y un mal momento de decisión:
- El router elige experto **antes** de generar, mirando solo 12 tokens. Por eso rescata casi tanto como daña, 1,2–1,3 : 1.
- La colonia selectora toma esa misma decisión **después**, comparando las respuestas terminadas del borrador, los 4 expertos y 3 intentos del huésped.

Resultado (3 pasadas sobre 4.391 preguntas nuevas):
- La semilla exportada (s44) saca de media un neto de **+76**, con un ratio de 1,9–2,3 : 1. El MoLE entregado saca +35 a +39 (1,2–1,3 : 1) y E1, en las mismas pasadas, +54 (1,4–1,8 : 1).
- La ventaja sobre E1 es modesta y varía mucho entre pasadas: +25, +35 y +7.
- Contando solo las veces que la colonia cambia la respuesta, rescata unas **4 veces** más de lo que daña (96/25 con s44). E1 cambia igual de limpio (103/26). Es una medida aproximada.
- Los expertos aportan la mayoría de los rescates por cambio de la colonia (70 de 96 con s44), con 3,5 : 1. Los intentos del huésped, 26/5.

Conclusión de diseño:
- **Expertos** = generadores.
- **Colonia** = compuerta final, que incluye la decisión del experto nulo.
- **Router** = elige qué experto generar. El diagnóstico (6.7) muestra que, con lo que ve en 12 tokens, el router puede elegir experto pero no sabe cuándo quedarse con el nulo. Esa decisión la toma bien la colonia. *(Superado el 20/12: el router sale de la arquitectura, sección 9.4.)*

Desde el 19/12 (secciones 6.6, 6.7 y 8):
- Re-entrenar el MoLE solo con las elecciones de la colonia (231 rescates) da +10, peor que el entregado (+38 a +53).
- Ajustando solo la capa final del router, el mismo MoLE pasa de +18 a +73 en las preguntas nuevas (+55, p=0,005, medida sin GPU).
- Propuesta: entrenar esa capa final para predecir la ganancia de cada experto (sección 8).

Desde el 20/12 (sección 9):
- La capa final entrenada da +52 frente al huésped sin GPU; todos los mecanismos se quedan en +50 a +75.
- Los expertos arreglan 531 fallos del huésped, pero cada uno estropea casi tantos aciertos como arregla. El valor está en elegir bien, y eso solo lo puede hacer quien ve las respuestas terminadas: la colonia.
- Decisión: huésped + expertos + colonia (retina + selector). El router y el experto nulo salen. Próximo paso propuesto: entrenar primero el selector y después la retina (9.6).

---

## 2. Arquitectura actual

### 2.1 Piezas

| Pieza | Qué es | Origen |
|---|---|---|
| Huésped | Qwen2.5-1.5B-Instruct, pesos congelados | — |
| Experto nulo | El borrador greedy del propio huésped | Entregado |
| 4 expertos LoRA (r=16) | Adaptadores entrenados en rescates del huésped; cada uno genera desde el token 0 | MoLE entregado, `runs/v3-mole-keep/base_s44` |
| Router MoLE | Lee MTP-2 de los 12 primeros tokens greedy en las capas relativas [14,18,22] y elige experto o nulo | Entregado. **No se usa en la colonia selectora. Sale de la arquitectura el 20/12 (9.4)** |
| Colonia selectora | Alarma y selector de E1 (`SeedCodeSymbiontColony` epigenética con retina contrastiva), evolucionada para elegir entre 8 candidatos | Nueva: `runs/v3-mole-select/select_s{42,43,44}.colony`; exportada `select.colony` = s44 |

### 2.2 Flujo de inferencia

1. **Borrador.** El huésped genera en greedy y se capturan sus conceptos en las capas de la colonia (tras la poda: 8, 12, 14, 22 y 27) y su propiocepción (entropía, sorpresa, márgenes top-1/top-2).
2. **Alarma.** La colonia puntúa el borrador. Si no salta, la respuesta es el borrador y el coste es el del huésped solo.
3. **Candidatos** (solo con alarma). Se generan 7 más:
   - los 4 expertos, en greedy y desde el token 0;
   - 3 muestras del huésped a temperatura 0,75, con el prompt sin añadidos.
4. **Selección.** La retina contrastiva (`ContrastiveSensoryRetina`, `retina.py`, `extract_multilayer_commit_features`) construye para cada uno de los 8 candidatos:
   - propiocepción **relativa** a los demás candidatos (más confianza, menos entropía, más concisión que el resto);
   - **consenso ColBERT** por capa y tramo temporal: cuánto se parecen sus trozos de razonamiento a los de los otros candidatos;
   - distancia a la **variedad de borradores correctos** del propio huésped;
   - 8 slots contrastivos supervisados;
   - una marca de "borrador".

   La colonia elige un candidato. Si es el 0, se queda el borrador, que es la decisión del experto nulo.

**Coste medido:**
- La alarma salta en el 25,5 % de las preguntas nuevas (1.120 de 4.391, s44, pasada 0) y en el 0 % de C.
- Eso da una media de unas 2,8 generaciones por pregunta.

---

## 3. Pipeline de entrenamiento

### 3.1 Día: recogida

Herramienta: `v3_mole_colony_select.py --phase harvest`.

**Preguntas:** 2.974 que no se usaron en ningún entrenamiento ni evaluación anterior, más 250 de C (`pool_ids.json`).
- Es a propósito que **no** sean las preguntas de entrenamiento de los expertos: así la colonia no aprende a fiarse de más de ellos.
- arc y mbpp no tienen preguntas libres, así que quedan sin ver al entrenar.

| Familia | Preguntas |
|---|---|
| gsm8k | 600 |
| gsm_symbolic | 600 |
| math | 574 |
| mmlu_pro | 600 |
| commonsense_qa | 600 |

**En cada pregunta** se generan los 8 candidatos y el verificador automático marca cuáles aciertan. El verificador es la única supervisión; no hay prompts específicos ni etiquetas manuales.

### 3.2 REM: evolución

Herramientas: `--phase tensors` y `--phase evolve`.

**Datos:**
- Conceptos comprimidos en 7 capas [4,8,12,14,18,22,27].
- Variedad de borradores correctos: hasta 250 por familia.
- Rasgos fuera de pliegue con `build_e1_domain_tensors_oof`.

**Evolución:** método entregado de E1, sin cambios. La aptitud es `0,65·(rescates − 3·daños) + 0,35·suave`, con `damage_mult` = 3.

**Receta REM apilada** (`v3_rem_stacked.py`):
- 6 épocas: 3 con todas las familias, 1 solo con la familia que más pierde y 2 más con todas.
- Una época se mantiene si no empeora en un 20 % reservado de las preguntas de entrenamiento; si empeora, se revierte.
- Al final se poda a las 3 mejores capas por órgano (`prune_top_k_layers(3, 3)`; quedan 5 capas en total) y se recalibra la alarma.
- Se hacen 3 semillas (42, 43 y 44) y se exporta la mejor en el 20 % reservado, nunca elegida por las preguntas nuevas.

**Reproducibilidad:** repetir la evolución da exactamente el mismo log, y la colonia s44 sale idéntica byte a byte.

**Desviación respecto al ciclo definido:** el REM no usa el sustituto lineal W_dream. Evoluciona directamente sobre los rasgos reales recogidos en el Día, porque los candidatos ya están generados y medirlos no cuesta nada.

### 3.3 Sueño profundo: gradiente (pendiente, sección 6)

Las elecciones de la colonia se convierten en datos de entrenamiento del MoLE, en el formato entregado. Con ellos se re-entrenan expertos y router con el entrenador entregado sin cambios. Después viene un Día nuevo con los expertos nuevos.

---

## 4. Por qué: datos y observaciones

Todas las mediciones son sobre las preguntas nuevas de `v3_fresh_eval.build_fresh()`: 4.391 de 7 familias más 249 de C, nunca vistas por ningún componente. "Rescates / daños" son las preguntas que pasan de mal a bien y de bien a mal frente al huésped solo (`host_a`) en la misma pasada.

### 4.1 Decidir antes de generar no funciona

| Sistema | Rescates / daños | Neto | Ratio |
|---|---|---|---|
| MoLE entregado base_s43 | +163 / −128 | +35 | 1,27 |
| MoLE entregado base_s44 | +203 / −164 | +39 | 1,24 |
| MoLE re-entrenado con decisiones de E1 (198 rescates), s43 | +65 / −102 | −37 | 0,64 |
| MoLE re-entrenado con decisiones de E1 (198 rescates), s44 | +78 / −79 | −1 | 0,99 |

- Comparar solo dos candidatos, el borrador frente a un experto, no separa rescates de daños: tres medidas de distancia dieron AUROC al azar. Con dos opciones que discrepan no hay información para desempatar.
- Re-entrenar el MoLE con pocos rescates (198) dejó el router mal entrenado: mandaba todas las preguntas de gsm8k y math a un experto.

### 4.2 Con muchos candidatos terminados sí hay información

E1 elige entre el borrador y 7 intentos del huésped y llega a 1,4–2,2 : 1 según la pasada:

| E1, pasada | Rescates / daños | Neto | Ratio |
|---|---|---|---|
| Medición independiente (`runs/v3-e1-fresh`) | +128 / −58 | +70 | 2,21 |
| Pasada 0 | +143 / −100 | +43 | 1,43 |
| Pasada 1 | +145 / −95 | +50 | 1,53 |

Con varios candidatos terminados, el acuerdo entre ellos lleva la señal de qué es correcto, y eso es lo que lee la retina.

### 4.3 Los expertos aportan alcance que los intentos del huésped no tienen

Recogida de entrenamiento:
- El borrador falla en 1.225 preguntas.
- Un experto tiene la respuesta correcta en 389 de ellas y una muestra del huésped en 356. **Juntos llegan a 528**, el 43 % de los fallos.
- E1 y el MoLE solo comparten 38 de los 128 rescates de E1 en las preguntas nuevas: llegan a sitios distintos.

### 4.4 Resultado de la colonia selectora

**Frente a `host_a`, todas las familias:**

| Pasada | Semilla | Rescates / daños | Neto | Ratio | p |
|---|---|---|---|---|---|
| 0 | s44 | +121 / −53 | +68 | 2,28 | <0,0001 |
| 1 | s42 | +164 / −85 | +79 | 1,93 | <0,0001 |
| 1 | s43 | +112 / −71 | +41 | 1,58 | 0,003 |
| 1 | s44 | +158 / −73 | +85 | 2,16 | <0,0001 |
| 2 | s42 | +157 / −80 | +77 | 1,96 | <0,0001 |
| 2 | s43 | +114 / −79 | +35 | 1,44 | 0,014 |
| 2 | s44 | +157 / −81 | +76 | 1,94 | <0,0001 |

**Referencias en la misma pasada:**

| Pasada | E1: rescates / daños | Huésped repetido (`host_b`) |
|---|---|---|
| 0 | +143 / −100 | +65 / −96 |
| 1 | +145 / −95 | +78 / −86 |
| 2 | +154 / −85 | +78 / −87 |

**Resumen por pasada de s44 frente a E1:**

| Pasada | s44: neto | E1: neto | Diferencia |
|---|---|---|---|
| 0 | +68 | +43 | +25 |
| 1 | +85 | +50 | +35 |
| 2 | +76 | +69 | +7 |
| Media | +76 | +54 | +22 |

- Las 3 semillas juntas (7 medidas) dan un neto medio de +66, con desviación típica 20 y un rango de +35 a +85.
- La semilla s43 es la floja en todas las pasadas.

- Alarmas en C: 0 en todas las semillas y pasadas.
- Sin ver arc al entrenar sale +7 a +9 / −1 a −3 en arc. mbpp está en torno a 0, con 90 preguntas.

### 4.5 Ruido de la GPU y rescates de decisión

El huésped en greedy, con la misma semilla, da respuestas distintas entre ejecuciones:
- 161 de 4.391 en la pasada 0;
- 164 en la pasada 1;
- 165 en la pasada 2.

La causa es el no determinismo de vLLM y la GPU, sobre todo en respuestas largas de mates. Eso añade "rescates" y "daños" casi simétricos a cualquier brazo: no cambia el neto, pero diluye el ratio hacia 1:1.

Desde la pasada 2 se registra qué candidato elige la colonia. Datos de la pasada 2 completa, las 7 familias:

| Brazo | Se queda el borrador (ruido): rescates / daños | **Cambia de respuesta: rescates / daños** | Cambia a experto | Cambia a muestra |
|---|---|---|---|---|
| s44 | 61 / 56 | **96 / 25 (3,8 : 1)** | 70 / 20 | 26 / 5 |
| s42 | 54 / 43 | **103 / 37 (2,8 : 1)** | 63 / 21 | 40 / 16 |
| s43 | 66 / 67 | **48 / 12 (4,0 : 1)** | 37 / 11 | 11 / 1 |
| E1 | 51 / 59 | **103 / 26 (4,0 : 1)** | — | 103 / 26 |

- **Aproximación:** se compara con el borrador de `host_a`, no con el borrador de la propia ejecución de la colonia, que todavía no se guarda.
- **Corrección:** con solo gsm8k y gsm_symbolic, s44 parecía 40/3 al cambiar de respuesta. Con las 7 familias es 96/25. Los daños de los expertos se concentran en math y mmlu_pro.

**Lectura:**
- El neto total es real, porque el ruido se cancela.
- Cambiar de respuesta sale unas 4 veces más rescate que daño, tanto en la colonia selectora como en E1.
- La colonia selectora no cambia más limpio que E1. Su aporte es que los expertos le dan candidatos que E1 no tiene: el 73 % de sus rescates por cambio vienen de expertos.

### 4.6 Por qué la colonia cambia poco y bien

- La aptitud cuesta 3 rescates por cada daño, así que la evolución favorece quedarse con el borrador salvo prueba clara.
- Con alarma, s44 se quedó con el borrador en 540 de 1.139 casos (pasada 2).
- Los expertos razonan en el espacio del huésped, porque se entrenaron con sus propios rescates, y en greedy son estables. Cuando varios coinciden contra un borrador aislado, el consenso ColBERT y la propiocepción relativa favorecen el cambio.
- Esto último es la lectura del diseño de la retina: no se ha medido qué rasgo pesa en cada decisión.

---

## 5. Limitaciones y preguntas abiertas

1. **Hace falta un verificador** al entrenar, así que el método sirve para tareas con respuesta comprobable.
2. **Variación entre semillas:** s43 queda claramente por debajo de s42 y s44. Elegir por el 20 % reservado eligió bien (s44), pero ese 20 % son unas 600 preguntas.
3. **El ratio de las decisiones es aproximado** hasta registrar el borrador de la propia ejecución.
4. **El router decide a priori** y no puede ver lo que ve la colonia. Confirmado en 6.7 y 9.1: ningún umbral, vector ni capa final entrenada mejora el "cuándo" lo bastante. Por eso sale de la arquitectura (9.4).
5. **Coste:** unas 2,8 generaciones por pregunta de media. Se acepta si los aciertos netos suben de forma significativa (9.4).

---

## 6. Sueño profundo

**Objetivo:** pasar a los pesos del MoLE lo que decide la colonia. Los expertos se entrenan con los rescates que la colonia elige a ciegas y el router aprende cuándo la colonia usa un experto y cuándo el nulo. Después, un Día y un REM nuevos con los expertos nuevos, y medir.

### 6.1 Día de recogida para el sueño

- La colonia s44 sirve tal como en la evaluación (borrador, alarma, 7 candidatos y elección) sobre el conjunto de entrenamiento entregado del MoLE.
  - Es `SCALED_TRAIN_SPECS` sin las preguntas de EVAL_SPECS: unas 11.200 preguntas, el mismo origen y orden que los 1.528 rescates entregados.
  - Así la única diferencia con el MoLE entregado es quién elige la traza: el oráculo con verificador entonces, la colonia a ciegas ahora.
  - Las 2.974 preguntas de la colonia no entran, porque esas familias no tienen topes de PASSING entregados y habría que fijarlos a mano.
- Se guardan por pregunta:
  - el borrador propio y si acierta;
  - la alarma;
  - el candidato elegido (0 borrador, 1–4 expertos, 5–7 muestras);
  - su texto y si acierta.
- Herramienta: `v3_mole_deep_sleep.py --phase harvest`.

### 6.2 Cubos, en el formato entregado de `mole_train_data.pt`

| Cubo | Qué entra |
|---|---|
| RESCUED | La colonia cambió, el borrador propio falla y lo elegido acierta. Par DPOP: (elegido, borrador) |
| PASSING | Los daños de la colonia (cambió con el borrador correcto), más borradores correctos que la colonia mantuvo hasta los topes entregados por familia, más C |
| UNRESCUED | El borrador falla y la colonia no lo rescató |

**Diferencia con lo entregado:** el elegido es la elección de la colonia, que es ciega, en lugar de "la muestra correcta de menor sorpresa" escogida con el verificador. El verificador solo decide en qué cubo cae cada pregunta.

### 6.3 Entrenamiento

- `v3_mole_deep_sleep.py --phase build` (reglas de `v3_mole_from_colony.phase_build`) y `--phase train`.
- Entrenador entregado `phase_train_mole` sin cambios: expertos LoRA nuevos desde cero, router con BCE del nulo y semilla 44.
- **Desviación:** si hay menos rescates que los 1.528 entregados, las épocas se escalan para igualar los pasos de entrenamiento entregados, `épocas = round(2·1528 / RESCUED)`. La causa del fallo de 4.1 fue un router con pocos pasos.

### 6.4 Día y REM nuevos y medición

1. Recogida en las 2.974 preguntas de la colonia con los expertos nuevos.
2. REM con la misma receta y las 3 semillas.
3. Medición en las preguntas nuevas, con 2 pasadas y el huésped repetido en cada una, de estos brazos:
   - MoLE nuevo solo, frente al MoLE entregado;
   - colonia nueva con expertos nuevos, frente a la colonia actual con expertos entregados.
4. Se registran el borrador propio y el candidato elegido, para dar el ratio de decisiones exacto.

### 6.5 Riesgo conocido

- En el conjunto entregado, los expertos actuales ya se entrenaron con esas preguntas, así que sus candidatos aciertan más ahí que en preguntas nuevas.
- Parte de los rescates serán trazas de expertos que la colonia confirma. Se reportará qué fracción viene de expertos y cuál de muestras del huésped.

### 6.6 Resultado del primer sueño profundo (2026-12-19)

Recogida en el conjunto entregado (11.224 preguntas, C incluido):
- La colonia eligió 231 rescates frente a 81 daños; de los rescates, 157 vienen de expertos y 74 de muestras del huésped.
- Cubos: RESCUED=231, PASSING+C=1.358, UNRESCUED=3.013.
- Entrenamiento con el entrenador entregado, semilla 44, 13 épocas (pasos escalados a 1.528×2).
- En el entrenamiento, el router saltaba en el 96 % de los rescates, el 5 % de los aciertos y el 0 % de C.

Preguntas nuevas, 2 pasadas greedy, neto frente a host_a sin C (`runs/v3-mole-colony/sleep_rep{1,2}`):

| MoLE | Pasada 1 | Pasada 2 | Preguntas enviadas a un experto |
|---|---|---|---|
| Entregado (s42) | +53 | +39 | ~1.970 |
| Datos entregados, s44 | +38 | +41 | ~2.080 |
| **Sueño profundo, s44** | **+10** (n.s.) | **+10** (n.s.) | **~335** |
| Datos de E1, s44 | −14 | −11 | ~1.860 |
| host_b (ruido) | −13 | +15 | — |

En C no hubo ningún daño.

Observaciones:
- El sueño profundo con solo las elecciones de la colonia **no mejora el MoLE**.
- El router del MoLE nuevo es muy prudente: manda a un experto el 8 % de las preguntas y ninguna de gsm_symbolic.
- Donde actúa, el resultado es mixto: gana en math, commonsense y arc, y pierde en gsm8k y gsm_symbolic.
- Es mejor que el MoLE re-entrenado con decisiones de E1.
- Con pocos positivos el router queda mal calibrado y su tasa de salto sigue el equilibrio de clases del entrenamiento, no lo que puede predecir:
  - Con 198 positivos (E1) mandaba a un experto todo gsm8k y math.
  - Con 231 (selectora) casi nada.
  - Con 1.528 (entregado), cerca de la mitad de las preguntas, a 1,3:1.

### 6.7 Diagnóstico del router: ¿cuánto daría un router mejor? (2026-12-19)

Herramienta `tools/v3_router_probe.py`, salidas en `runs/v3-router-probe/`, MoLE `base_s44`.

Montaje:
- Tabla completa: huésped dos veces y cada uno de los 4 expertos desde el token 0 en todas las preguntas.
- Se guarda la entrada del router, que reproducido sin GPU coincide al 100 % con el router en vivo.
- Los ajustes se hacen en las 2.974 preguntas reservadas (sin arc ni mbpp) y se prueban en las 4.391 nuevas.
- Las etiquetas de acierto solo se usan para diagnosticar.

Preguntas nuevas, neto frente al huésped (mismo patrón de medida en todas las filas):

| Router | Neto | Frente al router entregado |
|---|---|---|
| Router entregado (tau 0,5) | +18 | — |
| Mejor umbral (0,70, elegido en reservadas) | +15 | — |
| 5 sesgos de puntuación ajustados a mano | +49 | +31, p=0,13 |
| Vector de dirección en la capa interna | +29 como máximo | — |
| Experto 3 siempre | +51 | +33, p=0,08 |
| **Capa lineal sobre la capa interna del router que predice la ganancia de cada experto** | **+73** | **+55, p=0,005** |
| Techo: saber cuándo saltar, con el experto que elige el router | +297 | — |
| Techo: saber cuándo saltar y qué experto | +531 | — |

Nota: en vivo el MoLE da +48 en esta misma pasada. Las respuestas sin enrutar de la tabla son las del huésped (host_a), así que la medida sin GPU es más baja, pero es la misma para todos los routers.

Observaciones:
- La capa interna del router ya contiene información sobre qué experto ayuda. La cabeza entregada, entrenada solo con los cubos de rescates, no la aprovecha.
- La capa lineal manda a un experto el 95 % de las preguntas y reparte entre los 4. Gana en mmlu_pro (+29), gsm_symbolic (+26) y commonsense (+18).
- Decidir *cuándo* no saltar sigue sin funcionar: ningún umbral ayuda y la mejora viene de elegir el experto. El techo de esa decisión (+297) no se puede alcanzar con lo que el router ve en los primeros 12 tokens, lo mismo que se vio en 4.1.
- En las reservadas la capa lineal da +202 y en las nuevas +73: se sobreajusta, y además las reservadas no tienen arc ni mbpp.
- Camino de entrenamiento que sugiere: re-entrenar la cabeza del router (expertos congelados) para predecir la ganancia de cada experto sobre una tabla completa de preguntas de entrenamiento, con el verificador como única señal.

---

## 7. Archivos y reproducción

**Herramientas:**
- `lib/python/colony_world/tools/v3_mole_colony_select.py`:
  - fases `harvest`, `tensors`, `evolve` (`--export-all`), `eval` (`--rep N`), `report` y `report_reps`;
  - usa `v3_rem_stacked.py` y `v3_fresh_eval.py`.
- Lanzadores en `runs/`: `_msel.sh` (ejecuta sobre una copia limpia de `6d0aa97`), `_msel_chain.sh` y `_msel_reps.sh`.

**Resultados:**
- Versionados en `resultados/v3-mole-select/` (commit `5bcaf13`): colonia s44, colonia E1 de referencia, registros por pregunta, logs y README.
- Sin versionar: los 4 expertos LoRA, 284 MB.

**Registros por pasada** en `runs/v3-mole-select/`:
- `records/` (pasada 0), `records_rep1/` y `records_rep2/`;
- informes en `report.txt` y `report_reps.txt`.

---

## 8. Informe 19/12: sueño profundo y diagnóstico del router. Hallazgos y propuesta

**Estado:** la propuesta (8.3) está escrita pero **no implementada**. Los datos de 8.1 y 8.2 están medidos; sus detalles, en 6.6 y 6.7.

### 8.1 Hallazgos

**H1. El sueño profundo con solo las elecciones de la colonia empeora el MoLE.**
- La colonia s44 sirvió sobre las 11.224 preguntas de entrenamiento del MoLE y eligió 231 rescates frente a 81 daños (157 de expertos, 74 de muestras).
- El MoLE re-entrenado con eso, con el entrenador entregado, semilla 44 y pasos escalados, da **+10 y +10** (no significativo) en las 2 pasadas.
- En las mismas pasadas, el entregado da +53 y +39, y el de datos entregados con s44, +38 y +41.
- La causa principal es el router: solo manda a un experto el 8 % de las preguntas, y ninguna de gsm_symbolic.

**H2. Con pocos positivos, el router aprende la proporción de clases, no cuándo ayuda el experto.**

| Rescates en el entrenamiento | Comportamiento del router en preguntas nuevas |
|---|---|
| 198 (decisiones de E1) | Manda a un experto todo gsm8k y math; neto −37 / −1 |
| 231 (colonia selectora) | Manda solo el 8 %; neto +10 |
| 1.528 (oráculo entregado) | Manda ~47 %; neto +38 a +53, 1,3 : 1 |

Dos conjuntos casi del mismo tamaño dan extremos opuestos: lo que decide es el equilibrio de cubos, no la información.

**H3. La capa interna del router sí sabe qué experto ayuda; la capa final entregada no lo usa.**
- Medido sobre una tabla completa: los 4 expertos responden a cada pregunta, con 2.974 preguntas reservadas para ajustar y 4.391 nuevas para probar.
- Una capa lineal sobre la capa interna del router, ajustada para predecir la ganancia de cada experto (acierto del experto menos acierto del huésped), da **+73** en las nuevas frente a +18 del router entregado: **+55, p=0,005**.
- Gana en mmlu_pro (+29), gsm_symbolic (+26) y commonsense (+18). En el resto queda igual.

**H4. El "cuándo quedarse con el nulo" no se puede leer en los 12 primeros tokens.**
- Barrer el umbral no mejora nada (+15 con el mejor umbral elegido en las reservadas).
- Un vector de dirección en la capa interna da como mucho +29, y solo por mandar más preguntas.
- La capa lineal buena manda a un experto el 95 % de las preguntas: su mejora viene de elegir bien el experto, no de abstenerse.
- El techo de un "cuándo" perfecto es +297, inalcanzable con estas entradas. Es lo mismo que en 4.1: decidir antes de generar no separa rescates de daños.

**H5. Hay mucho margen en la elección de experto y, sobre todo, en la decisión final.**
- Techo con cuándo y qué experto perfectos: +531. Techo con el experto del router y un cuándo perfecto: +297.
- Un experto fijo para todo ya da +51 (experto 3) o +40 (experto 1), más que el router entregado.
- La decisión final, después de generar, la hace bien la colonia selectora (cambios ~4 : 1, sección 4.5). Es la pieza que debe quedarse con el "cuándo".

**H6. Cuidado con medir solo en las preguntas de ajuste.**
- La capa lineal da +202 en las reservadas y +73 en las nuevas: se sobreajusta.
- Además, las reservadas no tienen arc ni mbpp.

**Corrección de un dato.** En el chat dije que la recogida del sueño profundo fue de 17.024 preguntas. Fueron 11.224, C incluido; corregido también en 6.6.

### 8.2 Qué se concluye para la arquitectura

| Pieza | Función que respaldan los datos |
|---|---|
| Expertos | Generadores con alcance distinto al del huésped (4.3, H5) |
| Router | **Qué experto** generar. Su capa interna tiene esa información (H3) |
| Colonia selectora | **Cuándo** cambiar: decide después de ver las respuestas terminadas (4.5, H4) |
| Experto nulo | Lo decide la colonia, no el router |

El fallo del sueño profundo (H1) no invalida la colonia. Muestra que re-entrenar expertos y router desde cero con pocos rescates rompe al router (H2).

### 8.3 Propuesta: entrenar la capa final del router con una tabla de ganancias (implementada el 20/12; resultado en 9.1)

**Idea.** La capa final del router se entrena hoy con cubos (rescatado / acierto / fallo sin rescate) y nunca ve qué habría dado cada experto en cada pregunta. Se propone entrenarla con esa información contrafactual completa.

**Qué cambia y qué no:**
- No cambia: el huésped, los 4 expertos de `base_s44`, los codificadores por capa del router, las entradas (MTP-2 de 12 tokens en [14,18,22]), el módulo `ConceptGatedRouter`, el código de servicio ni la colonia selectora.
- Cambia: solo los pesos de la capa final `head` (`Linear(cat_dim, E+1)`) y su umbral. Es un cambio del **objetivo de entrenamiento** del router.

**Pasos:**
1. **Día (tabla de entrenamiento).**
   - En las 11.224 preguntas de entrenamiento del MoLE: huésped greedy, cada experto greedy desde el token 0 y la entrada del router. Es lo mismo que hace `v3_router_probe.py --phase table` con otro conjunto.
   - El verificador marca aciertos. Es la única señal; sin prompts ni etiquetas manuales.
   - Unas 2,2 horas de GPU.
2. **Sueño profundo del router.**
   - Objetivo: regresión de la ganancia de cada experto, `g_k = acierto_k − acierto_huésped` ∈ {−1, 0, 1}, sobre la capa interna congelada.
   - Ridge, que equivale a un descenso de gradiente con *weight decay*.
   - Las filas de expertos de `head` quedan como predicción de ganancia; la fila del nulo es un margen constante.
3. **Calibración en preguntas que los expertos no vieron.**
   - Los expertos se entrenaron con las preguntas del paso 1, así que allí sus ganancias salen optimistas (riesgo de 6.5).
   - Por eso la regularización y el margen del nulo se eligen en la tabla de las 2.974 reservadas, que ya existe, nunca en las preguntas nuevas.
4. **Comprobación sin GPU.**
   - En la tabla de las preguntas nuevas, que ya existe, antes de gastar GPU.
   - Se verifica que la regla de servicio (`p_null < tau`) reproduce las decisiones de la regresión. Si no las reproduce, se informa antes de seguir.
5. **Evaluación en vivo.**
   - 2 pasadas sobre las 4.391 preguntas nuevas, con estos brazos: host_a, MoLE `base_s44` con router entregado, MoLE `base_s44` con la capa final nueva y host_b.

**Regla de decisión, fijada antes de medir:**
- Confirmado si la capa final nueva supera al router entregado con un neto > 0 y p < 0,05 en las dos pasadas, y sin daños en C.
- Si solo mejora sin GPU y no en vivo, se informa como no confirmado.

**Coste:** unas 2,2 horas de tabla, minutos de ajuste y unos 70 minutos de evaluación en vivo.

**Riesgos:**
- Lo que se espera es lo que H3 mide sin GPU (de +18 a ~+73). En vivo, el ruido de la GPU mueve unos ±15.
- El router mandará a un experto casi todas las preguntas. En el MoLE eso cuesta aproximadamente lo mismo que el huésped solo, porque el experto regenera una vez.
- La tabla de entrenamiento es 4 veces mayor que la de las reservadas, lo que debería reducir el sobreajuste de H6. Pero sus ganancias están sesgadas a favor de los expertos (paso 3).

**Siguientes pasos si se confirma (no incluidos en la propuesta):**
- Usar las puntuaciones del router para que la colonia genere solo los 2 expertos más prometedores en lugar de los 4, lo que bajaría el coste de 4.5.
- Repetir el sueño profundo de los expertos cuando el router ya no dependa del equilibrio de cubos.

### 8.4 Archivos de este informe

- `tools/v3_mole_deep_sleep.py`: fases `harvest`, `build` y `train`. Salidas en `runs/v3-mole-sleep/` y evaluación en `runs/v3-mole-colony/sleep_rep{1,2}/`.
- `tools/v3_router_probe.py`: fases `table` (`--set pool|fresh`) y `analyze`. Salidas en `runs/v3-router-probe/`: `table_pool/`, `table_fresh/` y `analyze.txt`. La prueba de significación pareada está en `runs/v3-router-probe/_sig.py`.
- Lanzadores en `runs/`: `_msleep.sh`, `_msleep_chain.sh`, `_msleep_eval.sh`, `_rprobe.sh` y `_rprobe_chain.sh`.

---

## 9. Cambio de rumbo 20/12: retina y selector, sin router

### 9.1 Resultado de la capa final del router entrenada (propuesta 8.3)

Se implementó la propuesta 8.3 en `tools/v3_router_probe.py --phase table --set train` y `--phase fit`.

**Tabla de entrenamiento:** 11.224 preguntas (10.974 reales + 250 de C), 6 brazos, unas 2,2 horas de GPU.

**Ajuste:**
- Elegido en las reservadas: regularización 100, margen del nulo −0,010.
- **Desviación respecto a 8.3.** La primera exportación usaba una escala de 200 para escribir el ajuste en la capa. Con esa escala, la regla de servicio solo reproducía el 98,84 % de las decisiones en las preguntas nuevas, y la comprobación del paso 4 (exigía > 99 %) paró la cadena. Muchas preguntas quedan muy cerca del margen, y la suma de las 4 probabilidades de experto no equivale al máximo. Se subió la escala a 20.000. Con ella coincide en el 100 % de las preguntas de los tres conjuntos. El ajuste es el mismo; solo cambia lo nítida que es la capa exportada. El router corre en float32, así que la escala no da problemas numéricos.

**Sin GPU, en las 4.391 preguntas nuevas:**

| | Rescates | Daños | Neto |
|---|---|---|---|
| Capa nueva vs huésped | 239 | 187 | +52 |
| Capa nueva vs capa entregada | 173 | 139 | +34, p = 0,06 |

- Por familias, frente al huésped: mmlu_pro +27, commonsense_qa +15, gsm_symbolic +11, math +3, mbpp +1, arc 0, gsm8k −5. Sin daños en C.
- Uso de expertos: 685 / 925 / 1.218 / 1.006. Manda a un experto casi todas las preguntas.
- Queda por debajo de lo que daba el diagnóstico H3 (+55).

**En vivo: no evaluado.** La evaluación se paró a petición del usuario al cambiar el rumbo (9.4). Según la regla de 8.3, **no está confirmado**. La capa queda guardada en `runs/v3-router-probe/head_s44/`.

### 9.2 Todos los mecanismos se estancan en +50 a +75

| Mecanismo | Neto vs huésped, 4.391 preguntas nuevas |
|---|---|
| Colonia E1 | +54 de media (3 pasadas) |
| Colonia selectora | +66 de media (7 pares pasada × semilla), +35 a +85 |
| MoLE entregado, router entregado | +35 a +53 |
| MoLE `base_s44`, capa final nueva | +52 sin GPU |

Es alrededor de un 1,5 % de las preguntas. Mejorar el router o la colonia por separado no ha movido esa cifra.

**Por qué.** Cada experto, solo, arregla casi tantos fallos del huésped como aciertos estropea (tabla de las preguntas nuevas, greedy, desde el token 0):

| Experto | Arregla | Estropea |
|---|---|---|
| e0 | 273 | 298 |
| e1 | 306 | 266 |
| e2 | 180 | 192 |
| e3 | 206 | 155 |

Entre los cuatro arreglan **531** de los 1.739 fallos del huésped. Una segunda pasada greedy del huésped (host_b) arregla solo 37, así que los expertos sí alcanzan respuestas que el huésped no da por sí solo (confirma 4.3). El límite está en saber **cuál** de esos cambios es el bueno en cada pregunta.

### 9.3 La colonia tiene el mecanismo; el router no puede copiarlo

- **La colonia** decide después de tener las respuestas terminadas del borrador, los 4 expertos y 3 muestras del huésped. Cuando cambia de respuesta acierta unas 4 veces por cada error (96/25 con s44, 4.4).
- **El router** decide antes de que exista ninguna respuesta, con las 12 primeras palabras del borrador. La capa final nueva aprende la ganancia media de cada experto dada esa entrada. Tiene la misma ceguera, por eso se queda en +52.
- Esto explica también por qué fallaron los dos intentos de enseñar al MoLE con las elecciones de la colonia: los datos de E1 dieron −14 y el sueño profundo +10 (6.6). Se le pedía al router adivinar algo que la colonia decide mirando las respuestas.

### 9.4 Decisión de arquitectura (usuario, 20/12)

| Pieza | Papel |
|---|---|
| Huésped | Borrador; pesos congelados |
| Expertos LoRA | **Se mantienen** como generadores: aportan rescates que el huésped no alcanza (9.2, 4.3) |
| Retina / alarma | Decide **cuándo** sospechar del borrador y generar candidatos |
| Selector de la colonia | Decide **cuál** de los 8 candidatos responder; elegir el borrador es la decisión del experto nulo |
| Router MoLE | **Sale de la arquitectura.** No se usa al responder |
| Experto nulo como salida del router | **Sale.** Su función la hace el selector al quedarse con el borrador |

Es el flujo de 2.2 tal como se subió en `5bcaf13`, sin el router. El coste (unas 2,8 generaciones por pregunta de media; la alarma salta en el 26 %) se acepta si los aciertos netos suben de forma significativa.

### 9.5 Dónde pierde la colonia selectora

Cruce de las decisiones de s44 con la tabla de las preguntas nuevas (`tools/v3_select_decomp.py`). Las dos fuentes son ejecuciones distintas en la GPU, así que las cifras son aproximadas. "Rescatable" = el huésped falla y al menos un experto acierta; no incluye los rescates que solo consiguen las muestras del huésped.

| | Pasada 1 | Pasada 2 |
|---|---|---|
| Fallos del huésped rescatables | 531 | 531 |
| … sin alarma | 290 | 284 |
| … con alarma | 241 | 247 |
|   · respuesta final correcta | 94 | 92 |
|   · se queda con el borrador | sin registro | 97 |
|   · elige otra respuesta equivocada | sin registro | 72 |
| Alarmas totales | 1.148 | 1.139 |
| Alarmas en preguntas que el huésped acertaba | 338, estropea 50 | 335, estropea 44 |

Hay margen en las dos piezas:
- **Retina:** no salta en más de la mitad de los casos rescatables, unas 280 preguntas.
- **Selector:** con la respuesta buena delante, acierta unas 4 de cada 10. Quedan unas 150 preguntas.

### 9.6 Propuesta (sin implementar, pendiente del visto bueno del usuario)

Entrenar las dos piezas por separado, con el verificador como única señal y la receta REM que funcionó (épocas apiladas multidominio con una de un solo dominio y descarte si empeora, al menos 6 épocas por fase REM). Sin prompts ni etiquetas manuales.

1. **Selector primero.** Se puede medir sin generar nada nuevo, con los candidatos ya guardados en la recogida de las preguntas de entrenamiento (`runs/v3-mole-select/harvest`). Objetivo: elegir bien entre los candidatos cuando hay alarma.
2. **Retina después.** Objetivo: saltar en más casos rescatables sin disparar las alarmas en preguntas que el huésped ya acierta. Cada alarma más cuesta 7 generaciones.
3. **Evaluación final** en las 4.391 preguntas nuevas, varias pasadas y semillas, frente a la colonia selectora actual.

### 9.7 Archivos

- `tools/v3_router_probe.py`: fase `fit` (8.3, 9.1). Salidas en `runs/v3-router-probe/`: `table_train/`, `fit.log` (escala 20.000), `fit_s200_failed.log` (escala 200, comprobación fallida) y `head_s44/`.
- `tools/v3_select_decomp.py`: tablas de 9.2 y 9.5, solo CPU, a partir de los archivos guardados.
- Lanzadores en `runs/`: `_rhead_chain.sh` (tabla y ajuste) y `_rhead_eval.sh` (evaluación en vivo, parada).
