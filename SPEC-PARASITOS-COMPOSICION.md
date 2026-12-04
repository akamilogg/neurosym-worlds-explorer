# SPEC · Poblaciones de parásitos que aprenden tareas y se componen

Estado (03/12/2026): **validada en sus líneas; F1–F2 (fusión) en implementación**. Sigue a SPEC-PARASITOS-APRENDIZAJE.
L1f (el aprendizaje que ve una muestra exacta) queda aparcado (APRENDIZAJE §13).

## 1. El cambio de enfoque (usuario, 03/12/2026)

El objetivo es **aprender mediante una población de simbiontes**. No dañar otras tareas no es un objetivo aparte: el
daño en otra tarea es el rendimiento en una tarea que esa población no ha aprendido. Por tanto:
- se entrenan **poblaciones por tarea**;
- se **componen**;
- se mide si cada una conserva lo aprendido en su tarea, formato incluido.

Las poblaciones aprenden en vida con **Lamarck**: el código se actualiza al final de cada episodio y se hereda
(APRENDIZAJE §4, η = 3, K = 10). La física es la de R1 + R1b, con `sqrtn`.

## 2. Qué hay que aprender en cada tarea

Qwen solo, sobre las 700 preguntas reservadas:

| familia | acierta | margen bien, respuesta libre mal (formato) | falla |
|---|---|---|---|
| tablas p4 / p8 | 53 / 43 | 4 / 9 | 43 / 48 |
| update2first / update2last | 79 / 85 | 4 / 2 | 17 / 13 |
| add2 | 90 | 0 | 10 |
| table1 / compare2 | 96 / 99 | 0 | 4 / 1 |

- **Tarea T (las tablas):** ~45 % de fallos que rescatar.
- **Tarea C (las familias competentes):** 10–17 % de fallos en tres de ellas, y conservar los aciertos.
- **El formato como tarea aparte apenas existe con Qwen solo** (19 de 700). Se rompe cuando otra población escribe
  fuerte. Por eso sólo la composición apilada (§4) puede enseñar a preservarlo.

## 3. Composición por fusión (primero: todo en el sustituto salvo el juez)

**F1 · Especializar.** Una vida en el sustituto, 4000 ticks, 8 mundos por brazo, con Lamarck en los tres brazos:

| brazo | se le paga por | papel |
|---|---|---|
| tablas | sólo las tablas (pago `niche`) | la población A |
| competentes | sólo las familias competentes (pago `outside`, nuevo) | la población B |
| las dos | todas las preguntas (pago `full`) | referencia: una sola población que aprende ambas |

Cada tick sirve, como siempre, 6 preguntas de tablas y 6 de familias competentes; cada brazo sólo cobra (y aprende) de
las suyas. El juez exacto da el rendimiento por tarea en generación libre.

**F2 · Fusionar.** El mundo j fusionado es la unión del mundo j de A y del mundo j de B. Los mundos de un mismo j
comparten el inicio (R1b), así que la fusión empareja poblaciones que partieron del mismo punto.
- **Sin cruce entre poblaciones.** Las especies de B se reetiquetan con identificadores nuevos (sus mapas se copian),
  de modo que A y B no se cruzan.
- **Presupuesto de norma por capa compartido.** Es la física del mundo: con `sqrtn`, la escritura de la capa es la
  suma de todos sobre √(M_A + M_B), así que con poblaciones iguales cada una escribe ~1/√2 de lo que escribía sola.
  La proyección actúa si la norma pasa de 1.
- **Capacidad.** Una neurona admite como mucho 4. Si la unión pasa de 4, se eliminan al azar los sobrantes, y se
  registra cuántos.
- **Tamaño.** Los mundos fusionados admiten 8192 individuos (`--n-max 8192`). La renta basal se reparte entre todos,
  así que la vida conjunta los irá reduciendo.

**Medidas de F2:**
1. **Al instante** (0 ticks): el juez sobre los mundos fusionados. ¿Conserva cada población su tarea, T para A y C
   para B, y el formato?
2. **Vida conjunta** de 2000 ticks en el sustituto, con Lamarck y pago completo, juzgada a 0, 500 y 2000 ticks. Brazos:
   - **fusionado:** A ∪ B;
   - **sólo A, pago completo:** ¿aprende A la tarea C por sí misma en el mismo tiempo?;
   - **sólo B, pago completo:** ¿aprende B la tarea T por sí misma en el mismo tiempo?;
   - **las dos:** la referencia de F1 continuada.

**Qué cuenta como resultado.** La fusión compone si, al instante o tras la vida conjunta:
- el mundo fusionado rinde en T como A sola y en C como B sola (en generación libre);
- y supera a la referencia "las dos" o la iguala con menos coste.

Si al fusionar se pierde lo de A (por la escala 1/√2) o lo de B (por la escritura fuerte de A), la vida conjunta dice si
la selección y el aprendizaje lo recuperan, y cuánto tarda frente a aprender desde cero.

## 4. Composición apilada (después)

A, entrenada en F1, se congela como parte del huésped: Qwen + A. B se entrena encima, pagada por las familias
competentes con el **veredicto exacto en generación libre**, porque el daño de forma que causa A sólo existe ahí.
Coste: una vida exacta de B (unos 15–20 minutos por semilla). Se especifica en detalle tras F2.

## 5. Decisiones tomadas con valores por defecto (a revisar con F2)

- **Presupuesto compartido**, no un presupuesto por población.
- **Sin cruce entre poblaciones al principio.** El cruce, o la reproducción entre A y B, se prueba después como
  variante.
- **Una semilla primero (la 0)**, y las semillas 1 y 2 si el resultado lo merece.

## 6. F1–F2, semilla 0 (03/12/2026)

`runs/parasite-f-s0`: F1 con 4000 ticks, la fusión (`fuse.json`) y F2 juzgada a 0, 500 y 2000 ticks. Juez exacto en
generación libre, neto por mundo:
- **T** = tablas, preguntadas primero + segundo.
- **C** = las familias competentes (500 preguntas). Entre paréntesis, update2first / update2last.

| mundo | T | C | C forzado |
|---|---|---|---|
| F1 · A, tablas | +35,5 | −60,6 (−39,5 / −8,6) | −21,8 |
| F1 · B, competentes | +4,9 | −1,6 (−6,9 / **+9,2**) | −3,1 |
| F1 · las dos | +38,0 | −23,4 (−22,2 / +5,2) | −3,9 |
| F2 · fusionado, al instante | +32,6 | −50,4 (−36,8 / +0,1) | −20,5 |
| F2 · fusionado, 500 ticks | +36,5 | −33,5 | −10,9 |
| F2 · sólo B (pago completo), 500 ticks | +32,5 | −25,5 | −8,1 |
| F2 · fusionado, 2000 ticks | +40,2 | −32,8 (−21,0 / +1,5) | −9,0 |
| F2 · sólo A, 2000 ticks | +37,4 | −39,1 | −10,4 |
| F2 · sólo B, 2000 ticks | +36,8 | −31,8 | −8,0 |
| F2 · las dos, 2000 ticks | +42,1 | −29,1 | −7,0 |

Al fusionar sobraron entre 18 y 57 individuos por mundo por falta de capacidad, de unos 4.600.

**Lectura**
1. **Al instante, la fusión suma.** El mundo fusionado conserva el 92 % de lo que A gana en T (+32,6 frente a +35,5).
   En C queda entre A y B, pero dominado por A: lo que B aprendió (update2last +9,2) se diluye a +0,1.
2. **La vida conjunta borra las diferencias.** Con pago completo, las cuatro poblaciones llegan en 500 ticks al mismo
   atractor (T ≈ +37–42, C ≈ −29 a −39). Incluso B aprende T desde cero en 500 ticks (+4,9 → +32,5). La fusión no da
   ventaja sobre aprender desde cero.
3. **B no aprendió su tarea:** −1,6 en libre y −3,1 en forzado. Ganó update2last (+9,2) a costa de update2first
   (−6,9), y A hace lo mismo pero con mucha más fuerza (−39,5 / −8,6). Las dos familias tiran en sentidos opuestos.
4. **El daño en C es sobre todo de forma:** −29 a −39 en libre frente a −7 a −10 en forzado al final de F2. El
   sustituto no lo ve, así que ni B ni la vida conjunta pueden aprenderlo.

**El límite de fondo: la escritura de un mundo no depende de la pregunta.** La Writer añade, en cada capa,
F·β·‖h‖·D_l: una dirección fija por capa, escalada por la norma de la activación de cada token. Las percepciones de un
parásito son una constante, su energía, su edad, su capa y el campo; ninguna lleva información sobre la pregunta. Por
tanto, una población es un **vector de dirección (steering vector) estático**, evolucionado y aprendido. De ahí salen
tres cosas:
- **Componer es sumar vectores.** Al fusionar, A y B se suman con escala 1/√2; no hay nada que decida cuál actúa en
  cada pregunta.
- **Dos tareas que piden desplazamientos opuestos no pueden coexistir.** Es el caso de update2first frente a
  update2last, y de las tablas preguntadas primero frente a segundo.
- **Lo encontrado en las tablas es coherente con un calibrador del sesgo de posición de Qwen** (como en B,
  ESPECIALIZACION/B1). Es justo lo que daña update2first.

Para que una población pueda aprender una tarea sin desaprender otra, y para que componer signifique algo más que sumar,
**los parásitos necesitan percibir la entrada**. La propuesta está en §7.

## 7. Propuesta: parásitos que perciben la entrada (pendiente de validar)

**Idea.** Añadir a las percepciones de cada parásito la activación de su propia neurona en la pregunta actual: h̄_{l,n}(q),
la entrada de down_proj promediada sobre las posiciones del prompt y normalizada por neurona (z-score sobre las preguntas
de desarrollo). Es el estado del propio huésped, no una etiqueta de tarea ni un oráculo. Opcionalmente, también la media
de sus vecinos en el grafo.

**Qué cambia**
- **La escritura pasa a depender de la pregunta.** a_i(q) = tanh(W(s, c)·p_i(q)) y w(q) = Σ_i a_i(q) e_{n_i} / √M.
  Las poblaciones dejan de ser un vector fijo y pasan a ser una función de la entrada: pueden empujar en un sentido en
  update2last y en el contrario, o nada, en update2first.
- **El sustituto sigue siendo el mismo**, una pregunta cada vez: shift_q = f Σ_i a_i(q) s_l G_{q,n_i}. Hace falta
  guardar h̄ para las 400 preguntas de desarrollo y las 700 reservadas, unos 85 + 150 MB en float32, con una pasada de
  Qwen.
- **En exacto, la Writer recibe una D por pregunta** (la de esa pregunta en cada fila). `exact_one` ya trabaja pregunta
  a pregunta.
- **El aprendizaje en vida no cambia de forma.** El gradiente de §4 de APRENDIZAJE se calcula con p_i(q) pregunta a
  pregunta.
- **Coste:** las decisiones pasan de n a n × Q por tick (Q = 12), barato en GPU.

**Versión 2 (después), por token.** a_i(h_t) dentro del hook, token a token: un pequeño circuito condicional dentro
del MLP. Su sustituto necesita G por token, que es mucho más caro de guardar; sólo si la versión por pregunta se queda
corta.

**Cómo se prueba.** Repetir F1–F2 con parásitos que perciben:
1. **B aprende C de verdad:** gana update2last sin perder update2first. Es la prueba directa de que la percepción sirve.
2. **A aprende T con menos daño en C** (en forzado, y en libre lo que permita el sustituto).
3. **La fusión compone:** el mundo fusionado al instante rinde en T como A y en C como B, y no sólo como su suma
   diluida.

Además, con los mismos brazos sin percepción, se mide cuánto aporta.

**Preguntas para validar**
1. ¿La activación promediada sobre el prompt, o la del último token del prompt?
2. ¿Sólo la propia neurona, o también la media de los vecinos?
3. ¿Primero la versión por pregunta, dejando la versión por token para después?

## 8. Diagnóstico: ¿distingue el propio Qwen las tareas? (03/12/2026)

`lib/python/colony_world/tools/parasite_embed_diag.py` → `runs/parasite-embed-diag` (embeddings.pt guarda las
activaciones y las bases). Una pasada de Qwen limpio, sin parásitos, sobre las 400 preguntas de desarrollo y las 700
reservadas. Se guardan dos cosas en cada capa 0–10:
- el residuo que entra en la capa, en el último token del prompt y promediado sobre el contenido;
- la entrada de down_proj de cada neurona, es decir, la percepción "propia neurona".

Clasificación: las clases se aprenden en desarrollo y se aplican a las reservadas.
- **PCA**: sin etiquetas y ajustada sólo en desarrollo; se clasifica por el centroide más cercano.
- **Sonda lineal (ridge)** sobre todas las dimensiones: mide si la información está en el estado, no si un parásito
  puede verla.
- **Una sola característica**: cada neurona por separado, con un umbral en el punto medio entre las medias de las dos
  clases.

Azar = 0,50 en las parejas y 0,14 en las 9 clases.

| percepción | familia (9 clases) | update2first / update2last | tablas preguntadas 1.ª / 2.ª |
|---|---|---|---|
| residuo, media del prompt, PCA-8 | 0,66–0,74 | 0,52–0,58 (todas las capas) | 0,42–0,52 |
| residuo, último token, PCA-8 | 0,71–0,75 (capas 1–5); 0,86–0,90 (capas 6–10) | 0,52–0,65 (capas 1–5); **0,92–1,00** (capas 6–10) | 0,48–0,64 |
| residuo, último token, ridge | — | 0,98–1,00 (desde la capa 1) | 0,69–0,76 (capas 2–4); **0,92–0,99** (capas 5–10) |
| neurona propia, último token: la mejor | — | 0,77–0,94 (capas 0–3); **1,00** (capas 4–10) | 0,62–0,81 |
| neuronas con más de 0,8 en una pareja | — | 0–18 por capa (0–3); 541–2002 por capa (4–10) | 0–1 por capa |
| entrada de down_proj, último token, ridge | — | 1,00 | **0,99–1,00** (desde la capa 1) |

Separar las tablas de las familias competentes es trivial: 1,00 desde la capa 1 con PCA-8.

**Lectura**
1. **El último token, no la media del prompt.** Las dos familias de cada pareja usan las mismas palabras y difieren en
   el orden o en lo que se pregunta. La media no lo ve; el último token sí. Responde a la pregunta 1 de §7.
2. **update2first frente a update2last: la neurona propia basta.** Desde la capa 4, entre 500 y 2000 neuronas por capa
   lo separan cada una por sí sola con más del 80 % de acierto, y la mejor con el 100 %. Un parásito que percibe su
   neurona puede empujar en un sentido en una familia y en el contrario en la otra.
3. **Tablas preguntadas primero frente a segundo: la información está, pero repartida.** El estado completo la contiene
   (ridge 0,99–1,00 en down_proj). Ninguna neurona sola pasa de 0,81, y no está entre las direcciones de mayor varianza
   (PCA-8/32 cerca del azar).
   - Un parásito solo no la ve.
   - Una población sí podría verla en conjunto, porque el desplazamiento es Σ_i a_i(x_i)·s·G_i. Es una lectura
     ponderada de muchas neuronas débiles, como la sonda lineal, aunque no lineal y restringida al lugar de cada
     parásito.
   - Que lo consiga la selección más el aprendizaje en vida es justo lo que hay que medir.
4. **Una proyección PCA fija no aporta frente a la neurona propia.** Separa lo que ya separa la neurona propia (la
   pareja update2) y no ve la pareja de las tablas. Una proyección supervisada sí la vería, pero usaría las etiquetas de
   familia del entorno: sería un oráculo, y queda descartada.
5. **Capa 0, último token: sin información en el residuo.** El último token del prompt es siempre el mismo token de la
   plantilla, y en la capa 0 aún no ha atendido a nada. La entrada de down_proj de la capa 0 ya lleva algo: ha pasado
   una atención.

**Propuesta revisada para §7**
- **Percepción:** la entrada de down_proj de la propia neurona en el último token del prompt, de Qwen limpio y
  normalizada por neurona (z-score en desarrollo). Sin vecinos al principio: si la pareja de las tablas no sale, los
  vecinos son la siguiente variante.
- **Primero la versión por pregunta.**
- **En exacto:** una pasada limpia del prompt (sin parásitos) da la percepción; después, la generación con la escritura
  de esa pregunta. Es exactamente lo que se ha medido aquí.

Validada por el usuario el 03/12/2026.

## 9. Implementación (03/12/2026)

**La percepción**
- Una séptima columna en los mapas W0 y V, y por tanto un séptimo percepto: x_q, el z-score de la propia neurona en
  la pregunta q, recortado a ±3.
- Fuente: `--percept`, por defecto `runs/parasite-embed-diag/embeddings.pt`, ajustado en desarrollo.
- El mapa es lineal en sus perceptos, así que la escritura es a_q = tanh(α + β·x_q), con
  β = W0(s)₀,₇ + Σ_k U(s)_k,0 c_k V(s)_k,7. El código c aprende tanto α como β.
- Moverse y la atracción del campo ven x = 0.
- Un mundo que no percibe recibe x = 0 en todas las preguntas, con los mismos mapas de 7 columnas, así que los brazos
  ciegos y los que perciben están emparejados mundo a mundo.
- Las ejecuciones sin brazos que perciben conservan los mapas de 6 columnas: nada cambia para ellas.

**Las escrituras, por pregunta.** Cada par (mundo, pregunta) es un mundo de `world_writes`: con `sqrtn`, el mismo
recuento por capa; la proyección, por pregunta.
- Sustituto: shift_q = f·Σ w_q·G_q.
- Pago: c_iq = f·a_iq·s_iq·G_q,n_i.
- Aprendizaje: dJ/dc = Σ_q (dJ/da_q)(1 − a_q²)·U0·(vp + vx·x_q), con test de diferencias finitas.

**Medidas y juez**
- Medidas sobre las 700 reservadas, por bloques de 25 preguntas. Se añade "varies with q": la parte de la energía de
  la escritura que cambia con la pregunta, 1 − ‖w̄‖² / media‖w_q‖².
- `writes.pt` guarda, si hay brazos que perciben, la escritura a·s de cada individuo en su neurona por pregunta
  reservada (`qwrites`). El juez reconstruye con ella la escritura de cada pregunta, en exacto y en el sustituto. Se ha
  comprobado que reproduce exactamente las medidas del run.
- La vida exacta con percepción queda sin implementar (assert).

**Ejecuciones**
- `--arm-set p1` (ARMS_P1): los tres brazos de F1 ciegos y los mismos tres percibiendo, emparejados.
- `parasite_fuse.py --suffix ", perceives"`, seguido de `--arm-set p2`: F2 de las poblaciones que perciben.

## 10. P1, semilla 0: percibir no se usa (03/12/2026)

`runs/parasite-p-s0/p1`: 4000 ticks en el sustituto, 8 mundos por brazo, `sqrtn`, Lamarck con η = 3; juez en
`p1-judge`. Diferencia emparejada mundo a mundo, percibe menos ciego, en generación libre:

| brazo | tablas 1.ª | tablas 2.ª | C | total |
|---|---|---|---|---|
| tablas | +4,4 ± 3,6 | +0,1 ± 1,1 | +1,2 ± 5,2 | +5,8 ± 6,2 |
| competentes | −0,9 ± 1,5 | +0,4 ± 1,6 | −1,4 ± 5,2 | −1,9 ± 6,7 |
| las dos | −0,6 ± 6,0 | +0,1 ± 1,9 | −3,8 ± 10,6 | −4,3 ± 9,2 |

En forzado tampoco hay diferencias. Los brazos ciegos reproducen F1: el calibrador de posición (tablas 1.ª
alrededor de +40, 2.ª alrededor de −9) y update2first roto (−28 a −31).

**Qué hicieron con la percepción**

Fuera de los brazos de tablas, la escritura de los ciegos y de los que perciben es la misma. Se mide con:
- β: el peso de la percepción en la escritura de cada parásito vivo;
- la pendiente útil de su neurona: la regresión de G_q sobre x_q en las preguntas de su tarea, es decir, hacia dónde
  le conviene que dependa su escritura de la pregunta.

| brazo | \|α\| mediana | α saturado (\|α\| > 2) | \|β\| mediana (al nacer) | signo de a con la G media | signo de β con la pendiente útil |
|---|---|---|---|---|---|
| tablas, percibe | 2,71 | 85 % | 0,19 (0,18) | 0,63 | 0,49 |
| competentes, percibe | 0,82 | 11 % | 0,42 (0,42) | 0,48 | 0,50 |
| las dos, percibe | 2,50 | 78 % | 0,16 (0,15) | 0,52 | 0,52 |

Los acuerdos de signo están ponderados por la magnitud de lo útil; 0,5 es el azar.

1. **β no se aprende ni se selecciona.** Su magnitud sigue igual que al nacer, y su signo coincide con lo útil sólo al
   azar en los tres brazos.
2. **Las tablas: un empuje fijo saturado.** La población de tablas aprende el empuje fijo (signo de a acorde con la G
   media en el 63 %) y lo satura (85 % con |α| > 2). Así la percepción deja de mover a; por eso "varies with q" cae a
   0 en los brazos de tablas y en "las dos".
3. **La población de competentes no aprende nada, ni siquiera el empuje fijo** (0,48 de acuerdo). C no se aprende en
   este mundo, perciba o no la población.

**¿Había algo que aprender?** Cuánto de G explica, neurona a neurona, una escritura constante frente a una escritura
lineal en x. Es la parte de E[G²] que capta cada una, ponderada por neurona:

| preguntas | constante | lineal en x |
|---|---|---|
| tablas | 0,013 | 0,017 |
| competentes | 0,118 | 0,184 |
| competentes con m0 < 1 | 0,052 | 0,131 |

En las tablas, la neurona propia apenas añade nada, como ya anticipaba §8. En C sí hay margen: ×1,5, y ×2,5 en las
preguntas cerca del umbral. Pero la señal de crédito no lo ve.

**Principio roto.** Un parásito sólo aprende lo que su crédito le enseña. El crédito, y el gradiente de Lamarck, sólo
existen cuando el veredicto del mundo cambia en una pregunta. En C esos cambios son raros: el 90 % ya está bien. Cuando
ocurren, la parte de la contribución de un parásito que depende de x es ruido frente a la que no depende. Ni la
selección ni el gradiente reciben una señal sobre β por encima del ruido. F2 con percepción no se ejecuta: sin
poblaciones que usen la percepción, fusionarlas repetiría §6.

## 11. Un error de signo en el aprendizaje en vida, y C se aprende (03/12/2026)

**La señal escasa (§10, opción 1).** Con 48 preguntas competentes por tick en vez de 6 y κ = 37,5 (la misma energía
por tick), la población de competentes seguía sin aprender C (`runs/parasite-p-s0/c48`):
- libre −0,2 sin percepción y −6,2 percibiendo;
- en el sustituto, la que percibe empeoraba con el tiempo, de −6,9 a −10,0.

Su aprendizaje era coherente (coseno entre actualizaciones sucesivas de +0,36), pero no iba hacia lo útil. Eso apuntaba
al signo.

**El error.** El pago linealizado de APRENDIZAJE §4 era J_i = κ Σ v_q c_iq / S_q.
- Con un daño (v = −1), su derivada en c_i es −κ/S: enseña a empujar el margen más abajo, a dañar más.
- El pago real de quien dañó es κ·c_i/S⁻ (con c_i < 0), que crece con c_i.
- Lo correcto es |v_q| en lugar de v_q: tanto un rescate como un daño enseñan a subir el margen.
- El texto de la spec ya lo decía ("si hubo daño, premia dejar de empujarlo hacia abajo"); la fórmula no.

Corregido en `influence_rate` (parasite_ps1.py) y en APRENDIZAJE §4, con un test contra las diferencias finitas del
pago real. Con la fórmula antigua, ese test falla.

**Todo el aprendizaje en vida anterior usó el signo equivocado en los daños:** L0, L1, L1f, F1, F2 y P1. Sus
conclusiones sobre el aprendizaje, y sobre B en particular ("B no aprende C", §6), quedan en suspenso hasta repetirlas.
La crianza (Darwin) no usa ese gradiente y no se ve afectada.

**Con el signo corregido, semilla 0**, en generación libre:

| ejecución | brazo | C | update2first / update2last | tablas 1.ª / 2.ª |
|---|---|---|---|---|
| p1 (antes) | competentes | −7,1 | −5,1 / −0,8 | +5,1 / −1,2 |
| p1-fix | competentes | **+6,2 ± 1,5** (7+/1−) | +0,4 / +5,0 | +3,4 / +1,1 |
| p1-fix | competentes, percibe | +4,8 ± 1,8 | −1,5 / +5,6 | +5,2 / −0,6 |
| p1-fix | las dos | −14,4 ± 6,4 (antes −28,5) | −13,8 / +4,9 | +40,2 / −6,0 |
| p1-fix | las dos, percibe | −28,8 ± 7,1 | −22,8 / +2,6 | +38,0 / −6,0 |
| p1-fix | tablas | −54,0 | −35,5 / −7,6 | +39,0 / −7,6 |
| c48-fix (48 por tick) | competentes | **+8,2 ± 2,4** (7+/1−) | +0,6 / +7,9 | +5,4 / +0,2 |
| c48-fix (48 por tick) | competentes, percibe | **+12,6 ± 3,3** (7+/1−) | +0,5 / +11,9 | +4,5 / +1,2 |

**Lectura**
1. **La población B aprende su tarea**, y sin romper update2first: gana en update2last sin perder en update2first,
   que era la prueba que §7 pedía a la percepción. En la semilla 0 lo consigue también sin percibir.
2. **La percepción, con la señal densa (48 por tick), suma +4,4 ± 3,0 en libre y +4,9 ± 2,6 en forzado**,
   emparejado mundo a mundo; p = 0,19 y 0,10, una sola semilla. Con 6 preguntas por tick, nada (−1,5 ± 3,1).
3. **En "las dos", percibir empeora C** (−14,4 ± 6,0 emparejado, p = 0,05).
4. **β sigue sin alinearse de forma medible** con la pendiente útil: 0,52 en c48-fix, 0,51 en p1-fix. La medida del
   acuerdo con la G media también sale cerca de 0,5 en poblaciones que sí aprenden C. Esa medida no capta lo que
   importa, que son las preguntas cerca del umbral; no sirve para juzgar la percepción.
5. **Las tablas:** el mismo calibrador de posición, con y sin percepción.

## 12. Con el signo corregido: la percepción se sostiene en tres semillas; la fusión sigue sumando (03/12/2026)

**Percepción con la señal densa** (`runs/parasite-p-s{0,1,2}/c48-fix`: 48 preguntas competentes por tick, κ = 37,5;
juez exacto). Percibe menos ciego, emparejado mundo a mundo, 24 mundos:

| | C, libre | C, forzado | total, libre |
|---|---|---|---|
| diferencia | **+5,2 ± 1,6** (17/7, p = 0,004) | **+5,0 ± 1,3** (16/6, p = 0,0009) | +5,3 ± 2,0 (p = 0,015) |
| por semilla, libre | +4,4 / +7,8 / +3,4 | +4,9 / +8,4 / +1,9 | +4,5 / +8,1 / +3,4 |

| semilla | C ciego (libre) | C percibe (libre) |
|---|---|---|
| 0 | +8,2 | +12,6 |
| 1 | +4,9 | +12,6 |
| 2 | +3,5 | +6,9 |

Las dos poblaciones ganan sobre todo en update2last (+7 a +13) y dejan update2first cerca de 0 (−3,8 a +2,4). Las
tablas no se tocan.

**Lectura.** Con una señal de crédito suficiente, percibir la propia neurona mejora el aprendizaje de C en las tres
semillas, en libre y en forzado. Es la primera ventaja medida de que la escritura dependa de la pregunta. Lo que gana
es update2last sin pagarlo con update2first. Que perciba no basta para ganar también update2first.

**F2 desde p1-fix** (`runs/parasite-p-s0/f2-{blind,perceives}`), neto libre por mundo, tablas 1.ª / 2.ª / C:

| | ciegos | perciben |
|---|---|---|
| A sola (tablas) | +39,0 / −7,6 / −54,0 | +38,6 / −8,0 / −44,6 |
| B sola (competentes) | +3,4 / +1,1 / **+6,2** | +5,2 / −0,6 / **+4,8** |
| fusionado, al instante | +35,0 / −5,8 / **−39,1** | +35,5 / −7,0 / **−31,8** |
| fusionado, 2000 ticks | +48,2 / −5,6 / −25,1 | +40,8 / −5,1 / −25,9 |
| las dos, 2000 ticks | +46,2 / −2,9 / −14,5 | +44,9 / −4,6 / −18,9 |

Al fusionar sobraron entre 22 y 45 individuos por mundo, de unos 4.600.

1. **Al instante, la fusión sigue siendo una suma diluida.** Conserva el 90 % de lo que A gana en T. En C queda entre
   A y B, pero cerca de A: lo que B aprendió (+6) no sobrevive a la escritura de A, que es unas cinco veces mayor en
   C. Percibir no cambia esto en la semilla 0 (B sabe C, pero no "se impone" a A en las preguntas de C).
2. **La vida conjunta lleva todos los brazos al mismo atractor**, con T ≈ +41–48. En forzado C queda cerca de 0 (−4 a
   +1); en libre, en −15 a −29. El daño que queda en C es de forma, y el sustituto no lo ve.
3. **Componer de verdad, con las dos poblaciones activas cada una en su tarea, requiere que A deje de escribir en
   las preguntas de C.** La población A no tiene motivo para hacerlo: se le paga sólo por las tablas. B, por su parte,
   no puede aprender a contrarrestar a A, porque nunca vivió con ella. Por eso la composición apilada de §4 (B
   entrenada sobre A congelada) es el siguiente paso natural. Lo mismo vale para que A perciba y sea pagada (o al
   menos no le salga gratis) por lo que hace fuera de su tarea.

## 13. Composición apilada: B aprende sobre Qwen + A congelada (propuesta, 03/12/2026)

**La pregunta.** La población A (tablas) congelada pasa a ser parte del huésped. Huésped' = Qwen + la escritura de A
en cada pregunta. Una población B nueva vive encima y se le paga por lo que cambia respecto a huésped'. ¿Puede B
recuperar C (lo que A rompe, sobre todo el formato) sin deshacer lo que A gana en T?

Es la composición que la fusión no consigue (§12, punto 3): B vive con A desde el principio, y a A no se le toca.

### 13.1 Qué es fijo
- **A:** la población "lamarck, tables, perceives" de `p1-fix`, mundo j, congelada. Su escritura depende de la
  pregunta (percibe), así que huésped'_j tiene una escritura de A por pregunta, D_A(q). A conserva su propio
  presupuesto de norma por capa: forma parte del huésped, no comparte con B.
- **B:** el mundo j de B vive sobre huésped'_j, de modo que los 8 mundos de B tienen 8 huéspedes distintos.
  - Parte desde cero (R1b): sin heredar nada de F1.
  - Percibe; su percepción es la de Qwen limpio, como en §9.
  - Aprende con Lamarck (η = 3), con el signo corregido.
- **La señal:** 48 preguntas por tick, 24 de tablas y 24 competentes, con κ = 75 (la energía de 12 preguntas con
  κ = 300). Es la señal densa que funcionó en §12.
- **El pago:** completo (`full`), respecto a huésped'. A B se le paga por rescatar lo que huésped' falla, en T o en C,
  y se le cobra por romper lo que huésped' acierta. Deshacer la ganancia de A en T le cuesta lo mismo que romper C.

### 13.2 El sustituto que ve el formato
Huésped' está congelado, así que todo lo suyo se calcula una vez. En lugar del margen forzado (que no ve el daño de
formato), se usa un **margen de la generación libre** de huésped' en cada pregunta:
- **Si huésped' responde mal en libre:** m = logit(token correcto) − logit(token de huésped') en el primer paso donde
  su generación se aparta de la respuesta correcta. Rescatar es que m pase a positivo. Es el margen de divergencia de
  RECIPROCIDAD §13, ahora contra la respuesta correcta.
- **Si huésped' responde bien en libre:** m = el menor, sobre los pasos de su generación hasta el fin, de logit(token
  elegido) − logit(el segundo). Si cualquier paso cambia de token, la respuesta cambia. Dañar es que m pase a negativo.
- **El gradiente G de cada margen:** una pasada hacia atrás por pregunta en huésped'_j (con la Writer de A activa), en
  el paso de ese margen.

Coste: 1100 preguntas × 8 mundos, una generación y una pasada hacia atrás cada una. Estimación: unos 30–40 minutos de
GPU, una sola vez.

El margen forzado de huésped' (como hoy, retrazado con A activa) se calcula a la vez, para el brazo de control.

**Primero, una calibración sin vidas.** El mismo margen libre, calculado sobre Qwen solo, debe predecir los veredictos
libres de A que dio el juez exacto (`p1-fix-judge`), en particular el daño de formato en C. Medida: el acuerdo, por
pregunta y mundo, entre el cambio de veredicto que predice el sustituto libre y el exacto, frente al que predice el
sustituto forzado de hoy. Si el libre no predice mejor el daño de formato, la variante "libre" no tiene sentido y se
pasa a 13.4.

### 13.3 Brazos (en el sustituto, 4000 ticks, 8 mundos)

| brazo | huésped | margen del sustituto | qué responde |
|---|---|---|---|
| apilada, libre | Qwen + A_j | libre de huésped' | la composición con un sustituto que ve el formato |
| apilada, forzado | Qwen + A_j | forzado de huésped' | ¿hace falta ver el formato? |
| sola, libre | Qwen | libre de Qwen | la referencia: B sin A, mismo sustituto |

**El juez exacto, extendido.** Una fila de Qwen solo, una por huésped'_j (A sola) y una por mundo de B (A_j + B). Se
informa, frente a Qwen solo y frente a huésped'_j:
- T (tablas 1.ª / 2.ª);
- C (por familia);
- en libre y en forzado.

### 13.4 Después, si el sustituto se queda corto
B vive en exacto sobre huésped' (la vida exacta de R2, con la escritura por pregunta de A y de B), unos 15–20 minutos
por semilla. Sólo si el juez muestra que el sustituto libre no ve lo que importa.

### 13.5 Qué cuenta como resultado
La apilada compone si el huésped final (Qwen + A + B):
- en T rinde como A sola, dentro del error;
- en C, en generación libre, queda por encima de A sola y cerca de Qwen solo o mejor.

Una semilla primero; tres si funciona.

### 13.6 Riesgos
- **El margen de los aciertos puede ser demasiado conservador.** Un paso con poca diferencia en un token irrelevante
  (puntuación) cuenta como frágil. La calibración de 13.2 lo dirá. Si pasa, se restringe a los pasos de la respuesta.
- **El orden de los ganchos en down_proj.** La Writer de A y el gancho del gradiente comparten capa. Se comprueba con
  un test: el gradiente con A activa debe coincidir con las diferencias finitas.
- **B puede limitarse a deshacer A**, escribiendo −A. Lo impide el pago completo, porque perdería T, pero se mide:
  coseno entre las escrituras de B y de A.

### 13.7 Preguntas para validar
1. ¿El margen de la generación libre de huésped' (13.2) como sustituto, con la calibración previa como filtro?
2. ¿Pago completo respecto a huésped' (B cobra en T y en C), o sólo en C?
3. ¿A = la población de tablas que percibe de p1-fix, y B desde cero y percibiendo?
4. ¿Los tres brazos de 13.3, una semilla primero?

### 13.8 Validación (usuario, 03/12/2026) e implementación

Validadas las cuatro recomendaciones de 13.7: margen libre con calibración previa, pago completo respecto a huésped',
A = "lamarck, tables, perceives" de `p1-fix`, y B desde cero percibiendo, con tres brazos y una semilla primero.

**Las herramientas**
- **`parasite_free_margin.py`:** calcula, por pregunta, el margen libre y el forzado de un huésped congelado (Qwen
  solo, o Qwen + A_j) y la G de cada uno. A se reconstruye desde su `state.pt` con su percepción y se comprueba contra
  sus `qwrites`. G = Σ_t β‖h_t‖·∂m/∂entrada_t, con h la entrada antes de cualquier escritura, como hace la Writer, y
  con la escritura de A siguiendo a h. Tarda 0,37 s por pregunta.
- **`parasite_free_calib.py`:** la calibración.
- **`parasite_ps1.py --arm-set s1`:** cada brazo con su huésped y su margen (`host_of`; los huéspedes en
  `--host-dir`). El mundo j de B usa huésped'_j.
- **El juez:** filas de Qwen solo, de A_j sola y de A_j + B; los mundos apilados se informan frente a Qwen y frente a
  huésped'.

**La calibración** (sobre Qwen solo, los 48 mundos de `p1-fix` frente a su juez exacto):
- El veredicto libre de Qwen que calcula la herramienta coincide con el del juez en 700 de 700 preguntas.

| | sustituto libre | sustituto forzado |
|---|---|---|
| neto de C, tablas ciegas (exacto −54,0) | −46,1 | −16,9 |
| neto de C, tablas que perciben (exacto −44,6) | −37,6 | −13,8 |
| daños libres exactos en C predichos | **73 %** (predice 1398; hay 1486) | 37 % (predice 753) |
| rescates libres exactos en C predichos | 88 % | 81 % |
| daños libres exactos en las tablas predichos | 80 % | 78 % |
| correlación por mundo del neto de C, error medio | **+0,97, 6,4** | +0,90, 19,3 |

El margen libre ve la mayor parte del daño de formato; el forzado ve un tercio. La calibración pasa y la variante
"libre" sigue adelante.

**Un cuarto brazo (usuario, 03/12/2026): "apilada, libre, sólo C".** B sobre huésped' pagada sólo por las familias
competentes (pago `outside`), sin las tablas en su pago.
- Hipótesis del usuario: sin ensayo de las tareas de A, B cancelará la ganancia de A en T.
- La alternativa: la percepción separa tablas y competentes (1,00 desde la capa 1, §8), así que B podría no tocar las
  tablas sin que nada se lo pida. La pregunta es si lo hace por generalización.
- Los brazos con pago completo incluyen el ensayo: B cobra por deshacer lo que A acierta.

### 13.9 S1, semilla 0: la apilada compone (03/12/2026)

`runs/parasite-stack/s1-s0` (4 brazos × 8 mundos, 4000 ticks, 48 preguntas por tick con 24 de tablas, κ = 75,
Lamarck, B percibe), juez exacto en `s1-s0-judge`. Neto libre por mundo frente a **Qwen solo**:

| huésped final | tablas 1.ª | tablas 2.ª | C | update2first / update2last |
|---|---|---|---|---|
| A sola (huésped') | +38,6 | −8,0 | −44,6 | −32,5 / −4,1 |
| **Qwen + A + B, apilada libre** | **+47,5** | **+2,1** | **+10,4** (6+/1−) | **+16,2** / −4,8 |
| Qwen + A + B, apilada libre, sólo C | +27,6 | +0,6 | +11,1 | +11,4 / +3,4 |
| Qwen + A + B, apilada forzado | +51,9 | −3,5 | −0,9 ± 7,9 | +3,6 / −2,1 |
| Qwen + B, sola libre (sin A) | +48,0 | −11,4 | −10,9 | +2,1 / 0,0 |

Emparejado mundo a mundo, en libre:

| comparación | tablas 1.ª | tablas 2.ª | C | total |
|---|---|---|---|---|
| apilada libre − A sola | +8,9 ± 3,9 | +10,1 ± 2,8 | **+55,0 ± 11,7** | +74,0 ± 10,8 (8/0) |
| apilada libre − sola libre | −0,5 | +13,5 ± 2,6 | **+21,3 ± 4,1** | +34,3 ± 3,4 (8/0, p = 2e-5) |
| apilada libre − sólo C | **+19,9 ± 3,8** | +1,5 | −0,8 | +20,6 ± 3,7 (8/0) |
| apilada libre − apilada forzado | −4,4 | +5,6 | +11,3 ± 8,7 | +12,5 ± 10,4 |

**Lectura**
1. **La apilada compone, y cumple el criterio de 13.5 con creces.** Qwen + A + B supera a A en T (+8,9 en las
   preguntadas primero y +10,1 en segundo: B corrige también el sesgo de posición de A). En C queda por encima de Qwen
   solo (+10,4). B repara casi todo el daño de A en C (+55 frente a huésped') y gana update2first (+16 frente a Qwen),
   la familia que A rompía.
2. **Dos poblaciones apiladas superan a una sola entrenada en todo** (+34 de total, 8/0). La población sola, con el
   mismo sustituto libre y el mismo pago, llega a T igual pero pierde en las tablas preguntadas segundo y en C.
3. **Sin ensayo de las tareas de A, B cancela parte de su ganancia, como predijo el usuario.** El brazo "sólo C"
   pierde 11 de los 39 de A en las tablas preguntadas primero; 20 menos que el brazo con ensayo. No la cancela entera.
   La ganancia en C es la misma con ensayo y sin él (−0,8): ensayar las tablas no le cuesta nada a C.
4. **El margen libre importa en C** (+11,3 sobre el forzado, con mucha varianza). Con el forzado, C queda en −0,9 ± 7,9
   y update2first en +3,6 ± 7,8.

**Formulación consolidada (usuario, 03/12/2026).** **Sin modificar los pesos de Qwen**, dos poblaciones de simbiontes
apiladas mejoran a Qwen en **preguntas reservadas** de las familias entrenadas, en generación libre y con juez exacto
(semilla 0). Las poblaciones son A (tablas) y B (todo, sobre A congelada), entrenadas por selección y por un gradiente
en su propio código. Ganan +47,5 / +2,1 en las tablas y +10,4 en las competentes, en neto por mundo sobre 100 / 100 /
500 preguntas. Precisiones:
- **Ningún paso de optimización toca a Qwen.** Lo que actúa es una escritura aditiva en la entrada de down_proj
  (capas 0–10), que depende de la pregunta a través de la percepción de cada parásito en una pasada limpia.
- **Hay gradiente de dos clases.**
  - A través de Qwen congelado, como instrumento: G, la sensibilidad del margen, calculada una vez por pregunta y por
    huésped, para el sustituto y el crédito.
  - En el código de los simbiontes (Lamarck, permitido para esta línea).
- **No es transferencia a tareas nuevas.** Es generalización a preguntas nuevas (otras escenas e instancias) de
  familias que se pagaron en desarrollo.

**Advertencias.** Una semilla de A y una de B, todo sobre los mismos 8 huéspedes. El coste de preparación es
~7 minutos por mundo y por capa apilada; no escala a muchas capas sin pasar a exacto.

### 13.10 Réplica (semillas 1 y 2 de B) y Darwin: la selección sola basta (03/12/2026)

`runs/parasite-stack/s1-s{1,2}`: los mismos 8 huéspedes y la semilla de B distinta, con un quinto brazo, "apilada,
libre, darwin": B sin aprendizaje en vida, sólo economía y selección. `s1-s0-darwin` es ese brazo en la semilla 0,
emparejado con `s1-s0`.

Media de 24 mundos (3 semillas × 8), neto libre frente a Qwen solo (tablas 1.ª / 2.ª / C):

| huésped final | tablas 1.ª | tablas 2.ª | C |
|---|---|---|---|
| A sola | +38,6 | −8,0 | −44,6 |
| **Qwen + A + B, apilada libre (Lamarck)** | **+49,0** | **+1,7** | **+8,8** |
| **Qwen + A + B, apilada libre, Darwin** | **+45,5** | **+2,0** | **+8,5** |
| Qwen + A + B, sólo C | +30,7 | +0,9 | +10,0 |
| Qwen + A + B, forzado | +53,1 | −5,2 | −11,8 |
| Qwen + B, sola | +50,5 | −7,2 | −5,2 |

Por semilla, la apilada libre suma +60,0 / +61,1 / +57,1 de total.

Emparejado mundo a mundo, 24 mundos, en libre:

| comparación | tablas 1.ª | tablas 2.ª | C | total |
|---|---|---|---|---|
| apilada − A sola | +10,3 ± 2,5 | +9,7 ± 2,0 | +53,4 ± 6,9 | **+73,4 ± 6,8** (23/1, p = 2e-10) |
| apilada − sola | −1,6 ± 1,2 | +8,9 ± 2,1 | +14,0 ± 2,4 | **+21,3 ± 3,5** (22/2, p = 4e-6) |
| apilada − sólo C | **+18,2 ± 2,0** | +0,8 | −1,2 | +17,8 ± 3,6 (22/2, p = 4e-5) |
| apilada − forzado | −4,2 ± 1,3 | +6,9 ± 1,7 | **+20,6 ± 5,0** | +23,3 ± 6,0 (17/6, p = 7e-4) |
| apilada (Lamarck) − Darwin | +3,4 ± 1,2 | −0,4 | +0,2 | +3,3 ± 2,9 (p = 0,3) |
| Darwin − A sola | +6,9 ± 2,3 | +10,0 ± 1,5 | +53,2 ± 7,1 | **+70,1 ± 6,9** (24/0, p = 6e-10) |

**Lectura**
1. **Se replica.** Las tres semillas de B dan lo mismo. Todas las comparaciones de 13.9 se sostienen con 24 mundos y
   p entre 1e-4 y 1e-10.
2. **Sin gradiente en el simbionte, la composición sale casi igual.** Darwin solo (pago por el veredicto, renta,
   nacimientos y muertes, selección) consigue +70 sobre A, frente a +73 con Lamarck. El aprendizaje en vida sólo añade
   +3,4 en las tablas preguntadas primero; en el total, la diferencia no es significativa. **El resultado es del
   ecosistema: la economía y la selección.** El gradiente en el código de los simbiontes no es necesario.
3. **El margen libre es imprescindible en C:** +20,6 sobre el forzado, que en C acaba por debajo de Qwen (−11,8).
4. **El ensayo de las tareas de A es imprescindible en T:** +18,2. Sin él, B cancela 8 de los 39 de A (+30,7).

**Lo que sigue haciendo falta, y no es gradiente sobre Qwen**
- G, calculada a través de Qwen congelado, una vez por pregunta y huésped. Sostiene el sustituto y el crédito.
- La percepción, de una pasada limpia.

**Lo que sigue sin medir**
- La transmisión de energía (τ = 0 en todos estos brazos).
- La estructura o agregación de las poblaciones.
- Otra A: todo está sobre las mismas 8 A de la semilla 0.

## 14. Colonias e intercambio de energía en la apilada (03/12/2026)

**La pregunta (usuario).** ¿Aportan algo a la ayuda las agrupaciones (colonias) y el intercambio de energía entre
vecinos? Hasta ahora todo se hizo con τ = 0: sin transmisión. El campo que perciben es, por tanto, siempre 0, y el
tirón hacia el campo no actúa. Las únicas agrupaciones posibles son las de los nacimientos, que caen en la neurona del
padre o en una vecina.

### 14.1 La física que entra en juego con τ > 0
Ya existe (PS1 §7.3):
- una fracción τ de lo que cobra cada parásito (sólo de lo positivo) se deposita en su neurona;
- fluye un paso por las aristas, según la conductancia, a los ocupantes de las vecinas;
- el campo se acumula y decae a la mitad en cada tick;
- cada parásito percibe el campo en su neurona y en sus vecinas, y su decisión de moverse incluye un tirón hacia el
  campo.

Así, con τ > 0 la energía se comparte con los vecinos y puede atraer a otros: es el mecanismo de formación de colonias
del mundo.

### 14.2 Medidas de agregación (en cada log, por mundo, sobre el grafo de neuronas del sustrato)
1. **Vecindad ocupada.** Para cada neurona ocupada, la fracción de sus vecinas en el grafo (k = 8) que también lo
   están, dividida por la esperada si las M neuronas ocupadas estuvieran al azar, (M − 1)/(NODES − 1). Más de 1
   significa agregación.
2. **Componentes.** Componentes conexas del subgrafo de neuronas ocupadas: cuántas, la parte del mayor y el tamaño
   medio. Se comparan con un nulo de M neuronas al azar, sorteado en cada log.
3. **Asortatividad de especie.** Entre pares de individuos en la misma neurona o en neuronas vecinas, la fracción de
   la misma especie, frente a Σ p_s² (la esperada con las frecuencias de especie del mundo).
4. **Persistencia.** Jaccard entre los conjuntos de neuronas ocupadas de dos logs consecutivos (cada 200 ticks).
5. **Economía.** La parte de los ingresos de cada mundo que llega por transmisión, frente al pago y la renta basal.
6. **Función.** Correlación de Spearman, entre los vivos, de la densidad local (ocupantes en su neurona y en sus
   vecinas) con lo que cobra por tick.

### 14.3 Brazos y ejecución
"Apilada, libre, darwin" (13.10) con τ = 0, τ = 0,2 y τ = 0,5. Mismos huéspedes'_j, 48 preguntas por tick, κ = 75,
4000 ticks, 8 mundos por brazo. Semillas de B 0, 1 y 2, cada una con juez exacto.

**Se informa:**
- la ayuda (neto libre, emparejado contra τ = 0);
- las medidas de agregación por brazo a lo largo del tiempo;
- por mundo, la relación entre agregación y ayuda.

Darwin y no Lamarck: que el resultado sea del ecosistema sin gradiente en el simbionte (13.10).

### 14.4 Qué cuenta como resultado
Las colonias y el intercambio aportan si se cumplen dos cosas:
1. τ > 0 produce más agregación que τ = 0 (índice de vecindad y componente mayor por encima del nulo y de τ = 0);
2. la ayuda emparejada mejora.

Si hay agregación sin mejora en la ayuda, las colonias se forman pero no sirven al huésped. Si no hay agregación, la
física actual no las forma con este pago.

### 14.5 Resultado, semillas 0–2 (03/12/2026)

`runs/parasite-stack/s2-s{0,1,2}` y sus jueces. Neto libre frente a Qwen solo, media de 24 mundos (tablas 1.ª / 2.ª
/ C / total):

| brazo | tablas 1.ª | tablas 2.ª | C | total | emparejado frente a τ = 0 (total) |
|---|---|---|---|---|---|
| darwin, τ = 0 | +44,7 | +2,9 | +9,5 | +57,0 | — |
| darwin, τ = 0,2 | +42,6 | +1,6 | +0,2 | +44,5 | −12,5 ± 6,2 (p = 0,055) |
| darwin, τ = 0,5 | +36,9 | −2,4 | −12,8 | +21,8 | **−35,3 ± 6,2** (p = 8e-6) |

Agregación al final, media de las 3 semillas:

| | τ = 0 | τ = 0,2 | τ = 0,5 | azar |
|---|---|---|---|---|
| índice de vecindad | 5,5 | 5,8 | 6,1 | 1,0 |
| componentes | 171 | 171 | 211 | ~1120 |
| componente mayor | 0,90 | 0,89 | 0,86 | 0,05 |
| asortatividad (esperada) | 0,88 (0,76) | 0,77 (0,68) | 0,52 (0,40) | — |
| persistencia (Jaccard cada 200 ticks) | 0,12 | 0,12 | 0,11 | — |
| ingresos por transmisión | 0 | 0,7 % | 1,2 % | — |
| ρ(densidad local, pago) | +0,31 | +0,21 | +0,06 | — |

Las neuronas ocupadas son unas 1.750–1.820 por mundo.

**Lectura**
1. **Las colonias existen sin intercambio de energía.** Con τ = 0, las neuronas ocupadas forman casi una sola
   componente conexa (90 % frente al 5 % al azar). Cada neurona ocupada tiene 5,5 veces más vecinas ocupadas que al
   azar, con asortatividad de especie por encima de la esperada. Su origen: los hijos nacen en la neurona del padre o
   en una vecina. Además, los que viven en zonas densas cobran más (ρ = +0,31).
2. **Las colonias no son estables en el sitio.** Sólo el 12 % de las neuronas ocupadas sigue ocupado 200 ticks
   después. La estructura (una gran componente) persiste, pero se desplaza.
3. **El intercambio de energía, tal como está, perjudica la ayuda**: −12 con τ = 0,2 y −35 con τ = 0,5, en las tres
   partes. Agrega un poco más (índice 6,1), pero mueve muy poca energía (1,2 % de los ingresos) y rompe el vínculo
   entre densidad y pago (ρ baja de +0,31 a +0,06).
4. **Por mundo, más agregación va con algo más de ayuda** (Spearman +0,24, p = 0,045, 72 mundos), pero está mezclado
   con τ.

**Por qué el intercambio puede perjudicar.** Dos mecanismos, y aún no se sabe cuál pesa:
- **Económico.** Una parte de lo que cobra quien ayuda pasa a sus vecinos, ayuden o no. Eso debilita la selección
  sobre la contribución (ρ densidad–pago cae).
- **Perceptivo.** El campo de energía entra como percepto en el mapa que decide la escritura (tanh del campo propio y
  del de los vecinos). Con τ > 0 el campo deja de ser 0 y mete en la escritura un ruido que no depende de la pregunta.

Se distinguen con un brazo τ > 0 en el que el campo no entre en la decisión de escribir: sólo en el movimiento y el
tirón.

### 14.6 Brazo con la escritura ciega al campo (S3, semillas 0–2, 03/12/2026)

**Brazos** (`--arm-set s3`, mismos argumentos que S2, `runs/parasite-stack/chain-s3.sh`), los tres Darwin apilados
con margen libre, percepción propia y A = p1-fix s0:
- τ = 0;
- τ = 0,5;
- τ = 0,5 con la escritura ciega al campo: para decidir *a*, los perceptos 4 y 5 (tanh del campo propio y del de los
  vecinos) valen 0. El movimiento y el tirón sí ven el campo (`blind_write` en `decide_parasites`; test
  `test_blind_field_write`).

**Resultado** (juez exacto, libre, neto por mundo frente a Qwen, 24 mundos = 8 × 3 semillas; diferencias emparejadas
por mundo de A):

| brazo | tablas, 1.ª | tablas, 2.ª | fuera | total |
|---|---|---|---|---|
| τ = 0 | +44,2 | +2,3 | +7,7 | **+54,2** |
| τ = 0,5 | +36,5 | −4,0 | −18,5 | **+14,0** |
| τ = 0,5, escritura ciega al campo | +37,1 | −3,2 | −12,6 | **+21,2** |
| ciega − τ 0,5 | +0,6 | +0,7 | +5,9 | **+7,2 ± 4,8** (13+/11−, p = 0,15) |
| ciega − τ 0 | −7,1 | −5,6 | −20,3 | **−33,0 ± 6,6** (3+/21−, p = 4e-5) |
| τ 0,5 − τ 0 | −7,7 | −6,3 | −26,2 | **−40,2 ± 5,4** (1+/23−, p = 2e-7) |

Frente a host' (Qwen + A): +68,2 / +28,0 / +35,2.

**Selección y ecología** (último registro, media de las semillas):

| | τ = 0 | τ = 0,5 | τ = 0,5, ciega |
|---|---|---|---|
| ρ(crédito por tick, hijos) | +0,19 / +0,18 / +0,22 | +0,11 / +0,10 / +0,10 | +0,13 / +0,10 / +0,12 |
| especies vivas (s0) | 9 | 21 | 25 |
| Σp_s² (asortatividad esperada) | 0,72 | 0,34 | 0,38 |
| "varía con q" (s0) | 0,006 | 0,20 | 0,15 |
| ρ(densidad, pago) | +0,28 | +0,04 | +0,06 |
| transmitido | 0 | 1,1 % | 1,2 % |

**Lectura**
1. **El daño del intercambio es sobre todo económico.** Quitar el campo de la escritura recupera +7 de los −40, es
   decir un 18 %, y no es significativo. El brazo ciego sigue 33 por debajo de τ = 0 en las tres partes.
2. **El mecanismo es la selección debilitada.** Con τ = 0,5 el vínculo entre crédito y descendencia cae a la mitad
   (+0,19 → +0,10). Sobreviven más del doble de especies, y la población es menos dominada por las que ayudan (Σp_s²
   0,72 → 0,34). Se pierde además la relación entre vivir en zonas densas y cobrar.
3. **Lo que en S2 parecía ruido de percepción es también efecto económico.** Con τ = 0 la escritura casi no varía con
   la pregunta (0,006), porque la selección fija una escritura estática que ayuda. Con τ = 0,5 varía mucho (0,15–0,20)
   aunque la escritura no vea el campo. Esa variación viene del percepto de la propia neurona (x_q), que la selección
   debilitada ya no poda.
4. **Consecuencia de diseño.** Un intercambio que reparte energía a los vecinos, contribuyan o no, es un subsidio a
   quien no ayuda. Para que el intercambio sirva a la simbiosis, la energía tendría que fluir hacia quien contribuye
   (por ejemplo, en proporción a su crédito o a lo que se paga a sí misma la colonia), no por vecindad. Eso es una
   regla nueva y necesita su propia spec.

## 15. Intercambio por mérito: la energía va a quien contribuye (spec, 03/12/2026, pendiente de validar)

**De dónde sale.** §14.6 mostró que el intercambio vecinal perjudica la ayuda por economía: reparte a los vecinos
ayuden o no, y eso subsidia a quien no ayuda. Con τ = 0,5 el vínculo entre crédito y descendencia cae a la mitad y
sobreviven el doble de especies. El usuario pide que la energía vaya a quien contribuye ("nada de comunismo").

**La pregunta.** Si la energía compartida sólo llega a quien contribuye, ¿deja el intercambio de perjudicar? ¿Las
colonias con intercambio ayudan entonces más que sin él (τ = 0)? ¿Importa que el intercambio sea local (la colonia) o
basta con que sea por mérito?

### 15.1 Mérito
Cada parásito lleva un mérito *m*: la media móvil exponencial de su pago positivo.

  m ← λ·m + (1 − λ)·max(pago, 0), con λ = 0,9 (vida media unos 7 ticks).

- Nace con m = 0: no se hereda. Un hijo tiene que cobrar antes de recibir.
- Es la misma señal que ya le paga el mundo (el crédito de influencia en la apilada libre), y no un juicio nuevo: el
  intercambio sólo decide a quién llega lo que se comparte.
- Se actualiza con el pago del tick *antes* del intercambio, de modo que quien no ha ayudado nunca tiene m = 0.

### 15.2 La regla local por mérito
1. Cada parásito i cede g_i = τ·max(pago_i, 0), como ahora.
2. g_i se reparte entre los ocupantes j de las neuronas vecinas de la suya (las mismas aristas k = 8 de ahora, sin
   incluirse a sí mismo) con peso cw(i → nodo de j) · m_j. Dentro de una neurona, entre sus ocupantes en proporción a
   su mérito.
3. Si ningún vecino tiene mérito (Σ cw·m = 0), g_i vuelve a i. La energía no se pierde ni va a quien no contribuye.

Consecuencias:
- quien no ayuda nunca recibe;
- un contribuidor aislado no pierde nada (su cesión vuelve);
- entre contribuidores vecinos la energía se reparte en proporción al mérito; el total de la colonia se conserva, se
  amortiguan las rachas malas, y quien más contribuye recibe más.

### 15.3 El campo y el movimiento
El campo sigue siendo lo que ha llegado a cada neurona por intercambio (decae a la mitad en cada tick). Con la regla
por mérito marca dónde viven contribuidores que reciben, y el tirón lleva hacia ellos.

Quien no contribuye puede ir allí y ocupar sitio (node_cap = 4), pero no recibe nada. Eso se mide (15.5) en vez de
prohibirse.

La escritura sigue viendo el campo como en §14. §14.6 mostró que ese canal pesa poco.

### 15.4 Brazos
Los cuatro brazos son "apilada, libre, darwin", con percepción propia y A = p1-fix s0. Mismos argumentos que S2/S3:
48 preguntas por tick, κ = 75, sqrtn, 4000 ticks, 8 mundos por brazo. Semillas de B 0, 1 y 2, cada una con juez
exacto (`--arm-set s4`).

| brazo | intercambio |
|---|---|
| τ = 0 | ninguno (referencia) |
| τ = 0,5 vecinal | el de ahora, a todos los vecinos por igual (referencia del subsidio) |
| τ = 0,5 local por mérito | 15.2 |
| τ = 0,5 global por mérito | control: lo cedido se junta por mundo y se reparte entre todos los vivos del mundo en proporción a su mérito, sin vecindad. El campo queda a 0 |

El control global separa las dos cosas que la regla local mezcla: que el intercambio sea por mérito y que sea dentro
de la colonia.

### 15.5 Medidas
Además de las de §14.2:
1. **Ayuda.** Neto libre emparejado por mundo de A contra τ = 0, y entre los brazos por mérito.
2. **Selección.** ρ(crédito por tick, hijos) y el número de especies vivas: los indicadores que separaron economía de
   percepción en §14.6.
3. **A quién llega.** La parte de lo cedido que llega a individuos con mérito por encima de la mediana de los vivos, y
   la parte devuelta al cedente por falta de receptores.
4. **Concentración.** Gini del ingreso por intercambio entre los vivos.
5. **Ocupación sin mérito.** La fracción de ocupantes con m = 0 en neuronas vecinas de contribuidores, frente a la
   misma fracción en el resto.

### 15.6 Qué cuenta como resultado
- **El intercambio deja de perjudicar.** "Local por mérito" ≈ τ = 0 en ayuda y en ρ(crédito, hijos), sin diferencia
  significativa, cuando "vecinal" queda por debajo como en §14.6.
- **Las colonias con intercambio aportan.** "Local por mérito" > τ = 0 de forma emparejada y significativa.
- **Lo que aporta es la colonia y no sólo el mérito.** "Local por mérito" > "global por mérito".

Si local ≈ global > τ = 0, lo que ayuda es el reparto por mérito y la vecindad no añade nada. Si local por mérito
sigue por debajo de τ = 0, el perjuicio no se explicaba sólo por el subsidio; se mira entonces la concentración y la
ocupación sin mérito.

### 15.7 Riesgos
- **Rico se hace más rico.** La energía fluye hacia el mérito alto. Puede concentrar la población en pocas especies y
  perder variedad, que la búsqueda necesita. Se ve en el Gini, en las especies y en la ayuda fuera.
- **Mérito con retraso.** La media móvil premia lo que ayudó hace unos ticks, no lo de este. λ = 0,9 es una elección;
  si el resultado depende de ella, se repite con λ = 0,5.
- **Devoluciones.** Si los contribuidores son escasos y dispersos, casi todo se devuelve y "local por mérito" se
  vuelve τ = 0 por construcción. Se ve en la parte devuelta.
- **La renta basal.** Se reparte a partes iguales entre los vivos: 2400 por tick y mundo, más o menos igual al
  metabolismo con unos 2300 vivos. También es un subsidio igualitario, pero es la capacidad de carga del mundo y es
  igual en todos los brazos. No se toca aquí.

### 15.8 Preguntas para validar
1. ¿Mérito = media móvil del pago positivo propio, sin herencia (los hijos empiezan en 0)?
2. ¿Lo que no encuentra receptor con mérito vuelve al cedente, en vez de perderse?
3. ¿Los cuatro brazos de 15.4 (con el control global por mérito), τ = 0,5, tres semillas de B directamente? Cada
   semilla son unos 5 minutos más el juez.
4. ¿La renta basal igualitaria se queda como está (15.7)?

### 15.9 Validación (usuario, 03/12/2026) y resultado S4, semillas 0–2

**Validación.** El usuario validó las cuatro preguntas de 15.8 tal como están ("Valido, adelante con las pruebas").

**Implementación.** En `parasite_ps1.py`:
- `merit_exchange`, `exchange_of`, `MERIT_LAMBDA = 0,9` y `ARMS_S4` (`--arm-set s4`), con su test
  `test_merit_exchange`: conservación, nada a quien no tiene mérito, devolución al cedente;
- el mérito se pone a 0 al nacer;
- las medidas de 15.5 en una línea "exchange" por brazo;
- `runs/parasite-stack/chain-s4.sh`.

**Ayuda** (juez exacto, libre, neto por mundo frente a Qwen, 24 mundos; diferencias emparejadas por mundo de A):

| brazo | tablas, 1.ª | tablas, 2.ª | fuera | total |
|---|---|---|---|---|
| τ = 0 | +44,7 | +3,5 | +12,2 | **+60,4** |
| τ = 0,5 vecinal | +36,9 | −3,8 | −11,4 | **+21,7** |
| τ = 0,5 local por mérito | +37,6 | −0,0 | −3,2 | **+34,4** |
| τ = 0,5 global por mérito | +44,7 | +1,5 | −1,0 | **+45,2** |

| comparación emparejada | total |
|---|---|
| vecinal − τ 0 | −38,7 ± 5,7 (1+/23−, p = 7e-7) |
| local por mérito − τ 0 | −26,0 ± 5,5 (2+/22−, p = 1e-4) |
| global por mérito − τ 0 | −15,1 ± 6,6 (8+/15−, p = 0,03) |
| local por mérito − vecinal | **+12,7 ± 5,0** (16+/8−, p = 0,02) |
| local por mérito − global por mérito | **−10,9 ± 4,0** (4+/20−, p = 0,01) |

Frente a host': +74,4 / +35,7 / +48,4 / +59,2.

**Selección, ecología e intercambio** (último registro, media de las semillas):

| | τ = 0 | vecinal | local por mérito | global por mérito |
|---|---|---|---|---|
| ρ(crédito por tick, hijos) | +0,19 | +0,12 | +0,13 | +0,14 |
| especies vivas | 6–7 | 19–22 | 11 | 10–12 |
| vivos por mundo | 2.550 | 2.295 | 2.430 | 2.495 |
| índice de vecindad | 5,5 | 6,1 | 7,0 | 5,4 |
| persistencia | 0,12 | 0,11 | 0,17 | 0,11 |
| transmitido (parte del ingreso) | 0 | 1,2 % | 4,7 % | 6,0 % |
| a mérito sobre la mediana | — | 0,60 | 0,76 | 0,70 |
| devuelto al cedente | — | 0 | 0,08 | 0 |
| Gini de lo recibido | — | 0,68 | 0,75 | 0,61 |
| ρ(densidad, pago) | +0,30 | +0,06 | +0,19 | +0,25 |

**Lectura**
1. **El mérito arregla una parte.** Llevar la energía a quien contribuye recupera +13 de los −39 del reparto vecinal.
   Se recupera sobre todo en las tablas preguntadas en segundo lugar y fuera. Sobreviven la mitad de especies que con
   el reparto vecinal, y vuelve el vínculo entre vivir en zona densa y cobrar.
2. **Ningún intercambio supera a no intercambiar.** El mejor, global por mérito, queda 15 por debajo de τ = 0
   (p = 0,03), y el local por mérito 26 por debajo. Con τ = 0,5 el vínculo entre crédito e hijos sigue en +0,13–0,14,
   frente a +0,19.
3. **La colonia no añade; resta.** Local por mérito queda 11 por debajo de global por mérito (20 de 24 mundos), sobre
   todo en las tablas preguntadas en primer lugar (−7). Agrega más (índice 7,0) y persiste algo más (0,17), pero ayuda
   menos. El criterio "lo que aporta es la colonia" (15.6) no se cumple.
4. **La comparación local–global no es limpia.** El brazo global tiene el campo a 0: sin tirón al moverse y sin campo
   percibido. El local tiene ambos, y lo mismo el vecinal. §14.6 sólo cegó al campo la escritura, no el movimiento.
   Así que el −11 de lo local y parte del daño vecinal pueden venir del **tirón**: el campo lleva a los parásitos a
   moverse fuera de las neuronas donde su escritura ayudaba. Esto también encaja con que el reparto vecinal mueve sólo
   el 1,2 % del ingreso y aun así cuesta −39. Para separarlo hace falta un brazo local por mérito con el campo fuera de
   todo (ni percibido ni tirón), y otro vecinal igual.
5. **Lo que queda aun sin campo.** Global por mérito no tiene campo y sigue 15 por debajo de τ = 0. El mérito es una
   media móvil (λ = 0,9) y nace en 0, así que el reparto favorece a los ya establecidos y llega con retraso respecto
   a lo que ayuda ahora. Por eso debilita algo la selección sobre la contribución presente (ρ 0,14 frente a 0,19).

### 15.10 El campo apagado del todo (S5, semillas 0–2, 03/12/2026)

**Pregunta (15.9, 4).** ¿El coste de lo local viene de la vecindad o del tirón del campo?

**Implementación.** Etiqueta `field-off` (`field_off`, `ARMS_S5`, `--arm-set s5`, `chain-s5.sh`): la energía se
reparte igual, pero no se deposita campo. Nada se percibe y no hay tirón al moverse. Se comprobó en el estado que el
campo de esos mundos queda en 0 y el del brazo local con campo no.

**Ayuda** (juez exacto, libre, neto por mundo frente a Qwen, 24 mundos; diferencias emparejadas por mundo de A):

| brazo | total |
|---|---|
| τ = 0 | **+56,0** |
| τ = 0,5 vecinal, campo apagado | +25,3 |
| τ = 0,5 local por mérito | +33,5 |
| τ = 0,5 local por mérito, campo apagado | +38,7 |
| τ = 0,5 global por mérito (sin campo por construcción) | +49,6 |

| comparación emparejada | total |
|---|---|
| local por mérito: sin campo − con campo | **+5,1 ± 3,3** (p = 0,13) |
| local por mérito sin campo − global por mérito | **−10,9 ± 3,9** (p = 0,01) |
| local por mérito sin campo − vecinal sin campo | +13,3 ± 3,8 (p = 0,002) |
| vecinal sin campo − τ 0 | −30,7 ± 4,8 (p = 2e-6) |
| global por mérito − τ 0 | −6,4 ± 4,2 (p = 0,14) |

Juntando S4 y S5 (48 mundos):
- global por mérito − τ 0: **−10,8 ± 3,9** (p = 0,008);
- local por mérito − global por mérito: **−13,5 ± 2,8** (p = 2e-5).

**Lectura**
1. **El campo pesa poco.** Apagarlo del todo (ni percibido ni tirón) mejora lo local en unos 5 puntos, sin
   significación. El reparto vecinal sin campo cuesta −31, frente a −39 con campo en S4 (entre ejecuciones, no
   emparejado). Junto con §14.6, la física del campo explica unos 5–8 puntos del daño. La lectura económica de §14.6 se
   sostiene.
2. **La vecindad cuesta por sí misma.** Sin campo, lo local por mérito sigue 11 por debajo de lo global por mérito.
   Mecanismo probable: el mérito local es *relativo* a los vecinos. El mejor de un vecindario pobre recibe mucho
   aunque aporte poco; el reparto global compara a todos con la misma vara. Lo local deja más especies vivas (10–14
   frente a 8–10) y un vínculo crédito→hijos algo menor (0,12–0,13 frente a 0,13–0,17).
3. **Ningún intercambio supera a no intercambiar.** El mejor, global por mérito, queda unos 11 por debajo de τ = 0
   con 48 mundos.

**Por qué, desde primeros principios.** En la apilada libre el mundo ya paga a cada parásito su crédito de influencia,
es decir su parte del veredicto. Esa es la asignación justa: cualquier redistribución la emborrona, aunque sea hacia
quien contribuye, porque el mérito es una media pasada y la ayuda de ahora no coincide del todo con ella. Para que
juntarse compense, la colonia tendría que producir algo que el crédito individual no ve: una **sinergia**, ayuda que
sólo aparece si varios escriben juntos. En el sustituto lineal las contribuciones se suman (shift = f Σ w·G), y la
única no linealidad es el umbral del veredicto, que el crédito ya reparte. Mientras la ayuda sea aditiva, el
intercambio de energía no tiene nada que añadir. Si se quiere que las colonias aporten, el siguiente paso es un
pago o un sustituto que reconozca la ayuda conjunta, y eso es una spec nueva.

### 15.11 Pendiente de ejecución y rescate tras S5 (03/12/2026)

A raíz de la auditoría de esta SPEC y del historial del repositorio quedan pendientes de ejecución/validación los
siguientes frentes (los tres primeros ya implementados en `70cdbf3`):

1. **Control de presupuesto de norma en la apilada (`--arm-set s1b` + `parasite_stack_diag.py`):** confirmar con
   4 000 ticks y juez exacto cuánto de la ventaja de `B` sobre la sola viene de la relinealización sobre `Qwen + A` y
   cuánto del presupuesto `‖D_A + D_B‖ ≈ √2`.
2. **Composición condicional por enrutamiento desacoplado (`--arm-set p3` y `p4`, modo `pca-gate`):** rescata PCA-8
   del residual (que separa `T` vs `C` con precisión `1,00` desde la capa 1, descartado en §8 por mezclar enrutamiento
   inter-tarea con memoria intra-tarea) con compuerta multiplicativa `a_q = tanh(α) · σ(γ₀ + W_g · z_{l,q})` para evitar
   la saturación `|α| > 2` de §10. Incluye comparar Darwin frente a Lamarck en este espacio más rico.
3. **Intercambio corregido sin fuga ni mérito sin signo (`--arm-set s6`):** validar `neighbours-occ` (corrige la fuga
   del ~80 % a neuronas vacías) y `merit-net-local` / `merit-net-global` (mérito con signo, autoinclusión local y
   herencia al nacer) tanto en `mixed` como en `blocks`, para cerrar limpiamente si el reparto corregido sigue limitado
   por la aditividad del sustituto.
4. **Sinergia real y colonias con división de trabajo (spec nueva):**
   [SPEC-PARASITOS-CANAL-SINERGIA](SPEC-PARASITOS-CANAL-SINERGIA.md) rescata `shared_slots` + `channel_credit` con
   señal direccional y puentes de bajo rango para dar al intercambio de energía un motivo computacional no aditivo.
5. **Banco sin techo estático y reevaluación de aprendizaje en vida (spec nueva):**
   [SPEC-BANCO-MEMORIA-SIMBIONTE](SPEC-BANCO-MEMORIA-SIMBIONTE.md) (memoria de 1–2 bits + `L1 (b)` y `L1f` con signo
   corregido).

## 16. Iterar rápido (03/12/2026)

**Por qué.** El usuario prioriza la velocidad de iteración sobre la rigurosidad de cada paso: explorar barato y
confirmar caro sólo lo que lo merezca. Antes de esto, un experimento de tres semillas costaba unos 25 minutos: el
sustituto, unos 4,5 minutos por semilla, más el juez exacto, unos 4. Un huésped nuevo costaba 56 minutos de
trazado. El punto de partida es una revisión externa con su implementación (70cdbf3, Cursor). Lo de abajo es lo que
se comprobó y se cambió.

### 16.1 Trazado del margen libre (`parasite_free_margin.py`)
Medido en el huésped A del mundo 0, sobre las 400 preguntas de `life`:

| variante | tiempo | frente al trazado original |
|---|---|---|
| original: de una en una, con pasada forzada | 158 s | — |
| de una en una, sin pasada forzada | 103 s | igual |
| lotes de 8, fp32, con pasada forzada | 69 s | igual |
| **lotes de 8, fp32, sin pasada forzada** | **40 s** | igual: 400/400 aciertos y pasos, G con error relativo de 1e-4 |
| lotes de 8, bf16 | 26 s | **distinto**: 7 veredictos libres cambian, error de G mediano del 13 % |
| lotes de 16 | — | sin memoria (GPU de 12 GB) |

Con Qwen limpio, fp32 en lotes de 8 también coincide exactamente.

**Opciones por defecto:** fp32 y lotes de 8; bf16 queda como opción. Un huésped completo (`life` + `reserved`)
cuesta unos 2 minutos, así que 8 huéspedes son unos 15 minutos, frente a 56.

### 16.2 Escrituras dispersas en el tick (`parasite_ps1.py`)
El tick construía las escrituras de cada mundo como matrices densas de mundos × preguntas × neuronas (53.504), y lo
mismo la G del huésped, aunque sólo está ocupado un 3 % de las neuronas.

Ahora:
- la escala de cada individuo por pregunta sale de las sumas por neurona ocupada (`scales_q`);
- el desplazamiento del margen es la suma por mundo de las contribuciones individuales, con G leída en la neurona
  de cada uno;
- las medidas sobre `reserved` se calculan igual.

El camino denso sólo se usa con el veredicto exacto o las muestras de forma (L1f).

**Equivalencia.** Con `PS1_CHECK_SPARSE=1` cada tick compara las dos versiones. Las líneas de medida de 20 ticks son
idénticas a las de la versión anterior (`parasite_ps1_dense_ref.py`).

**Velocidad.** Con 120 mundos se pasa de 0,47 a 0,078 s por tick. La GPU está al 12 % de uso: el límite ahora es
lanzar muchas operaciones pequeñas.

### 16.3 Sin juez exacto al iterar
La medida del sustituto que el log ya da sobre `reserved` (rescates − daños frente a host', con la G libre del
huésped) predice el neto del juez exacto (frente a host') en los 45 brazos-semilla de S2–S5:
- Pearson 0,993, pendiente 1,10;
- la misma ordenación de brazos en 11 de 12 ejecuciones (en la otra, ρ = 0,9).

A 2.000 ticks: Pearson 0,94 y ordenación media ρ = 0,96.

**Protocolo.** Explorar con el bucle rápido y confirmar con 4.000 ticks y juez exacto.

El bucle rápido es una ejecución con 24 mundos por brazo sobre los 8 huéspedes (`--host-cycle 8`, que equivale a
tres semillas de B), 2.000 ticks y sin juez (`runs/parasite-stack/chain-fast.sh`). El log guarda el neto por mundo
(`net_per_world`) para las pruebas emparejadas.

**Validación con S5** (frente a host'):

| brazo | rápido (sustituto) | completo (sustituto) | completo (exacto) |
|---|---|---|---|
| τ = 0 | 61,2 | 66,3 | 70,0 |
| global por mérito | 52,8 | 63,4 | 63,6 |
| local por mérito, sin campo | 44,8 | 53,4 | 52,7 |
| local por mérito | 40,8 | 48,3 | 47,5 |
| vecinal, sin campo | 22,5 | 40,7 | 39,3 |

La ordenación es la misma. Con menos ticks las diferencias salen algo mayores.

**Coste:** unos 3–4 minutos por experimento de 4–5 brazos (el primer bucle rápido, aún denso, tardó 16), frente a
unos 25.

### 16.4 Primer uso: el presupuesto de la apilada (s1b, bucle rápido)
**La pregunta** (revisión externa). A y B escriben cada uno con norma 1 por capa y son ortogonales (cos ≈ 0,00 en
S1, `parasite_stack_diag.py`). La apilada escribe, por tanto, con norma √2 = 1,41, y la sola con 1. ¿Cuánto del +21
de la apilada sobre la sola (§13.10) es sólo presupuesto?

**Brazos** (`--arm-set s1b`): "apilada, libre, darwin" frente a "sola, libre, darwin" con f = 1; 1,41; 2. Son 24
mundos por brazo y 2.000 ticks.

**Referencia común.** La apilada se mide frente a host' y la sola frente a Qwen. Para ponerlas frente a Qwen se suma
el efecto de A, que el trazado da exacto: aciertos libres en `reserved` de cada huésped A menos los de Qwen.
- Por huésped: −22, −18, +15, −65, −21, +1, +16, −18.
- Media −14,0, que es lo mismo que mide el juez para "A alone" en S2 s0.

| brazo (frente a Qwen) | total |
|---|---|
| apilada | **+47,3** |
| sola, f = 1 | +20,9 |
| sola, f = 1,41 (misma norma que la apilada) | +30,9 |
| sola, f = 2 | +37,3 |

| comparación emparejada | total |
|---|---|
| apilada − sola f = 1 | +26,4 ± 4,6 (21+/2−, p = 7e-6) |
| apilada − sola f = 1,41 | **+16,4 ± 4,9** (19+/5−, p = 0,003) |
| apilada − sola f = 2 | +10,0 ± 3,9 (20+/4−, p = 0,02) |

**Lectura**
1. **El presupuesto explica algo más de un tercio.** A igual norma, la ventaja baja de +26 a +16, pero sigue siendo
   significativa. Ni con el doble de norma la sola alcanza a la apilada (+10).
2. **Lo que el presupuesto no da es lo de fuera.** Con más f, la sola gana en tablas (+20 → +51) y pierde fuera
   (+0,4 → −13). La apilada consigue las dos cosas (tablas +14,8 y fuera +46,5 frente a host'): B, relinealizado
   sobre Qwen + A, repara lo que A rompe.
3. **Queda en pie que componer por etapas aporta**, aunque menos que lo estimado en §13.10. Es la parte de la
   relinealización: B ve la G de Qwen + A, no la de Qwen.

Es resultado del bucle rápido (sustituto a 2.000 ticks). La confirmación sería con 4.000 ticks y juez exacto.

### 16.5 Límite de memoria del bucle rápido
El pico de memoria de la GPU crece unos 30 MB por mundo sobre una base de unos 2 GB: 2,4 GB con 12–28 mundos, 3,4
con 48 y 5,0 con 112. El tick ahora lo registra.

Con 168 mundos (s6 entera) la GPU de 12 GB, que comparte el escritorio, se llenó: el driver pasó a la memoria del
sistema, el tick subió a 0,65 s y la memoria virtual de Windows se agotó. p3 cayó con segmentation fault y s6 hubo
que pararla.

**Regla:** menos de unos 100 mundos por ejecución. `chain-fast.sh` acepta `set:brazos:nombre` para partir un
conjunto, y usa `expandable_segments`.

### 16.6 La compuerta PCA (p3 frente a p3own, bucle rápido sobre Qwen libre)
Código de la revisión externa (70cdbf3):
- la escritura es a_q = tanh(α) · σ(γ₀ + W_g · z_q);
- z_q es el PCA-8 del residuo en el último token de la capa del parásito, sin supervisión.

La referencia es `ARMS_P3OWN`: los mismos brazos con la percepción de la neurona propia. La comparación se empareja
por mundo j.

| brazo | propia: T / C / total | compuerta: T / C / total | compuerta − propia |
|---|---|---|---|
| lamarck, tablas (pago sólo T) | +46,9 / −56,8 / −10,0 | +23,7 / −9,3 / +14,4 | **+24,3 ± 4,6** (p = 2e-5) |
| lamarck, competentes (pago sólo C) | +3,5 / +6,2 / +9,7 | +2,0 / +3,2 / +5,3 | −4,4 ± 2,1 (p = 0,04) |
| lamarck, las dos | +49,6 / −7,7 / +41,9 | +24,0 / +2,2 / +26,2 | −15,7 ± 3,5 (p = 2e-4) |
| darwin, las dos | +22,2 / −0,1 / +22,0 | +3,1 / +0,8 / +3,8 | −18,2 ± 3,9 (p = 1e-4) |

**Lectura**
1. **La compuerta encamina algo.** La especialista en tablas con compuerta rompe C seis veces menos (−9 frente a −57)
   y gana en T la mitad (+24 frente a +47). Si sólo escribiera más flojo, las dos cosas bajarían en la misma
   proporción.
   - Su escritura varía más con la pregunta (0,056 frente a 0,006).
   - Es la propiedad que necesita una A para componer sin que B tenga que reparar lo que rompe.
2. **Aprende más despacio.** Con pago completo, Lamarck con compuerta queda 16 por debajo, y Darwin no la encuentra
   en 2.000 ticks (+3,8, |w| 0,26). La compuerta parte en σ ≈ 0,5, que la mitad de la amplitud, y tiene más
   dimensiones que buscar.

### 16.7 El intercambio corregido (s6, bucle rápido, apilada, campo apagado)
Código de la revisión externa:
- `neighbours-occ`: reparto a las vecinas ocupadas, sin fuga;
- `merit-net`: mérito con signo, que se hereda, y el cedente entra en el denominador local.

| brazo − τ 0 (emparejado por mundo) | mezcladas | por bloques |
|---|---|---|
| vecinal sin fuga | **−29,3 ± 7,3** (p = 6e-4) | **−23,5 ± 6,5** (p = 0,001) |
| mérito neto local | +1,0 ± 2,8 (p = 0,72) | −1,0 ± 4,6 (p = 0,83) |
| mérito neto global | −2,9 ± 4,8 (p = 0,56) | — |

**Lectura**
1. **La fuga no era la causa principal del daño vecinal.** Sin fuga, el reparto a partes iguales sigue costando
   23–29, y sobreviven el doble de especies (24 frente a 11). La lectura de §14.6 se sostiene: es un subsidio a quien
   no contribuye.
2. **El mérito corregido deja de dañar, pero no ayuda,** ni con tareas mezcladas ni por bloques. Es lo que predice
   §15.10: sin sinergia, el intercambio no tiene nada que añadir a un crédito individual que ya es justo.
3. **Los bloques no cambian esto.** Que la energía mantenga vivos a especialistas fuera de su tarea no se nota con
   bloques de este tamaño.

**Nota.** El mérito heredado contradice lo validado en §15.8 (sin herencia). Aquí sólo se mide la versión de la
revisión; las tres correcciones no se han separado.

### 16.8 Apilar sobre una A que encamina (bucle rápido)
**Montaje.**
- A es la especialista en tablas con compuerta de p3, mundos 0–7.
- Se trazaron 8 huéspedes nuevos: Qwen + A con compuerta, en lotes de 4 y fp32. Con lotes de 8 el proceso subía a
  9,5 GB y agotaba la memoria virtual en las preguntas `reserved`.
- Encima va B, el brazo "darwin, τ 0" de S3, con 24 mundos y 2.000 ticks.

Todo frente a Qwen, sobre las 700 preguntas `reserved`: 200 de tablas (Qwen acierta 96) y 500 de fuera (Qwen
acierta 449). A sola es exacta, del trazado; B es el sustituto frente a host'.

| | A sola: T / C | B sobre host': T / C | A + B frente a Qwen: T / C / total |
|---|---|---|---|
| A propia (p1-fix) | +30,6 / −44,6 | +14,8 / +46,5 | +45,4 / +1,9 / **+47,3** |
| A con compuerta (p3) | +19,2 / −5,4 | +8,6 / +7,5 | +27,8 / +2,1 / **+29,9** |
| sola, f = 1 (referencia) | — | — | +20,5 / +0,4 / +20,9 |
| sola, f = 1,41 (referencia) | — | — | +37,5 / −6,6 / +30,9 |

Apilada sobre A con compuerta − apilada sobre A propia: −17,4 ± 5,2 (5+/19−, p = 0,003).

**Lectura (corrige el alcance de §13.9–§13.10)**
1. **Fuera, B repara; no aprende nada nuevo.** Con la A propia, el +46,5 de B fuera es casi exactamente deshacer el
   −44,6 de A. Frente a Qwen, fuera queda en +1,9 en el bucle rápido. Con el juez a 4.000 ticks quedaba en +8 a +12
   de 500 (§13.10, S3–S5).
2. **Con una A que no rompe, B tiene poco que hacer** (+16 frente a host'), y la apilada queda igual que la sola con
   la misma norma (+29,9 frente a +30,9). La ventaja de componer por etapas a igual norma (§16.4, +16) era sobre
   todo reparar.
3. **El cuello de botella es aprender C.** Qwen ya acierta 449 de 500 fuera. Los veredictos que pueden cambiar son
   pocos y los márgenes son grandes. Ninguna configuración ha subido C más de unos 10 sobre Qwen. Lo que sí se aprende
   son las tablas (Qwen 96/200): +20 a +45.
4. **La A con compuerta aprende menos tablas** (+19 frente a +31): la compuerta frena el aprendizaje (§16.6).

**Consecuencia.** Lo que se ha llamado "componer" ha sido aprender T y reparar el daño colateral. Para medir
composición de verdad hace falta una segunda familia con margen de mejora, como T: que Qwen falle en la mitad.

### 16.9 Sustituto fijo: componer sin trazar (03–04/12/2026)
**Pregunta (usuario).** Si una A que no rompe deja poco que hacer a B, ¿hace falta trazar un huésped' por mundo? ¿O
el sustituto puede quedar fijo durante toda la evolución y entre rondas de tareas?

**1. ¿Ve el sustituto libre de Qwen, fijo, el efecto de A?** (`parasite_fixed_surrogate.py`)
- Se reconstruye la escritura de A por pregunta `reserved`.
- Se predice su cambio de veredicto con el margen y la G libres de Qwen: v = 1[m + f·D_A·G > 0] − 1[m > 0].
- Se compara con el cambio exacto en el huésped' trazado. Son 8 mundos de cada A.

| | tablas: predicho / real | fuera: predicho / real | daños vistos | rescates vistos |
|---|---|---|---|---|
| A propia (p1-fix) | +34,4 / +30,6 | −37,6 / −44,6 | 75 % | 95 % |
| A con compuerta (p3) | +18,9 / +19,2 | −4,8 / −5,4 | 82 % | 90 % |

El sustituto libre fijo ve casi todo el efecto de A. El daño de la A de p1-fix era invisible sólo para el sustituto
**forzado** con el que se entrenó (37 % de daños vistos, §13.8), no para el libre.

**2. Huéspedes virtuales.** `--virtual-out` escribe archivos de huésped con la G libre de Qwen y A como desplazamiento
congelado en el margen (m + f·D_A·G). `parasite_ps1.py --host-dir` los usa sin cambios. Los 8 se construyen en
segundos, frente a 15 minutos de trazado.

**3. Juez exacto** (24 mundos, 2.000 ticks; B = "darwin, τ 0"; el juez usa siempre la A real):

| | tablas 1.ª | tablas 2.ª | fuera | total frente a Qwen |
|---|---|---|---|---|
| B sobre huéspedes virtuales (+ A) | +39,3 | −0,8 | +6,5 | **+45,1 ± 6,3** |
| B sobre huéspedes trazados (+ A) | +42,0 | +2,0 | +5,2 | **+49,2 ± 5,1** |
| sola, f = 1 | +18,0 | +0,4 | −0,5 | +17,9 |
| sola, f = 1,41 | +40,0 | −5,9 | −6,6 | +27,5 |
| sola, f = 2 | +54,5 | −22,4 | −22,8 | +9,4 |
| A sola | +38,6 | −8,0 | −44,6 | −14,0 |

- virtuales − trazados: **−4,1 ± 6,1** (p = 0,51): sin diferencia;
- trazados − sola f = 1,41: +21,6 ± 5,3 (p = 5e-4);
- virtuales − sola f = 1,41: +17,5 ± 5,3 (p = 0,003).

**Lectura**
1. **Se compone sin trazar.** Una B entrenada sobre el sustituto fijo de Qwen, con A como desplazamiento, ayuda igual
   que una entrenada sobre el huésped' trazado. Desde ahora el sustituto queda fijo:
   - cada población congelada es un desplazamiento más;
   - cada ronda de tareas es una continuación sobre la misma G.
2. **El juez confirma el control de presupuesto de §16.4,** y con más fuerza: a igual norma la apilada gana +22 en
   exacto (+16 en el sustituto).
3. **El límite del sustituto es la norma.** "Sola, f = 2" da +37 en el sustituto y +9 en exacto: con escrituras
   grandes aparece daño no lineal (tablas 2.ª y fuera, −22 cada una). La región de confianza está en torno a norma
   1–1,4 por capa. Por encima hay que comprobar con un trazado real (unos 2 minutos por huésped) o con el juez.
4. **C sigue sin aprenderse más allá de reparar** (+5 a +7 de 500 frente a Qwen, §16.8).
