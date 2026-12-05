# SPEC · Noches sucesivas: componer tareas de una en una sobre el sustituto fijo

Estado (04/12/2026): **validada por el usuario ("aplica tus sugerencias y criterio propio"); implementada (§10); cadenas en ejecución.** Lleva a experimento la visión de
[VISION-SUENO-Y-CONSOLIDACION](VISION-SUENO-Y-CONSOLIDACION.md) §6.1–§6.2. Continúa
[SPEC-PARASITOS-COMPOSICION](SPEC-PARASITOS-COMPOSICION.md) §13 (apilada) y §16 (bucle rápido, sustituto fijo).

## 1. La pregunta

**Vocabulario.** "Día" y "noche" son figurados; no hay ningún reloj. Cada uno se ejecuta sobre algo distinto:

| fase | sobre qué corre | qué hace | duración |
|---|---|---|---|
| **día** | el **huésped real**: Qwen con la pila congelada de cada mundo escribiendo de verdad. Sin sustituto y sin aprendizaje | responde, en generación libre, a una corriente de preguntas **nuevas** de la familia del día y de las anteriores. Registra, por pregunta y mundo, el veredicto del mundo y el margen libre | 1–3 min |
| **noche** | el **sustituto fijo**: la G de Qwen, con la pila como desplazamiento | una población nueva vive **repasando las preguntas que vivió el día**, cobra por los veredictos del sustituto y se congela al final | 3–4 min |

- **La medida no es el día.** Se hace aparte, con el juez exacto sobre las preguntas reservadas, que no se viven ni se
  repasan nunca (SPEC-VALIDEZ-MEDIDA).
- **Una ronda dura 5–7 minutos**, y la siguiente empieza en cuanto acaba la anterior.

**Por qué hace falta un día de verdad** (VISION §5.1): sin él, la noche repasaría una lista fija y no lo vivido. Con
él, la noche repasa lo que el huésped real, con la pila de ese momento, acaba de hacer. El día da además dos cosas
gratis:
- **El hueco entre sustituto y realidad,** pregunta a pregunta. El día mide el margen real de la pila y el sustituto
  predice m + f·Σ s_k·D_k·G. La diferencia indica si hay que relinealizar, sin trazados aparte.
- **El repaso priorizado** (VISION §6.3) se vuelve natural: las preguntas falladas o con el margen cerca de 0 son las
  que la noche puede usar.

Las preguntas del día salen de un fondo **ya trazado sobre Qwen** (su G y su margen libres, una sola vez). Así la noche
tiene la G de todo lo que el día vio.

**¿Puede Qwen aprender familias de tareas de una en una, noche tras noche, sin olvidar las anteriores y sin tocar sus
pesos?**

Cada noche una población nueva vive sobre el sustituto fijo de Qwen, con las poblaciones de las noches anteriores
congeladas como desplazamientos. Repasa las preguntas que el huésped real vivió ese día, con la familia del día intercalada con las de días
anteriores. Al final se congela y se suma a la pila. El juez exacto, sobre las preguntas reservadas, mide cada familia.

Hasta hoy la composición se ha probado con dos poblaciones. La segunda, B, sobre todo reparaba el daño de la primera,
A, porque C no tenía margen de mejora: Qwen acierta 449 de 500 (§16.8–§16.9). Aquí hace falta que **cada día traiga una
familia en la que Qwen falle mucho**, y al menos tres noches para ver si lo aprendido se acumula.

## 2. Los días

| noche | familia del día | por qué |
|---|---|---|
| 1 | T: tablas emparejadas, preguntada la actual o la archivada | ya hecha. Es la A propia de p1-fix ("lamarck, tables, perceives"), la misma de §16.9 |
| 2 | L: una familia **lejana**, con otro formato y sin tablas | ¿se aprende algo nuevo encima, sin estorbar a T? |
| 3 | Q: `archivedq8` (Qwen acierta el 46 %), una familia **cercana** | mismo formato que T pero otra necesidad: la dirección útil choca con las tablas preguntadas primero (coseno −0,27, COLONIA-HUESPED §30.16). ¿Se aprende sin deshacer T? |

C, las familias competentes, no es un día: entra siempre en el repaso. Conservarla es aprenderla.

**N0 · Elegir L.** No hay ninguna familia lejana con margen de mejora: `linear` se queda en el 1 % y las competentes
pasan del 80 %. Se proponen candidatas nuevas en `parasite_world/tasks.py`. Van en un diccionario aparte, para que
ninguna herramienta las use por defecto. Todas son numéricas y terminan con "Answer with the number only.":

| candidata | ejemplo |
|---|---|
| `add3` | suma de tres números de dos cifras |
| `sub2` | a − b; la mitad de las veces el resultado es negativo |
| `mul1` | un número de dos cifras por uno de una cifra |
| `mid3` | el mediano de tres números |

Se miden con Qwen solo, sobre 100 preguntas de vida por candidata, en generación libre. Se mide el acierto y la parte de
preguntas con el margen libre cerca de 0, que es donde una escritura acotada puede cambiar el veredicto. Se elige la que
cumpla las dos condiciones:
- un acierto entre el 30 % y el 70 %;
- la mayor masa de margen cerca de 0.

Si ninguna cumple, se ajusta la dificultad (el número de cifras) y se repite. Cuesta minutos.

## 3. Lo que no cambia

- **El sustituto fijo** (§16.9):
  - la G libre de Qwen, trazada una sola vez;
  - cada población congelada k suma f·s_k·D_k·G al margen, con s_k su escala (§4);
  - nada se vuelve a trazar.
- **La percepción** es la de la propia neurona sobre Qwen limpio, como en todo §13–§16.
- **El bucle rápido** (§16):
  - una vida de 2.000 ticks, 24 mundos por brazo y 48 preguntas por tick;
  - escrituras dispersas, menos de unos 100 mundos por ejecución;
  - la población de cada noche es "darwin, τ 0", la misma de §16.9, para comparar.
- **La medida:** el juez exacto (`parasite_judge.py` con pila), en generación libre, sobre las preguntas reservadas de
  cada familia: T (200), L (200), Q (200) y C (500).

## 4. Brazos

Son cadenas de noches. En cada cadena, el mundo w de la noche k vive sobre la pila de su propia cadena: A_{w mod 8} más
las poblaciones w de las noches 2…k−1.

| cadena | repaso | rebaja homeostática | pregunta |
|---|---|---|---|
| R-H0 | sí | no | ¿se acumula lo aprendido? |
| R-H1 | sí | sí | ¿hace falta mantener la pila dentro de la región de confianza? |
| N-H0 | no | no | ¿olvida sin repaso? Es la predicción de los sistemas complementarios, ya vista en §13 con dos noches |
| conjunta | — | — | referencia: una sola población sobre Qwen, pagada por T, L, Q y C, con norma 1 y tantos ticks como las noches 2–3 juntas (4.000) |

- **Repaso.**
  - El día ya mezcla: la mitad de sus preguntas son de la familia del día y la otra mitad se reparte a partes iguales
    entre las familias de días anteriores y C.
  - La noche repasa esa mezcla y cobra por todas.
  - Sin repaso, el día sólo trae la familia del día, y la noche sólo cobra por ella.
- **Rebaja homeostática (H1).** Al final de cada noche, la pila se reescala de forma uniforme para que su norma por capa
  no pase de 1.
  - Es el renormalizado del sueño (Tononi y Cirelli): todas las poblaciones se rebajan por el mismo factor, y la
    siguiente noche puede compensar lo que falte.
  - Además deja a la pila y a la conjunta con el mismo presupuesto, que es el control de §16.4 hecho por construcción.
  - Sin rebaja (H0), cada población escribe con su propia norma y la de la pila crece como √k. A la tercera noche ya
    está por encima de la región de confianza medida (1–1,4, §16.9).

Cada noche son 3 cadenas × 24 mundos = 72 mundos: una sola ejecución. La conjunta es otra ejecución de 24 mundos.

## 5. Medidas

Tras cada noche, con el juez exacto y frente a Qwen solo, por familia y cadena:

1. **Ganancia por familia** (T1, T2, L, Q, C), la media sobre los 24 mundos y su error.
2. **Retención.** La ganancia en la familia del día k tras las noches k+1, k+2…, dividida entre la que tenía justo
   después de su noche.
3. **Contribución de cada noche.** El juez sin la población de la noche k (ablación). ¿Sigue cada noche pagando su
   sitio en la pila?
4. **Hueco entre sustituto y juez.** La ganancia que predice el sustituto menos la del juez, por noche y cadena. Mide
   cuándo la pila sale de la región de confianza.
5. **Norma por capa de la pila,** y el factor de rebaja en H1.

## 6. Qué cuenta como resultado

1. **Componer noche a noche (R-H0 o R-H1).**
   - Tras la noche 3, T, L y Q están cada una por encima de Qwen (p < 0,05).
   - Cada una retiene al menos el 80 % de la ganancia que tenía justo después de su noche.
   - C no baja de Qwen más que el error.
2. **Mejor que aprenderlo todo de una vez.** El total de la cadena supera al de la conjunta con los mismos ticks.
3. **La rebaja.**
   - Si R-H1 retiene igual o más que R-H0 y su hueco entre sustituto y juez es menor, el renormalizado es necesario para
     encadenar noches sobre el sustituto fijo.
   - Si R-H0 no diverge en tres noches, la región de confianza es más ancha de lo medido con una sola población.
4. **El repaso.** Si N-H0 retiene claramente menos que R-H0, el intercalado es necesario, como en el cerebro y como
   anticipaba §13.
5. **Lejana frente a cercana.**
   - Si L compone y Q no, el choque de direcciones necesita una percepción mejor: la pregunta "¿actual o archivada?"
     está en la neurona propia (§8).
   - Si Q compone, la población lee esa distinción.

## 7. Implementación

1. **Familias candidatas** en `parasite_world/tasks.py`, en un diccionario aparte, con sus tests de verificador. Una
   herramienta pequeña para N0 (acierto y margen libre de Qwen).
2. **Trazado y percepción de Qwen sobre las familias nuevas.** Hace falta la G y el margen libres de vida y reservadas
   para L y Q, y la percepción de la propia neurona (`parasite_embed_diag.py`). Es una sola vez: con lote 4 y fp32, son
   unos minutos.
3. **Huéspedes virtuales ligeros.** Hoy cada huésped virtual copia la G de Qwen (118 MB por mundo). Como G es la misma
   para todos, un huésped virtual pasa a ser **sólo su vector de margen** (unos KB): la G de Qwen se carga una vez y cada
   mundo lleva su m. Es lo que permite 24 pilas distintas por cadena sin coste. `parasite_fixed_surrogate.py` acepta una
   pila de poblaciones con su escala s_k.
4. **Pago por conjunto de familias** en `parasite_ps1.py`. Se paga por las familias del día y, con repaso, también por
   las anteriores y C. La mezcla del tick sigue §4. Sustituye a los modos fijos `niche`, `outside` y `full` en estos
   brazos, sin cambiarlos en los demás.
5. **El juez** ya admite pilas (`;`). Le falta la escala s_k por población y el informe por familia nueva.
6. **El día** (`parasite_day.py`, nuevo). Reutiliza la generación libre exacta del juez con pila. Por mundo y pregunta
   nueva del fondo trazado, registra el veredicto, el margen libre real y el predicho por el sustituto. Escribe la lista
   de preguntas vividas por mundo, que la noche usa como su conjunto de vida (`parasite_ps1.py --life-from`).
7. **Script de cadena** (`chain-nights.sh`): día k → noche k → huéspedes virtuales de la ronda k+1 → juez.

**Coste estimado:**
- N0 y los trazados: unos 15 minutos;
- cada noche: 3–4 minutos;
- cada día: 1–3 minutos (72 mundos, unas 200 preguntas cada uno);
- cada juez: unos 3 minutos por cadena;
- en total, menos de una hora de máquina.

## 8. Riesgos

- **Que L no tenga margen cerca de 0.** Con una escritura acotada sólo cambian los veredictos cercanos al margen, y una
  familia difícil puede estar lejos de él. N0 lo mide antes.
- **Que A propia domine.** A rompe C (−44,6 en exacto) y la noche 2 gastaría su repaso de C en repararla. Si eso tapa a
  L, se repite con la A con compuerta (p3), que apenas rompe (§16.8).
- **Ocho A para 24 mundos.** Cada A sirve a tres mundos, así que las cadenas no son 24 réplicas independientes de A.
  Los errores se calculan sobre las 8 A, como en §16.9.
- **La conjunta con norma 1 frente a la pila H0 con norma √3.** No es una comparación justa en presupuesto; H1 sí lo es.
  El resultado 2 se lee sobre R-H1.

## 9. Preguntas para validar

1. ¿Las familias L (elegida en N0 entre `add3`, `sub2`, `mul1` y `mid3`) y Q (`archivedq8`)? ¿O prefieres otra
   familia cercana u otra lejana?
2. ¿La A propia de p1-fix como noche 1, la de §16.9? ¿O la A con compuerta, que apenas rompe?
3. ¿La mitad del tick para el repaso?
4. ¿Rebaja uniforme a norma 1 por capa?
5. ¿Tres noches de 2.000 ticks?
6. ¿Un día con unas 200 preguntas nuevas por mundo, todas repasadas por igual, sin priorizar todavía?

Lo que queda para después: el repaso priorizado (el día ya registra lo necesario), el sueño ruidoso y la consolidación en pesos (VISION §6.3–§6.5).

## 10. Implementación (04/12/2026)

El usuario validó las seis preguntas de §9 con "aplica tus sugerencias y criterio propio", y se tomaron las respuestas
por defecto.

**Herramientas**
- `parasite_world/tasks.py`: candidatas `add3`, `sub2`, `mul1` y `mid3` en `HEADROOM`, aparte de `FAMILIES` y
  `COMPETENT`.
- `tools/parasite_nights.py`: los subcomandos `n0`, `pool`, `init`, `day`, `consolidate` y `judge`.
- `parasite_ps1.py --night FILE --arm-set night`. La G es la de Qwen para todos los mundos y el margen es el real de cada
  mundo, medido de día. La población es la de §16.9: darwin, τ 0, percibe la neurona propia.
- `parasite_free_margin.trace_part_batched` devuelve además el contexto del paso crítico y el inicio de la escritura.
- `runs/parasite-nights/chain-nights.sh`: por ronda, día → noche → consolidar → juez con ablaciones.

**Lo que se decidió al implementar**
1. **El margen de la noche es el real del día,** medido en el contexto crítico de Qwen: la misma cantidad que G
   linealiza. Su signo se ajusta al veredicto real del día.
   - Así, cada día recentra el sustituto a orden cero sin trazar nada.
   - Sólo la escritura nueva de la noche va a primer orden.
2. **Un fondo único** (`runs/parasite-nights/pool/pool.pt`, 2.700 preguntas), trazado una vez en 323 s. Contiene:
   - por grupo y ronda, 200 preguntas de vida nuevas, a partir del índice 2.000 para no repetir las de vidas
     anteriores;
   - las reservadas: T y C son las de siempre (700); L y Q, 200 nuevas cada una.
3. **Los huéspedes virtuales no existen como archivos.** G se carga una vez y cada mundo lleva sólo su vector de
   margen.
4. **La rebaja de H1 es un único factor por mundo,** c = 1 / max(1, norma media por capa de la pila sobre las preguntas
   del día), aplicado a todos sus miembros.
5. **La conjunta** usa 400 preguntas (100 por grupo) y 4.000 ticks.

**Comprobaciones superadas**

| comprobación | resultado |
|---|---|
| percepciones del fondo frente a `embeddings.pt` (700 reservadas) | idénticas (0,0) |
| trazado del fondo frente a `qwen.pt` de §16.9 (700) | veredictos 1,000, error relativo de G 6e-5 |
| fila de Qwen del día frente al fondo | veredictos 1,000, margen 6e-5 |
| noche corta (40 ticks, 24 mundos) | 9 s, pico de GPU 2,5 GB |

**N0** (`runs/parasite-nights/n0`, 100 preguntas por candidata, Qwen solo en generación libre):

| candidata | acierta | \|m\| < 1 | \|m\| < 2 |
|---|---|---|---|
| `add3` | 43 % | 25 % | 46 % |
| `sub2` | 85 % | 10 % | 18 % |
| `mul1` | 74 % | 17 % | 34 % |
| **`mid3`** | **46 %** | **53 %** | **84 %** |

**L = `mid3`**: en las reservadas, Qwen acierta 69 de 200.

**Primer día** (R-H0, ronda 2, sólo A en la pila), 198 preguntas nuevas en 53 s:

| grupo | Qwen | Qwen + A, real | Qwen + A, según el sustituto |
|---|---|---|---|
| T | 29 / 48 | +4,6 | +4,6 |
| C | 43 / 50 | 0,0 | +0,5 |
| L | 46 / 100 | −14,8 | −10,2 |

La A de tablas rompe `mid3`, la familia nueva. La noche 2 tiene que aprender L encima de ese daño.

## 11. Primeras cadenas, con la G fija de Qwen (04/12/2026)

`runs/parasite-nights/{R-H0,R-H1,N-H0,J}`. Juez exacto en las 1.100 reservadas, 24 mundos. Es la ganancia frente a
Qwen, con el error estándar sobre los mundos. Qwen acierta 96/200 en T, 69/200 en L, 104/200 en Q y 449/500 en C.

| cadena, tras | T | L (`mid3`) | Q | C | total |
|---|---|---|---|---|---|
| A sola (la ablación de la noche 2) | +30,6 | −19,4 | +0,8 | −44,6 | −32,6 |
| R-H0, noche 2 | +28,4 ± 2,2 | **+38,7 ± 2,7** | +12,8 | +6,0 ± 1,5 | **+85,8** |
| R-H1, noche 2 | +25,1 ± 1,9 | **+42,0 ± 1,5** | +11,0 | +8,5 ± 1,0 | **+86,6** |
| N-H0, noche 2 (sin repaso) | +10,8 | +23,0 ± 5,7 | +4,4 | −20,8 ± 6,3 | +17,4 |
| R-H0, noche 3 | +40,0 | +12,0 ± 5,3 | +20,2 | −11,5 ± 6,3 | +60,8 |
| R-H1, noche 3 | +37,8 | +20,3 ± 2,3 | +16,8 | −4,8 ± 1,6 | +70,2 |
| N-H0, noche 3 | +34,3 | +4,9 ± 6,6 | +14,2 | −39,7 ± 12,6 | +13,8 |
| conjunta (una población, T+L+Q+C, 4.000 ticks) | +28,8 | +20,5 | +11,1 | −0,8 | +59,6 |

**Lectura**
1. **La noche 2 compone.** Se aprende la familia nueva, de 69 a ~110/200. T conserva el 82–93 % de lo de A, y se repara
   el daño de A en C, que pasa de −44,6 a +6 / +8,5.
   - Q mejora sin entrenarse (+11 a +13). Es transferencia de B, no de A.
   - Supera a la conjunta (+86 frente a +60), aunque la conjunta sí se entrenó en Q.
   - Matiz de presupuesto: la cadena acumula 4.000 + 2.000 ticks y la conjunta 4.000. La conjunta tiene norma 1, igual
     que R-H1.
2. **Sin repaso se olvida,** como predicen los sistemas complementarios (VISION §4.2) y como ya vio §13.
   - T cae de +30,6 a +10,8.
   - C se rompe (−20,8).
   - L se aprende peor (+23).
   - El repaso es imprescindible.
3. **La noche 3 falla con la G fija.** Gana en T y en Q, pero pierde más de la mitad de L y empuja C a negativo.
   - El sustituto creía que L seguía en +52 a +62.
   - **La causa la mide el día 3:** con A + B en la pila, el margen real de L se separa del predicho en 2,4 de mediana
     (1,7 con H1), frente a 0,27 en el día 2 con sólo A.
   - `mid3` vive cerca del margen (la mitad de sus preguntas tiene |m| < 1), y B empuja fuerte justo ahí. El huésped
     real ya no está cerca de Qwen en esas preguntas, y la G de Qwen deja de describir el efecto de la escritura nueva.
   - **Esto corrige §16.9:** el sustituto fijo vale para apilar una población, no para toda la evolución.
4. **La rebaja homeostática ayuda, pero no basta.** En la noche 3, R-H1 pierde 16 y R-H0 pierde 25, y la varianza baja
   mucho (C: ±1,6 frente a ±6,3).

**El principio roto: el punto de linealización tiene que estar donde actúa la población** (VISION §5.5: el sueño del
cerebro usa el cerebro de ese día).
- **Arreglo:** el día también relinealiza. A la pasada por el contexto crítico de cada mundo se le añade la
  retropropagación, que da la G real de cada mundo con su pila (`init --relinearize`, `life_G` en `night.pt`).
- **Prueba:** las cadenas R-H0-G y R-H1-G, iguales en preguntas y semillas; sólo cambia la G.

## 12. Relinealizar no basta; verificar el paso sí (04/12/2026)

**1. Relinealización diaria** (R-H0-G). El día también da la G real de cada mundo con su pila.
- **Resultado de la noche 2: −115,5 en total, bimodal.** En 13 de 24 mundos, sobre todo con las A 0, 1, 3 y 5, Qwen se
  rompe por completo: C llega a −400 de 449 y L queda en −69 de 69. En el resto, L sube unos +45.
- **No es un error de código.** En exacto, con 0,1·B, la G relinealizada predice el cambio del margen casi exactamente:
  −0,20 frente a −0,23, +0,29 frente a +0,27, +0,73 frente a +0,68.
- **La causa es el sustituto mismo.** Sólo mira una pareja de tokens (la respuesta frente a la competidora en el paso
  crítico). Con B entero, el margen de esa pareja **sube**, pero la generación falla porque gana un tercer token o se
  rompe un paso posterior.
  - La selección encontró esa explotación en la mitad de los mundos (VISION §4.6: el agente explota el sueño).
  - Con la G de Qwen no la encontró en la noche 2, pero en la noche 3 sí se pasó de largo (§11).

**2. El principio: la noche propone la dirección y el mundo decide el paso.** Al consolidar, cada mundo prueba en exacto
la población nueva a escalas 0, ¼, ½ y 1 sobre las 198 preguntas que vivió ese día. Se queda con la escala que más
acierta (`init --verify 0,0.25,0.5,1`). Las reservadas no se tocan. Después se aplica H1.

**Aciertos medios por mundo en las preguntas del día, según la escala de la población nueva:**

| cadena, noche | 0 | ¼ | ½ | 1 | escala elegida (moda) |
|---|---|---|---|---|---|
| R-H1-V, noche 2 | 107,9 | 135,3 | **144,0** | 142,7 | ½ (16 mundos); 1 (8) |
| R-H1-V, noche 3 | 122,9 | 132,6 | **135,7** | 123,9 | ½ (20) |
| R-H1-GV, noche 2 | 107,9 | 116,4 | **116,8** | 93,8 | dispersa; 0 en 5 mundos |
| R-H1-GV, noche 3 | 116,2 | 125,4 | **128,3** | 102,0 | ½ |

**Juez exacto en las reservadas** (ganancia frente a Qwen; R-H1 es §11, sin verificar):

| cadena, tras | T | L | Q | C | total |
|---|---|---|---|---|---|
| R-H1, noche 2 | +25,1 | +42,0 | +11,0 | +8,5 | +86,6 |
| **R-H1-V, noche 2** | +31,0 ± 2,1 | +40,2 ± 1,5 | +14,7 ± 1,3 | +8,9 ± 0,9 | **+94,8** |
| R-H1, noche 3 | +37,8 | +20,3 | +16,8 | −4,8 | +70,2 |
| **R-H1-V, noche 3** | **+42,3 ± 1,1** | **+29,0 ± 2,5** | **+19,7 ± 1,1** | **+4,1 ± 1,3** | **+95,1** |
| R-H1-GV, noche 2 | +29,8 | +7,5 ± 6,1 | +13,8 | −19,0 ± 7,0 | +32,1 |
| R-H1-GV, noche 3 | +37,4 | +3,5 ± 7,6 | +20,1 | −24,0 ± 7,0 | +37,0 |
| conjunta, 4.000 ticks | +28,8 | +20,5 | +11,1 | −0,8 | +59,6 |

En R-H1-V, noche 3, los 24 mundos son positivos en T, L y Q, y 19 de 24 en C.

**Lectura**
1. **Con la G fija, el margen real del día, H1 y el paso verificado, las noches se acumulan:**
   - **T** crece de noche en noche: +31,0 y después +42,3.
   - **L** retiene el 72 % (de +40,2 a +29,0). No llega al 80 % de §6.
   - **Q** pasa de +14,7 (transferencia) a +19,7.
   - **C** queda por encima de Qwen.
   - Con tres poblaciones en la pila, el total es +95,1 frente a +59,6 de la conjunta.
2. **El fallo de la noche 3 de §11 era sobre todo de paso.** La noche se pasa de largo: con la población entera
   (escala 1) se acierta menos que con la mitad, y menos que sin ella en la noche 3 (123,9 frente a 122,9 y 135,7).
   Verificar el paso lo arregla sin cambiar la G.
3. **Relinealizar empeora las cosas,** incluso verificando.
   - La verificación rechaza los mundos más explotados (escala 0 en 5).
   - Pero la explotación es parcial y en las preguntas del día hay pocas de C (50), así que el daño en C y L no se ve
     bien.
   - La G de Qwen resulta más robusta para proponer direcciones que la del huésped actual. Lo más probable es que, en un
     huésped ya desplazado, la pareja de tokens del contexto crítico de Qwen sea un peor indicador. Se queda la G fija.
4. **Lo que dice de la visión.**
   - El sueño (el sustituto) sirve para **proponer**, no para **decidir cuánto**. Por la mañana, el mundo regula la
     fuerza de lo consolidado.
   - Es la homeostasis medida, no fijada: la escala elegida suele ser ½.

**Siguiente**
- Más noches (4–5 días, con familias nuevas) para ver si la acumulación sigue.
- Una rejilla de escalas más fina alrededor de ½.
- Un repaso que proteja mejor L.
- Una segunda semilla de A.

## 13. Cuarta noche: `linear` (05/12/2026)

El usuario pidió continuar con `linear`, la familia que B1 no movió (COLONIA-HUESPED §30.10).
- **N0:** Qwen acierta el 2 %, pero el 21 % de sus fallos tiene m > −1 en el primer token donde se aparta de la
  respuesta.
- **Fondo ampliado:** `extend` añade el grupo `Lin` (200 reservadas, Qwen acierta 3) y la ronda 4 de todos los grupos.
  Sólo se trazan las 1.200 preguntas nuevas, en 170 s.
- **Continuación de R-H1-V, ronda 4:** 100 preguntas de `Lin` y unas 25 de T, L, Q y C, con paso verificado y H1.

**Juez exacto, 1.300 reservadas.** "Sin noche k" es la ablación de esa población:

| | T | L | Q | C | Lin | total |
|---|---|---|---|---|---|---|
| tras la noche 3 (§12) | +42,3 | +29,0 | +19,7 | +4,1 | — | +95,1 |
| **tras la noche 4** | **+41,0 ± 1,1** | **+38,7 ± 3,1** | **+18,0 ± 1,1** | +1,0 ± 1,6 | **+3,4 ± 0,3** | **+102,0** |
| sin la noche 4 | +38,6 | +29,8 | +15,2 | +4,3 | +2,2 | |
| sustituto, tras la noche 4 | +41,2 | +45,8 | +15,4 | −3,9 | **+36,9** | |

En `Lin`, 23 mundos son positivos y ninguno negativo (p = 6e-10).

**Lectura**
1. **`linear` se mueve, pero poco.** Pasa de 3 a unas 6,4 de 200 (+3,4 ± 0,3).
   - Más de la mitad ya venía de las noches anteriores, por transferencia (+2,2 sin la noche 4).
   - Es un efecto real (23 de 24 mundos) y el doble que Qwen, pero sigue siendo diminuto.
2. **La cuarta noche no borra lo anterior y además recupera L** (de +29,8 a +38,7). El repaso de L en el día 4 ayuda.
   - T y Q se mantienen.
   - C queda en Qwen.
   - El total sube a +102,0, con 4 poblaciones en la pila.
3. **El sustituto se equivoca de cabo a rabo en `linear`:** +36,9 predicho frente a +3,4 real. Ve sólo el 22 % de los
   cambios del día.
   - **La causa:** las respuestas de `linear` tienen varios tokens (signo y cifras), y el margen libre mira sólo el
     primer token donde la generación se aparta de la respuesta.
   - Darle la vuelta a ese token no basta si el siguiente también falla.
   - En las familias anteriores la respuesta se decidía, en la práctica, en un solo token.

**El principio roto: el sustituto tiene que ver toda la respuesta, no un token.** Bajo generación greedy, la respuesta
sale entera si y sólo si, forzando la respuesta correcta, cada uno de sus tokens gana en su paso.
- Con m_k = logit(ref_k) − max de los demás en el paso k, se acierta ⇔ min_k m_k > 0.
- **El sustituto que lo ve:** v = 1[min_k (m_k + f·D·G_k) > 0], con una G por paso de la respuesta.
- Para `linear` son de 2 a 4 pasos, así que se guardan de 2 a 4 G por pregunta. El día mide los m_k reales igual que hoy
  mide uno.
- Esto vale también para cualquier respuesta corta de varios tokens. GSM8K, con razonamiento libre de cientos de
  tokens, es otro problema.

## 14. El sustituto de la respuesta entera, y por qué `linear` sigue sin moverse (05/12/2026)

**El sustituto** (`parasite_nights.py seq`, `init` con `seq`, `parasite_ps1.py`).
- Para cada paso k de la respuesta correcta, forzada y con el token de fin, se guardan:
  - m_k = logit(ref_k) − max de los demás;
  - su G en Qwen.
- Una pregunta se acierta si min_k (m_k + f·D·G_k) > 0. El crédito va al paso que decide.
- El día mide los m_k reales de cada mundo en una sola pasada.
- **La equivalencia es exacta:** "acierta en generación greedy" ⇔ "min_k m_k > 0". Coincide al 1,0000 en las 3.900
  preguntas del fondo y en los 24 mundos del día.
- Ve en `Lin` el 60 % de los cambios del día, frente al 22 % del sustituto de un token.
- 11.787 pasos, 3,0 por pregunta, trazados en 769 s.

**R-H1-VS, ronda 4:** R-H1-V restaurada tras la noche 3, y la misma noche de `linear` con el sustituto nuevo.

| | T | L | Q | C | Lin | total |
|---|---|---|---|---|---|---|
| R-H1-V, ronda 4 (§13, un token) | +41,0 | +38,7 | +18,0 | +1,0 | +3,4 | +102,0 |
| R-H1-VS, ronda 4 (respuesta entera) | +37,6 | +35,3 | +14,9 | +5,0 | +2,5 | +95,3 |

Ver mejor no sirve: en `Lin`, la noche 4 añade +0,2 (+2,3 sin ella).

**¿Hay algo que aprender?** Se escribe, para cada pregunta que Qwen falla, su propia dirección: la suma de las G de sus
pasos débiles, con norma por capa s. Es una cota con oráculo, porque usa la respuesta.

| familia | Qwen falla | arregladas, s = 0,02 / 0,05 / 0,1 / 0,2 / 0,3 | con alguna s | una dirección común, de desarrollo (s = 0,05): arregla / rompe |
|---|---|---|---|---|
| `Lin` | 197 | 26 / 24 / 24 / 14 / 5 | 45 | 8 / 0 de 3 |
| L (`mid3`) | 131 | 68 / 75 / 52 / 33 / 25 | 94 | 32 / 37 de 69 |
| T | 104 | 49 / 78 / 84 / 61 / 33 | 90 | 35 / 17 de 96 |

- Con la dirección propia de cada pregunta, `Lin` tendría entre 26 y 45 rescates. Las poblaciones sacan +3.
- En L y T, las poblaciones capturan cerca de la mitad de la cota (+40 de unos 80); en `Lin`, menos del 10 %.
- **Las direcciones propias son casi ortogonales entre preguntas en todas las familias** (coseno medio 0,07 en `Lin`,
  0,06 en L, 0,14 en T). Una dirección común no basta en ninguna: en L arregla 32 y rompe 37.
- Lo que una población consigue en L lo consigue **leyendo la pregunta**: su escritura depende de su percepción.

**¿Qué puede leer?** Sondas lineales (ridge) sobre la entrada de down_proj en el último token del prompt. Se entrenan
con las preguntas de vida y se evalúan en las reservadas:

| qué | capas 0–10 (el hábitat) | capas 0–22 | clase mayoritaria |
|---|---|---|---|
| `mid3`: qué posición es la del medio | 0,66 | — | 0,40 |
| `Lin`: signo de la respuesta | 0,73 | 0,56–0,70 | 0,51 |
| `Lin`: primera cifra | 0,22–0,24 | 0,15–0,27 | 0,34 |
| `Lin`: última cifra | 0,08–0,12 | 0,09–0,14 | 0,14 |

**Lectura.** Al terminar de leer el prompt, Qwen sabe qué número es el del medio y el signo del resultado de `linear`,
pero **no sus cifras, en ninguna de las 24 capas.**
- Una escritura que depende de lo que Qwen representa puede expresar lo que Qwen sabe y no dice. Es el caso de L y de T,
  y de la calibración de §30.9.
- No puede producir un resultado que Qwen no calcula. La cota de 26–45 rescates en `Lin` necesita conocer la respuesta,
  es decir, un oráculo.
- **El sustituto ya no es el límite. El límite es lo que el huésped representa.** El enunciado de B1 ("lo que Qwen no
  sabe no aparece") se precisa así: aparece lo que Qwen representa, aunque no lo diga.

**Lo que abriría `linear` es que la colonia calcule por sí misma.** Hasta ahora sólo leía y escribía. Hay dos vías:
1. **Percibir durante la generación,** no sólo al final del prompt. Las cifras se deciden token a token, y lo que Qwen
   representa en esos pasos puede ser distinto. Es barato de sondar antes de construir nada.
2. **Colonias con canales entre individuos** (SPEC-PARASITOS-CANAL-SINERGIA). Una red propia que combine lo que leen
   varias neuronas. Es la visión de §1: la colonia como red que controla al huésped, no como un conjunto de empujones
   independientes.

## 15. Qué representa Qwen mientras escribe, y desde dónde se puede dictar una cifra (05/12/2026)

`parasite_gen_probe.py` (`runs/parasite-nights/gen-probe`): 3.000 preguntas `linear` nuevas para entrenar y 1.000 para
evaluar (las 200 reservadas primero). La respuesta correcta va forzada. En cada paso de la respuesta se guardan:
- el residual de las 25 capas;
- las neuronas propias de las 24 capas.

**Sondas (ridge) del token que toca, por paso:**

| paso | Qwen forzado acierta | clase mayoritaria | mejor sonda (residual / neuronas, cualquier capa) | en los pasos que Qwen falla |
|---|---|---|---|---|
| primera cifra | 0,22 | 0,29 | 0,33 / 0,33 | 0,24 / 0,25 |
| segunda cifra | 0,08 | 0,115 | 0,18 / 0,18 | 0,15 / 0,16 |

**Al final del prompt** (exactitud para los operandos; R² para el resto):

| | capas 1–17 | capas 18–23 |
|---|---|---|
| operandos a, b, c, x, y | 1,00 desde la capa 1 (0,96–1,00 en las neuronas de la 0) | 0,86–1,00 |
| a·x | R² 0,70–0,93 | baja a 0,66–0,73 |
| f | R² 0,55–0,83 | baja a 0,36–0,45 |

**Qwen lee el problema perfectamente y no lo resuelve.** Tiene los cinco operandos exactos desde la capa 1. Tiene una
idea aproximada del tamaño del resultado: R² 0,8, que con una desviación típica de unas 25 unidades es un error de unas
10. Las cifras exactas no están ni al final del prompt ni mientras las escribe, en ninguna capa. La propuesta 1
(percibir durante la generación) queda descartada como fuente de las cifras.

**Desde dónde se puede dictar una cifra, si se conociera.** Juez exacto, generación libre, las 200 reservadas (Qwen
acierta 3). En la posición que genera cada cifra se escribe una dirección en el espacio de neuronas propias de cada
capa del bloque, y se compara la cifra correcta con una equivocada.

| dirección | bloque de capas | s = 0,1 | 0,2 | 0,4 | 1,0 |
|---|---|---|---|---|---|
| media de las G de la cifra en las preguntas de vida, sin la parte común | 0–10, desde el prompt | 7 | 7 | 6 | — |
| la misma, con una cifra equivocada | 0–10, desde el prompt | 2 | 1 | 3 | — |
| W_downᵀ (desembebido de la cifra − media de las cifras) | 0–10 | 3 | 3 | 3 | 5 |
| | 11–17 | 5 | 5 | 8 | 5 |
| | **18–23** | **26** | **42** | **106** | **162** |
| | 18–23, cifra equivocada | 4 | 3 | 1 | 0 |

- **El sustituto lineal engaña a esta escala.** Con s = 0,2 predecía 202 de 281 pasos de cifra arreglados. Una
  dirección común a todas las cifras arreglaba los mismos. Pero en exacto, desde las capas 0–10, apenas pasa nada.
- **Desde las capas 0–10 una cifra no se dicta, ni conociendo la respuesta.** Desde las 18–23 sí, y es específico
  de la cifra: con la cifra equivocada da 0.

**Lo que `linear` pide.** No basta con dirigir. Una colonia que lo abra tiene que:
1. leer los operandos, que Qwen ya representa exactamente en las capas tempranas;
2. **calcular** f, que Qwen no calcula;
3. **dictar** cada cifra desde las capas tardías, en el paso que la genera, así que tiene que saber en qué paso está.

Es justo la división sensor → actuador de SPEC-PARASITOS-CANAL-SINERGIA, con dos cambios: el canal lleva un resultado
calculado, y los actuadores viven en las capas 18–23 y actúan por paso de generación. Ver allí §7.

## 16. Hábitat abierto a las 24 capas (05/12/2026, primera prueba)

**Implementación.**
- `parasite_nights.py relayer`: el mismo fondo de preguntas, retrazado en las capas 0:24 (`runs/parasite-nights/pool24`).
  En las capas 0–10 coincide con el fondo anterior: G con error relativo 6e-6 y percepciones idénticas.
- Cada miembro de la pila conserva su propio hábitat (`layers`), y la pila lo coloca en el de la cadena.
- La homeostasis promedia sólo sobre las capas en las que la pila escribe.
- `init --stack-from C --upto r` ramifica una cadena tal como estaba tras la ronda r: deshace los factores de
  homeostasis posteriores.
- La noche toma el hábitat de su `night.pt`. Los parásitos parten uniformes en las 24 capas y se mueven por el grafo
  del sustrato `qwen05-24L-k8`.

**R24-Lin: R-H1-V tras la noche 3, y la noche de `linear` con el hábitat de 24 capas.**

| | T | C | L | Q | Lin | total |
|---|---|---|---|---|---|---|
| R-H1-V, ronda 4 (hábitat 0–10) | +41,0 | +1,0 | +38,7 | +18,0 | +3,4 | +102,0 |
| R24-Lin, ronda 4 (hábitat 0–23) | +40,6 | −13,4 | +39,2 | +20,4 | +3,0 ± 0,3 | +89,8 |
| R24-Lin sin el miembro nuevo | +42,3 | +4,1 | +29,0 | +19,7 | +2,4 | +97,5 |

- **Dónde se instalan:** el 35 % de los vivos en las capas 0–10, el 42 % en las 11–17 y el 23 % en las 18–23. Al azar
  sería 46 / 29 / 25. Hay un pico en la capa 22 (7 %).
- La escritura satura la cota en todas las capas (4 % de la norma en cada una), así que el reparto de la norma no
  sigue al de la población.
- **El paso verificado** eligió casi siempre ¼. Aciertos del día según la escala: 0 → 73,2; ¼ → 76,7; ½ → 74,6;
  1 → 52,5.
- **El miembro nuevo aporta +0,6 en `Lin`, ayuda en L (+10) y daña C (−17,5).** El sustituto vio el daño en C (−13,4
  predicho) pero prometía +38,9 en `Lin`. En las capas tardías, el sustituto lineal de un token con escritura constante
  sobrestima mucho, como ya mostró §15.
- **Lectura:** abrir el hábitat no abre `linear` por sí solo. Las capas tardías dictan, pero hace falta saber qué cifra
  dictar y en qué paso, y la población sólo percibe el final del prompt y escribe lo mismo en todas las posiciones.
  Queda pendiente CANAL-SINERGIA §7: escritura por paso y un resultado calculado.

**R24-L** (la noche de L con el hábitat de 24 capas, desde la ronda 1): interrumpida por el operador a mitad de la
noche. Sólo hay día: A solo en el día de L da −14,8 en L, como en R-H1-V. Pendiente.

Nota: D: se llenó durante el primer intento. Los `night.pt` de R-H0-G y R-H1-GV y `pool/pool-r23.pt` se movieron a
`E:/archive-gato-y-raton` (ver `runs/parasite-nights/MOVED-TO-E.txt`).
