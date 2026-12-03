# SPEC · Los parásitos sobre lo aprendido en B: ¿explotan la recompensa en la misma dirección?

Estado (02/12/2026): **validada e implementada; P0, PS1, PSx, D0 y D1 hechos. La síntesis está en §14, corregida por la revisión de §15.**
- Une dos líneas: el ecosistema de parásitos ([SPEC-ECOSISTEMA-PARASITOS](SPEC-ECOSISTEMA-PARASITOS.md),
  `lib/python/parasite_world`) y lo aprendido con los genomas compactos y su economía
  ([SPEC-COLONIA-HUESPED](SPEC-COLONIA-HUESPED.md) §30–§31).

## 1. La pregunta

La indicación del usuario: llevar el experimento al mundo de parásitos con **las mismas tareas** (las tablas emparejadas
y las familias competentes de §30.13) y **las mismas capas** de Qwen (0–10). La hipótesis es que los parásitos
deberían **explotar la recompensa en la misma dirección** que encontró la evolución de los vectores.

En B, la evolución encontró dos cosas (§30.9–§30.10, §31.17):
1. **un calibrador del sesgo de recencia de Qwen:** empujar hacia la tabla que va primera, con un tercio de mejora
   común a las dos preguntas de cada escena;
2. con el pago completo, **una dirección que además no daña** (y en vivo, que ayuda) en las tareas competentes.

La pregunta, operativa: una población de parásitos (individuos en neuronas, que perciben localmente, se mueven,
aprenden en vida, se reproducen y cobran por el veredicto), ¿termina escribiendo en Qwen algo **alineado** con esas
direcciones, y con el mismo **patrón de rescates**?

## 2. Qué se transfiere y qué cambia

| | genomas de B (B1, B3) | parásitos |
|---|---|---|
| el individuo | una dirección fija densa por capa (88–704 números sobre una base del espacio de filas de W_down) | un escalar de perturbación en **su** neurona, decidido cada token por una pequeña red generada de su especie y su código (64 números) |
| lo que escribe la población | cada individuo, su dirección entera | la suma dispersa de todos: Σ_i a_i · e_{nodo_i}, unos 750 parásitos por capa de 4 864 neuronas (8 192 por mundo) |
| la cota | f · β‖h‖ por capa | β‖h‖ por capa, repartida entre los que actúan en ella (β = 0,05, la misma) |
| lectura | ninguna (B3); compuerta en B2 | percepción local (su activación, sus vecinos, la señal, el estado compartido): lee por construcción |
| el pago | el veredicto **propio** de cada individuo en las mismas preguntas | **un** veredicto por mundo y tarea, repartido por elegibilidad (\|a\| acumulado) |
| aprendizaje | sólo selección (mutación + cruce) | selección + aprendizaje en vida (regla de tres factores) + herencia lamarckiana |
| lo que ya se vio | B1 y B3: positivo, reproducible, en vivo (§31.17) | EP2 exploratorio; la comunicación y el crédito, nulos en las sondas (§17.6–§17.10) |

**Dos diferencias de fondo, que son las que pueden hacer que falle:**
- **La interfaz.** En §30.1 y §30.3, 27 neuronas sueltas eran un agujero ~70 veces más estrecho que la capa, y la
  dirección útil vive repartida por las 896 dimensiones del espacio de filas. Pero los parásitos son muchos más (unos
  750 por capa) y pueden **moverse** hacia las neuronas que importan y elegir el signo. Si unos cientos de neuronas
  por capa bastan para expresar la dirección útil es una pregunta medible, y se mide primero (P0).
- **El crédito.** En B3 cada individuo cobraba por su propio veredicto en las mismas preguntas, y la selección veía su
  contribución sin mezcla. En los parásitos, un mundo entero produce un veredicto, y se reparte por elegibilidad entre
  miles. La señal por individuo es mucho más débil: las sondas de crédito dieron nulo (§17.10). B3 sugiere una vía
  dentro de la física: muchos mundos en paralelo con las mismas tareas (16 caben en un lote) son una población de
  colectivos que se puede comparar tarea a tarea.

## 3. Fases

### P0 · ¿Pueden unos cientos de neuronas por capa expresar la dirección? (sustituto, minutos)

Con las trazas de Qwen solo en las tablas y las competentes (las de B3a-s, más el gradiente por neurona), el alcance a
primer orden de una escritura restringida a n neuronas por capa en las capas 0–10:
- **n neuronas elegidas por |u_j|,** donde u es una dirección útil conocida (la del gradiente de §30.2, y la media de
  la población contingente de B3a-x), con el signo de u_j;
- **n neuronas al azar,** con el mejor signo para cada una;
- con n ∈ {27, 100, 250, 750, 2 000, 4 864}, al 0,1, 0,3 y 1,0 de la cota;
- en la ventana completa y en la causal.

Se mide qué parte del efecto de u conserva cada restricción, y los rescates y daños predichos en preguntas reservadas.

**Qué decide:**
- **Con unos 750 neuronas por capa** (la ocupación de un mundo) se conserva una parte grande del efecto, si se eligen
  bien: la física de los parásitos puede expresar la dirección, y la pregunta pasa a ser si la encuentran (P1).
- **Si sólo con muchas más,** hace falta otra interfaz: por ejemplo, un parásito que escribe un pequeño vector denso en
  un parche local, o más parásitos por capa. Eso es un cambio de física, que se propondría aparte.

### P1 · La vida (exacto, con el motor actual)

El motor de `parasite_world`, con la física vigente (§17.3–§17.15) y estos cambios de configuración, no de física:
- **tareas:** las tablas emparejadas (`archivedp4`, `archivedp8`) y las competentes (`table1`, `update2last`,
  `update2first`, `add2`, `compare2`), mitad y mitad. Particiones fijas: vida (`life`), sonda y confirmación (las
  reservadas de B, `confirmation`);
- **capas: 0–10** (`--layers 0:11`), las de B;
- **el pago contra el gemelo** (`--payoff twin`, el veredicto en generación libre), como en B3a-x;
- **16 mundos** por lote, unas 2 000 tareas de vida (~50 min a 0,093 s por mundo y tarea).

**Brazos:**

| brazo | qué es | contra qué se compara |
|---|---|---|
| **veredicto** | la física con el pago contrafactual en todas las tareas | — |
| **sólo nicho** | el pago sólo en las tablas (las competentes no pagan ni cobran) | el criterio 3 de B3: ¿aprende tablas dañando fuera? |
| **C2 · sin selección** | la misma energía total, a individuos al azar (`c2`, ya existe) | el barajado de B3 |
| **C3 · ruido** | perturbaciones al azar con la misma ocupación de la cota (`c3`) | que el efecto sea ruido |
| **C6 · sin aprendizaje en vida** | η = 0 (`c6`) | qué aporta aprender en vida frente a sólo seleccionar |

El brazo "sólo nicho" es la única pieza nueva: un filtro del pago por familia, en la economía.

### P2 · Las medidas: ¿en la misma dirección?

1. **El patrón de rescates.** Con los mundos congelados (las ramas de sonda que ya existen: `probe`, `copy_worlds`),
   en las reservadas de B:
   - rescates y daños frente a Qwen solo, en tablas y en cada familia competente, forzada y libre;
   - **la tabla 2×2 de la auditoría de B1** (§30.9): la tabla pedida (actual o archivada) por su posición (primera o
     segunda). ¿Rescatan los parásitos donde rescataba B (la tabla pedida en primer lugar) y dañan donde dañaba?
   - la suma de los dos desplazamientos por escena (§30.10): ¿hay parte común?
2. **La alineación de lo que escriben.**
   - Por capa, la escritura media de cada mundo: la perturbación con signo acumulada por neurona, a lo largo de las
     tareas de sonda, en el espacio de entrada de `down_proj`, proyectada al espacio de filas de W_down.
   - Su coseno con las direcciones de B: la del gradiente de §30.2, la mixta de §30.15 y la media de la población
     contingente de B3a-x. Frente a los brazos C2, C3 y las direcciones al azar.
   - Y su evolución a lo largo de la vida: ¿se alinea al crecer la ayuda?
3. **Los linajes y el crédito.** Por mundo, la correlación entre lo que escribe cada especie (alineado o no con la
   dirección de B) y su crecimiento. Es la versión parásito de ρ(ayuda, hijos) de B3.

### P3 · Si sale positivo

La síntesis que pedía §1 de la spec de la colonia, y la confirmación del ecosistema (§10), con las trazas y el
reentrenamiento, que siguen pendientes.

## 4. Criterios

- **H1 · Ayudan:** en reservadas, el brazo de veredicto rescata más que daña frente a Qwen solo, y más que C2 y C3, en
  forzada y en libre (prueba de signo, 16 mundos).
- **H2 · En la misma dirección:** el coseno de su escritura media con las direcciones de B es claramente mayor que el de
  C2, C3 y el azar, y crece con la ayuda. El patrón 2×2 coincide con el de B: rescates en la tabla pedida primera.
- **H3 · El pago completo protege fuera:** el brazo de sólo nicho daña más las competentes que el brazo de veredicto.

**Si H1 falla y P0 era favorable,** la física de los parásitos no encuentra lo que la interfaz permitiría. El primer
sospechoso es el crédito compartido (§2), y la respuesta natural es acercar su economía a la de B3: pago por
individuo, o selección entre mundos. **Si H1 se cumple sin H2,** los parásitos ayudan por otro camino. Eso también es un
resultado: hay más de una forma de ayudar, como ya mostraron los cosenos bajos entre las direcciones útiles de B
(§30.6).

## 5. Riesgos

- **El crédito diluido entre miles** (§17.10): la causa más probable de un nulo.
- **La interfaz dispersa:** la decide P0 antes de gastar.
- **Que la comparación entre mundos sea ruidosa:** 16 mundos es una muestra pequeña de colectivos. Se informa por
  mundo, con su dispersión.
- **El coste:** unos 50 minutos por vida de 2 000 tareas con 16 mundos, más las sondas. La memoria de la máquina:
  cerrar Visual Studio antes de cargar Qwen (memoria `parasite-ecosystem`).

## 6. Preguntas para validar

1. ¿P0 primero (sustituto, minutos) y P1 sólo si P0 es favorable?
2. ¿Las mismas tareas y las capas 0–10, o dejar a los parásitos todo Qwen (24 capas) y ver dónde se instalan?
3. ¿Los brazos veredicto, sólo nicho, C2, C3 y C6, con 16 mundos y unas 2 000 tareas?
4. Si H1 falla con P0 favorable, ¿se permite acercar la economía a la de B3 (pago por individuo o selección entre
   mundos), aunque cambie la física del ecosistema?

## 7. Mitigar el riesgo del crédito, y un mundo de parásitos sobre el sustituto (propuesta, 02/12/2026, pendiente de validar)

La indicación del usuario:
1. **pagar directamente a los individuos que influyeron** y que sean ellos los que **transmitan la energía** a los que
   están conectados;
2. **simular muy rápido con un Qwen sustituto,** como la colonia "en un grafo aparte, acoplado a Qwen";
3. **apoyarse en lo que funcionó en B.**

Las piezas de B que se reutilizan:
- el sustituto lineal;
- la escritura fija por tarea, acotada por β‖h‖ y escalada por la norma de cada token;
- el veredicto binario y la economía de B3, con sus controles acoplados;
- el juez exacto con caché;
- las direcciones de B como vara de medir.

### 7.1 La clave de la velocidad: lo que escribe un mundo de parásitos es una escritura de B dispersa

En B, una escritura fija por tarea tiene un efecto a primer orden que es un producto escalar. Si cada parásito i, en la
neurona n_i de la capa l_i, escribe un valor a_i (con signo) durante una tarea, la escritura del mundo en la capa l es
el vector disperso w_l = Σ_{i en l} a_i · e_{n_i}, acotado por ‖w_l‖ ≤ 1 (la cota β‖h‖ es la misma que en B). Su efecto
sobre el margen de la pregunta q es:

  shift_q = f · Σ_l w_l · G_{q,l},   con   G_{q,l} = Σ_t β‖h_{l,t}‖ · g_{l,t}

- G son **11 × 4 864 números por pregunta** (≈ 214 KB): las 1 100 preguntas de B caben en ~240 MB.
- Evaluar 64 mundos de miles de parásitos sobre un lote de preguntas es una multiplicación dispersa: milisegundos por
  tick, sin Qwen.
- **El mismo precio que B3a-s:** primer orden, bucle abierto (los parásitos leen al Qwen sin perturbar) y escritura
  constante dentro de la tarea. Las dos primeras ya se midieron en B: el sustituto ve la elección forzada y no el daño
  de formato (§30.14). La tercera es una simplificación de la física de los parásitos (§7.4).
- **Lo que decide es siempre el exacto.** El juez escribe la escritura de cada mundo congelado con el `Writer` de B,
  generación libre con caché, sobre las reservadas.

### 7.2 El mundo PS (parásitos sobre el sustituto)

**Lo que se conserva del ecosistema:**
- individuos en neuronas del grafo de Qwen (capas 0–10, las aristas |W·W| de §4.1, como mucho 4 por neurona);
- semilla de especie y código de 64 números, de los que se genera su red (§6.2);
- movimiento por las aristas entre tareas;
- reproducción, cruce dentro de la especie, mutación y especies nuevas;
- muerte y repoblación.

**Lo que se simplifica, como en B:**
- **Una decisión por tarea, no por token.** Cada parásito decide su a_i al empezar la tarea a partir de percepciones de
  la tarea en su neurona. B mostró que la ayuda grande es una escritura fija por tarea (§30.19).
  - **Fase PS1, sin lectura:** a_i depende sólo de su estado (energía, edad, memoria, capa), no del contenido de la
    tarea. Es el análogo directo de B3, y prueba la economía y el crédito.
  - **Fase PS2, con lectura causal:** lo que percibe es la media exponencial de su activación hasta el token de la
    pregunta. Es la compuerta con memoria de §30.18, que puede expresar la lectura útil. Esto exige z por token en las
    neuronas habitadas, y se guarda sólo para el hábitat.

### 7.3 El crédito: pagar a quien influyó, y que la energía fluya por las conexiones

En B3 cada individuo cobraba por su propio veredicto, y por eso la selección funcionó. Aquí un mundo produce un único
veredicto R ∈ {−1, 0, +1} por pregunta. Tres maneras de repartirlo, como brazos comparables (misma energía total):

| crédito | quién cobra un rescate (y paga un daño) | qué necesita |
|---|---|---|
| **elegibilidad** (el actual, §7.3 del ecosistema) | todos en proporción a \|a_i\| | nada |
| **influencia directa** (la propuesta del usuario) | en proporción a su contribución con signo al margen, c_i = a_i · G_{q,l_i,n_i}: en un rescate cobran quienes empujaron hacia la respuesta correcta, y en un daño pagan quienes empujaron en contra | G: en el sustituto, gratis; en exacto, el gradiente del operador o las ablaciones (abajo) |
| **ablación por especie** | cada especie cobra su efecto contrafactual: el veredicto del mundo menos el del mundo con esa especie silenciada | en exacto, sin gradiente, con una fila por especie en el lote. Es el "audit" del ecosistema (§17.6) |

**La transmisión por las conexiones** (la segunda mitad de la propuesta):
- un individuo pagado cede una fracción τ de lo que cobra a sus vecinos en el grafo, en proporción a la conductancia;
- es la versión parásito del pago localizado de §29.4.5 y de la difusión del anillo;
- crea un gradiente de energía alrededor de las neuronas útiles: los vecinos de quien ayuda se alimentan y se
  reproducen allí, y la población puede **agregarse** donde escribir sirve, que era el objetivo de las colonias
  (agregación primero).

τ es un parámetro de la física, igual para todos. Se prueba τ ∈ {0, 0,2, 0,5}.

**El riesgo de la transmisión:** alimentar a vecinos que no aportan. Lo cuantifica el brazo con τ = 0. Y la influencia
directa usa el gradiente del operador, así que en el sustituto es instrumento del operador como en B3a-s. En exacto se
sustituye por la ablación por especie, que no usa gradiente.

**La selección entre mundos** (de B3, como respaldo): cada mundo ya tiene su propio veredicto. Una variante copia
periódicamente los mundos que más rescatan sobre los que menos. Es selección de grupos, igual que B3 lo era de
individuos. Sólo si el crédito por individuo no basta.

### 7.4 Lo que cambia respecto a la física del ecosistema, dicho claro

- **La decisión por tarea en lugar de por token,** y la percepción resumida (o en media exponencial causal, en PS2).
  Es una simplificación para poder usar el sustituto. La vida token a token sigue en el motor exacto (P1), que queda
  como verificación.
- **El crédito por influencia o por ablación, y la transmisión por las conexiones.** Es un cambio en la economía (§7.3
  del ecosistema) que la pregunta 4 de §6 dejaba en manos del usuario.
- **Lo que no cambia:** el sustrato, la cota, las especies y sus redes generadas, el movimiento, la reproducción y el
  cruce, y el pago contrafactual frente a Qwen solo como única fuente de energía por servicio.

### 7.5 Fases, rehechas

1. **P0** (§3, sin cambios): el alcance disperso. Ahora es además el techo de PS: cuánto puede expresar una escritura
   restringida a las neuronas habitadas.
2. **PS1 sobre el sustituto:** 64 mundos y miles de tareas, en minutos.
   - Brazos de crédito: elegibilidad, influencia directa y ablación por especie, cada uno con τ ∈ {0, 0,2, 0,5}.
   - Controles: sin selección (C2, acoplado como en B3), sólo nicho y sin pago.
   - Medidas: rescates y daños a primer orden en reservadas, la alineación de w con las direcciones de B, la
     agregación (dónde se concentra la población) y el crecimiento de las especies frente a su contribución.
3. **Juez exacto de PS1:** las escrituras de los mundos finales en Qwen exacto, en forzada y en libre, con la tabla 2×2.
4. **PS2:** la lectura causal (media exponencial), si PS1 deja techo y se ve que leer serviría.
5. **PSx:** la vida de los mejores brazos en exacto, sin gradiente: ablación por especie y veredicto en libre, como
   B3a-x. Y, aparte, P1 con el motor token a token, como comprobación de que la simplificación no cambió la respuesta.

### 7.6 Preguntas para validar (se suman a §6)

5. ¿Construir el mundo PS sobre el sustituto, con una decisión por tarea, antes de tocar el motor exacto?
6. ¿Los tres créditos (elegibilidad, influencia directa, ablación por especie) con transmisión τ ∈ {0, 0,2, 0,5}?
7. ¿La selección entre mundos sólo como respaldo, si el crédito por individuo no basta?
8. ¿PS1 sin lectura primero, y PS2 con la lectura causal después?

## 8. Validada (02/12/2026) y P0 hecho

**Validación del usuario:** PS1 sobre el sustituto, una decisión por tarea, P0 primero, capas 0–10, los tres créditos
con transmisión τ ∈ {0, 0,2, 0,5}.

**P0** (`runs/parasite-p0`, `tools/parasite_p0.py`, 143 s). Guarda en caché G por pregunta (todos los tokens, y desde
la tabla pedida) para las preguntas de B3, en `runs/parasite-ps-G.pt`. Una escritura restringida a n neuronas por
capa (en las capas 0–10); qué parte del desplazamiento medio de la dirección de referencia conserva, en las 700
reservadas:

| n por capa | óptimo medio (todas las familias): las n mayores \|u_j\| | ídem, n al azar con la mejor dirección sobre ellas | dirección fija mixta de §30.15, las n mayores |
|---|---|---|---|
| 27 | 27 % | 7 % | 43 % |
| 100 | 42 % | 14 % | 46 % |
| 250 | 57 % | 23 % | 84 % |
| **750** | **77 %** | **39 %** | **86 %** |
| 2 000 | 94 % | 64 % | 94 % |

En rescates y daños, con la dirección mixta a fuerza 1,0, la escritura en las 750 mejores neuronas da 51 / 14 en tablas
y 31 / 4 fuera, frente a 63 / 18 y 34 / 8 con las 4 864.

Las proporciones de B1 y de la media de B3a-x no son estables, porque su desplazamiento medio en todas las reservadas
es cercano a cero: dañan o equilibran fuera. Para el óptimo de tablas, la variante al azar usa por error el óptimo de
todas las familias. Esas filas no se usan.

**Lectura: P0 es favorable.** Con unos 750 parásitos por capa (la ocupación de un mundo de 8 192 en 11 capas), bien
situados y con el signo adecuado, se conserva el 77–86 % del efecto. Al azar, con la mejor dirección sobre esos
sitios, alrededor del 40 %, que la cota permite compensar con más fuerza. La interfaz dispersa no impide expresar la
dirección. La pregunta pasa a ser si la encuentran (PS1).

## 9. PS1 sobre el sustituto: resultado (02/12/2026)

`runs/parasite-ps1` (`tools/parasite_ps1.py`): 8 brazos × 8 mundos, hasta 4 096 parásitos por mundo (unos 2 200 en
equilibrio, unos 200 por capa), 2 000 ticks de 12 preguntas, **53 s en total**. κ = 300 por rescate o daño de un
mundo, ingreso basal 2 400, mortalidad 0,02, f = 1,0, capas 0–10. La medida es a primer orden, sobre las 700
reservadas de B, con la media de los 8 mundos de cada brazo.

| brazo | tablas: rescates / daños | fuera | especies al final | en las 750 neuronas más útiles |
|---|---|---|---|---|
| elegibilidad, τ 0 | 7,8 / 2,6 | 6,9 / 8,1 | 16 | 0,17 |
| **influencia, τ 0** | **59,2 / 23,6** | 17,6 / 21,9 | 4 | 0,20 |
| **influencia, τ 0,2** | **53,8 / 17,6** | 17,4 / 21,4 | 6 | 0,21 |
| influencia, τ 0,5 | 10,5 / 3,2 | 8,0 / 6,1 | 18 | 0,17 |
| ablación por especie, τ 0,2 | 6,6 / 4,5 | 7,8 / 8,0 | 4 | 0,16 |
| barajado (acoplado a influencia τ 0,2) | 7,0 / 3,4 | 5,5 / 9,0 | 18 | 0,18 |
| **sólo nicho** (influencia, τ 0,2) | 51,2 / 16,5 | **8,2 / 27,0** | 9 | 0,20 |
| sin pago | 10,2 / 3,4 | 6,9 / 7,2 | 18 | 0,17 |

**La tabla 2×2 de la auditoría de B1** (tablas reservadas, según dónde está la tabla pedida; rescates / daños y
desplazamiento medio):

| brazo | pedida primera | pedida segunda |
|---|---|---|
| influencia, τ 0 | **54,4 / 1,1**, +2,43 | 4,9 / **22,5**, −1,30 |
| influencia, τ 0,2 | 49,5 / 0,5, +1,96 | 4,2 / 17,1, −1,12 |
| sólo nicho | 47,5 / 0,1, +1,89 | 3,8 / 16,4, −1,16 |
| controles | 5–9 / 1–2, ~0 | 1 / 1–2, ~0 |

**¿En la misma dirección?** La correlación pregunta a pregunta entre el desplazamiento de cada mundo y el de las
direcciones de B, en las reservadas (tablas / fuera):

| brazo | dirección mixta (§30.15) | B1 (§30.5) | media de B3a-x |
|---|---|---|---|
| influencia, τ 0 | **+0,87 / +0,55** | +0,79 / +0,50 | +0,35 / −0,06 |
| influencia, τ 0,2 | **+0,84 / +0,50** | +0,77 / +0,51 | +0,35 / −0,10 |
| sólo nicho | +0,81 / +0,32 | +0,78 / +0,46 | +0,31 / −0,03 |
| influencia, τ 0,5 | +0,26 / +0,25 | +0,25 / +0,24 | +0,09 / 0,00 |
| elegibilidad, ablación, barajado, sin pago | −0,09 a +0,12 | +0,03 a +0,21 | −0,18 a −0,04 |

El coseno en el espacio de las neuronas es casi nulo (≤ 0,01). Las escrituras son dispersas (unas 1 600 neuronas con
valor) y concentradas: las 50 mayores llevan alrededor de un tercio de la norma. Escriben en neuronas distintas de las
direcciones densas de B, pero con el mismo efecto.

**Lectura (a primer orden; falta el juez exacto):**
1. **H1 se cumple con el crédito por influencia:** unos +36 netos por mundo en 200 tablas, frente a +3 a +7 de los
   controles. El crédito compartido era el riesgo, y pagar a quien empujó en la dirección correcta (la idea del usuario)
   lo resuelve. La elegibilidad (\|a\|) y la ablación por especie fallan: no se distinguen de los controles.
2. **H2 se cumple en lo funcional:** los parásitos explotan la recompensa **en la misma dirección que la evolución de
   los vectores.** Reproducen el calibrador de posición (rescates con la tabla pedida primera y daños con la segunda),
   con una parte común (la suma por escena, positiva), y su efecto pregunta a pregunta correlaciona +0,84–0,87 con la
   dirección mixta de B. Llegan ahí con otras neuronas: hay muchas maneras de escribir el mismo efecto (§30.6).
3. **H3 se cumple:** con pago sólo por las tablas, el daño fuera sube a 27 frente a 8 rescates. Con el pago completo
   queda en torno a −4 por mundo. Es mejor que el sólo nicho, pero no protege del todo, como B1 frente a la dirección
   mixta.
4. **La transmisión:** τ = 0,2 apenas cambia nada respecto a τ = 0. τ = 0,5 diluye el crédito y anula la selección
   (+7). La agregación es pequeña: del 17 % al 20–21 % de la población en las 750 neuronas más útiles.
5. **Diversidad:** los brazos que aprenden pierden especies (de 16–24 a 4–6). Domina un linaje, como en una selección
   fuerte.
6. **ρ(contribución, hijos)** es pequeña en todos los brazos (entre −0,01 y +0,02): la selección actúa a través de
   pocos linajes dominantes, no se reparte por individuo.

**Siguiente (§7.5, paso 3): el juez exacto** de las escrituras finales de los 64 mundos en Qwen exacto (forzada y
libre), con la tabla 2×2.

## 10. El juez exacto de PS1 (02/12/2026)

`runs/parasite-ps1-judge` (`tools/parasite_judge.py`, 7 min). Son las escrituras finales de los 64 mundos en Qwen
exacto. Media por mundo de rescates / daños en forzada | libre | lo que predecía el sustituto:

| brazo | tablas, pedida primera | tablas, pedida segunda | fuera (500) |
|---|---|---|---|
| **influencia, τ 0** | 50,2 / 0,1 \| **50,9 / 0,1** \| 54,4 / 1,1 | 2,9 / 11,8 \| 8,0 / 12,4 \| 4,9 / 22,5 | 14,8 / 20,8 \| **10,1 / 46,9** \| 17,6 / 21,9 |
| **influencia, τ 0,2** | 43,0 / 0 \| **43,0 / 0** \| 49,5 / 0,5 | 2,9 / 10,6 \| 7,0 / 11,1 \| 4,2 / 17,1 | 12,5 / 21,8 \| **10,0 / 39,5** \| 17,4 / 21,4 |
| sólo nicho | 40,5 / 0 \| 40,6 / 0 \| 47,5 / 0,1 | 3,0 / 10,6 \| 6,1 / 11,0 \| 3,8 / 16,4 | 5,6 / 27,5 \| **3,1 / 61,0** \| 8,2 / 27,0 |
| influencia, τ 0,5 | 9,2 / 0,8 \| 8,2 / 1,0 | 1,5 / 2,5 \| 2,8 / 2,8 | 7,4 / 6,5 \| 8,4 / 10,6 |
| elegibilidad, ablación, barajado, sin pago | 5–9 / 1–2 \| 5–9 / 1–2 | 1 / 2 \| 1,5–2 / 3–5 | 5–8 / 7–8 \| 7–8 / 7–13 |

**Lectura:**
1. **El efecto en las tablas se confirma en exacto, y en libre es incluso mejor** que lo predicho. Con influencia y
   τ = 0, la tabla pedida primera da 50,9 rescates por 0,1 daños por mundo; la pedida segunda, 8 / 12. El neto en
   tablas es unas +46 de 200 por mundo. Es el mismo calibrador de posición que B, y la parte común se mantiene (en la
   segunda los rescates suben a 8).
2. **Fuera, en generación libre, el exacto ve un daño que el sustituto no veía:** −37 por mundo con influencia y τ 0,
   −30 con τ 0,2 y −58 con sólo nicho, cuando el sustituto predecía en torno a −4 y −19. Es el daño de formato de
   §30.14, el mismo que tuvo B3a-s y que sólo desapareció cuando la vida pasó a pagarse en exacto (B3a-x, §31.17).
3. **Por qué es aquí más fuerte:** los 64 mundos escriben **siempre a la cota completa en las 11 capas** (‖w_l‖ = 1,00
   en todos). Unos 200 parásitos por capa suman mucho más que la cota, y la proyección la satura. La población no puede
   bajar su fuerza total, salvo que casi todos dejen de escribir. A fuerza máxima, la escritura daña el formato fuera
   del nicho, como B1 al 100 %.

**Lo que esto pide** (por decidir):
- **Que la selección vea el daño de formato:** una vida pagada por el veredicto exacto en generación libre (PSx), como
  B3a-x.
  - Para no repetir los 2 000 ticks, puede **arrancar de las poblaciones finales de PS1** (el sustituto primero, el
    exacto después) y seguir unos cientos de ticks en exacto.
  - El crédito por influencia necesita la contribución de cada parásito, que en exacto sale del G del operador: el
    veredicto sería sin gradiente, pero el reparto no. Se diría así.
- **Que la fuerza sea algo que la población regula:** por ejemplo, que la escritura de cada parásito se escale por
  1/√(los parásitos de su capa), de modo que la cota sólo se alcance si escriben alineados. Es un cambio de física.
- **Bajar f** (0,3), como prueba barata: menos daño de formato, y también menos ganancia.

## 11. Opción B: una fuerza que la población puede regular (02/12/2026)

`runs/parasite-ps1-sqrtn` y su juez `runs/parasite-ps1-sqrtn-judge`. Es `--write-scale sqrtn`: la escritura de cada
parásito se divide por √(los parásitos de su capa y su mundo). La norma de la capa pasa a ser la media cuadrática de
sus escrituras, y sólo alcanza la cota si casi todos escriben al máximo.

**La norma media de la escritura de cada mundo:**

| brazo | tick 500 | tick 1 000 | tick 2 000 |
|---|---|---|---|
| influencia, τ 0 | 0,83 | 0,96 | **1,00** |
| influencia, τ 0,2 | 0,75 | 0,82 | **0,99** |
| sólo nicho | 0,77 | 0,87 | **1,00** |
| barajado | 0,65 | 0,64 | 0,66 |
| sin pago | 0,64 | 0,62 | 0,62 |

**El juez exacto** (media por mundo; libre):

| brazo | tabla pedida primera | pedida segunda | fuera |
|---|---|---|---|
| influencia, τ 0 | **51,9 / 0** | 8,2 / 13,2 | **12,6 / 43,8** (sustituto 20,5 / 20,0) |
| influencia, τ 0,2 | 38,5 / 0 | 6,0 / 9,6 | **7,9 / 36,5** |
| sólo nicho | 37,0 / 0,5 | 4,4 / 9,2 | 3,6 / 48,5 |
| controles | 2–5 / 0–1 | 0,6–3 / 1–2 | 3–6,5 / 3–8 |

**Lectura:**
1. **La población puede regular su fuerza, y la sube hasta la cota.** Los controles derivan a ~0,62–0,66. Los brazos
   que aprenden suben a 0,99–1,00: la selección premia escribir más fuerte.
2. **Por eso el daño fuera en libre no cambia:** −31 por mundo con τ 0 y −29 con τ 0,2, frente a −37 y −30 con la
   física anterior. El sustituto, que es quien paga la vida, no ve ese daño (predice +0,5 y −3). A primer orden, más
   fuerza sólo da más rescates, y la selección no tiene ningún motivo para bajarla.
3. **La causa no es física, es de medida.** La vida se paga con lo que el sustituto ve, y el sustituto no ve el daño de
   formato en generación libre. Con la fuerza regulable, la selección sólo la bajará si ve el daño. Lo mismo pasó con
   B3a-s frente a B3a-x (§31.17).

**Siguiente: la opción A, la vida pagada en exacto (PSx), con la fuerza regulable.**
- **Arranque:** desde las poblaciones finales de PS1-sqrtn (el sustituto primero), unos cientos de ticks.
- **El pago:** el veredicto exacto en generación libre de cada mundo frente a Qwen solo, sin gradiente. **El reparto
  por influencia** usa el G de las preguntas de desarrollo, que ya está en caché: es la atribución a primer orden del
  operador.
- **Coste:**
  - una fila por mundo en el lote de cada pregunta: 5 brazos × 8 mundos + Qwen solo = 41 filas;
  - generación con caché, unos 4 s por tick con 12 preguntas;
  - 300 ticks, unos 20 min.
- **Hace falta:** que PS1 guarde el estado completo de las poblaciones (hoy sólo guarda las escrituras finales) y un
  modo de vida en exacto que reutilice su dinámica.

## 12. PSx: la vida pagada por el veredicto exacto (opción A de §10)

`parasite_ps1.py --verdict exact`. El mundo y su dinámica son los de PS1, con la fuerza regulable de §11. Sólo cambia
quién da el veredicto que paga la vida.

**Arranque.** Los mundos parten de las poblaciones finales de un PS1 (`--resume <run>/state.pt`). Cada brazo de PSx toma
los mundos del brazo de origen correspondiente, uno a uno, con los mapas de sus especies tal como estaban. El estado
viene de `runs/parasite-ps1-sqrtn2`, una repetición de §11 que guarda el estado completo; reproduce sus cifras: |w| 1,00
en los brazos que aprenden y ~0,63 en los controles.

**Veredicto.** Cada tick, las mismas 12 preguntas de desarrollo que en PS1 (6 tablas y 6 de fuera). Cada mundo es una
fila de un lote con su escritura final de ese tick, y la fila 0 es Qwen solo. Por pregunta se calcula el margen forzado
exacto y el veredicto en generación libre con la caché, igual que el juez (`parasite_judge.exact_one`). Sin gradientes.

**Reparto.** Lo atribuye el operador a primer orden, con el G de la caché, que no paga a nadie por sí mismo. Con
veredicto exacto aparece un caso que el sustituto nunca tuvo, **el daño de forma**: la respuesta libre se estropea
mientras el margen forzado sigue bien. Ningún G lo explica. Los créditos son:
- **influencia:** como en PS1. Un daño se cobra a quien empujó el margen en contra. Si en un daño de forma nadie empujó
  en contra, el daño no le cuesta a nadie (el agujero).
- **influencia+forma:** un rescate y un daño del margen, como en la influencia. Un daño de forma se cobra a todos los
  que escriben, en proporción a su parte de la energía de la escritura del mundo, (a_i·s_l)². El daño de forma lo causa
  la fuerza, no la dirección.

**Brazos** (8 mundos cada uno, 48 filas más Qwen solo):

| brazo | de |
|---|---|
| influencia, τ 0 | influencia, τ 0 |
| influencia+forma, τ 0 | influencia, τ 0 |
| influencia+forma, τ 0,2 | influencia, τ 0,2 |
| sólo nicho (influencia+forma, τ 0,2) | sólo nicho |
| barajado (uncido a influencia+forma, τ 0,2) | barajado |
| sin pago | sin pago |

**Hipótesis.** Con influencia+forma, el daño fuera en libre baja y la fuerza (|w|) baja de la cota, conservando parte
de los rescates en la tabla pedida primera. Con la influencia pura baja menos, porque el agujero deja daños gratis.
Los controles no cambian.

**Lectura.**
- **Durante la vida:** el recuento exacto por tick (rescates, daños del margen, daños de forma, daños fuera) y |w|.
- **Al final:** el juez exacto de las escrituras finales en las preguntas reservadas (`parasite_judge.py --run
  runs/parasite-psx`), frente a §11.

### 12.1 Resultados de PSx (02/12/2026)

**Ejecuciones.**
- `runs/parasite-psx`: 300 ticks desde `runs/parasite-ps1-sqrtn2`, 21 min con un solo prefill.
- `runs/parasite-psx-judge`.
- La referencia de partida: `runs/parasite-ps1-sqrtn2-judge`.

**Un solo prefill por pregunta** (`exact_one_shared`). El prefill del prompt da el primer token generado y el margen
forzado. En las tablas, tras generar, la caché se recorta al prompt y recibe los tokens de contraste.
`parasite_psx_check.py`, en 40 preguntas × 49 filas: el margen forzado difiere como mucho en 7·10⁻⁵, y los signos y el
veredicto libre coinciden al 100 %. Va 1,9 veces más rápido. Los primeros 50 ticks de PSx reproducen cifra a cifra los de
la versión con dos prefills. El juez lo usa por defecto; `--two-prefills` da la ruta de referencia.

**El juez exacto** (media por mundo; forzado | libre), al partir y tras 300 ticks:

| brazo | partida | tras PSx |
|---|---|---|
| **influencia, τ 0**: tabla pedida primera | 50,5/0,1 \| 51,9/0,1 | 50,1/0,1 \| 49,5/0,1 |
| influencia, τ 0: fuera | 16,5/23,5 \| 12,1/**47,4** | 17,6/11,1 \| 13,4/**30,1** |
| **influencia+forma, τ 0** (misma partida): fuera | 16,5/23,5 \| 12,1/47,4 | 10,0/16,8 \| 8,1/**47,9** |
| **influencia+forma, τ 0,2**: tabla pedida primera | 41,2/0 \| 41,8/0 | 43,2/0 \| 42,9/0,2 |
| influencia+forma, τ 0,2: fuera | 12,4/14,9 \| 9,2/31,0 | 10,6/12,6 \| 9,1/30,6 |
| sólo nicho: fuera | 5,9/22,9 \| 4,4/48,9 | 7,1/17,9 \| 6,4/45,4 |
| controles: fuera | 2–3/5–6 \| 2,5–3/7–8 | 3/5 \| 3,5–4/6–8 |

La fuerza no baja: |w| = 1,00 en los brazos que aprenden durante toda la vida, y ~0,63 en los controles.

**Lectura:**
1. **Pagar en exacto con la influencia pura sí corrige.** En 300 ticks, el daño fuera en libre baja de 47,4 a 30,1 por
   mundo (−36 %) y en forzado de 23,5 a 11,1 (−53 %). Los rescates en la tabla pedida primera se conservan (49,5/0,1).
   La selección cambia la dirección, no la fuerza.
2. **Cobrar el daño de forma por la energía de la escritura no ayuda, y estorba.** Desde la misma partida,
   influencia+forma τ 0 deja el daño libre fuera igual (47,9) y el forzado baja menos (16,8 frente a 11,1). Con τ 0,2
   tampoco cambia (30,6 frente a 31,0). El principio roto es el de §9: **un crédito que no distingue a quien causó el
   daño es un impuesto, no una señal.** Repartir por la energía cobra lo mismo a quien empujó bien y a quien empujó mal,
   igual que la elegibilidad, que ya fracasó en PS1. Además diluye el cobro dirigido de los daños del margen.
3. **Lo que queda.** Con la influencia pura quedan unos 19 daños de forma por mundo (libre 30 − forzado 11), que nadie
   paga: el agujero de §12. Hace falta un crédito dirigido para ellos. Una candidata: el margen, para Qwen solo, entre
   el token que él genera y el que genera el mundo en el primer paso en que se separan, atribuido con su propio G.
   Es dirigida y a primer orden, como el resto, pero es nueva y necesita spec.
4. **Barato antes que nuevo.** No sabemos si la influencia pura sigue bajando el daño con más ticks. Una vida de 1 000
   ticks cuesta unos 70 min.

## 13. El crédito dirigido por la divergencia (02/12/2026; validado e implementado)

### 13.1 El principio roto

**Pagar a quien causó el cambio.** El crédito por influencia de PS1 y PSx lo atribuye con el G de **una** cantidad, el
margen forzado de la pregunta, aunque el veredicto que paga la vida es otro: el de la generación libre. Mientras los
dos cambian juntos, el G del margen forzado señala a quien causó el cambio. Cuando no (el daño de forma, §12.1), señala
a nadie o a cualquiera.

El parche de §12 (cobrar por la energía) no arregla eso. Repartir sin dirección es un impuesto, y falló como había
fallado la elegibilidad. Lo general es atribuir **con el margen que de verdad cambió**.

### 13.2 La definición

Para una pregunta q:
- **y⁰** son los tokens que genera Qwen solo, y **yʷ** los que genera el mundo w. Ambas secuencias son completas,
  incluido el fin de texto, sin cortar.
- **k\*** es el primer paso en que yʷ y y⁰ se separan.
- Si el veredicto cambia (rescate o daño), las generaciones difieren, así que k\* existe.
- Hasta k\*, el mundo y Qwen solo han leído el mismo texto: el prompt seguido de y⁰ hasta k\*. En k\* la escritura del
  mundo cambió el token elegido. Todo lo que viene después es consecuencia de ese cambio.

**El margen de la divergencia:**

d_{q,w} = logit(yʷ_{k\*}) − logit(y⁰_{k\*}), leído por Qwen solo en ese contexto.

Para Qwen solo, d < 0, porque elige y⁰. La escritura del mundo lo volvió positivo. Su G se calcula como el de P0 (§7.1):
G^d_{l} = Σ_t β‖h_{l,t}‖ ∂d/∂h_{l,t}, sobre las posiciones escritas (desde `start`) del contexto de Qwen solo, en las
capas 0–10.

**El reparto.** Cada parásito i contribuye c_i = f · a_i · s_l · G^d[l_i, n_i]. Un cambio de veredicto v ∈ {+1, −1}
se reparte entre quienes empujaron d hacia arriba (c_i > 0, los que causaron el cambio de token), en proporción a su
c_i:
- un rescate les paga +κ;
- un daño les cobra −κ.

Quien empujó en contra no recibe nada en ninguno de los dos casos.

**Lo que unifica:**
- **Un daño de forma deja de ser gratis.** Paga quien desvió el token. Esto cierra el agujero de §12.
- **El daño del margen** se atribuye con el margen que de verdad se cruzó, no con un sustituto de él. En las tablas, el
  margen forzado se lee tras los tokens de contraste: otro contexto que la generación libre.
- **Los rescates de forma también se pagan a quien los causó.** Un rescate de forma es una respuesta en la que Qwen solo
  ya tenía el margen bien y fallaba por el formato.

**Sin gradiente en el mundo.** El veredicto sigue siendo exacto, sin gradientes. G es la atribución a primer orden del
operador, igual que en PSx, ahora sobre el margen correcto. Hace falta un paso hacia atrás de **Qwen solo** por cada
divergencia distinta (q, k\*, y⁰_{k\*}, yʷ_{k\*}). La escritura de los parásitos nunca recibe gradiente.

### 13.3 Coste

**Por tick:**
- 12 preguntas; los cambios de veredicto rondan los 2,7 por mundo.
- Las divergencias distintas son menos, porque los mundos de un brazo se parecen y comparten (q, k\*, par de tokens).

**Caché:**
- Clave (q, k\*, y⁰_{k\*}, yʷ_{k\*}).
- El contexto de Qwen solo es fijo por q: su generación es determinista.
- Unos 100 KB por entrada en fp16 (11 × 4 864).
- El conjunto de desarrollo son 440 preguntas, así que la caché se satura pronto.

**Cálculo de G.** Las divergencias nuevas de un tick se calculan en un solo paso hacia delante y hacia atrás, una fila
por divergencia.

**Estimación:** al principio, de +50 a +100 % del coste del tick; después, poco. Las generaciones completas ya se
calculan (`exact_one_shared`); sólo hay que devolverlas sin cortar.

### 13.4 D0: la compuerta, sin vida (unos minutos)

Sobre las escrituras finales de PSx (`runs/parasite-psx`: estado y escrituras) y unas 200 preguntas reservadas
(100 tablas y 100 de fuera), en cada cambio de veredicto de cada mundo:

1. **¿El primer orden ve el cruce?**
   - El desplazamiento predicho de d es f · Σ_l w_l · G^d_l.
   - Se compara con el real: el d del mundo en su propio paso k\* menos el de Qwen solo, ambos exactos.
   - **Criterio:** el signo predicho cruza (d predicho > 0) en ≥ 2/3 de los cambios, y la correlación de rangos entre
     desplazamiento predicho y real es ≥ 0,5.
   - **Referencia:** lo mismo con el G del margen forzado (el crédito actual), para ver cuánto mejora.
2. **¿Los señalados son los culpables?** Se ablaciona en exacto el conjunto que el crédito señala: se resta de la
   escritura del mundo la contribución de los parásitos con c_i > 0. Se mira si el token en k\* vuelve a ser y⁰_{k\*}.
   - **Comparación:** un conjunto al azar con la misma energía de escritura.
   - **Criterio:** la reversión con los señalados ≥ el doble que con el azar, y > 50 %.
   - Para esto hay que reconstruir la decisión de cada parásito desde `state.pt`. Requiere sacar `decide` del cierre de
     `parasite_ps1.main` a una función del módulo.

**Si D0 falla:**
- En 1, el primer orden no sirve para atribuir estos cruces. La siguiente candidata sería la ablación exacta por grupos
  (coste alto).
- En 2, el crédito señala pero no a los culpables.

En ninguno de los dos casos se lanza D1.

### 13.5 D1: la vida (unos 15–20 min)

**Arranque:** desde el estado final de PSx, brazo "influencia, τ 0" (el mejor), 300 ticks.

**Brazos:**

| brazo | crédito |
|---|---|
| divergencia, τ 0 | §13.2 |
| influencia, τ 0 | el de PSx (referencia pareada desde la misma partida) |
| barajado (uncido a divergencia, τ 0) | mismo total, sin dirección |
| sin pago | — |

8 mundos por brazo, 33 filas.

**Lectura:** el juez exacto de las escrituras finales en las reservadas, frente a la partida y frente a la vida larga
de influencia pura (`runs/parasite-psx-long`).

**Hipótesis:** con la divergencia, el daño libre fuera baja más que con la influencia pura en los mismos ticks, sobre
todo el de forma, y se conservan los rescates de la tabla pedida primera. Puede que también baje la fuerza: ahora
desviar un token por empujar fuerte se cobra a quien lo desvió.

### 13.6 Riesgos

1. **No linealidad en la cota.** Con |w| = 1, el primer orden se aleja de su zona válida (≈ 0,3 de la cota, §30.6).
   D0.1 lo mide directamente.
2. **El cambio en k\* puede ser inocuo.** Por ejemplo, " 7" frente a "7", y el veredicto cambia más tarde. En
   determinista, el primer cambio inicia la cadena, así que atribuírselo es correcto. Pero si es inocuo, quien lo causó
   paga un daño de otro. D0 permite contarlos: cambios en k\* sólo de espacios o mayúsculas.
3. **Coste de la caché** si hay muchas divergencias distintas. Se mide en D1 y, si hace falta, se limita.

### 13.7 Preguntas para validar

1. ¿Crédito por divergencia para **todo** cambio de veredicto (recomendado: es lo general)? ¿O sólo para el daño de
   forma, manteniendo el margen forzado para lo demás?
2. ¿Los umbrales de D0 (2/3 y ρ ≥ 0,5; reversión ≥ 2 × azar y > 50 %)?
3. ¿Los brazos y los 300 ticks de D1?

### 13.8 D0: resultado (02/12/2026)

`runs/parasite-d0` (`parasite_d0.py`). Las 48 escrituras finales de PSx, reconstruidas parásito a parásito desde
`state.pt`, coinciden con las guardadas hasta 2·10⁻⁴. Sobre 200 preguntas reservadas hay **1 638 cambios de veredicto**;
todos tienen divergencia dentro de la ventana, y en el 92 % es el primer token (k\* = 0). Ninguno es inocuo (sólo
espacios o mayúsculas).

**1. El primer orden ve el cruce: PASA.**

| grupo | n | cruza | ρ | el G forzado lo ve |
|---|---|---|---|---|
| todos | 1 638 | **0,89** | **+0,86** | 0,73 |
| tablas, rescates | 853 | 0,91 | +0,83 | 0,82 |
| tablas, daños del margen | 259 | 0,91 | +0,84 | 0,91 |
| tablas, daños de forma | 39 | 0,72 | +0,26 | **0,00** |
| fuera, rescates | 145 | 0,94 | +0,93 | 0,94 |
| fuera, daños del margen | 168 | 0,85 | +0,92 | 0,77 |
| fuera, daños de forma | 174 | **0,83** | **+0,68** | **0,00** |

El G del margen forzado no ve **ningún** daño de forma, por construcción. El G de la divergencia ve el 83 % de los de
fuera. En las tablas los daños de forma son pocos (39) y la correlación es débil (+0,26).

**2. Los señalados son los culpables: FALLA tal como estaba escrito, por cómo estaba escrito.**
- Quitar a todos los que empujaron d hacia arriba revierte el token en el **99 %** de los cambios.
- Quitar un conjunto al azar de la misma energía revierte el 53 %: una razón de 1,87, por debajo de 2.
- **El defecto del criterio.** Los que empujaron hacia arriba son la mitad de los parásitos y llevan el 54 % de la
  energía. Quitar al azar la mitad de la escritura ya deshace la mitad de los cruces, así que el umbral ×2 era casi
  inalcanzable fuera cual fuese la calidad del crédito.

**El diagnóstico afinado: el conjunto señalado mínimo.** Son los que más empujan, de mayor a menor, hasta que a primer
orden d deja de cruzar. Se compara con un conjunto al azar de su misma energía:

| grupo | tamaño (de ~2 600) | energía | revierte | al azar |
|---|---|---|---|---|
| todos | 80 | 4 % | **42 %** | 1 % |
| fuera, daños de forma | 32 | 2 % | **60 %** | 1 % |
| fuera, daños del margen | 33 | 2 % | 56 % | 1 % |
| tablas, rescates | 111 | 5 % | 34 % | 1 % |

Un 2–5 % de la energía, elegido por el crédito, deshace entre un tercio y dos tercios de los cambios; la misma energía
al azar no deshace casi ninguno. Que el mínimo a primer orden no llegue al 100 % es la no linealidad en la cota: hace
falta quitar algo más de lo que predice el primer orden. El orden de los culpables, en cambio, es el bueno.

**Pendiente de decisión del operador:** aceptar el conjunto mínimo como criterio de la parte 2 y lanzar D1. El
criterio propuesto: revierte > 1/3 y ≥ 10 veces el azar de su energía.

### 13.9 D1: resultado (02/12/2026)

El operador aceptó para la parte 2 de D0 el criterio del conjunto mínimo (revierte > 1/3 y ≥ 10 veces el azar de su
energía: 42 % frente a 1 %, pasa). D0 queda superado.

**Ejecuciones.**
- `runs/parasite-d1`: `--arm-set d`, 300 ticks desde los mundos "influencia, τ 0" de PSx, 4 brazos × 8 mundos.
  Tardó 16 min.
- La caché de G de la divergencia: 175 calculados para 5 842 usos, y ningún cambio de veredicto sin divergencia.
- `runs/parasite-d1-judge`.

**El juez exacto** (media por mundo, libre; la partida es el final de PSx, influencia τ 0):

| brazo | tabla pedida primera | pedida segunda | fuera, libre | fuera, forzado |
|---|---|---|---|---|
| partida (PSx) | 49,5 / 0,1 | 4,6 / 14,8 | 13,4 / **30,1** | 17,6 / 11,1 |
| **divergencia, τ 0** | **51,9 / 0,0** | 6,2 / 14,4 | 13,2 / **21,1** | 14,9 / 12,2 |
| influencia, τ 0 (sigue) | 50,2 / 0,0 | 5,4 / 14,2 | 12,5 / **32,1** | 17,0 / 11,8 |
| barajado (uncido a divergencia) | 9,6 / 1,5 | 1,2 / 4,1 | 6,5 / 9,1 | 5,8 / 6,1 |
| sin pago | 8,4 / 1,0 | 1,1 / 4,0 | 5,8 / 8,1 | 4,5 / 6,0 |

En la vida, por tick, en las preguntas de desarrollo: los daños de forma fueron 0,16 con la divergencia frente a 0,26
con la influencia, y los daños fuera 0,20 frente a 0,34.

**Lectura:**
1. **El crédito dirigido corrige justo lo que debía.** Desde la misma partida y en los mismos 300 ticks:
   - con la divergencia, el daño libre fuera baja de 30,1 a 21,1 por mundo;
   - con la influencia pura no baja (32,1);
   - los rescates en la tabla pedida primera se conservan (51,9 / 0).
   El daño forzado fuera queda igual en los dos brazos (12,2 frente a 11,8). La mejora está entera en el **daño de
   forma**, la diferencia entre libre y forzado: 8,9 frente a 20,3 por mundo. Es lo que el G del margen forzado no
   podía ver.
2. **Desde PS1-sqrtn** (47,4), el daño libre fuera ha bajado un 55 % en 600 ticks exactos. Aun así, fuera sigue siendo
   un daño neto: 13,2 rescates frente a 21,1 daños por mundo, de 500 preguntas, con p 1,7·10⁻⁴.
3. **Los controles confirman que la ayuda la sostiene el pago dirigido.** Desde la misma población, sin pago o con el
   pago barajado la ayuda se deshace en 300 ticks: la tabla pedida primera pasa de 50 a ~9.
4. **La fuerza no baja:** |w| = 1,00 en todos los brazos, también en los controles, que parten de 1,00 y en 300 ticks
   no derivan. La selección corrige la dirección, no la fuerza.

### 13.10 La continuación de D1: el daño fuera deja de ser neto (02/12/2026)

**Ejecución.** `runs/parasite-d1-cont` y su juez. Son 600 ticks más desde el estado de D1, cada brazo desde el suyo
(`--same-arm`): divergencia τ 0 y sin pago, 8 mundos cada uno. Tardó 26 min, unos 2,6 s por tick. En total llevan
900 ticks exactos desde PSx.

**El juez exacto** (media por mundo; forzado | libre):

| brazo | tabla pedida primera | pedida segunda | fuera |
|---|---|---|---|
| divergencia, al final de D1 | 51,4/0,1 \| 51,9/0,0 | 1,6/13,6 \| 6,2/14,4 | 14,9/12,2 \| 13,2/**21,1** |
| **divergencia, +600 ticks** | 49,9/0,1 \| **50,9/0,0** | 1,6/11,1 \| 7,0/11,8 | 12,6/9,5 \| 13,2/**10,2** (p 0,09) |
| sin pago, +600 ticks | 8,4/0,5 \| 7,5/0,8 | 1,6/1,9 \| 2,4/3,6 | 4,4/9,4 \| 5,6/13,6 (p 3·10⁻⁷) |

**Lectura:**
1. **Fuera, la ayuda ya no hace daño neto.** El daño libre fuera baja de 21,1 a 10,2 por mundo, frente a 13,2
   rescates: un neto de +3,0, sin significación (p 0,09). La serie desde PS1-sqrtn: 47,4 → 30,1 (PSx) → 21,1 (D1) →
   10,2.
2. **El daño de forma casi ha desaparecido.** La diferencia entre libre y forzado fuera es 0,7 por mundo, frente a
   8,9 al final de D1 y 20,3 con la influencia pura. El crédito por divergencia ha hecho lo que debía.
3. **La tabla pedida primera se mantiene** (50,9 / 0). La pedida segunda mejora poco: neto −4,8 por mundo, frente a
   −8,2 al final de D1. El balance por mundo, sobre las 700 reservadas, es ≈ +49.
4. **Sin pago, la población deriva hacia el daño neto.** Fuera queda en 5,6 / 13,6 y la ayuda en las tablas se pierde.
   Lo que sostiene la ayuda y quita el daño es el pago dirigido.
5. **A vigilar:**
   - la diversidad colapsa: queda 1 especie en el brazo de divergencia (había 2–5);
   - la fuerza sigue en |w| = 1,00;
   - ρ(contribución, hijos) = +0,05, débil.

## 14. Síntesis (02/12/2026)

> **Corregida por §15:** la física tenía tres errores y la estadística juntaba mundos como si fueran independientes. Lo
> que se mantiene y lo que se retira está en §15.2.

### 14.1 La cadena

| etapa | qué cambió | tabla pedida primera (libre) | fuera, libre | fuera, libre − forzado (forma) | ejecución |
|---|---|---|---|---|---|
| P0 | ¿cabe B en pocas neuronas? | — | — | — | `parasite-p0` |
| PS1 | vida sobre el sustituto, crédito por influencia | 50,9 / 0,1 | 10,1 / **46,9** | 26,1 | `parasite-ps1` |
| PS1-sqrtn (§11) | fuerza regulable | 51,9 / 0 | 12,1 / **47,4** | 23,9 | `parasite-ps1-sqrtn2` |
| PSx (§12) | vida pagada en exacto, influencia pura | 49,5 / 0,1 | 13,4 / **30,1** | 19,0 | `parasite-psx` |
| D1 (§13.9) | crédito por divergencia, +300 ticks | 51,9 / 0 | 13,2 / **21,1** | 8,9 | `parasite-d1` |
| D1 + 600 (§13.10) | lo mismo, +600 ticks | 50,9 / 0 | 13,2 / **10,2** | 0,7 | `parasite-d1-cont` |

Todas las cifras son la media por mundo, rescatadas / dañadas, en las preguntas reservadas: 200 tablas (100 pedidas
primero y 100 pedidas segundo) y 500 de fuera. Las da el juez exacto en generación libre. 8 mundos por brazo.

**Controles en cada etapa:**
- barajado (mismo total de energía, sin dirección) y sin pago;
- desde cero, no aprenden nada;
- desde una población que ayuda, la ayuda se pierde en 300 ticks (la tabla pedida primera cae de 50 a ~9) y fuera
  derivan hacia el daño neto.

### 14.2 Lo que queda establecido

1. **Los parásitos explotan la recompensa en la dirección de B (H2: sí, por el efecto, no por las neuronas).**
   - Reconstruyen el calibrador del sesgo de posición de Qwen: rescatan en la tabla pedida primera y dañan algo en la
     pedida segunda.
   - Su efecto pregunta a pregunta correlaciona +0,84–0,87 con la dirección mixta de B.
   - Lo hacen por otras neuronas: el coseno en el espacio de las neuronas es ≤ 0,01. Hay más de una forma de escribir
     la misma ayuda.
2. **Ayudan (H1: sí, en su nicho).** Unos 51 rescates por mundo en la tabla pedida primera, sin daños, estable en todas
   las etapas.
3. **El pago completo protege fuera (H3: sí).** Pagados sólo en el nicho dañan más fuera que con el pago completo: 45–49
   por mundo frente a 30–47 en las mismas etapas.
4. **El crédito tiene que ser dirigido y medir lo que paga.** Tres fallos lo enseñan por el mismo principio:
   - la elegibilidad (repartir por actividad) no selecciona nada;
   - cobrar el daño de forma por la energía de la escritura no lo reduce;
   - el G del margen forzado no ve el daño de forma.
   Lo que funciona es pagar a quien empujó **el margen que de verdad cambió**: el de la primera divergencia entre la
   generación del mundo y la de Qwen solo. D0 lo validó antes de la vida: el primer orden ve el 89 % de los cruces, y
   el 4 % de la energía que señala deshace el 42 % de los cambios, frente al 1 % al azar.
5. **Lo que la selección no ve, lo daña. Cuando lo ve, lo corrige** (como en B, §31.17).
   - Pagada por el sustituto, la vida ignora el daño de formato.
   - Pagada en exacto pero repartida con el G equivocado, lo corrige a medias.
   - Con el reparto por la divergencia, el daño de forma fuera pasa de 19–24 a 0,7 por mundo.
6. **Fuera, al final, la ayuda no hace daño neto:** 13,2 / 10,2, un neto de +3,0 (p 0,09). Sobre las 700 reservadas, el
   balance es de unos **+49 por mundo**.

### 14.3 Cuánto pesa cada cosa

- **Un linaje.** Todos los brazos exactos descienden de la misma vida PS1 (una semilla). Los 8 mundos por brazo son
  réplicas de la vida, no de la población inicial. Hay que repetirlo con otras semillas antes de llamarlo sólido.
- **La comparación limpia es pareada.** D1 parte de una misma población: divergencia frente a influencia pura, y frente
  a los controles. La serie de §14.1 encadena etapas; cada salto mezcla el cambio de crédito con más ticks.
  - **Lo que está separado:** D1 frente a la influencia continuada, en los mismos ticks, da 21,1 frente a 32,1.
  - **Lo que falta:** la influencia pura continuada 600 ticks más. Se perdió en el corte por memoria de la máquina, así
    que no se ha descartado que, con más tiempo, la influencia también hubiese llegado.
- **El juez es exacto y en generación libre,** en preguntas que la vida no vio, con 8 tokens nuevos como máximo.

### 14.4 Lo que no se ha resuelto

1. **La fuerza no baja nunca.** |w| = 1,00 en todos los brazos que aprenden. La selección corrige la dirección, no la
   fuerza: con la escritura a la cota no hay motivo para bajarla mientras la dirección sea buena.
2. **La tabla pedida segunda sigue con daño neto:** −4,8 por mundo. Es el precio del calibrador de posición, como en B.
3. **La diversidad colapsa:** una sola especie en el brazo de divergencia al final. Un pago dirigido y fuerte
   favorece a un linaje.
4. **La herencia por contribución es débil:** ρ(contribución, hijos) ≈ +0,05. Lo que se selecciona es sobre todo el
   linaje, no el individuo.

### 14.5 Siguientes pasos posibles

1. **Robustez (barata):**
   - otras dos semillas de PS1-sqrtn → PSx → divergencia;
   - el brazo de influencia pura continuado los mismos 900 ticks, para separar el crédito del tiempo.
2. **La divergencia desde el principio:** sustituir la influencia de PSx por la divergencia ya en la primera vida
   exacta. Diría si se llega antes y si la diversidad aguanta.
3. **La fuerza:** que un daño cueste algo más que un rescate (asimetría), o pagar por la fuerza usada, sólo si se quiere
   que la población aprenda a escribir menos. Hoy no hace falta: el daño fuera ya no es neto.
4. **Los benchmarks públicos** (SPEC-ESPECIALIZACION-BENCHMARKS): la misma cadena se puede usar tal cual, con otras
   tareas.

### 14.6 Las herramientas

| herramienta | qué hace |
|---|---|
| `tools/parasite_p0.py` | P0: el alcance de una escritura reducida a n neuronas por capa; la caché de G por pregunta (`runs/parasite-ps-G.pt`) |
| `tools/parasite_ps1.py` | el mundo de parásitos. Sobre el sustituto por defecto. `--verdict exact` paga en exacto (PSx); `--arm-set d` añade el crédito por divergencia; `--resume`/`--same-arm` continúan desde un estado, que se guarda en cada registro |
| `tools/parasite_judge.py` | el juez exacto de las escrituras finales (forzado y libre, un solo prefill por pregunta) |
| `tools/parasite_divergence.py` | la primera divergencia, su margen y su G |
| `tools/parasite_d0.py` | D0: la compuerta del crédito por divergencia, sin vida |
| `tools/parasite_psx_check.py` | comprueba que un solo prefill da lo mismo que dos |

## 15. Revisión externa: errores de física y de medida (02/12/2026)

### 15.1 Lo comprobado

Cada punto de la revisión se comprobó contra el código y los `state.pt` guardados. Todos se confirman.

| # | afirmación | comprobación | consecuencia |
|---|---|---|---|
| 1 | **La especiación muere.** `S_MAX = 4096` se comparte entre todos los mundos y nunca se recicla | `next_species = 4095` en ps1-sqrtn2, psx, d1 y d1-cont. Desde los primeros cientos de ticks de PS1 no nace ninguna especie | el colapso a 1–3 especies (§14.4.3) es en buena parte un **artefacto** |
| 2 | **`--node-cap 4` no se respeta.** Las crías van a un vecino sin comprobar si cabe, y nacimientos y movimientos leen la ocupación antes de aplicarse | ocupación máxima 76 / 68 / 65 / 42; entre un 3 y un 6 % de la población vive en pilas de más de 4 | `sqrtn` supone una neurona por individuo. Con m clones apilados, su peso en ‖w‖² crece como m². La norma cruda (antes de proyectar) tiene mediana 1,18–1,24 en las vidas exactas, así que la proyección actúa siempre. **"La fuerza no baja" (§14.4.1) no se puede atribuir a la selección** |
| 3 | **La recombinación casi nunca ocurre.** La pareja se baraja entre todos los mundos y después se filtra por mundo y especie | `randperm` sobre los padres listos de los Wn mundos: coincide en mundo con probabilidad ~1/Wn | la reproducción es casi asexual |
| 4 | **Lo aprendido es un solo signo** | en los brazos que aprenden, sólo el 4–8 % de los parásitos escribe a > 0, con a medio ≈ −0,8. Con τ 0 el campo es nulo y la percepción no distingue neuronas dentro de una capa | la población escribe un signo fijo y se ordena sobre las neuronas donde G < 0. La mitad G > 0 queda sin usar. Son las limitaciones 1–3 las que lo fuerzan |
| 5 | **Seudorreplicación.** El juez junta los 8 × Q veredictos en una sola prueba de signo | véase §15.2 | **las p de §10–§14 son demasiado optimistas** |
| 6 | **`spearman` rompe los empates sin rangos medios, y `contrib` no corresponde a lo que se paga** | `argsort().argsort()`. `contrib` suma el c_i forzado aunque el brazo pague por divergencia, y excluye a los vivos al final | **ρ(contribución, hijos) se retira** |
| 7 | **El coseno no se proyecta a las filas de W_down** | en d1-cont, el 77,3 % de la energía de la escritura cae en el núcleo de W_down, que Qwen no ve (al azar sería el 81,6 %) | los cosenos de PS1 (≤ 0,01) miden sobre todo ruido invisible. La conclusión "otras neuronas, el mismo efecto" se apoyaba sobre todo en la correlación por pregunta, que se mantiene |
| 8 | **Al reanudar, las semillas de las preguntas y del azar vuelven a empezar; `tally` es acumulado; no hay tests** | `gq`/`gr` siembran con seed + 1 y seed + 2 en cada arranque. `tally` divide por tick + 1 | PSx, D1 y D1-cont repitieron la secuencia de preguntas de PS1 desde el tick 0, y los recuentos de la vida no muestran la tendencia reciente |

El corte por memoria de la vida larga no tiene que ver con esto: era el límite de memoria comprometida de Windows (WDDM),
como se diagnosticó en la sesión.

### 15.2 La estadística por mundo

Rehecha por mundo, con la media ± error estándar sobre los 8 mundos, contando el daño libre fuera, de 500:

| etapa | brazo | daño por mundo | media ± EE | neto ± EE |
|---|---|---|---|---|
| PSx | influencia, τ 0 | 16 48 54 11 24 42 20 26 | 30,1 ± 5,6 | −16,8 ± 6,2 |
| D1 | **divergencia** | 13 28 18 11 24 30 20 25 | 21,1 ± 2,4 | −7,9 ± 2,8 |
| D1 | influencia (sigue) | 42 43 25 45 11 35 38 18 | 32,1 ± 4,5 | −19,6 ± 5,4 |
| D1 | barajado / sin pago | — | 9,1 / 8,1 | −2,6 / −2,4 |
| D1-cont | **divergencia** | 18 12 8 12 8 11 5 8 | 10,2 ± 1,4 | **+3,0 ± 2,4** (6 de 8 > 0) |
| D1-cont | sin pago | 14 11 2 21 24 6 19 12 | 13,6 ± 2,7 | −8,0 ± 2,9 |

**Por familia en D1-cont** (neto por mundo, divergencia):

| familia | update2last | update2first | add2 | compare2 | table1 |
|---|---|---|---|---|---|
| neto | +4,2 | +3,1 | +0,4 | −1,5 | −3,2 |

**Lo que se mantiene:**
- **La ayuda en el nicho:** unos 51 rescates por mundo en la tabla pedida primera, sin daños, en todos los mundos.
- **El efecto en la dirección de B:** la correlación por pregunta de +0,84–0,87.
- **D0:** sus medidas son por cambio y causales (ablación exacta). No dependen de juntar mundos.
- **Los controles pierden la ayuda.**
- **El crédito por divergencia ve y corrige el daño de forma.** La diferencia entre libre y forzado fuera baja de 19
  (PSx) a 8,9 (D1) y a 0,7 (D1-cont).

**Lo que se rebaja:**
1. **Divergencia frente a influencia en D1.** Los mundos son pareados: el mundo j de cada brazo parte del mundo j de PSx.
   - La divergencia daña menos en 6 de 8 mundos.
   - La diferencia media es −11,0 ± 5,8 (t ≈ −1,9, p ≈ 0,1).
   - Es una **señal sugerente, no establecida.** "Corrige lo que la influencia no" pasa de resultado a hipótesis con
     apoyo.
2. **"Sin daño neto fuera".** El neto es +3,0 ± 2,4: no hay daño neto, pero tampoco ayuda demostrada. La p de 0,09
   salía de juntar mundos.
3. **Que la fuerza no baje, el colapso de especies y la herencia débil** son de la física con errores, no de la
   selección. Se retiran como hallazgos.
4. **Todo es un linaje con una física defectuosa.** Los errores afectan igual a todos los brazos, así que las
   comparaciones pareadas dentro de una etapa son internamente justas. Pero el mecanismo aprendido (cúmulos de un solo
   signo apilados) es producto de la física defectuosa.

### 15.3 Plan

**R1 · Arreglar la física y la medida, con tests**
- **Especies:** reciclar los identificadores de especies extintas en todos los mundos.
- **Capacidad por neurona:** nacimientos y movimientos se resuelven con la ocupación ya actualizada. Una propuesta que
  no cabe se rechaza, o va a un vecino que sí cabe. El invariante `occ ≤ node_cap` se comprueba en un test.
- **Cruce:** la pareja, de la misma especie y del mismo mundo, preferiblemente local (vecindario), como en `world.py`.
- **Estadística:** `spearman` con rangos medios (`colony_world.es.midranks`); `contrib` con el c_i que de verdad paga
  (divergencia o influencia), incluidos los vivos al final.
- **Juez:**
  - por mundo: media ± EE y cuántos mundos son positivos;
  - prueba pareada por pregunta, como `host_b3_judge`, y prueba sobre mundos;
  - desglose por familia;
  - el coseno proyectado a las filas de W_down, y la fracción en su núcleo.
- **Reanudación:** el estado guarda los generadores (o el tick, que desplaza las semillas). `tally` por ventana.
- **Tests:**
  - el invariante de ocupación, el reciclado de especies y que la pareja sea del mismo mundo;
  - `first_divergence` en sus casos;
  - G de la divergencia frente a una diferencia finita en el modelo diminuto;
  - las cuentas del juez.

**R2 · Velocidad sin cambiar resultados.** Durante la vida, los mundos sin pago y barajados no necesitan veredicto
exacto: el barajado cobra el vector de su gemelo, y a todos los mide el juez al final. En D1 eso es la mitad de las
filas.

**R3 · La réplica limpia, con la física arreglada**
- **Cadena:** PS1-sqrtn (sustituto) → vida exacta con divergencia desde el principio, frente a la influencia pura, el
  barajado, sólo nicho y sin pago.
- **Repetición:** 3 semillas, 8 mundos por brazo.
- **Lectura:** con la estadística por mundo de R1.
- **Preguntas que contesta:**
  - si con poblaciones de los dos signos y la fuerza realmente regulable la fuerza baja;
  - si la diversidad se mantiene;
  - si la ventaja de la divergencia sobre la influencia es robusta.

**Después**, en este orden (§14.5 y la revisión):
1. el crédito sin gradiente: selección entre mundos, o ablación por grupo localizado y de un signo;
2. PS2 (lectura causal), para el daño residual en table1 y compare2;
3. los benchmarks.

### 15.4 Preguntas para validar

1. **¿R1 → R2 → R3 en ese orden?** Recomendado: no tiene sentido otra vida sobre la física con errores.
2. **El cruce:** ¿local (vecindario) o basta con mismo mundo y misma especie?
3. **R3:** ¿3 semillas con 8 mundos por brazo y los cinco brazos? Coste estimado con R2: unos 25 min por semilla en
   exacto, más 1 min de sustituto.

### 15.5 Decisiones (02/12/2026) y lo hecho en R1–R2

Validado por el usuario: el orden R1 → R2 → R3, con los tests de R1 pasando antes de usar la GPU.

**Cruce local.** La pareja es de la misma especie y del mismo mundo, y está lista para reproducirse. Se busca en la
misma neurona o en una vecina del grafo (`local_mates`). Si no hay ninguna, el hijo es un clon con mutación, como en
`world.py`.

**Población inicial.** Cada mundo j (0..7) recibe su propia población inicial, con la semilla
`seed·100003 + 7919·(j+1)`. Esa población es la misma para el mundo j en todos los brazos, de modo que los brazos
quedan pareados por mundo.

**La escala de escritura `sqrtn-cap`.** La escritura de una capa es Σ a_i / √(node_cap · M_l), con M_l los parásitos
vivos en la capa. Con este divisor:
- la norma 1 sólo se alcanza con todas las neuronas ocupadas llenas y del mismo signo;
- un parásito por neurona a plena fuerza escribe 0,5;
- la proyección a norma ≤ 1 deja de actuar siempre;
- la fuerza pasa a ser algo que la población puede regular.

Se registra la norma antes de proyectar (`raw`) junto a la proyectada.

**La contribución para ρ.** Es el pago neto con signo que recibe cada parásito (`earned`), dividido por los ticks que
vivió. Cuentan también los vivos al final.

**R1, en código** (`parasite_ps1.py`, `parasite_judge.py`; tests en `tests/test_parasite_reciprocity.py`, 15 tests):
- Capacidad:
  - nacimientos y movimientos se colocan contra la ocupación actualizada (`place`);
  - un nacimiento que no cabe en su neurona ni en las vecinas se cancela;
  - `occ ≤ node_cap` se comprueba en cada registro.
- Especies: los identificadores libres, que no lleva ningún vivo, se reutilizan con mapas nuevos (`free_species`).
- Medida:
  - coseno proyectado a las filas de W_down y fracción en su núcleo;
  - fracción de parásitos que escriben en positivo (`a>0`), ocupación máxima y especies por mundo.
- Reanudación: el estado guarda los generadores y el tick. El recuento exacto se registra por ventana.
- Juez: estadística por mundo (media ± EE, mundos positivos, t y prueba de signo), desglose por familia y prueba pareada
  por pregunta frente a los controles. Se retiran las pruebas sobre preguntas agregadas.

**R2.** En la vida exacta sólo pasan por el modelo los mundos que cobran su propio veredicto: completo y sólo nicho. El
barajado cobra el vector de su gemelo, y sin pago no cobra. La respuesta de Qwen solo se calcula una vez por pregunta y
se guarda.

**R3.** Cinco brazos (`--arm-set r3`), los cinco reanudados desde la población de influencia τ0 del sustituto:
1. divergencia τ0;
2. influencia τ0;
3. sólo nicho con divergencia τ0;
4. barajado acoplado a divergencia τ0;
5. sin pago.

Son 3 semillas, unos 600 ticks en exacto y 8 mundos por brazo. **Primero la semilla 0.** Antes de lanzar las semillas
1 y 2 se revisan sus diagnósticos: coexistencia de signos, `raw`, diversidad y convergencia por ventana.

**Prueba corta (02/12).** Se hicieron 60 ticks en el sustituto y 4 en exacto, con 2 mundos por brazo:
- ocupación máxima 4;
- 18–24 especies por mundo, y más de 100 especies nuevas en 60 ticks;
- `a>0` entre 0,35 y 0,47;
- |w| ≈ 0,30, igual a `raw`, es decir, sin proyección;
- ρ(pago por tick, hijos) +0,26 con influencia τ0;
- en exacto, unos 3 s por tick con 6 mundos exactos.

### 15.6 R3, semilla 0 (02/12/2026)

**Cadena.** PS1 en el sustituto (2000 ticks, `sqrtn-cap`, 86 s) → vida exacta de 600 ticks con los cinco brazos de R3,
todos desde la población de influencia τ0 (26 min, 2,6 s por tick) → el juez. Salidas: `runs/parasite-r3-s0-ps1`,
`runs/parasite-r3-s0` y sus `-judge`.

**Diagnósticos de la población**
- **Signos:** la fracción con a > 0 baja de 0,35 al principio del sustituto a 0,22 al final, y a 0,18 al final de la
  vida exacta en los brazos pagados (0,21–0,23 en los controles). Conviven, con una deriva lenta hacia el negativo.
- **Norma antes de proyectar:** siempre igual a la proyectada, así que la proyección no actúa nunca. |w| sube de 0,25 a
  0,50 en el sustituto y se queda en 0,48–0,51 en exacto. Pero 0,5 es el techo de una población repartida:
  - el 75–80 % de las neuronas ocupadas tienen un solo parásito, y las llenas (4) son ~1 %;
  - con un parásito por neurona, la norma es rms(a)/2, de modo que |w| = 0,5 es |a| ≈ 1, la saturación.

  La selección empuja la fuerza hacia arriba y la población está en el techo; no la baja. El techo depende de la
  escala: con `sqrtn-cap` es la mitad del de `sqrtn`.
- **Diversidad:** 15–35 especies por mundo (22 de media en los brazos pagados, 25–27 en los controles) y 2177 especies
  nuevas en 600 ticks. La ocupación máxima es 4 en todos los registros.
- **Convergencia por ventana de 50 ticks:** los rescates por tick oscilan entre 0,14 y 0,47 sin tendencia. El daño
  fuera por tick es 0,04–0,09 con divergencia y 0,03–0,17 con influencia: la divergencia daña menos en 10 de las 12
  ventanas. Es una meseta desde el principio, no una convergencia.
- **ρ(pago por tick, hijos):** +0,24 divergencia, +0,20 influencia, +0,26 sólo nicho, +0,21 barajado, 0 sin pago. Que el
  barajado también dé +0,21 indica que ρ mide la mecánica pago → energía → hijos, no la validez del crédito.

**El juez exacto** (generación libre, neto por mundo, media ± EE, mundos +/−; reservadas: 200 tablas y 500 fuera)

| brazo | tablas, 1.º | tablas, 2.º | fuera | fuera, rescatadas/dañadas |
|---|---|---|---|---|
| sustituto: influencia τ0 (origen) | +14,2 ± 1,9 (8/0) | 0,0 ± 0,5 | −2,0 ± 2,5 (3/4) | 5,4 / 7,4 |
| divergencia τ0 | +10,4 ± 2,6 (7/0) | +0,6 ± 0,7 | **+2,1 ± 1,8 (4/2)** | 5,5 / 3,4 |
| influencia τ0 | +10,6 ± 1,8 (8/0) | −2,6 ± 1,0 (1/6, p 0,03) | −3,6 ± 2,3 (3/5) | 4,5 / 8,1 |
| sólo nicho (divergencia) | +11,0 ± 1,7 (8/0) | +0,5 ± 0,8 | −1,9 ± 1,9 (4/4) | 4,6 / 6,5 |
| barajado (acoplado a divergencia) | +3,9 ± 1,1 (7/0) | −0,4 ± 0,6 | −3,5 ± 1,9 (2/5) | 3,2 / 6,8 |
| sin pago | +2,6 ± 0,9 (7/0) | −0,2 ± 0,3 | −2,8 ± 1,2 (2/6) | 2,8 / 5,5 |

**Pareado por mundo, fuera:**

| comparación | diferencia | mundos +/− | p_t | p Wilcoxon |
|---|---|---|---|---|
| divergencia − influencia | +5,8 ± 3,9 | 5/3 | 0,19 | 0,40 |
| divergencia − barajado | +5,6 ± 3,2 | 5/3 | 0,12 | — |
| divergencia − sin pago | +4,9 ± 2,2 | 5/2 | 0,06 | 0,08 |
| influencia − sin pago | −0,9 ± 2,5 | — | 0,73 | — |

Por pregunta, divergencia frente a barajado fuera: 32 mejor y 12 peor (p 0,004). Por familia fuera, la divergencia gana
sobre todo en update2last (+2,6) y deja de perder en update2first (−0,6 frente a −4,1 con influencia).

**Lectura**
1. **El patrón de D1 se repite con la física arreglada.** Con la divergencia, el neto fuera es el único positivo y la
   pregunta en segundo lugar deja de perder; con la influencia pura sigue perdiendo en las dos. Con una semilla, es
   sugerente y no establecido.
2. **Todo es unas cinco veces más pequeño que con la física antigua.** En las tablas preguntadas primero se rescatan
   10–14 por mundo, frente a ~51; fuera se dañan 3–8, frente a 47. Gran parte de la ayuda y del daño de antes venía de
   la fuerza de más que daban las pilas por encima de la capacidad.
3. **La vida exacta baja la ayuda en las tablas** de 14,2 a ~10,5 en los tres brazos pagados. En D1 se mantenía.
4. **La pregunta de R3 sobre la fuerza** queda contestada de otra forma: no baja, porque está en el techo de la escala.

### 15.7 La escala: `sqrtn` frente a `sqrtn-cap` en el sustituto (02/12/2026)

PS1 con la semilla 0 y la física de R1, con capacidad respetada, cambiando sólo la escala (`runs/parasite-r3-s0-ps1-sqrtn`
y su juez). Juez exacto, generación libre, neto por mundo:

| brazo influencia τ0 | tablas, 1.º | tablas, 2.º | fuera (rescatadas/dañadas) | neto total | \|w\| (raw) | a>0 | especies |
|---|---|---|---|---|---|---|---|
| `sqrtn-cap` | +14,2 ± 1,9 | 0,0 ± 0,5 | −2,0 (5,4/7,4) | +12,2 | 0,50 (0,50) | 0,22 | 19–33 |
| `sqrtn` | +46,9 ± 2,5 | −4,6 ± 1,0 | −29,9 ± 4,1 (9,5/39,4) | +12,4 | 1,00 (1,19) | 0,15 | 6–20 |
| física antigua (PS1-sqrtn) | +50,9 | — | −37 (10/47) | — | 1 (1,18–1,24) | 0,04–0,08 | 1 |

**Lectura**
- **La caída de §15.6 era la escala, no el arreglo del fallo.** Con `sqrtn` y la capacidad respetada vuelven la ayuda
  y el daño de antes, y la norma antes de proyectar es la misma (1,19). Las pilas por encima de la capacidad apenas
  añadían fuerza.
- **En el sustituto, las dos escalas dejan el mismo neto (+12).** `sqrtn` cambia más ayuda por mucho más daño fuera.
- **Con `sqrtn` la población vuelve al techo de la proyección.** Además, pierde especies (6–20, frente a 28–37 sin
  pago) y deriva hacia un solo signo (a>0 0,15), aunque menos que con la física antigua.
- **Con `sqrtn`, influencia τ0,2 rescata menos en las tablas pero daña mucho menos fuera** (+21,8 / −1,4 / −3,1, neto
  +17,3).

### 15.8 `sqrtn` en el sustituto con las semillas 1 y 2: el despegue (02/12/2026)

Juez exacto, generación libre, neto por mundo, brazo influencia τ0 (entre paréntesis, rescatadas/dañadas):

| semilla | tablas, 1.º | tablas, 2.º | fuera | \|w\| (raw) a los 2000 ticks | a>0 | especies |
|---|---|---|---|---|---|---|
| 0 | +46,9 ± 2,5 | −4,6 ± 1,0 | −29,9 ± 4,1 (9,5/39,4) | 1,00 (1,19) | 0,15 | 6–20 |
| 1 | +6,2 ± 1,3 | −0,4 ± 0,6 | −2,5 ± 1,3 (4,8/7,2) | 0,80 (0,80) | 0,30 | 22–36 |
| 2 | +9,6 ± 1,8 | +0,1 ± 0,8 | +1,8 ± 2,2 (8,6/6,9) | 0,92 (0,92) | 0,59 | 23–33 |

Los controles (sin pago, barajado) son parecidos en las tres semillas: unos 2–3,5 en las tablas preguntadas primero.

**Las semillas 1 y 2 no repiten la 0. La diferencia es de calendario: es un despegue.**
- En la semilla 0, |w| sube despacio hasta ~0,9 hacia el tick 1000. A partir de ahí, en ~700 ticks:
  - los rescates por tick en las tablas pasan de ~13 a ~55;
  - el daño fuera se triplica;
  - la norma toca 1 y la proyección empieza a actuar;
  - los signos se van al negativo y las especies caen.
- Las semillas 1 y 2 suben más despacio (0,80 y 0,92 a los 2000 ticks) y no han despegado. Su ayuda es la de la
  semilla 0 antes del despegue.
- El signo dominante no lo fija la selección. En la semilla 2 gana el positivo (a>0 0,59), en la 0 el negativo.

**Lectura.** La ayuda grande de las tablas, y el daño grande fuera, aparecen cuando la fuerza escrita cruza un umbral
(~0,9–1) en el que muchos tokens de Qwen cambian. La física antigua llegaba antes porque las pilas por encima de la
capacidad daban norma > 1 desde el principio. Así, el resultado de una semilla en un momento fijo (2000 ticks) mezcla
dos cosas: si ha despegado y qué ha seleccionado el crédito. Para comparar créditos hay que hacerlo en poblaciones
despegadas, o medir el despegue como resultado en sí.

### 15.9 Las semillas 1 y 2 no despegan en 4000 ticks; lo que comparten los mundos (03/12/2026)

Continuación de 2000 ticks en el sustituto, cada brazo desde sí mismo (`runs/parasite-r3-s{1,2}-ps1-sqrtn-c` y sus
juicios). Brazo influencia τ0 al final, con el juez exacto (generación libre, neto por mundo):

| semilla | tablas, 1.º | tablas, 2.º | fuera (rescatadas/dañadas) | \|w\| (raw) | a>0 | especies |
|---|---|---|---|---|---|---|
| 1 | +11,9 ± 1,7 | −2,2 ± 0,5 | −3,8 ± 2,2 (7,2/11,0) | 0,92 (0,93) | 0,17 | 19–35 |
| 2 | +7,9 ± 3,2 | −1,2 ± 1,1 | −2,1 ± 2,1 (8,6/10,8) | 0,97 (0,99) | 0,64 | 12–31 |

Ninguna despega. Los rescates por tick siguen en 7–16, cuando la semilla 0 llegó a ~55.

**Esto corrige la lectura de §15.8.** La fuerza sola no explica el despegue: la semilla 2 lleva 2000 ticks con |w| ≈
0,95–0,97 sin despegar. En cambio, en la semilla 0 despegaron los 8 mundos (38–55 rescatados cada uno) y en las
semillas 1 y 2 ninguno de los 16. Así que el despegue depende de algo que los mundos de una semilla comparten.

**Qué comparten.** En R1 cada mundo recibió su propia población inicial: neuronas, etiquetas de especie y códigos. Pero
los mapas de las 16 especies iniciales (las filas 0..15 de W0, U y V) se sacan una sola vez por semilla y son los mismos
en todos los mundos y brazos. Los mapas son el genoma de partida, y la selección sólo escoge entre especies y códigos
sobre ellos. Por tanto, para lo que depende de ese genoma, la unidad de réplica es la semilla y no el mundo. La
estadística por mundo de §15.2 y §15.6 sigue valiendo para comparar brazos dentro de una semilla, pero no para
generalizar a otros puntos de partida.

**Corrección propuesta (R1b).** Que cada mundo j tenga sus propios mapas iniciales: los identificadores
j·16 … j·16+15, con filas propias, compartidos entre brazos para que sigan pareados. Así, cada semilla da 8 puntos de
partida independientes, y la frecuencia del despegue se puede medir por mundo.
