# SPEC · Parásitos que aprenden en vida: Darwin, Baldwin y Lamarck

Estado (03/12/2026): **validada; R1b y L1 implementados, L0 hecho, L1 con la semilla 0 en marcha** (§11). Continúa SPEC-PARASITOS-RECIPROCIDAD §15. La idea de un código
individual que aprende está también en SPEC-PLASTICIDAD-LOCAL §3.3, en otra línea; aquí se lleva al mundo de parásitos
sobre las tareas de B.

## 1. Pregunta

Hoy el código c de un parásito, 64 números que su especie convierte en su mapa
W(s, c) = W0(s) + Σ_k c_k u_k(s) v_k(s)ᵀ, sólo cambia entre generaciones: es la media de los padres más una mutación.
Lo que vive un individuo no vuelve a su código. Las preguntas:
- ¿Ayuda que el código aprenda durante la vida (c → c + δc)?
- ¿Ayuda más si lo aprendido se hereda (Lamarck) que si sólo sirve para sobrevivir (Baldwin)?
- ¿Cambia la respuesta si las tareas llegan mezcladas o una tras otra?

En biología la herencia de lo aprendido no ocurre. Aquí el genoma es un vector que el propio individuo puede reescribir,
así que se puede probar.

## 2. Decisiones de partida (usuario, 03/12/2026)

- **Gradiente permitido en el simbionte.** Se levanta para esta línea la restricción de que el simbionte aprenda sin
  gradiente (B3a-x, especialización hacia delante). Lo que se pierde es poder decir «sin gradiente en el simbionte». Se
  declara en cada resultado.
- **Aprender entre tareas, no por tick.** La vida se divide en episodios, y el código se actualiza al cerrar cada uno
  con la señal acumulada: una recompensa o una penalización clara. Sólo aprende quien completa el episodio.
- **Medir las dos formas de presentar las tareas**, (a) mezcladas y (b) por bloques (§5), porque es barato.

## 3. R1b · Mapas iniciales propios de cada mundo (prerrequisito)

Las 16 especies iniciales de un mundo j llevan los identificadores j·16 … j·16+15, con filas de W0, U y V sorteadas con
el generador del mundo j (`seed·100003 + 7919·(j+1)`). El mundo j de cada brazo usa los mismos mapas, así que los brazos
siguen pareados. Las especies nuevas siguen tomando identificadores libres con mapas nuevos.

Con esto, los 8 mundos de una semilla son 8 puntos de partida independientes (SPEC-PARASITOS-RECIPROCIDAD §15.9).

Test: dos mundos distintos no comparten ninguna fila inicial; el mismo j en dos brazos comparte todas.

## 4. La regla de aprendizaje

**La señal es el veredicto del mundo, la de siempre.** Ninguna etiqueta nueva y ningún oráculo. En cada tick y en cada
pregunta q, el veredicto v_q vale +1 si el mundo rescató, −1 si dañó y 0 si no cambió nada. El crédito por influencia
paga a cada parásito con su contribución al margen, c_{i,q} = f · a_i · s_l · G_{q,n_i}, repartida entre los que
empujaron en el sentido del cambio.

**El objetivo de cada individuo es su pago linealizado:**

J_i = κ · Σ_t Σ_q |v_{q,t}| · c_{i,q,t} / S_{q,t}

**Corrección del 03/12/2026 (COMPOSICION §11).** La primera versión decía v_{q,t} en lugar de |v_{q,t}|. Con un daño
(v = −1), eso premiaba empujar c hacia abajo, es decir, dañar más, en contra de lo que dice el texto de abajo. El pago
real de quien dañó es κ·c_i/S⁻ con c_i < 0, y crece con c_i. Todo el aprendizaje en vida anterior a esa fecha (L0, L1,
L1f, F1, F2, P1) usó el signo equivocado en los daños.

S_{q,t} es la suma de las contribuciones positivas del mundo si v > 0, o de las negativas si v < 0, y se trata como
constante.
- Si hubo rescate, J_i premia empujar el margen hacia arriba en esa pregunta. Si hubo daño, premia dejar de empujarlo
  hacia abajo.
- Un parásito que empujó en contra en un rescate también aprende a corregirse, aunque no cobrara.
- Al tratar S como constante se quita la parte de suma cero, la de quitar cuota a los vecinos sin cambiar el resultado.

**El gradiente es analítico y local.** a_i = tanh(o_i), con o_i = W0(s)₀·p + Σ_k U(s)_{k,0} c_k (V(s)_k·p), así que

∂J_i/∂c_k = κ Σ_t Σ_q (|v_{q,t}| / S_{q,t}) · f · s_l · G_{q,n_i} · (1 − a_i²) · U(s)_{k,0} · (V(s)_k · p_{i,t})

No se retropropaga por Qwen: G ya está calculado, porque es el del crédito. Sólo aprende la escritura a; el movimiento
y el tirón siguen sin gradiente, porque el pago no depende de ellos.

**El episodio.** K = 10 ticks, alineados para todo el mundo. Durante el episodio c no cambia y se acumula g_i = ∂J_i/∂c.
Al cerrarlo:
- c ← clip(c + η · g_i, −1, 1), con ‖η · g_i‖ recortada a 0,5;
- sólo para los individuos vivos desde el primer tick del episodio.

**η** se calibra en el piloto L0 (§7) para que la mediana de ‖δc‖ por episodio sea ≈ 0,4, la mitad de la norma de una
mutación (σ = 0,1 en 64 dimensiones da ≈ 0,8). Después queda fija para todos los brazos y semillas.

## 5. Los brazos

Todos con crédito por influencia τ0, en el sustituto y con la física de R1 + R1b, `--write-scale sqrtn`.

| brazo | aprende en vida | el hijo hereda | tareas |
|---|---|---|---|
| Darwin (a) | no | la media de los códigos de los padres, + mutación (lo actual) | mezcladas |
| Baldwin (a) | sí | la media de los códigos **con los que nacieron** los padres, + mutación | mezcladas |
| Lamarck (a) | sí | la media de los códigos **aprendidos** de los padres, + mutación | mezcladas |
| Darwin (b) | no | como Darwin (a) | por bloques |
| Baldwin (b) | sí | como Baldwin (a) | por bloques |
| Lamarck (b) | sí | como Lamarck (a) | por bloques |

Se guarda el código de nacimiento c₀ de cada individuo para Baldwin.

**(a) Mezcladas**, como hoy: cada tick sirve 6 preguntas de las tablas y 6 de las familias competentes.

**(b) Por bloques:** cada episodio de 10 ticks sirve 12 preguntas por tick de una sola familia.
- La familia es las tablas con probabilidad 1/2, o una de las 5 familias competentes (add2, compare2, table1,
  update2first, update2last) con probabilidad 1/10 cada una.
- El orden lo sortea un generador propio de la semilla, el mismo para todos los brazos (b).
- La proporción tablas / familias competentes es la de (a).

## 6. Medidas

1. **El juez exacto por familia**, como en §15 de RECIPROCIDAD: neto por mundo, rescatadas y dañadas, tablas
   preguntadas primero y segundo, fuera, y desglose por familia.
2. **Coherencia del aprendizaje:** el coseno entre los δc de episodios consecutivos de un mismo individuo.
   - Predicción: positivo en (a); en (b) cae cuando cambia la familia entre episodios.
   - Se registra por par de familias, la misma o distinta.
3. **Retención (b):** el neto por tick en una familia según cuántos episodios han pasado desde la última vez que se
   sirvió.
4. **Herencia de lo aprendido (Lamarck frente a Baldwin):** la proyección del δc acumulado de un padre sobre el código de
   sus descendientes a 1, 2 y 4 generaciones.
5. **Los diagnósticos de R3:** |w| y raw, a>0, especies, ocupación máxima, despegue (rescates por tick a lo largo de la
   vida) y ρ(pago por tick, hijos).
6. **Cuánto cambia el código en vida:** la mediana de ‖δc‖ por episodio y de ‖c − c₀‖ al morir.

## 7. Fases

- **L0 · Piloto de calibración.** Una semilla, Lamarck (a) solo, 2 mundos, 500 ticks, tres valores de η. Se elige η por
  la mediana de ‖δc‖ (§4) y se comprueba que el gradiente analítico coincide con una diferencia finita (test). Unos
  minutos.
- **L1 · Los seis brazos.** 3 semillas × 8 mundos × 6 brazos, 4000 ticks en el sustituto, y el juez exacto. Unos 25
  minutos en total.
- **L2 · Exacto.** Sólo si L1 muestra diferencias: vida exacta desde las poblaciones de L1, con el pago del veredicto
  exacto. El crédito por divergencia es lineal en a como el de influencia, así que su gradiente es la misma fórmula con
  G^d. Se especifica aparte.

## 8. Qué cuenta como resultado

Con R1b, la unidad es el mundo: 24 por brazo en 3 semillas, con la semilla como bloque.
- **Aprender en vida ayuda:** Baldwin (a) por encima de Darwin (a) en el neto total por mundo, pareado mundo a mundo, con
  el mismo signo en al menos 2 de las 3 semillas.
- **Heredar lo aprendido ayuda:** Lamarck (a) por encima de Baldwin (a), con el mismo criterio.
- **El entorno cambiante castiga a Lamarck:** la ventaja de Lamarck sobre Baldwin es menor en (b) que en (a), o se
  invierte. Es la predicción clásica de los modelos de evolución con redes (Sasaki y Tokoro; se cita de memoria y se
  comprueba antes de citarla en un resultado).
- **Nulo:** si los tres brazos de (a) no se distinguen, el aprendizaje en vida no añade nada a la selección con este
  presupuesto. También es un resultado.

Se informa siempre del neto total por mundo y de sus partes (tablas 1.º, 2.º, fuera). Una mejora en las tablas
comprada con daño fuera no cuenta como mejora.

## 9. Riesgos

- **La señal es escasa.** Muchos episodios no traen cambios para un individuo, y entonces g = 0 y no aprende. Es lo
  previsto, pero puede hacer que el aprendizaje sea demasiado lento para notarse. La medida 6 lo dice.
- **Aprender a escribir más fuerte.** Si el gradiente empuja sobre todo |a| hacia la saturación, el aprendizaje sólo
  adelanta el despegue (RECIPROCIDAD §15.8–§15.9). Se distingue mirando |w|, el despegue y el daño fuera.
- **Lamarck reduce la diversidad.** Si todos los linajes aprenden lo mismo, convergen. Se miden las especies y la
  dispersión de los códigos.
- **Bloques y herencia:** en (b), un hijo nacido en un bloque hereda lo aprendido en otro. Es justo lo que se quiere
  medir.

## 10. Preguntas para validar

1. **El objetivo J_i** (pago linealizado, con las cuotas constantes y sin el recorte a quien cobró) o el gradiente exacto
   del pago, recorte incluido, que sólo aprende quien cobró.
2. **K = 10 ticks** por episodio (unos 5 episodios en una vida media de 50 ticks).
3. **La escala de η** (mediana de ‖δc‖ ≈ la mitad de una mutación) y el recorte de 0,5.
4. **(b) con bloques de una familia** y tablas la mitad de las veces, frente a ciclos fijos (por ejemplo, tablas →
   add2 → tablas → compare2…).
5. **Escala `sqrtn`** para todo L1, como acordamos para R3.

## 11. Decisiones de validación e implementación (03/12/2026)

**Validación.** El usuario acepta la propuesta y fija el orden: se itera sobre L1 en el sustituto, y L2 (exacto con
divergencia) queda como referencia cara para comparar cuando L1 tenga resultados. Las preguntas de §10 se toman con los
valores recomendados:
- el objetivo linealizado;
- K = 10 ticks;
- η calibrado y recorte de 0,5;
- bloques al azar, con las tablas la mitad de las veces;
- `sqrtn`.

**Código** (`parasite_ps1.py`):
- **R1b:** `--maps per-world` por defecto; `shared` reproduce R1. Lo hace `initial_world`.
- **Brazos:** `--arm-set l1` (`ARMS_L1`), con `--episode`, `--eta` y `--step-clip`.
- **Gradiente:** `decide_parasites(..., grad=True)` devuelve da/dc. El gradiente de J_i se acumula en cada tick y se
  aplica al cerrar el episodio.
- **Herencia:** Baldwin hereda los códigos de nacimiento c₀; Lamarck y Darwin, los códigos actuales.
- **Preguntas por mundo:** cada mundo tiene sus preguntas (`qw`), así que los mundos (b) reciben su bloque mientras los
  (a) siguen con la mezcla de siempre (el mismo generador).
- **Medidas:** por ventana de registro, actualizaciones, ‖δc‖ (antes y después del recorte), coherencia
  (mezcla / misma familia / otra familia) y ‖c − c₀‖ de los vivos; al final, la retención por brazo, tipo de familia y
  hueco en episodios.
- **Pendiente:** la medida 4, la herencia de lo aprendido a 1, 2 y 4 generaciones, porque necesita seguir los linajes.

Tests en `tests/test_parasite_reciprocity.py` (17):
- da/dc frente a una diferencia finita;
- R1b: identificadores y mapas propios por mundo, y el mismo j da el mismo inicio.

Comparación pareada: `parasite_compare.py <juicios...>`, mundo a mundo, por semilla y juntas.

**L0 (semilla 0, Lamarck (a), 2 mundos, 500 ticks).** El tamaño del gradiente no es estacionario: baja a medida que la
población se fortalece, porque las cuotas S crecen. Mediana de ‖η·g‖ por ventana de 100 ticks:

| η | mediana de ‖η·g‖ | recortadas |
|---|---|---|
| 1 | 0,39 → 0,08 | 10–41 % |
| 3 | 1,15 → 0,27 | 36–73 % |
| 10 | 3,7 → 0,56 | 52–91 % |

Se fija **η = 3**: la mediana queda en torno a 0,4 durante casi toda la vida, con el recorte activo al principio. La
coherencia entre actualizaciones consecutivas ya es baja en (a), +0,13–0,17: la señal de un episodio a otro sólo se
parece un poco.

## 12. L1, semilla 0 (03/12/2026)

Seis brazos × 8 mundos, 4000 ticks en el sustituto, η = 3, `sqrtn`, R1b (`runs/parasite-l1-s0` y `-judge`, 173 s de
vida). Juez exacto sobre las preguntas reservadas, neto por mundo: tablas preguntadas 1.º / 2.º / fuera / total.

| brazo | sustituto | margen exacto (forzado) | **generación libre** |
|---|---|---|---|
| Darwin (a) | +20 / −4,5 / −1,1 / **+14** | +20 / −3,5 / −2,0 / **+15** | +19 / −3,5 / −3,8 / **+12** |
| Baldwin (a) | +50 / −22 / −3,0 / **+25** | +44 / −11 / −7,0 / **+26** | +45 / −8,9 / −28 / **+8** |
| Lamarck (a) | +49 / −19 / −5,9 / **+24** | +43 / −9,0 / −9,8 / **+25** | +43 / −7,4 / −36 / **−0,2** |
| Darwin (b) | +29 / −9,1 / +0,2 / **+21** | +31 / −8,1 / +0,1 / **+23** | +28 / −8,6 / −11 / **+9** |
| Baldwin (b) | +45 / −22 / −24 / **−0,1** | +41 / −14 / −18 / **+9** | +39 / −14 / −40 / **−15** |
| Lamarck (b) | +53 / −24 / −22 / **+7** | +48 / −14 / −17 / **+17** | +46 / −11 / −47 / **−12** |

**Pareado por mundo (total):**

| comparación | margen forzado | generación libre |
|---|---|---|
| Baldwin (a) − Darwin (a) | **+11,9 ± 4,1 (7/1, p 0,02)** | −3,6 ± 7,8 |
| Lamarck (a) − Darwin (a) | +10,0 ± 5,1 (6/2, p 0,09) | −11,8 ± 6,0 (3/5, p 0,09) |
| Lamarck (a) − Baldwin (a) | −1,9 ± 4,8 | −8,1 ± 8,3 |
| Lamarck (b) − Baldwin (b) | +7,5 ± 3,5 (7/1, p 0,07) | +3,6 ± 8,5 |

En generación libre, el daño fuera crece con el aprendizaje: Baldwin (a) daña 24,0 ± 6,8 más que Darwin (a) (0/8 mundos),
y Lamarck (a) 32,0 ± 7,9 más (1/7).

**Diagnósticos al final.** Con aprendizaje la población llega a la escritura plena antes y más lejos: raw 1,12–1,35,
frente a 1,05–1,11 en Darwin. También tiene menos especies (8–13 frente a 13–17). En Lamarck (a) dominan los parásitos
que escriben en negativo (a>0 0,18).

**Lectura**
1. **El aprendizaje en vida funciona en lo que ve.** Con el veredicto del sustituto y con el margen exacto forzado, los
   brazos que aprenden (a) casi duplican el neto de Darwin: +25 frente a +14.
2. **Lo que no ve lo anula.** En generación libre, el daño fuera crece por forma (el margen forzado sigue bien y la
   respuesta libre sale mal): −28 a −36 en libre frente a −7 a −10 en forzado. El aprendizaje empuja hacia escrituras
   más fuertes, donde la respuesta libre se rompe aunque el margen siga a favor. Es el mismo límite del sustituto que
   motivó PSx y la divergencia (RECIPROCIDAD §12–§13): el cuello de botella no es la velocidad de aprendizaje, sino
   qué veredicto se optimiza.
3. **Lamarck y Baldwin no se distinguen en (a).** Lamarck converge: al final su mediana de ‖δc‖ es 0,06, porque hereda
   códigos ya aprendidos. Baldwin reaprende en cada vida (‖δc‖ 0,50, ‖c − c₀‖ 0,52).
4. **(b) muestra la interferencia predicha.** La coherencia entre actualizaciones consecutivas es +0,44–0,57 si la
   familia se repite y +0,07–0,10 si cambia (en (a), +0,48). La retención en las tablas cae con el hueco: en Lamarck
   (b), de +1,42 por tick con hueco 1 a +0,66 con hueco 5; en Darwin (b), de 0,61 a 0,26. Contra la predicción
   clásica, en forzado Lamarck (b) supera a Baldwin (b) (+7,5, 7/1). Es una sola semilla.
5. **Es una sola semilla.** Falta repetir con las semillas 1 y 2.

### 12.1 L1 con tres semillas (03/12/2026)

Semillas 0, 1 y 2, con 24 mundos por brazo (`parasite_compare.py` sobre los tres juicios). Diferencias pareadas por
mundo en el total; entre corchetes, la media de cada semilla:

| comparación | margen exacto (forzado) | generación libre | libre, sólo fuera |
|---|---|---|---|
| Baldwin (a) − Darwin (a) | **+8,3 ± 2,7 (17/7, p 0,005)** [+12, +6, +7] | +2,1 ± 4,4 | −12,3 ± 4,0 (6/18, p 0,005) |
| Lamarck (a) − Darwin (a) | **+13,0 ± 3,5 (18/6, p 0,001)** [+10, +16, +13] | +5,4 ± 5,3 [−12, +18, +10] | −13,2 ± 5,0 (6/18, p 0,015) |
| Lamarck (a) − Baldwin (a) | +4,7 ± 2,9 (12/8, p 0,12) | +3,3 ± 4,9 | −0,8 |
| Baldwin (b) − Darwin (b) | −5,9 ± 2,9 (p 0,05) | −11,3 ± 4,5 (p 0,02) | −14,2 ± 4,6 |
| Lamarck (b) − Darwin (b) | +0,3 ± 3,2 | −4,4 ± 5,0 | −16,8 ± 4,6 |
| Lamarck (b) − Baldwin (b) | **+6,3 ± 2,7 (14/10, p 0,03)** [+8, +3, +8] | +6,8 ± 4,0 (p 0,10) | −2,6 |
| Darwin (b) − Darwin (a) | +0,6 ± 3,2 | +3,7 ± 4,9 | +3,8 |

**Lectura**
1. **Se confirma en las tres semillas.** Aprender en vida sube el neto de margen sobre Darwin (Lamarck +13, Baldwin
   +8), y en generación libre casi todo se pierde por el daño fuera (−12 a −13 por mundo, 18 de 24 mundos). El límite
   es lo que ve el veredicto, no el aprendizaje.
2. **Lamarck ≥ Baldwin**, y la diferencia es clara en (b), donde Lamarck supera a Baldwin en las tres semillas. **La
   predicción clásica no se cumple aquí:** el entorno cambiante castiga más a Baldwin. Hipótesis: un Baldwin reaprende
   desde su código de nacimiento en cada vida, y en (b) su vida sólo ve unos pocos bloques; Lamarck acumula lo aprendido
   en bloques distintos a lo largo del linaje.
3. **Con R1b, Darwin (a) ya no depende de la semilla.** Las tablas preguntadas primero dan 19–31 en las tres semillas;
   no se repite el despegue de todo o nada de §15.8–§15.9 de RECIPROCIDAD.
4. **Las tareas por bloques solas no cambian nada:** Darwin (b) − Darwin (a) ≈ 0.

## 13. L1f · Que el aprendizaje vea el daño de forma (propuesta, 03/12/2026)

**El problema (§12).** El aprendizaje mejora lo que ve, el margen, pero no ve el daño de forma: el margen sigue a favor
y la respuesta libre sale mal. Ese daño sólo existe en la generación libre exacta. L2, la vida entera en exacto, cuesta
unos 30 minutos por semilla y paga también la selección. Aquí sólo el aprendizaje recibe muestras exactas, de vez en
cuando.

**Diseño**
1. **Una muestra exacta por episodio.** En el último tick de cada episodio, los mundos de los brazos L1f se sirven en
   generación libre exacta (`exact_one_shared`) sobre las 12 preguntas de ese tick, frente a Qwen solo (`hcache`), como
   en R2. Para el resto de ticks, y para todos los mundos de los demás brazos, sigue el sustituto.
2. **El crédito de esa muestra es la divergencia** (RECIPROCIDAD §13). En cada pregunta donde el veredicto exacto v^x
   cambia, se toma k*, el primer token en que se separan la generación del mundo y la de Qwen solo, y su G^d, calculado
   por Qwen solo y guardado en caché. La contribución de cada parásito al margen de divergencia es
   c^d_{i,q} = f · a_i · s_l · G^d_{q,n_i}.
3. **El objetivo linealizado de ese tick es el de §4, con el exacto en lugar del sustituto:**

   J^x_i = κ Σ_q v^x_q · c^d_{i,q} / S^d_q

   con S^d la suma de las contribuciones del signo del cambio, tratada como constante.
   - En un daño de forma, el gradiente empuja al parásito a dejar de empujar hacia el token que rompió la respuesta.
   - En un rescate exacto, lo premia.
   - Su gradiente en c es la fórmula de §4 cambiando G por G^d.
4. **Ese tick sustituye al del sustituto en el gradiente del episodio**, no se suma: cada pregunta cuenta una vez, y
   las 12 preguntas exactas pesan lo mismo que 12 del sustituto.
5. **La selección no cambia.** La energía sigue pagándose con el veredicto del sustituto en todos los ticks. Así, la
   diferencia con Baldwin (a) y Lamarck (a) se debe sólo a lo que aprende el código.

**Brazos (sólo (a)):**
- Darwin (a), Baldwin (a) y Lamarck (a), como referencia;
- **Baldwin (a, forma)** y **Lamarck (a, forma)**.

Son 5 brazos × 8 mundos, con 16 mundos servidos en exacto una vez cada 10 ticks.

**Coste estimado.** Con R3 a 2,6 s por tick para 24 mundos × 12 preguntas, aquí son ~1,7 s por episodio más el
sustituto. Unos 12–15 minutos por semilla de 4000 ticks, más el juez. G^d se reutiliza mucho: en R3 se calcularon 88 en
600 ticks.

**La señal será escasa, y se mide.** Fuera se dañan ~30 de 500 preguntas (~6 %), y la muestra tiene 6 preguntas fuera
por mundo y episodio. Se esperan ~0,4 daños de forma por mundo y episodio. Se registran por ventana los cambios exactos
por episodio (rescates, daños de margen y de forma), la parte del gradiente que viene del tick exacto y el número de
G^d calculados. Si la señal resulta demasiado escasa, la palanca siguiente es más ticks exactos por episodio, o sólo
preguntas fuera en el tick exacto, con su coste.

**Resultado.** Baldwin/Lamarck (a, forma) frente a Baldwin/Lamarck (a) en el neto **libre** por mundo, sobre todo en el
daño fuera, y sin perder la ganancia en forzado frente a Darwin (a). Si el daño fuera baja y el total libre supera al de
Darwin (a), el aprendizaje que ve la forma convierte en ganancia real lo que hoy sólo es ganancia de margen.

**Preguntas para validar**
1. ¿Sólo el aprendizaje ve el exacto (la selección sigue en el sustituto), o también la energía de ese tick?
   Recomendado: sólo el aprendizaje, para aislar el efecto.
2. ¿Una muestra exacta por episodio con las 12 preguntas del tick, o sólo preguntas fuera?
3. ¿Sólo (a), dejando (b) para después?

## 14. Pendiente de rescate: repetir aprendizaje en vida con el signo corregido (03/12/2026)

Tal como se documentó en §4 y en `SPEC-PARASITOS-COMPOSICION §11`, **todos los runs originales de esta SPEC (`L0`,
`L1` en §12–§12.1 y `L1f`) se ejecutaron con el signo invertido en los daños (`v / S` en lugar de `|v| / S`)**,
enseñando al código a empujar aún más los daños. Y la única comparación posterior con el signo corregido (`S1` en
`SPEC-PARASITOS-COMPOSICION §13.10`) se hizo en un entorno estacionario donde la escritura colapsó a un vector casi
estático (`varies with q = 0,006`), pegado al mismo techo que Darwin alcanza en 4 000 ticks.

**Pendiente (con el signo ya corregido y sobre el sustituto rápido `G_free`):**
1. **Repetir `L1 (b)` (bloques no estacionarios):** Darwin vs Baldwin vs Lamarck en 3 semillas. Aun con el bug de signo
   Lamarck superó a Baldwin en bloques (`+6,3`, p = 0,03); hay que medir su ventaja limpia sin el sesgo destructivo en
   los daños.
2. **Repetir `L1f` (muestras exactas de divergencia por episodio):** comprobar si, con el signo correcto, las muestras
   exactas reducen el daño de formato `fuera` y convierten la ventaja de margen en ganancia en generación libre.
3. **Comparar Lamarck vs Darwin en espacios condicionales no saturados:** en `pca-gate` (`ARMS_P3`/`P4`) y en `mem1`
   ([SPEC-BANCO-MEMORIA-SIMBIONTE](SPEC-BANCO-MEMORIA-SIMBIONTE.md), fase M3), donde la mayor dimensionalidad efectiva
   evita el efecto techo estático de S1.
