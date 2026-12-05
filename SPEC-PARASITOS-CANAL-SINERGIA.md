# SPEC · Canal compartido entre capas, crédito direccional hacia atrás y colonias sensor→actuador

Estado (03/12/2026): **propuesta pendiente de validación e implementación**. Rescata el mecanismo de estado compartido
entre capas con crédito hacia atrás de [SPEC-ECOSISTEMA-PARASITOS](SPEC-ECOSISTEMA-PARASITOS.md) (§17.5–§17.10) y la
síntesis A + B de [SPEC-COLONIA-HUESPED](SPEC-COLONIA-HUESPED.md) (§30), sobre el sustituto rápido de margen libre y
crédito direccional de [SPEC-PARASITOS-COMPOSICION](SPEC-PARASITOS-COMPOSICION.md) (§13–§15). Cumple
[SPEC-VALIDEZ-MEDIDA](SPEC-VALIDEZ-MEDIDA.md).

## 1. Motivación: por qué fallaron el canal viejo y el intercambio plano

Dos líneas distintas llegaron por caminos opuestos al mismo cuello de botella:

1. **En `SPEC-ECOSISTEMA-PARASITOS` (§17.5–§17.10), `shared_slots` + `channel_credit` existió y se descartó sin
   evaluación limpia.** El resultado nulo (`−0,010 ± 0,031` frente a silenciado) se produjo con cuatro lastres que
   luego se aislaron en otras SPECs:
   - elegibilidad sin signo (`|a_eff|`), que días después `SPEC-PARASITOS-RECIPROCIDAD` demostró insuficiente incluso
     sin canal: si el crédito del lector es ruido, el crédito propagado a los emisores es ruido puro;
   - pago contra gemelo aleatorio donde el 55 % de los cambios de pago (89/162) venían del ruido del gemelo y no del
     veredicto de Qwen (§17.6);
   - ausencia de pago graduado o sustituto (propuesto en §17.10 y nunca corrido);
   - regla de 3 factores sobre ~4 000 individuos a la vez con una sola recompensa binaria por tarea.

2. **En `SPEC-PARASITOS-COMPOSICION` (§14–§15), el intercambio de energía en la apilada perdió contra `τ = 0`.** La
   conclusión de §15.10 es exacta: en un sustituto puramente aditivo (`shift = f Σ_i w_i · G_i`), el crédito individual
   de influencia ya reparte el valor exacto de cada contribución. Mientras un individuo pueda producir su contribución
   en solitario, ninguna redistribución de energía crea sinergia.

**La oportunidad:** unir las dos piezas que faltaban en cada lado.
- Del lado de `COMPOSICION`: tenemos el sustituto rápido `G_free`, crédito direccional con signo (`influence` /
  `divergence`) y validación barata en `parasite_ps1.py`.
- Del lado de `ECOSISTEMA-PARASITOS`: tenemos una razón física real para que existan **dos papeles complementarios**
  (sensores/emisores en capas tempranas y actuadores en capas tardías) donde la ayuda conjunta **no es aditiva** y
  ninguno de los dos puede resolver el enrutamiento en solitario.

## 2. Hipótesis central

Si los parásitos de capas tempranas pueden escribir en un **canal compartido de `K` ranuras** a partir del estado del
huésped (donde la identidad de la tarea o la señal contextual ya es linealmente separable, p. ej. PCA-8 del residual
desde la capa 1) y los parásitos de capas posteriores modulan **multiplicativamente** su escritura al huésped leyendo
ese canal:

1. **Sinergia real (no aditiva):** la escritura efectiva de un actuador *j* es `a_{j,q} = tanh(α_j) · σ(γ_j + u_j · s_q)`,
   donde `s_q ∈ ℝ^K` es el vector agregado del canal publicado por emisores de capas anteriores en la pregunta *q*. Un
   emisor solo tiene `G ≈ 0` si no escribe en el huésped (o escribe en una capa con poca palanca); un actuador solo no
   puede separar contextos si no percibe directamente la señal del emisor.
2. **Crédito direccional hacia atrás (`channel_credit` con signo):** cuando un actuador *j* recibe crédito direccional
   `pay_{j,q}` (de `influence` o `divergence` sobre `G_free`), una fracción `λ` de ese crédito —con su **signo** y
   ponderada por la sensibilidad `∂a_{j,q}/∂s_q · ∂s_q/∂e_{i,q}`— fluye hacia atrás a los emisores *i* cuyas
   publicaciones empujaron la compuerta en la dirección que produjo el rescate (o castiga a los que empujaron hacia el
   daño).
3. **Justificación económica de la colonia / intercambio:** aquí el emisor **necesita** que el actuador le pague
   (directamente por `channel_credit` o mediante intercambio de energía entre vecinos/roles en el grafo).

## 3. Diseño sobre `parasite_ps1.py`

### 3.1 Canal compartido por capa (`shared_slots`, `K = 4` u `8`)
- Cada mundo mantiene un tensor `S ∈ ℝ^{W × Q × K}` (por pregunta en el sustituto; por token con decaimiento
  `shared_decay = ρ` en la versión secuencial / en vivo).
- **Orden causal de capas:** las capas se recorren de `l = 0` a `L − 1` (o en dos bloques: tempranas `0..L_split−1`
  que publican y tardías `L_split..L−1` que leen y escriben en el huésped). En la fase inicial (`CS0`) basta un
  único paso de publicación (capas tempranas → `S`) seguido de lectura y acción (capas tardías), sin coste extra de
  bucle sobre 24 capas.
- **Publicación del emisor `i`:** a partir de su observación local `o_{i,q}` (p. ej. `z_pca[l_i, q]` o activación de
  su neurona), el mapa de su especie/código emite un vector acotado `e_{i,q} = tanh(E_i · o_{i,q}) ∈ (−1, 1)^K` con
  puerta de emisión `p_i ∈ [0, 1]`. El canal agrega la media normalizada (o suma escalada por `1 / √N_emit`) de los
  emisores vivos: `s_q = norm(Σ_i p_i · e_{i,q})`.
- **Lectura del actuador `j`:** lee `s_q` y modula multiplicativamente su amplitud de escritura al huésped:
  `a_{j,q} = tanh(α_j) · σ(γ_j + u_j · s_q)`.
  Se evita explícitamente meter `u_j · s_q` dentro del mismo `tanh(α_j + ...)` para no repetir la saturación que
  anuló `perceives` en `SPEC-PARASITOS-COMPOSICION §10`.

### 3.2 Crédito direccional hacia atrás (`channel_credit`)
- Sea `c_{j,q} = f · a_{j,q} · s_{l_j} · G_{q, n_j}` la contribución del actuador *j* al margen libre de la pregunta *q*,
  y `v_q ∈ {+1, −1, 0}` el veredicto del mundo.
- El actuador recibe `(1 − λ)` del pago de influencia habitual (conservación estricta de energía).
- La fracción `λ ∈ (0, 1)` se reparte entre los emisores *i* proporcionalmente a la contribución direccional al cambio
  de `a_{j,q}`:
  `g_{q, k} = Σ_j (∂J / ∂a_{j,q}) · (∂a_{j,q} / ∂s_{q,k})`
  `score_{i,q} = Σ_k g_{q,k} · (p_i · e_{i,q,k})`
  - Quien empujó `s_q` en la dirección que amplificó rescates o atenuó daños cobra; quien empujó en contra pierde (o
    corrige su código si hay aprendizaje Lamarck).
  - Ninguna suma usa `|a_eff|` sin signo.
- **Variante de colonia sin fórmula de gradiente (intercambio económico puro):** en una segunda fase, comparar
  `channel_credit` directo frente a intercambio de energía local sobre aristas del sustrato (rescatando la ley de
  disipación / puente de bajo rango de `SPEC-COLONIA-HUESPED §30`) cuando el actuador sólo lee ranuras producidas por
  emisores conectados a él.

### 3.3 Extensión opcional: puentes de bajo rango entre capas (síntesis A + B)
Si `CS0`–`CS1` muestran ventaja del canal, sustituir la escritura en una sola neurona del actuador por un puente de
bajo rango `r = 2..4` entre la capa del emisor y la del actuador (`Δh_{l2} = B_j · s_q` proyectado en `row(W_down)`),
tal como quedó propuesto en `SPEC-COLONIA-HUESPED §30` sin llegar a probarse.

## 4. Controles falsables (obligatorios por SPEC-VALIDEZ-MEDIDA)

Todo experimento compara los mismos 8 huéspedes emparejados y el mismo presupuesto de norma por capa:

1. **Canal vivo (`channel`):** emisores + actuadores con `channel_credit` direccional (`λ > 0`).
2. **Canal cortado (`channel-cut`):** misma población, arquitectura y presupuesto, pero `s_q = 0` (el actuador sólo
   ve su sesgo estático). Mide el aporte real del canal.
3. **Canal barajado entre preguntas (`channel-shuffle`):** `s_q` se permuta entre preguntas del mismo tick. Descarta
   que el beneficio venga sólo de ruido o de cambiar la norma media de `σ(...)`.
4. **Crédito hacia atrás apagado (`λ = 0`):** el canal sigue conectado, pero los emisores no cobran por el efecto en
   los actuadores (sólo cobran si escriben directamente al huésped). Prueba si la selección del emisor requiere el
   flujo de crédito hacia atrás.
5. **Techo sin canal (`pca-gate` directo, `ARMS_P3`/`P4`):** el actuador lee `z_pca` directamente sin pasar por
   emisores. Sirve de techo de referencia para saber cuánto recupera la división de trabajo emisor→actuador frente a
   lectura directa, y si aporta algo adicional cuando la señal sólo está disponible en capas distintas (o con memoria
   entre tokens).

## 5. Criterios de éxito y plan de validación

| Fase | Banco y protocolo | Criterio de éxito |
|---|---|---|
| **CS0** (bucle rápido) | `T + C` mezcladas (`parasite_ps1.py`, 2 000 ticks, sustituto `G_free`), 4 controles de §4 | `channel − channel-cut > 0` y `channel − channel-shuffle > 0` con p < 0,01; `λ > 0` supera a `λ = 0`; emisores sobreviven sin escribir al huésped |
| **CS1** (confirmación) | 4 000 ticks + juez exacto (`parasite_judge.py`) en generación libre | La ventaja sobre `channel-cut` y `channel-shuffle` aguanta en generación libre sin daño neto en `fuera` |
| **CS2** (sin techo estático) | Banco de memoria de 1–2 bits ([SPEC-BANCO-MEMORIA-SIMBIONTE](SPEC-BANCO-MEMORIA-SIMBIONTE.md)) donde cualquier vector fijo puntúa ~0 | `channel` con `shared_decay = ρ` resuelve el condicionamiento entre tokens donde `channel-cut` queda en ~0 |
| **CS3** (en vivo en Qwen) | Hooks de `parasite_world` (motor determinista de `SPEC-ECOSISTEMA-PARASITOS §17.15`) con pago graduado | Confirmar que el circuito sensor→actuador descubierto funciona fuera del sustituto lineal |

## 6. Preguntas abiertas antes de implementar CS0

1. ¿En CS0 los emisores **no escriben** en el huésped (separación estricta de papeles por capa: `0..11` emiten,
   `12..23` actúan) para aislar de forma limpia la dependencia del canal, o cualquier parásito puede elegir emitir y/o
   actuar? (Recomendado: separación limpia en CS0 para falsar rápido; libre elección de papel en CS1b si CS0 pasa.)
2. ¿Probamos primero `channel_credit` con Darwin puro y luego con Lamarck (con el signo ya corregido), para separar
   selección evolutiva del canal de aprendizaje en vida sobre el canal? (Recomendado: sí, ambos brazos en CS0.)
3. ¿Tamaño inicial del canal `K = 4` o `K = 8`? (Recomendado: `K = 4`, suficiente para separar familia y contexto sin
   disparar la dimensionalidad de búsqueda.)

## 7. Lo que `linear` pide al canal (05/12/2026, SPEC-NOCHES-SUCESIVAS §14–§15)

**Estado real del canal en el código.**
- El canal vivo existió en `parasite_world` (`shared_slots`, `shared_decay`, `channel_credit`). Se descartó con el
  resultado nulo y los cuatro lastres de §1.
- En `parasite_ps1.py` sólo está el techo sin canal: `pca-gate` (ARMS_P3/P4), una compuerta que lee la PCA del
  residual.
- **CS0 (emisores → canal → actuadores sobre el sustituto) no está implementado.**

**Lo que mostraron las medidas sobre `linear`.**
- Los operandos se leen exactamente desde la capa 1, por sondas lineales sobre las neuronas propias.
- El resultado no está en Qwen en ninguna capa ni en ningún paso.
- Una cifra conocida se dicta desde las neuronas de las capas 18–23, en la posición que la genera: 162 de 200 frente
  a 3, y 0 con la cifra equivocada. Desde las capas 0–10 no se dicta.

**Consecuencias para el diseño. Cambios respecto a §3:**
1. **Hábitat partido por papel.** Emisores en las capas tempranas (0–10, el hábitat de hoy). Actuadores en las capas
   18–23, hoy fuera del hábitat (`layers` de B1 es 0:11).
2. **El canal tiene que llevar un resultado calculado**, no una señal de contexto.
   - f = a·x + b·y + c es bilineal en los operandos. Un emisor que escribe `tanh(E·o)` sobre su propia neurona sólo
     llega a un producto de forma aproximada, a través de muchos.
   - Hace falta una capa intermedia: emisores que combinen dos lecturas (`tanh(e₁·o₁ + e₂·o₂)`, o un producto
     explícito o₁·o₂), o dos saltos de canal.
   - Con K = 4 el canal puede llevar f como escalar. Los actuadores lo convierten en cifras con bandas: cada actuador
     se activa en un intervalo de s (diferencia de dos sigmoides) y empuja la cifra de ese intervalo para su paso.
3. **Los actuadores actúan por paso de generación.** Leen su propia neurona en la posición actual, lo que da el paso
   (signo, primera cifra, segunda cifra), y la escritura ya no es constante en todas las posiciones. Escribir en la
   posición que se genera es compatible con la caché.
4. **El sustituto tiene que cubrir las capas tardías y el paso.** Hace falta G por paso en las capas 18–23 (el `seq` de
   NOCHES §14 sobre otras capas). Por §15, el juez exacto decide el paso de escala.

**Respuestas propuestas a §6:**
1. Separación estricta de papeles (emisores en 0–10, actuadores en 18–23).
2. Darwin y Lamarck, ambos brazos.
3. K = 4.

**Primera prueba falsable (CS0-L):**
- **Brazos:** `linear` solo, emisores y actuadores de cero. Controles `channel-cut` y `channel-shuffle` de §4, y un
  techo con oráculo: actuadores que leen f exacto en lugar del canal.
- **Éxito:** el canal supera a los dos controles en exacto sobre las reservadas.
- **Fracaso:** si el techo con oráculo tampoco aprende a dictar, el problema está en los actuadores y no en el cálculo.
