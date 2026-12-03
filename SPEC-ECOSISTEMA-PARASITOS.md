# SPEC · Ecosistema de parásitos sobre un LLM congelado

Estado (26/11/2026): **referencia de EP0 a EP2 implementada** en `lib/python/parasite_world` (§17); **EP0 pasado**; una primera vida de EP2, exploratoria, con dos controles mal construidos y ya corregidos (§17.1); trazas, reentrenamiento, C1 y `verify` pendientes. Línea distinta de [SPEC-PLASTICIDAD-LOCAL](SPEC-PLASTICIDAD-LOCAL.md):
aquella aprende **una** regla de plasticidad compartida con una ES exterior; ésta deja **vivir** una población dentro del
modelo. Reutiliza su fontanería (huésped Qwen con hooks, KV estática, captura en CUDA Graph, Triton) y el reentrenamiento
de [SPEC-METAPOLITICA-APRENDIZAJE](SPEC-METAPOLITICA-APRENDIZAJE.md) §8 y §11. Cumple
[SPEC-VALIDEZ-MEDIDA](SPEC-VALIDEZ-MEDIDA.md): nada se selecciona ni se promueve con una medida que se deje engañar.

## 1. La idea

Un LLM congelado resuelve tareas reales. Mientras lo hace, sus activaciones son el **clima** de un mundo en el que vive
una población de individuos pequeños: los **parásitos**. Nacen, perciben su entorno local, se mueven por el grafo del
modelo, emiten señales, se asocian, se cruzan, se reproducen y mueren. Pueden **perturbar** las activaciones del sitio
que ocupan, y eso cambia lo que el modelo responde.

La única fuente de energía útil es el **veredicto del mundo** sobre la respuesta. Un parásito que contribuyó a que el
modelo acertase donde solo fallaba cobra energía; uno que contribuyó a que fallase donde solo acertaba la pierde. Con
energía se reproduce; sin ella muere. Nadie fija qué especies deben existir ni qué deben hacer: las estructuras que
sobreviven son las que, junto al conocimiento del modelo, producen respuestas que el mundo acepta.

El ciclo completo:

1. **Vivir.** La población vive a lo largo de un flujo de tareas de desarrollo sobre el huésped congelado.
2. **Congelar.** Se toma una instantánea de la población.
3. **Trazar.** El huésped con la población congelada responde tareas de desarrollo; se guardan las respuestas que el
   mundo acepta.
4. **Reentrenar.** El huésped se ajusta (LoRA, SFT) sobre esas trazas.
5. **Volver.** El huésped reentrenado es el nuevo sustrato; la población vuelve a vivir sobre él.

La hipótesis: un ecosistema seleccionado por el veredicto desarrolla comportamientos **predecibles ante cada tipo de
estímulo**. La salida del modelo pasa a ser función de su conocimiento y de esas estructuras, y encuentra respuestas
correctas que el modelo solo no produce. Destilarlas mejora el modelo **más que** destilar las de un muestreo con filtro
al mismo cómputo. Si no lo hace, el ecosistema no aporta (§11).

## 2. Qué es y qué no es

| | Este ecosistema | SPEC-PLASTICIDAD-LOCAL |
|---|---|---|
| Individuos | Población variable en huecos de capacidad fija: nacen, mueren | Un sitio fijo por elemento de un factor |
| Reglas | Física fija del operador (§5) + semilla y código heredables por individuo (§6) | Un genoma único compartido |
| Pesos de cada individuo | Generados en el kernel desde su semilla y su código; nunca guardados (§6.2) | Generados desde un código, con un genoma común |
| Aprendizaje | En vida, sobre su propio código, y heredado (§6.4, §6.5) | En vida sobre el código; la regla, por ES |
| Evolución | Dentro del mundo: reproducción, mutación, cruce | Fuera: ES entre ejecuciones |
| Selección | Energía del veredicto del mundo (§7) | Aptitud externa sobre márgenes |
| Lo que se mejora | El huésped, por destilación de trazas (§9) | La regla |

**No es:**
- una regla aprendida fuera y aplicada por todos;
- una aptitud diseñada por el operador (márgenes, confianza del modelo, heurísticas): la energía sale del veredicto;
- un entrenamiento por gradiente de los parásitos: su código cambia por la regla local de aprendizaje en vida (§6.4) y por herencia, mutación y cruce;
- una búsqueda que lee las respuestas correctas: los parásitos nunca ven la tarea como texto ni su solución.

## 3. Principios

- **P1 · El veredicto es del mundo.** La energía útil entra sólo por el veredicto del verificador de la tarea, que es
  parte del mundo y no del operador. El operador no añade recompensas intermedias.
- **P2 · Pago contrafactual.** Se paga el **cambio** que el ecosistema produce respecto al huésped solo en la misma tarea
  (§7.2), no el acierto. Acertar donde el modelo ya acertaba no alimenta a nadie.
- **P3 · Física fija y declarada.** Las reglas del mundo (§5) y sus parámetros están en el manifiesto, por hash, antes de
  vivir. No cambian durante una vida.
- **P4 · Conservación.** La energía sólo entra por pagos positivos y sólo sale por metabolismo, costes y pagos negativos.
  El libro de energía cuadra en cada tick (§12).
- **P5 · Lo reservado no se toca.** Las tareas de confirmación no alimentan, no trazan y no entrenan.
- **P6 · Trazas verificadas.** Sólo entra en el reentrenamiento lo que el mundo aceptó.
- **P7 · El control decide.** El ecosistema sólo vale si supera al muestreo con filtro al mismo cómputo (§11).
- **P8 · Reconstruible.** Con el manifiesto, la semilla y el perfil numérico, una vida se repite; el registro basta para
  recomputar el libro de energía, las genealogías y los veredictos sin inferencia (§12).
- **P9 · Motor autónomo en GPU.** La simulación vive en tensores de capacidad fija; el arnés es cliente, fuera del camino
  crítico. Sin Docker ni servicios externos.
- **P10 · Lo aprendido cabe en la semilla.** Un individuo no tiene pesos guardados: tiene una semilla de especie y un
  código continuo pequeño, y sus operadores se generan de ellos donde se usan. Lo que aprende en vida cambia su código,
  y lo que hereda su descendencia es ese código. Nunca hay una matriz aprendida libremente que haya que comprimir
  después.

## 4. El mundo

### 4.1 Sustrato

El sustrato es el grafo funcional del huésped. En la primera versión (Qwen2.5-0.5B-Instruct):

- **Nodos:** las neuronas intermedias de cada MLP, es decir, la entrada de `down_proj`: `act(gate·x) * (up·x)`.
  24 capas × 4 864 = 116 736 nodos.
- **Aristas:** entre la neurona `i` de la capa `l` y la `j` de la capa `l+1`, la conductancia
  `|W_gate[l+1] · W_down[l]|[j,i] + |W_up[l+1] · W_down[l]|[j,i]`. Se guardan las `k` mayores por nodo (k = 8 por
  defecto), en ambos sentidos. Se precomputa una vez por huésped y se registra por hash.
- **Clima:** en cada tick, la activación de cada nodo, normalizada por la media y la desviación corrientes de ese nodo
  (ventana exponencial, no reiniciada entre tareas).

Las cabezas de atención como nodos son una extensión declarada (§14), no la primera versión.

### 4.2 Tiempo

- **Un tick es un token** procesado por el huésped, sea del enunciado o de la respuesta.
- **Una tarea** es un enunciado más la respuesta greedy del huésped, hasta EOS o el límite de tokens.
- **Una vida** es un flujo de tareas. La población **persiste entre tareas**: la KV se reinicia en cada tarea, la
  población no. Para que haya generaciones, una vida dura miles de tareas.

### 4.3 Mundos en paralelo

La GPU ejecuta `B` mundos independientes en un lote: cada fila del lote es un mundo con su población, su KV y su
semilla, y todos reciben la misma tarea en el mismo tick. Son islas: sin migración en la primera versión. La migración
es una extensión declarada (§14).

## 5. La física

Reglas fijas del operador, iguales para todos los individuos. Sus parámetros están en el manifiesto (§12).

1. **Metabolismo.** Existir cuesta `m` por tick. Cada acción tiene su coste (moverse, señalar, perturbar).
2. **Percepción local.** Un individuo sólo percibe lo de su nodo, sus vecinos y su vínculo (§6.1). Nunca percibe el
   texto, la tarea, la respuesta esperada, el veredicto ni el estado global.
3. **Movimiento.** Puede quedarse o moverse a un vecino por una arista. El movimiento cuesta `c_mov`.
4. **Señales.** Deposita señal (2 canales) en su nodo. La señal decae por tick y se difunde por las aristas en
   proporción a su conductancia.
5. **Perturbación.** Suma `a ∈ [−a_max, a_max]` a la activación de su nodo en ese tick, con coste `c_act·|a|`. En cada
   capa, la perturbación total se proyecta a una cota: `‖Δ_l‖ ≤ β·‖h_l‖`, con `h_l` el vector de activaciones
   intermedias de la capa y `β` en el manifiesto. La proyección escala por igual a todos los que actúan en la capa.
6. **Reproducción.** Con energía por encima de `θ_rep` y disposición a reproducirse, ocupa un hueco libre en su nodo o
   en un vecino con un hijo: la mitad de su energía, su semilla de especie y su código mutado (§6.5).
7. **Cruce.** Dos individuos de la **misma semilla de especie** en el mismo nodo, ambos con energía por encima de
   `θ_cruce` y ambos dispuestos, tienen un hijo con código cruzado y mutado. Cada uno aporta un cuarto de su energía.
   Entre especies distintas no hay cruce, porque el mismo código significa cosas distintas con otra semilla (§6.2).
8. **Vínculos** (retirados el 27/11/2026: §17.5). Dos individuos en el mismo nodo o en nodos vecinos, ambos dispuestos, se vinculan; cada uno tiene como
   mucho un vínculo. Vinculados, intercambian mensajes por un operador de transporte generado (§6.3), comparten energía
   a la tasa `ρ` hacia el que tiene menos y, al moverse uno, el otro puede seguirle. El vínculo se rompe si uno lo decide, si muere o si se separan más de una
   arista. Las **estructuras** son las cadenas y grupos de individuos vinculados y los patrones de señales que mantienen.
9. **Muerte.** Muere con energía ≤ 0 o al cumplir `edad_max`. Su hueco queda libre; su energía se pierde.
10. **Capacidad de carga.** Como mucho `n_nodo` individuos por nodo y `N` por mundo. Un nacimiento sin hueco no ocurre
    y se cuenta.
11. **Repoblación.** Si un mundo baja de `N_min` individuos, recibe individuos con semilla y código aleatorios y energía inicial
    hasta `N_min`. Es una regla del operador, declarada y registrada como evento; no recibe individuos de otros mundos.

12. **Aprendizaje en vida.** Cada individuo cambia su código con la regla local de §6.4, la misma para todos. Es parte
    de la física, como el metabolismo. Lo que varía entre individuos es cuánto y cómo aprenden: su tasa y su
    exploración son genes (§6.1).

**Orden dentro de un tick** (fijo): percibir → generar operadores y decidir → perturbar (proyección por capa) → el
huésped continúa su forward → metabolismo y costes → mover → señales (depósito, decaimiento, difusión) → mensajes por
vínculos → vínculos → cruce → reproducción → muerte → repoblación. Al cerrar cada tarea: veredicto, pago (§7) y
actualización de los códigos (§6.4). Cuando varios individuos compiten por un hueco, gana el de menor índice de hueco tras una
permutación de la semilla y el tick.

## 6. El individuo

### 6.1 Estado

Por hueco:
- **Lo heredable:**
  - la **semilla de especie** `s`: un entero;
  - el **código** `c`: 64 valores continuos acotados a [−1, 1];
  - dos genes de aprendizaje: la tasa `η` y la exploración `σ_vida` (§6.4).
- **Lo de su vida:**
  - vivo o libre, nodo, energía y edad;
  - memoria interna (4 valores) y vínculo (índice o ninguno);
  - trazas de elegibilidad (§6.4, §7.3) y línea base de pago;
  - el código con el que nació;
  - linaje, padres y tick de nacimiento.

### 6.2 Operadores generados

Un individuo no tiene pesos guardados. Su red, que traduce percepciones en decisiones, se genera de su semilla y su
código:

`W_capa(s, c) = W0_capa(s) + Σ_k c_k · u_k(s) v_k(s)ᵀ`

- `W0`, `u_k` y `v_k` salen de un PRNG basado en contador (Philox) con clave `(s, capa, k)`. Son la parte procedural: nunca se
  aprenden ni se guardan.
- `c` elige la combinación. Es lo único continuo que el individuo tiene y puede cambiar.
- La red es una MLP pequeña: unas 20 percepciones, una capa oculta de 16 y unas 12 salidas, unos 540 pesos generados
  desde 64 valores.

**Dónde viven los operadores.** Se generan dentro del kernel, en registros y memoria compartida del SM, y se consumen
allí mismo. Se aplican sin materializar `W`: `W x = W0 x + Σ_k c_k u_k (v_kᵀ x)`, con cada `u_k` y `v_k` regenerado de
su clave cuando se usa. En VRAM sólo persisten `s`, `c` y el estado de cada hueco. La memoria compartida no persiste
entre kernels, así que los operadores se regeneran en cada tick: se cambia tráfico de memoria por cómputo de PRNG,
que en GPU es barato. EP1 mide si ese intercambio sale a cuenta (§13).

**Especies.** Individuos con la misma `s` comparten bases y su código se puede mezclar con sentido. Con otra `s`, el
mismo código genera otra red. Por eso el cruce sólo ocurre dentro de una especie (§5.7), y las especies son
literalmente semillas distintas.

### 6.3 Comunicación por operadores de transporte (retirada el 27/11/2026: §17.5)

El mensaje que un individuo `i` envía a su vínculo `j` pasa por un operador generado:

`T_ij = G(s_i, c_i, i, j)`, una matriz de 4 × 4.

Se genera igual que `W` (§6.2), con clave `(s_i, i, j)` y el código de quien envía. El receptor lo recibe como
percepción. Así, cómo fluye la información entre dos individuos depende de quién la envía y de dónde están, y aprender
a comunicarse es, otra vez, cambiar `c`.

### 6.4 Aprendizaje en vida: el código cambia

Aprender es `c → c + δc`, nunca cambiar millones de pesos. La regla es local y de tres factores. Durante cada tarea:

- **Exploración:** el individuo actúa con `c + ε_t`, con `ε_t ~ N(0, σ_vida²)` sacado del PRNG por semilla, hueco y
  tick. Así se puede repetir sin guardar el ruido.
- **Traza:** `z ← λ·z + ε_t·|a_t|`. Acumula la exploración que coincidió con perturbar el huésped.
- **Al veredicto:** recibe su parte del pago `r` (§7.3), positiva o negativa, y su línea base `b` se actualiza como
  media móvil de sus pagos:

  `δc = η·(r − b)·z`, `c ← recorte(c + δc, −1, 1)`

Lo que aprende queda, por construcción, en su código: la adaptación siempre está representada en la familia `G(s, ·)`.
No hay gradiente ni ES dentro de la vida, y el modulador es el veredicto del mundo, como para la energía. `η` y
`σ_vida` son genes, así que cuánto aprender y cuánto explorar se seleccionan en el mundo: el ecosistema puede aprender
a aprender sin búsqueda exterior.

### 6.5 Herencia

- **Lamarckiana, por defecto:** el hijo hereda el código **actual** del padre, lo que aprendió incluido. Es lo que hace
  que lo aprendido vuelva a la semilla y pase a la siguiente generación.
- **Mutación:** ruido gaussiano `σ_mut` sobre `c`, `η` y `σ_vida`. Con una probabilidad pequeña `p_especie`, el hijo
  recibe otra semilla `s` y un código aleatorio: nace una especie nueva.
- **Cruce:** dentro de la misma especie, uniforme por bloques del código.
- **Darwiniana, como control:** el hijo hereda el código con el que nació el padre (C5, §11). La comparación dice si
  transferir lo aprendido a la semilla aporta.

### 6.6 Comportamiento

- **Percepciones:**
  - activación de su nodo y su cambio desde el tick anterior;
  - media de las activaciones de sus vecinos, ponderada por conductancia;
  - señal en su nodo (2 canales);
  - energía propia y edad normalizada;
  - capa normalizada;
  - fase del huésped: leyendo el enunciado o respondiendo;
  - estado del vínculo: si tiene, energía del otro, su última perturbación y su mensaje recibido por `T` (§6.3);
  - memoria interna.
- **Salidas:**
  - quedarse o moverse; si se mueve, a qué vecino, por una puntuación que su red generada calcula sobre las percepciones de
    cada vecino;
  - perturbación `a`;
  - señal emitida (2 canales) y mensaje para su vínculo (4 valores);
  - disposición a reproducirse, a cruzarse y a vincularse o romper el vínculo;
  - memoria interna nueva.

El comportamiento depende del estímulo, de la historia (memoria, vínculo, señales), de la especie y del código. Dos
individuos iguales en sitios distintos viven cosas distintas, aprenden distinto y acaban con códigos distintos: la
especialización sale de dónde viven, de con quién se asocian y de lo que aprenden, no de una asignación del operador.

## 7. La economía

### 7.1 Veredicto

El verificador de la tarea, parte del mundo, devuelve si la respuesta es correcta: 1 o 0. Si un mundo define veredictos
graduados, el manifiesto lo declara y se usan tal cual; el operador no los construye.

### 7.2 Pago contrafactual

Para cada tarea se conoce el veredicto del **huésped solo** (respuesta greedy sin población), calculado una vez y
guardado por hash de tarea y de huésped. El pago de un mundo es:

`R = veredicto(con ecosistema) − veredicto(huésped solo)` ∈ {−1, 0, +1}

- **+1, rescate:** el mundo reparte `E_tarea` de energía nueva.
- **−1, daño:** el mundo retira `E_tarea` de energía.
- **0:** no hay pago. Sólo cuenta el metabolismo.

Esto evita los polizones: actuar en tareas que el modelo ya resuelve no da nada y cuesta energía. Que la mayoría de
tareas den 0 es el precio de no usar señales que no sean del mundo.

### 7.3 Reparto por elegibilidad

El pago se reparte según cuánto actuó cada uno en esa tarea. Cada individuo acumula, durante los ticks de la tarea:

`e_i ← λ·e_i + |a_i|`, con `e_i = 0` al empezar la tarea.

Al llegar el veredicto, el individuo `i` recibe `R·E_tarea·e_i / Σ_j e_j`. En un daño, la retirada se limita a la energía
que tiene; lo que no se puede retirar se registra como deuda perdonada. Quien no actuó ni cobra ni paga. Los individuos
que nacieron o murieron durante la tarea cuentan con lo que acumularon en vida.

### 7.4 Flujo de tareas

- **Familias** con verificador propio: las de los pilotos actuales (claves vigentes frente a archivadas, aritmética de
  funciones) y otras del arnés que tengan verificación exacta.
- **En el borde del modelo:** antes de vivir se mide el huésped solo en el banco de desarrollo; el flujo se arma con
  tareas de familias con acierto del huésped entre el 20 % y el 80 %. Sin tareas que el modelo falle, no hay rescate
  posible; sin tareas que acierte, no hay daño que evitar.
- **Particiones fijas** por hash antes de vivir: vida (las que alimentan), trazas (§9), confirmación (§10). Una tarea
  pertenece a una sola.
- **Orden** fijado por la semilla. Una vida recorre el flujo de vida en épocas; cada época, permutado.

## 8. Observables

Son instrumentos para entender lo que pasa, nunca criterios de selección:

- **Demografía:** población viva, nacimientos, muertes, repoblaciones y nacimientos sin hueco.
- **Linajes y especies:** genealogías; semillas de especie y agrupamiento de códigos dentro de cada una; deriva del código en vida frente al de nacimiento; tamaño y edad de cada linaje.
- **Estructuras:** grupos vinculados, su tamaño, su vida y en qué capas viven; mapas de señales.
- **Economía:** el libro de energía; rescates y daños por época, familia y mundo.
- **Predecibilidad:** información mutua entre el tipo de estímulo (familia de la tarea, fase) y el patrón de
  perturbaciones por capa. Es la propiedad que la hipótesis necesita: comportamientos estables ante cada estímulo.
- **Ocupación del canal:** fracción de la cota `β` usada por capa y tick.

## 9. Trazas y reentrenamiento

1. **Instantánea:** la población de un mundo al final de una época, por hash (semillas, códigos, estado completo de cada hueco y
   clima normalizado).
2. **Trazas:** el huésped con la instantánea congelada responde las tareas de la partición de trazas. La población sigue
   percibiendo y actuando, pero no nace, ni muere, ni cobra. Se guarda cada respuesta con su veredicto.
3. **Conjunto de datos:** las respuestas aceptadas por el mundo, con procedencia (huésped, instantánea, tarea, rescate o
   no). Es un artefacto por hash, como en SPEC-METAPOLITICA-APRENDIZAJE §8.
4. **Reentrenamiento:** LoRA sobre el huésped con la receta de SPEC-METAPOLITICA-APRENDIZAJE §11 (módulos, plantilla,
   máscara de pérdida, semilla y recursos declarados). El producto es un adaptador por hash.
5. **Nuevo huésped:** base más adaptador. El grafo se recomputa (§4.1). La población puede trasplantarse, porque los nodos
   tienen el mismo índice y las percepciones están normalizadas, o empezar de cero; el manifiesto declara cuál.

## 10. Confirmación

- **El modelo reentrenado**, sin población, en la partición de confirmación: acierto frente al huésped anterior, por
  tarea y pareado.
- **El ecosistema congelado**, sobre el huésped con el que vivió, en la partición de confirmación: rescates y daños.
  Dice si el ecosistema mejora en sí mismo o sólo ha memorizado las tareas de vida.
- **Las reglas de SPEC-VALIDEZ-MEDIDA:** la prueba pareada fijada antes, el tamaño mínimo para poder decidir, nada que
  empeore en ninguna familia protegida, y la partición abierta una sola vez.

## 11. Controles

Todos con el mismo huésped, el mismo banco de tareas y el **mismo cómputo**, contado en tokens procesados por el huésped
y en tiempo de GPU:

| Control | Qué es | Qué descarta |
|---|---|---|
| **C0 · Huésped solo** | Greedy sin población | Que la mejora ya estuviera en el modelo |
| **C1 · Muestreo con filtro** | N muestras con temperatura por tarea de trazas, se quedan las aceptadas, misma receta de SFT | Que el ecosistema sea una forma cara de muestrear |
| **C2 · Sin selección** | Misma física, pero la energía llega a individuos al azar en la misma cantidad total | Que la organización surja sin el veredicto |
| **C3 · Ruido acotado** | Perturbaciones aleatorias con la misma ocupación de la cota por capa | Que el efecto sea ruido de exploración |
| **C4 · Sin vínculos ni señales** | Física sin las reglas 4 y 8 | Que lo colectivo no aporte nada |
| **C5 · Herencia darwiniana** | El hijo hereda el código de nacimiento del padre | Que transferir lo aprendido a la semilla no aporte |
| **C6 · Sin aprendizaje en vida** | `η = 0` para todos | Que la adaptación venga sólo de la selección |

**El criterio principal:** el modelo reentrenado con trazas del ecosistema supera en confirmación al reentrenado con C1,
con la prueba pareada fijada de antemano. Un resultado especialmente relevante: rescates en tareas que C1 no resuelve
en ninguna de sus N muestras.

## 12. Registro y reconstrucción

- **Manifiesto `parasite-world@1`:**
  - huésped y adaptador por hash;
  - grafo por hash;
  - física y sus parámetros;
  - el generador de operadores (forma de la red, dimensión del código, número de bases) y la regla de aprendizaje en vida;
  - `B`, `N`, `N_min`, semillas;
  - particiones del flujo por hash;
  - perfil numérico (precisión, tipo de GPU, versiones);
  - controles que se ejecutan.
- **Eventos por tarea y mundo:** veredicto con y sin ecosistema, pago, reparto (los individuos que recibieron o pagaron y
  cuánto), demografía y libro de energía.
- **Instantáneas** periódicas de la población completa, por hash.
- **Genealogías:** nacimientos (padres, tick, energía) y muertes (causa, tick).
- **`verify`:** sin inferencia, recomputa desde los eventos el libro de energía (P4), los pagos desde los veredictos, las
  genealogías y las particiones; comprueba que ninguna tarea de confirmación aparece en vida ni en trazas.
- **Repetición:** con el mismo manifiesto y perfil, una vida se repite tick a tick (RNG Philox por semilla, mundo, tick y
  hueco). Otro perfil numérico es otra vida, y se declara.

## 13. Coste

- **Por tick y mundo:** cada individuo aplica su red generada, unas 64 × (20 + 16 + 12) ≈ 3 000 multiplicaciones
  más la generación de las bases por PRNG. Con `N = 65 536`, unos 200 M por tick, más señales y aristas. El forward de
  0.5B por token ronda 1 GFLOP, así que el ecosistema queda por debajo del huésped.
- **Huella:** en VRAM sólo hay semilla, código y estado, unos 400 bytes por hueco: unos 26 MB por mundo con
  `N = 65 536`. Con pesos guardados (540 en FP16 por individuo) la población ocuparía unas 2,5 veces más y habría que
  leerla en cada tick. `B` se elige según la VRAM.
- **Tráfico frente a cómputo:** regenerar las bases en cada tick cambia lecturas de VRAM por PRNG en registros. EP1 mide
  las dos variantes (generar en el kernel frente a leer pesos materializados) y registra cuál gana en la GPU real.
- **El huésped solo** se calcula una vez por tarea y se reutiliza en todos los mundos y vidas.
- **El control C1** gasta lo mismo que el ecosistema: el presupuesto de C1 se fija con el registro de gasto del
  ecosistema.

## 14. Entregas y criterios de aceptación

Cada etapa tiene su puerta, con el criterio fijado antes de ejecutarla. Una puerta que no se pasa detiene las
siguientes y se registra.

- **EP0 · Techo del canal.**
  - Sobre tareas de desarrollo que el huésped falla, se optimiza por gradiente una perturbación por nodo y tick dentro
    de la cota `β` para que acierte. Es un oráculo, sólo un diagnóstico.
  - Se mide la fracción rescatada y se compara con C3 a la misma ocupación.
  - **Puerta:** el oráculo rescata una fracción fijada de antemano (por defecto, el 30 %) y supera a C3. Si no, se cambia
    el canal (nodos, capas, `β`) antes de construir nada más.
- **EP1 · El mundo sin huésped.**
  - La física completa sobre activaciones grabadas del huésped y reproducidas.
  - Pruebas: conservación de energía, capacidad, orden del tick, repetición por semilla, `verify`, captura en CUDA Graph.
  - Operadores generados: la red generada en el kernel coincide con la referencia que materializa `W(s, c)`; la
    exploración y la actualización del código se repiten desde la semilla sin guardar el ruido.
  - Aprendizaje en vida sobre una tarea sintética con pago conocido: el código de un individuo aislado converge hacia
    lo que paga, y su hijo lamarckiano empieza mejor que uno darwiniano.
  - **Puerta:** todas las pruebas pasan y el coste por tick cabe en §13.
- **EP2 · Vida sobre Qwen 0.5B.**
  - `B` mundos sobre el flujo de vida, con C2 a C6 al mismo cómputo.
  - **Puerta:** la tasa de rescates menos daños por época crece y supera a C2 y C3 en la prueba pareada fijada. Una
    población que se extingue o explota sin parar es un fallo de la física y se registra como tal.
- **EP3 · Confirmación del ecosistema congelado.**
  - **Puerta:** rescates menos daños > 0 en confirmación, con significación fijada, y por encima de C3.
- **EP4 · Trazas y reentrenamiento frente a C1.**
  - **Puerta:** el criterio principal de §11.
- **EP5 · Coevolución.**
  - Dos o tres vueltas del ciclo de §1.
  - **Puerta:** cada vuelta mejora la confirmación del modelo sin empeorar ninguna familia protegida.
- **EP6 · Extensiones declaradas.** Cabezas de atención como nodos; migración entre mundos; otros huéspedes (1.5B; la
  escala de 32B); veredictos graduados donde el mundo los tenga.

## 15. Riesgos

- **Extinción temprana.** Al principio los rescates son raros. Lo mitigan la energía inicial, el metabolismo bajo, el
  flujo en el borde del modelo y la repoblación. Si aun así se extingue, es un resultado de EP2.
- **Explotación del verificador.** Los parásitos encontrarán cualquier respuesta que el verificador acepte sin ser
  correcta. El verificador tiene que ser exacto, y su auditoría sigue SPEC-VALIDEZ-MEDIDA.
- **Reparto ruidoso.** La elegibilidad reparte por actividad, no por contribución causal. Un reparto contrafactual por
  grupos (retirar un linaje y repetir) es más fiel y mucho más caro; queda como extensión.
- **Canal insuficiente.** Es lo que EP0 comprueba antes de todo lo demás.
- **Código demasiado pequeño.** Con 64 valores sobre bases fijas, la familia `G(s, ·)` puede no contener el
  comportamiento que haría falta. La variedad de especies (otras semillas) amplía la familia, y la dimensión del código
  es un parámetro del manifiesto. Si EP2 falla con códigos que saturan su recorte, ésa es la primera sospecha.
- **Aprendizaje con poca señal.** La mayoría de tareas pagan 0, así que el código aprende poco por tarea. Es la misma
  escasez que la energía, y por la misma razón: no se usan señales que no sean del mundo.
- **Destilación débil.** Que el ecosistema rescate no garantiza que el SFT sobre pocas trazas mejore el modelo. C1 recibe
  el mismo tratamiento, así que la comparación sigue siendo justa.

## 16. Encaje en el repositorio

- **Motor:** `lib/python/parasite_world/`, un paquete hermano de `symbiont_runtime`, del que reutiliza el huésped, la KV
  estática, la captura y las utilidades Triton. No lo modifica.
- **Reentrenamiento y conjuntos de datos:** las piezas del junior (`lib/src/junior`: conjuntos por hash, receta de
  entrenamiento, trabajos y recibos).
- **Verificación y registro:** `verify` en Python sobre el registro; un lector del registro en el observatorio es una
  extensión.
- **SPEC-PLASTICIDAD-LOCAL** sigue como línea propia. Sus pilotos de oráculo son el punto de partida de EP0.

## 17. Implementación de referencia (26/11/2026)

`lib/python/parasite_world`. En CUDA, lo que cada individuo hace en un tick corre en dos kernels Triton
(`fused.py`), y el forward del huésped con sus hooks en un CUDA Graph. La ruta de PyTorch es la referencia contra la que
se comprueban los kernels, y la que usan las pruebas en CPU. Lanzador con el entorno de Triton de la máquina:
`lib/python/parasite.ps1`.

- **Módulos:**
  - `genome.py`: operadores generados (§6.2) y transporte (§6.3);
  - `substrate.py`: el grafo (§4.1);
  - `world.py`: la física, la economía y el aprendizaje en vida (§5–§7);
  - `host.py`: la fila 0 es el huésped solo y las filas 1..B son los mundos, en el mismo lote. El forward y los hooks se
    capturan en un CUDA Graph;
  - `tasks.py`: familias, particiones y veredicto exacto;
  - `fused.py`: los dos kernels.
    - `decide`: percepción, exploración por Philox (semilla, hueco, tick), marcos de especie generados por hash en
      registros, la red generada sin materializar y la acción.
    - `live`: costes con su libro, trazas, memoria, mensajes por el transporte generado (§6.3), depósito de señal y
      elección de movimiento.
    - Ningún individuo tiene pesos en memoria; sólo se leen las bases comunes del mundo, unos KB;
  - `oracle.py`: EP0;
  - `life.py`: una vida con manifiesto, eventos por tarea e instantáneas.
- **CLI:** `python -m parasite_world {calibrate,oracle,life}`.
- **Pruebas de los kernels:** `tests/test_parasite_gpu.py`, 4 pruebas contra la referencia:
  - percepciones, red y acción;
  - el paso individual: energía, trazas, memoria, mensajes recibidos, depósito y libro;
  - el ruido de Philox por semilla, hueco y tick, con la escala debida;
  - una vida que cuadra su energía.
- **Rendimiento** (RTX 3080 Ti, 4 mundos de 8 192 huecos sobre los 116 736 nodos de Qwen 0.5B):
  - la decisión cuesta 0,41 ms por tick con el kernel y 6–16 ms con PyTorch;
  - una tarea de ~110 ticks tarda 1,4 s, frente a 2,2 s sólo con el grafo y 9–17 s en eager;
  - lo que queda es la cola dinámica en PyTorch (admisión por capacidad, emparejamientos, nacimientos y muertes).
- **Determinismo en GPU:** los depósitos y el libro usan sumas atómicas, cuyo orden varía, así que una vida en GPU no se
  repite bit a bit. En CPU sí, y una prueba lo comprueba. Pendiente: sumas por nodo en orden fijo (P8).
- **Pruebas:** `tests/test_parasite_world.py` (EP1), 13 pruebas en CPU con un Qwen diminuto:
  - la red generada es igual a la materializada;
  - conservación de la energía y capacidad;
  - vínculos simétricos y C4 sin vínculos ni señales;
  - una vida se repite desde su semilla;
  - sin perturbación, cada mundo responde como el huésped;
  - el código aprende lo que paga mejor que C6;
  - la herencia lamarckiana frente a la darwiniana;
  - particiones disjuntas y veredicto exacto.

**Dónde la referencia simplifica lo especificado** (cada punto es una decisión para revisar, no un cambio silencioso):

1. **Percepción con un tick de retraso.** Se decide antes del forward, con el clima del tick anterior. Así la decisión
   queda fuera del grafo capturado y es una sola para todas las capas.
2. **Especies:** las bases de una especie son las comunes del mundo enmarcadas por diagonales de signo y escala que un
   hash deriva de `s`, generadas en registros por el kernel; no son bases independientes por especie. Generar también
   las bases por hash quitaría toda lectura de pesos, a cambio de unas 2 500 evaluaciones de hash por individuo y tick.
3. **Señal de aprendizaje:** `r` es el pago del mundo (−1, 0, +1) para quien actuó en la tarea; la parte de energía
   que le tocó no entra en `δc`.
4. **Vínculos sólo en el mismo nodo;** capacidad todo o nada por nodo, para llegadas y nacimientos.
5. **Genealogía** en las instantáneas (identificador, padre, linaje, tick de nacimiento), sin un evento por nacimiento.
6. **Costes por defecto** escalados a unos 100 ticks por tarea: un individuo sin ingresos vive unas 100 tareas.
   `β = 0,05` por defecto, a la vista de EP0.

**Primeras medidas (Qwen2.5-0.5B-Instruct, RTX 3080 Ti):**

- **Calibración** (40 tareas de vida por familia, huésped solo):
  - `archived4`: 50 %;
  - `archived8`: 62,5 %;
  - `linear`: 2,5 %, fuera de la franja del 20–80 % (§7.4) y fuera del flujo.
- **EP0** (`runs/parasite-ep0-a`): 40 tareas, 21 falladas por el huésped.
  - El oráculo las rescata todas con todas las β probadas (0,05, 0,1, 0,25 y 0,5), casi siempre en 1–3 pasos de
    gradiente.
  - El ruido de la misma norma rescata de 1 a 6 según β.
  - **Puerta pasada.**
  - Lo que enseña: el canal sobra, y estas tareas están al filo, a un empujón mínimo de cambiar. Por eso C3 rescatará
    y estropeará a menudo, y la medida de EP2 es rescates menos daños frente a C3, nunca rescates a secas.
- **Humo de EP2** (5 tareas, sin captura): de punta a punta, con el libro de energía cuadrado a 0,004. Los costes
  iniciales vaciaban la población en 3 tareas, lo que llevó a los valores de arriba.

### 17.1 La primera vida de EP2 y una auditoría externa, conciliada (26/11/2026)

**`runs/parasite-ep2-a`**:
- 300 tareas de `archived4` y `archived8`, con los brazos verdict, C2, C3 y C6, y 8 192 huecos por mundo.
- El huésped solo acertó 139.
- Rescates y daños:

  | Brazo | Rescates | Daños | Neto |
  |---|---|---|---|
  | verdict | 17 | 6 | +11 |
  | C2 | 14 | 4 | +10 |
  | C3 | 12 | 4 | +8 |
  | C6 | 13 | 7 | +6 |

- Las poblaciones cayeron de 4 096 a ~1 500. Las de verdict y C2 se recuperaron por nacimientos y cruces hasta
  ~2 700; las de C3 y C6 no.
- **No hay ventaja del mundo principal sobre los controles.** Con ~0,07 sucesos por tarea, estas diferencias son
  ruido.
- **La vida queda como exploratoria:** dos de sus controles no eran los especificados, como señaló una auditoría
  externa. Ambos se corrigen por su principio, con una prueba cada uno (`tests/test_parasite_world.py`).

1. **C3 es ruido a la misma *fracción* de su propia cota, no a la misma norma.** El código copiaba la norma absoluta
   de la perturbación del mundo principal. Cuando las activaciones de los dos mundos divergen, sus cotas `β‖h‖`
   también, y C3 superó la suya en 43 de las primeras 189 tareas (hasta el 103 %). Ahora la dirección aleatoria se
   escala a la fracción que usa el mundo emparejado de su cota, por la cota local de C3. La prueba da activaciones de
   normas distintas a los dos mundos.
2. **C6 es `η = 0` y nada más.** La bandera de aprendizaje también anulaba el ruido de exploración, en la referencia y
   en el kernel, así que cualquier diferencia con C6 mezclaba dos efectos. Ahora todos los mundos exploran igual, y C6
   sólo se distingue en que su código no recibe la actualización al llegar el veredicto. La prueba comprueba que C6
   explora, acumula traza y no cambia su código.

La auditoría precisa además cómo leer lo que emerja:
- **El pago es contrafactual para el mundo entero; el crédito individual es aproximado.** Un individuo puede prosperar
  por contribuir o por estar activo cuando otro produjo el rescate.
- **Superar a C2 en varias vidas** es por eso la señal informativa, mucho más que los nacimientos, los vínculos o la
  deriva del código.
- **El piloto de relojes de SPEC-PLASTICIDAD-LOCAL queda cerrado como antecedente de aquella línea:** 7/12 con estado
  propio, 7/12 intercambiado y 6/12 neutro.

**Lo que esta vida dice del ruido, y lo que no.** C3 dio un neto de +8: en esta vida, el ruido rescató más de lo
que estropeó. Con una sola intensidad de intervención, y con el C3 antiguo, esto **no** basta para concluir que la
economía premie actuar más que actuar bien. El pago contra un gemelo de ruido es una hipótesis razonable, no algo que
estos datos exijan. El operador decidió probarla (§17.2), y el pago contra el huésped solo sigue disponible
(`--payoff host`) para compararlos.

### 17.2 El pago contra el gemelo de ruido, y una segunda auditoría (26/11/2026)

**El gemelo** (`--payoff twin`, la opción por defecto desde ahora):
- **Filas del lote:** cada mundo tiene un gemelo. La fila 0 es el huésped solo, las 1..B son los mundos y las B+1..2B
  sus gemelos.
- **Perturbación:** el gemelo perturba con una dirección aleatoria propia, usando en cada capa y cada tick la misma
  fracción de *su* cota que su mundo usa de la suya.
- **Pago:** `veredicto(mundo) − veredicto(gemelo)`. Así, un mundo que sólo hace ruido cobra cero en esperanza, y lo que
  cobra es lo que supera al azar con su misma intensidad.
- **Registro:** cada tarea guarda el pago, el neto contra el huésped solo (`vs_host`) y los textos y veredictos de los
  gemelos. El resumen da los dos netos por brazo.
- **Coste:** una fila más por mundo en el lote.
- **Pruebas:**
  - el gemelo usa la fracción de su mundo sobre su propia cota, con su propia dirección;
  - el pago es contra el gemelo, y con `--payoff host` contra el huésped, sin filas de gemelos.

**Una segunda pasada de la auditoría:** dio por cerrado C6 y encontró que el emparejamiento seguía fallando cuando la
referencia termina de responder antes que su copia.
- **El fallo:** la fracción se tomaba antes de aplicar la máscara de los mundos que siguen respondiendo. Con verdict ya
  terminado y C3 todavía generando, C3 copiaba una perturbación que verdict nunca aplicó: 0 % de ocupación efectiva en
  verdict y 100 % en C3 en el mismo tick. El gemelo recién añadido tenía el mismo fallo.
- **La regla:** una copia sólo copia lo que su referencia aplicó de verdad. La fracción se toma después de la máscara,
  y cada copia conserva además la suya propia.
- **La prueba:** cubre verdict terminado con C3 y el gemelo activos (ocupación cero en los tres), y C3 terminado con su
  gemelo activo.

**Las dos vidas con el gemelo** (`runs/parasite-ep2-twin-s11` y `-s12`, 2 000 tareas previstas) se detuvieron a
las 572 y 591 tareas por decisión del operador. No hay `summary.json`; `events.jsonl` y las instantáneas de las
tareas 250 y 500 sí se conservan.
- **Netos contra el gemelo, hacia las 510–530 tareas:**

  | Brazo | Semilla 11 | Semilla 12 |
  |---|---|---|
  | verdict | −6 | −2 |
  | C2 | 0 | +2 |
  | C3 | −1 | +4 |
  | C6 | +7 | −7 |

- **Netos contra el huésped:** verdict −3 y 0, frente a C2 +4 y +8. Verdict no supera a C2 en ninguna semilla.
- **Los individuos cambian el texto del huésped en un 9–10 % de las tareas;** sus gemelos, en un 6–9 %.
- **Por qué se detuvieron:** la población no se sostenía. Con el pago contra el gemelo, el ingreso medio es ~0 y los
  costes son fijos, así que casi todos los mundos cayeron al suelo de repoblación (1 024). En verdict entraron más
  individuos al azar que nacidos (3 912 frente a 1 235 en la semilla 11; 5 148 frente a 1 135 en la 12). La
  repoblación decidía quién vivía y diluía la herencia: `η` y `σ_vida` no se movieron de 0,05, y la deriva del código
  se quedó en 0,02–0,08.
- **Antes de otra vida hay que cambiar la economía de la física** para que la selección pueda actuar. Alternativas, no
  excluyentes:
  - menos metabolismo y costes;
  - un ingreso basal igual para todos los vivos, que no selecciona pero sostiene;
  - repoblar con hijos mutados de los supervivientes en lugar de individuos al azar.

### 17.3 Una economía que sostenga la población (26/11/2026)

Las vidas de §17.2 vivían de la repoblación aleatoria: más recién llegados al azar que nacidos, y la herencia diluida
antes de que la selección pudiera actuar. Dos cambios de la física:
- **Costes ÷5.** Metabolismo 4·10⁻⁶ y acción 2·10⁻⁶ por tick, movimiento 2·10⁻⁵ y señal 2·10⁻⁶. Un individuo sin
  ingresos vive unas 500 tareas, no 100, y tiene tiempo de cobrar algún rescate.
- **Repoblación desde los supervivientes** (`repopulation = "offspring"`, por defecto). Por debajo del mínimo, entran
  hijos mutados de supervivientes elegidos al azar, en el nodo de su padre, con su especie y su linaje. Su código es
  el actual o el de nacimiento según el brazo (C5). Su energía inicial cuenta como inyectada. Sólo un mundo sin
  ningún superviviente recibe recién llegados al azar. `repopulation = "random"` conserva la regla anterior.
- **Pruebas** (`tests/test_parasite_intratick.py`, clase Economy): los hijos lo son de supervivientes, con su especie
  y su linaje, y el libro cuadra; un mundo vacío recibe recién llegados al azar; la opción aleatoria sigue
  disponible.

### 17.4 Comunicación dentro del token: la ronda en el hook de cada capa (26/11/2026; sustituida por §17.5)

Un encargo externo, valorado y adoptado con tres ajustes. Hasta ahora, un mensaje emitido en el token t sólo podía
influir en la perturbación del token t+1 (simplificación 1). Ahora un mundo puede decidir dentro del hook de su capa,
sobre la activación de este token, en una ronda de dos pasadas.

**Los modos, por mundo** (`--modes`; los manifiestos anteriores siguen en `delayed`, la semántica se registra como
`intratick@1`):

| Modo | Qué observa | Segunda pasada |
|---|---|---|
| A · `delayed` | El clima del tick anterior | No la hay: decide antes del forward, como hasta ahora |
| B · `immediate_silent` | La activación de este token de su nodo | Con la bandeja del tick anterior; el mensaje fresco se calcula y se silencia |
| C · `immediate_exchange` | Lo mismo que B | Con el mensaje que su pareja acaba de proponer en esta capa |

**La ronda**, en el pre-hook de `mlp.down_proj` de la capa *l*, para los residentes de esa capa (los vivos de los
mundos inmediatos que siguen respondiendo):
1. **Observar** `h_base`. Son frescas la activación del nodo propio, normalizada con las estadísticas al entrar al
   hook, y su cambio frente a la última observación. El resto de percepciones (vecinos, señales, estado del vínculo)
   sigue siendo del tick anterior, porque las capas posteriores aún no han corrido.
2. **Proponer**, todos a la vez, con la misma muestra de exploración del tick. La propuesta no compromete nada.
3. **Transportar** por el operador generado (§6.3), con búferes de propuesta y de recepción separados: el resultado no
   depende del orden de los individuos.
4. **Decidir** sobre la misma `h_base`, con el mismo código y el mismo ruido. En C, una pareja válida sustituye la
   bandeja anterior por el mensaje fresco; en B, la bandeja anterior se queda.
5. **Intervenir una vez** con la cota sobre lo aplicado, `‖Δh‖ ≤ β‖h_base‖`.
6. **Cerrar el tick una vez:** costes, edad, elegibilidad, memoria, movimiento y vínculos consumen la decisión
   definitiva. El mensaje fresco intratick es temporal y no se entrega otra vez en el tick siguiente.

**Pareja válida:** viva, residente de la misma capa, en un mundo social y con el vínculo del alcance que marca la
física. B y C hacen exactamente las mismas dos evaluaciones, con la misma exploración y el mismo transporte; sólo
difieren en la entrega.

**Los tres ajustes al encargo:**
1. **Vínculos dentro de la capa** (`bond_scope = "layer"`, opción del piloto). Con los vínculos en el mismo nodo, los
   dos miembros observan el mismo número y el mensaje fresco sólo puede llevar su estado interno. Con vínculos de
   capa, la pareja está en otro nodo de la misma capa, cuya activación también existe ya en el hook.
   - Un vínculo de capa se rompe si los dos dejan de estar en la misma capa.
   - Cada miembro se mueve por su cuenta; con vínculos de nodo, el líder sigue moviendo a los dos.
   - Con vínculos de nodo, la ronda sólo permite hablar a parejas del mismo nodo.
2. **B no es «sin comunicación».** La activación de la capa *l* ya incluye lo que hicieron en este token los
   individuos de las capas anteriores. A frente a B mide reaccionar a tiempo *y* coordinarse a través del modelo; B
   frente a C mide el canal directo.
3. **El orden:** primero el mecanismo y la prueba causal ramificada, que no dependen de que la economía funcione; luego
   la economía (§17.3); después, las vidas A/B/C.

**Implementación:**
- **Referencia en PyTorch:** `World.immediate_round`.
- **Ruta en GPU:** dos kernels Triton por capa, `_propose` y `_choose`. Recorren sólo los residentes de la capa a
  partir de la permutación ordenada por capa que `decide` calcula antes del forward, y comparten con `_decide` la
  percepción, la red y el transporte (`_perceive`, `_network`, `_transport`).
- **Captura en el CUDA Graph:** el hook se captura entero. Todo lo que lee se actualiza en el sitio (también nodo,
  vínculo, clima, campo, memoria, bandeja y código), y la fase se lee de un búfer en el dispositivo.

**Coste por tick**, con 3 mundos, 3 gemelos y el huésped, 8 192 huecos por mundo y vínculos de capa (RTX 3080 Ti; el
mínimo de varias medidas con el reloj de la GPU ya alto, porque la GPU es también la del escritorio y en reposo baja a
210 MHz):

| ms por tick | Decidir | Forward con los hooks, en grafo | Física posterior | Total |
|---|---|---|---|---|
| A · `delayed` | 0,57 | 6,86 | 4,11 | **11,5** |
| C · `immediate_exchange` (B cuesta lo mismo) | 1,14 | 7,12 | 4,43 | **12,7** |

La ronda intratick cuesta ~1 ms por tick (+10 %).
- **Una primera medida dio 25 ms.** El perfil por capa lo atribuyó a un fallo de los kernels: la rejilla cubre toda la
  población (768 tiles de 32) y sólo ~16 tiles tienen residentes de la capa, pero los demás calculaban todo
  enmascarado en vez de salir. Con la salida anticipada, `_propose` bajó de 205 a ~57 µs por capa y `_choose` de 249 a
  ~27–69 µs.
- **Lo que queda** es el forward de Qwen (el huésped solo, con 7 filas y en grafo, cuesta ~7 ms: los hooks apenas
  añaden) y la cola dinámica de `after_forward` en PyTorch (~4 ms).
- **El grafo es imprescindible:** sin capturar, el forward con los hooks tarda ~51–58 ms por la sobrecarga de lanzar
  kernels.
- **Probado y descartado:** cambiar el hash de las especies a float32, para evitar la doble precisión de las GPU de
  consumo, no mejoró nada medible, y cambiaría qué red genera cada semilla respecto a las vidas ya hechas.

**Pruebas** (`tests/test_parasite_intratick.py` y `tests/test_parasite_gpu.py`, clase FusedRound):
- un mensaje cambia la acción del receptor en el mismo token en C y no en B, también en la perturbación que aplica el
  hook en su nodo;
- la entrega cambia los logits de ese mismo forward, y sin vínculo no cambia nada;
- la observación es fresca en los modos inmediatos y no en `delayed`;
- sin canal (sin pareja, C4, pareja en otra capa, vínculo de nodo en otro nodo), B y C coinciden; un mundo terminado
  no aplica nada;
- una actualización física por tick y una sola muestra de exploración para las dos pasadas;
- la cota se cumple sobre lo aplicado, también con activación cero;
- los vínculos de capa y los de nodo se comportan según su alcance;
- los manifiestos anteriores siguen en `delayed`;
- paridad de Triton con la referencia en dos repeticiones con activaciones distintas;
- la ronda capturada en el grafo da los mismos textos que la ejecución eager desde el mismo estado.

**La prueba causal ramificada** (`python -m parasite_world probe`, `silent-vs-exchange@1`):
- Los mundos viven en C.
- Antes de cada tarea de sonda, el estado completo se guarda (`World.state`, `World.restore`, en el sitio). La tarea
  corre silenciada (B) y entregada (C) desde ese estado, sin pago, y la vida sigue con la tarea pagada.
- Por mundo y tarea se registra:
  - cuántas parejas pudieron hablar y la norma de lo que oyeron;
  - cuántos receptores cambiaron su acción en el primer tick, y cuánto cambió la perturbación aplicada;
  - textos y veredictos de las dos ramas;
  - la preferencia del huésped por el valor vigente frente al archivado, `logit(vigente) − logit(archivado)`, en la
    primera posición en que difieren y bajo su prefijo común.

### 17.5 Un estado compartido en lugar de parejas (27/11/2026)

**Por qué.** El operador considera arbitraria la asociación por parejas: dos individuos que coinciden en un nodo o una
capa quedan emparejados y sólo se oyen entre ellos. Se retiran del todo los vínculos (§5.8): su formación y ruptura,
la energía compartida, el movimiento de líder y seguidor, el transporte por parejas (§6.3) y la ronda de §17.4 con sus
modos. En su lugar hay un estado compartido de tamaño fijo por mundo, en el que todos publican y del que todos leen,
antes de que se genere el token.

**El estado y la recurrencia:**
- Por mundo, `shared_slots` ranuras (8 por defecto, como mucho 32) de 4 valores. Cada ranura guarda la suma
  ponderada de lo publicado y su peso total; se lee su media, así que la escala no depende del tamaño de la población.
- **Dentro del token**, se llena capa a capa: en el hook de la capa *l*, los residentes leen lo que publicaron en este
  token las capas anteriores, y lo que publican lo leen las capas posteriores. Lo publicado en una capa se une al
  estado al terminar esa capa: dentro de una misma capa nadie se lee, y el resultado no depende del orden.
- **Entre tokens**, el estado se multiplica por `shared_decay` (ρ) al empezar cada uno: con ρ = 0, percepción
  colectiva del token actual; con ρ > 0, memoria corta, como un SSM.

**Cada individuo, en una sola evaluación de su red** (la ronda de parejas hacía dos):
1. **Observa** la activación de su nodo en este token.
2. **Lee** `r = Σ_k q_k · media_k` y la presencia `tanh(log(1 + Σ_k q_k·peso_k)/4)`.
3. **Decide**: su acción, la compuerta de publicación `g = σ(salida 6)` y el contenido `u = tanh(salidas 7–10)`.
4. **Publica** `u` en las ranuras con pesos `g · w_k`.

Los pesos de escritura `w` y de lectura `q` son softmax, sobre las ranuras en uso, de proyecciones generadas de su
código (más exploración) enmarcadas por su especie (`Generator.keys`). A quién escucha cada uno lo deciden la evolución
y el aprendizaje en vida: quien escribe donde otro lee forma con él un canal, sin que el operador lo imponga.

**Percepción y salidas que cambian:**
- Las percepciones 10–12, que eran el vínculo, pasan a ser la presencia, la acción propia del tick anterior y la
  compuerta del tick anterior.
- Las 13–16, la bandeja de mensajes, pasan a ser lo leído del estado.
- La salida 6, que era la disposición a vincularse, pasa a ser la compuerta de publicación, que cuesta
  `publish_cost · g` por tick.

**Modos, por mundo:**

| Modo | Lee | Publica |
|---|---|---|
| `delayed` | nada; decide antes del forward | nada |
| `shared` | el estado de su mundo | sí |
| `shared_silent` | nada | sí |
| `shared_shuffled` | el estado vivo de otro mundo, en el mismo tick | sí |

C4 (sin señales) tampoco publica ni lee.

**Implementación:**
- **Referencia en PyTorch:** `World.shared_round` y `World._shared_layer`.
- **Ruta en GPU:** un único kernel Triton por capa, `_shared`, con rejilla (tiles, mundos) sobre los residentes
  ordenados por (capa, mundo). Lo publicado se suma en el tile y se acumula con una sola suma atómica por ranura y
  valor. El acumulador se une al estado tras cada capa, en el grafo capturado.
- **Coste:** 12,0 ms por tick, frente a 11,1 ms en diferido, con 3 mundos, 3 gemelos y el huésped (+0,9 ms). La física
  posterior al forward baja de ~4,1 a ~3 ms al desaparecer los vínculos.

**Pruebas** (`tests/test_parasite_intratick.py`, `tests/test_parasite_world.py` y `tests/test_parasite_gpu.py`, clase
FusedShared):
- lo publicado en una capa cambia la acción de una capa posterior en el mismo token, en `shared` y no en
  `shared_silent`;
- dentro de una capa nadie se lee;
- llega a los logits de ese mismo forward, y sin nadie antes en el token no hay nada que leer;
- el modo barajado lee el estado del otro mundo y no el propio;
- el decaimiento entre tokens y las ranuras en uso se respetan;
- una actualización física por tick y una sola muestra de exploración;
- publicar cuesta y el libro cuadra;
- la cota se cumple sobre lo aplicado;
- un mundo terminado no aplica ni publica, y C4 no publica ni lee;
- el código dirige las ranuras, enmarcado por la especie;
- paridad de Triton con la referencia en dos repeticiones;
- la ronda capturada en el grafo responde igual que la eager;
- el aprendizaje en vida, ya con las percepciones nuevas, supera a C6: con 32 mundos por brazo y 600 tareas, +0,20.
  Con estas percepciones aprende algo más lento que antes.

**La sonda** (`probe`, `shared-silent-shuffled@1`): los mundos viven en `shared`, y cada tarea de sonda corre desde un
mismo estado en tres ramas (compartido, silenciado, barajado), en las que todos publican igual. Se comparan respuestas,
aciertos y preferencia por el valor vigente frente al archivado, por celda y por tarea.

**La sonda de parejas** (`runs/parasite-probe-a`): se interrumpió a las 154 de 200 tareas. Mostró que entregar el
mensaje cambia acciones y, en ~8 % de las celdas, la respuesta, pero sin ganancia de conjunto: preferencia −0,046
logits por tarea (error estándar 0,023), con 56 tareas al alza y 81 a la baja.

**Resultado de la sonda del estado compartido** (`runs/parasite-probe-shared-a`, completa):
- **Diseño:** 4 mundos en `shared`, 50 tareas de calentamiento y 200 de sonda, 800 celdas.
- **El canal mueve mucho:** leer el estado cambia en el primer tick la acción de ~3 700 individuos por mundo, casi toda
  la población, y la respuesta en el 10–11 % de las celdas (87 frente a silenciado, 80 frente a barajado). Con
  parejas era el ~8 %.
- **Frente a silenciado:** 28 rescates y 33 daños (prueba de signos, p = 0,61). La preferencia por el valor vigente
  baja 0,049 logits por tarea (error estándar 0,026): sube en 83 tareas y baja en 107 (p = 0,09).
- **Frente a barajado:** 27 rescates y 30 daños (p = 0,79). Preferencia +0,004 (error estándar 0,025): 102 tareas al
  alza y 89 a la baja (p = 0,39). Leer el estado del propio mundo no es mejor que leer el de otro.
- **Lectura:** con la población recién nacida (50 tareas, claves de lectura y escritura casi al azar), el estado
  compartido influye en el huésped pero no lleva información útil propia de su mundo. Como las parejas (−0,046), leer
  tiende a bajar algo la preferencia por el valor vigente, sin llegar a ser significativo: más perturbación
  coordinada, no mejor dirigida.
- **Lo que esto no dice:** si un canal así se vuelve útil después de que la selección y el aprendizaje en vida den
  forma a las claves y al contenido. Para eso hay que sondear una población que haya vivido miles de tareas en
  `shared`.

**Una revisión externa del estado compartido, conciliada (27/11/2026).** La revisión mantiene la arquitectura y señala
tres fallos. Los tres se corrigen con su prueba.
1. **Un mundo terminado se lee como nada.** El control barajado podía leer el estado de un donante que ya había
   terminado de responder: un estado de un token anterior, congelado, presentado como del token actual (con
   `shared_decay = 0`, peso 8 y norma de lectura 116 en su reproducción). Ahora la lectura exige que la fuente siga
   respondiendo, en la referencia y en el kernel; si no, contenido y presencia son cero.
   - Pruebas: CPU, con el donante terminado y el receptor activo; GPU, con una segunda repetición de la paridad con el
     donante terminado.
   - La sonda exige al menos dos mundos: con uno, la rotación del barajado se elegía a sí misma.
   - **El contraste propio–barajado de `parasite-probe-shared-a` queda afectado por este fallo** y no cuenta como
     evidencia hasta repetirlo con el arreglo y otra semilla. El contraste propio–silenciado sigue siendo
     interpretable.
2. **Lo no medido es `null`, no una ganancia de cero, y la unidad es la tarea.** El resumen devolvía `margin_gain = 0`
   sin ningún margen válido, y promediaba la ganancia por celda mientras contaba los signos por tarea. Ahora publica:
   - el número de celdas y de tareas con margen válido;
   - la media por tarea de la diferencia, con su error estándar, o `null` si no hay ninguna;
   - las acciones etiquetadas como del primer tick (`first_tick_*`), porque el margen y el acierto son de la
     respuesta.
3. **La red ya no se evalúa dos veces.** `decide` evaluaba antes del forward la red de toda la población y descartaba
   la de los mundos inmediatos. Ahora sólo sortea su exploración, que se reutiliza en el hook, y evalúa la red sólo
   para los mundos diferidos. El ahorro medido es pequeño: `decide` pasa de 1,46 a 1,29 ms, porque lo domina la
   ordenación por capa. En total, 11,1 ms por tick frente a 10,2 en diferido.

La revisión partía de las primeras 21 tareas de la sonda (4 rescates y 0 daños frente a silenciado). Con las 200
completas no hay efecto (28 rescates y 33 daños, arriba).

### 17.6 ¿Le sale a cuenta comunicar al que comunica? Una auditoría del incentivo (27/11/2026)

**El planteamiento.** La hipótesis del proyecto es que se puede diseñar una economía en la que lo que favorece al
huésped también permita a sus portadores sobrevivir y dejar descendencia. Esa alineación hay que descubrirla, igual
que en RL: qué resultado merece recompensa, a quién se le atribuye y cómo cambia esa recompensa el comportamiento
futuro.

**Dos distancias entre la intención y la física:**
- **Del huésped al mundo.** Con el pago contra el gemelo, un mundo cobra cuando acierta y su gemelo de ruido falla,
  aunque el huésped solo también hubiera acertado. Premia intervenciones mejores que el ruido a igual intensidad. El
  beneficio sobre el huésped solo es otra magnitud, registrada aparte (`vs_host`).
- **Del mundo al individuo.** La física es ciega a la comunicación por las tres vías:
  - **Energía:** la elegibilidad del pago acumula sólo la perturbación directa (`|a_eff|`). Publicar no da
    elegibilidad y además cuesta (`publish_cost · g`).
  - **Aprendizaje en vida:** la traza que mueve el código es `Σ ε·|a_eff|`. La compuerta, las claves y el contenido
    salen del mismo código, así que sólo aprenden en la medida en que el individuo también perturba.
  - **Herencia:** sin cobro no hay reproducción, así que tampoco favorece a quien publica bien.

  Un individuo cuya publicación decide un rescate puede cobrar poco, mientras cobra quien perturbó mucho una
  activación irrelevante.

**La auditoría, antes de rediseñar** (`python -m parasite_world audit`, `species-silence@1`):
- **Unidad:** la especie. Los linajes de una vida corta tienen uno o dos individuos entre miles, y silenciarlos no
  movería el huésped de forma medible. Una especie agrupa cientos de individuos y comparte el marco de sus claves.
- **Silenciar:** la especie lee y actúa, pero no publica ni paga por publicar. El silencio se recalcula en cada
  `decide` por especie, así que alcanza a los hijos nacidos durante la tarea (`World.muted_species`, máscara en la
  referencia y en los kernels).
- **Ramas:** los mundos viven en `shared`. Por tarea se eligen al azar algunas especies presentes en todos los mundos.
  Desde un mismo estado, la tarea corre pagada una vez tal cual y otra por cada especie silenciada; después, la vida
  sigue con la tarea pagada.
- **Dos efectos pareados de dejar publicar a la especie,** por mundo y especie (referencia menos silenciada):
  - sobre el huésped: el veredicto, la preferencia por el valor vigente y el pago;
  - sobre la especie: su energía neta en la tarea, con pagos, costes, el coste de publicación que se ahorra callada,
    nacimientos y muertes propias.
- **La pregunta:** en las celdas en que publicar ayudó al huésped, ¿la especie ganó energía por hacerlo?
  - Si sistemáticamente le habría convenido callarse, el fallo de crédito queda localizado y hay razón para cambiar
    la física.
  - Premiar el volumen publicado sería prematuro, porque seleccionaría ruido.
  - El arreglo candidato es que el crédito fluya por el canal: lo leído es lineal en lo publicado, así que la
    elegibilidad de quien lee se reparte hacia quienes escribieron en lo que leyó, en proporción a su peso en cada
    ranura.
- **Pruebas** (`tests/test_parasite_intratick.py`, clase Audit; paridad en `tests/test_parasite_gpu.py`):
  - la especie silenciada no publica ni paga por publicar, pero actúa;
  - el silencio alcanza a sus hijos;
  - paridad del kernel con silencio;
  - una auditoría de punta a punta en la que, con veredictos y pagos iguales, la especie sólo pierde energía por
    publicar.

**Resultado** (`runs/parasite-audit-a`; 4 mundos en `shared`, 50 tareas de calentamiento; detenida por el operador a
las 104 de 150 tareas, con los resultados ya claros; 1 664 celdas tarea × mundo × especie):

| Al dejar publicar a la especie | Celdas | Energía media que gana la especie | Le salió a cuenta |
|---|---|---|---|
| el huésped acierta y silenciada no (ayudó) | 45 | +27,8 | 36 |
| el huésped falla y silenciada no (perjudicó) | 44 | −30,4 | 0 |
| el veredicto no cambia | 1 575 | +0,20 | — |
| el mundo cobra más | 84 | +34,1 | 84 de 84 |
| el mundo cobra menos | 78 | −32,7 | 0 de 78 |
| el pago no cambia | 1 502 | −0,05 (el coste de publicar) | — |

- **A nivel de especie, el incentivo está alineado.** Cuando la publicación de una especie hace cobrar a su mundo, la
  especie gana energía siempre (84 de 84), y cuando le hace perder, pierde. Ocurre aunque la elegibilidad no mire la
  publicación: sus propios miembros también actúan y se llevan su parte del pago. Las 9 celdas en que ayudó al
  huésped sin cobrar son celdas en que el gemelo de ruido también acertó. El fallo temido, que el emisor útil salga
  perdiendo de forma sistemática, no aparece.
- **Pero es un bien público.** La especie se queda con ~1/16 de lo que su publicación hace ganar al mundo; el resto se
  reparte entre todos los que actuaron, publicaran o no. Para un individuo, la parte que le vuelve por publicar bien
  es del orden de 1/4 000: casi no hay presión de selección sobre publicar bien, el problema del polizón.
- **Publicar ayuda tan a menudo como perjudica** (45 frente a 44), así que su valor esperado ronda cero, del orden de
  su coste. Coincide con las sondas: el canal todavía no lleva información útil.
- **Lo que sigue de aquí:** no hay un crédito invertido que arreglar, pero sí uno que concentrar. Que el crédito fluya
  por el canal hacia quienes escribieron lo que leyó quien actuó haría que el beneficio de un rescate vuelva sobre
  todo a los emisores leídos, en lugar de diluirse. Daría a la selección algo con lo que trabajar sobre la calidad de
  lo publicado.

**Matices de una revisión externa de la auditoría, aceptados:**
- Lo demostrado es que la energía de la especie sigue el pago de su mundo. Que esta física dé ventaja selectiva a
  quien comunica mejor sigue abierto: ganar energía absoluta no es ganar cuota frente a las demás especies. El orden
  de 1/4 000 por individuo era una estimación de reparto medio, no una medida.
- **El premio del mundo es ruidoso por el gemelo.** De las 162 celdas en que cambió el pago, en 89 el veredicto del
  huésped no cambió: todo el cambio vino del gemelo. Las 9 celdas en que publicar rescató sin premio son casos en que
  mundo y gemelo pasaron los dos de fallo a acierto. Concentrar el crédito también concentra esas fluctuaciones. La
  auditoría que queda pendiente es cuántas veces cambia el signo del premio con sólo cambiar la muestra de ruido del
  gemelo, conservando el estado, la trayectoria del mundo y la intensidad por capa.
- **Los 45 rescates y 44 daños no son independientes:** se concentran en 26 de las 104 tareas y no se pueden sumar
  como efecto conjunto. Para ese efecto está la sonda del canal completo.

### 17.7 El crédito que fluye por el canal (27/11/2026)

**Qué hace** (`channel_credit = λ`; con λ = 0, la física de antes, bit a bit):
1. Cada individuo que actúa y leyó el estado compartido de su propio mundo cede una fracción λ de su contribución del
   tick, `|a_eff|`, a quienes escribieron, en este token, lo que leyó.
2. El reparto sigue el peso efectivo de cada emisor en las ranuras que leyó, tal como las leyó su capa:
   `crédito_i = Σ_k g_i·w_ik · Σ_{m > l_i} Σ_{j en la capa m} λ|a_j|·q_jk / W_k(m)`. Escribir donde nadie lee no da
   crédito, ni se cobra de la propia capa ni de las anteriores.
3. **Conservación:** el lector sólo cede lo que le vino de emisores de este token (el peso que queda de tokens
   anteriores con ρ > 0 no es suyo). La contribución total de cada mundo no cambia.
4. **La contribución sustituye a `|a_eff|` en la elegibilidad del pago y en la traza de aprendizaje.** Así, quien
   publica lo que otros usan cobra y también aprende sobre lo que publica.
5. **Controles:** los modos silenciado y barajado no reparten crédito entre mundos; un emisor silenciado no cobra.

**Cálculo:** cada hook guarda el peso de las ranuras tal como lo leyó su capa (`w_read`), y `decide`, el que quedaba al
empezar el token (`w_start`). Después del forward, el precio de cada ranura por (mundo, capa) se reduce con una suma
por índices, y lo que corresponde a cada emisor es la suma de los precios de las capas posteriores. Esa suma se
calcula desplazando la suma acumulada, no restando: una capa que no leyó nada tiene un precio enorme y la resta
cancelaba mal.

**Lo que no resuelve:** leer no es aprovechar. El peso de lectura es una aproximación barata a la contribución de lo
leído a la acción. La bifurcación entregado frente a silenciado sirve para comprobar, fuera del camino crítico, si
los emisores que más crédito reciben son aquellos cuya ausencia más cambia la acción.

**Coste:** 15,2 ms por tick frente a 11,5 con λ = 0 (+32 %; 3 mundos de 8 192 huecos), todo en el cálculo posterior al
forward en PyTorch. Se puede fusionar en el kernel `_shared`, que ya tiene en el hook las claves y los pesos, si el
experimento lo justifica.

**Pruebas** (`tests/test_parasite_intratick.py`, clase Credit; paridad en `tests/test_parasite_gpu.py`):
- con λ = 0, idéntico a la física anterior;
- se conserva;
- cobran quienes escribieron en capas anteriores al lector, no la misma capa;
- un emisor silenciado no cobra, y un mundo silenciado no mueve nada;
- el crédito llega a la traza de aprendizaje;
- una tarea pagada paga a los emisores acreditados;
- paridad del kernel y la referencia en la contribución y la elegibilidad.

**El experimento que decide:** con exactamente el mismo premio del mundo (gemelo y física iguales), ¿devolver parte
del crédito a quienes escribieron lo que otros usaron hace que, con el tiempo, el estado propio rescate más de lo que
estropea? Dos vidas con la misma semilla y las mismas tareas, con λ = 0 y λ = 0,5, en `shared`, y al final de cada una
la sonda (compartido frente a silenciado y barajado) sobre la población evolucionada.

### 17.8 Generaciones más cortas y ejecuciones que sobreviven a la máquina (27/11/2026)

**Las primeras vidas del experimento de §17.7 murieron** (λ = 0 en la tarea 427, λ = 0,5 en la 352) por agotarse la
memoria virtual del sistema: dos procesos de PyTorch con CUDA más otras aplicaciones superaron los ~41 GB de RAM y
archivo de paginación. En paralelo tampoco se ganaba tiempo, porque la GPU estaba al 99 %. Mostraron además que,
con la física de §17.3, la evolución apenas empieza en 1 500 tareas:
- `η`, la exploración y la compuerta seguían exactamente en sus valores iniciales;
- cada mundo había renovado como mucho un 20 % de su población en 300 tareas;
- un individuo sin ingresos vivía ~500 tareas.

**Puntos de control y reanudación** (`probe --resume`, `--checkpoint-every 100`):
- **Guardado:** el estado completo del mundo (tensores, generador aleatorio, libro y contadores) se escribe cada 100
  tareas, primero en un archivo aparte y luego en su lugar.
- **Reanudación:** sigue desde el último punto, recorta los registros a lo ya guardado y rechaza continuar con otra
  configuración. `World.restore` crea, desde lo guardado, los búferes que un proceso nuevo aún no tiene.
- **Comprobación:** una sonda reanudada reproduce exactamente los registros de la que no se interrumpió.
- **El lanzador** corre las vidas en secuencia y, si un proceso muere, lo reanuda hasta cinco veces.

**Generaciones cortas: la física del experimento.**
- energía inicial 0,5;
- umbral de reproducción 1,0 y de cruce 0,8;
- metabolismo 1,2·10⁻⁵ por tick;
- edad máxima de 15 000 ticks (~120 tareas);
- mínimo de 2 048 individuos;
- repoblación `fitness`: por debajo del mínimo, los padres se eligen en proporción a su energía, no al azar.

**Calibración** (`runs/parasite-gen-calib`, 120 tareas):
- las rachas de rescates financian brotes de nacimientos (hasta ~750 nacidos y ~730 cruces en 20 tareas);
- la cohorte fundadora muere de vieja hacia la tarea 110–120 y la población se rellena hasta el mínimo con hijos de
  los supervivientes más ricos.

Una generación dura ~120 tareas, así que 1 500 tareas son ~12 generaciones, frente a 1–2 antes. Las generaciones
nacen sincronizadas, porque la cohorte fundadora nace a la vez, y se desincronizan con los nacimientos.

**El experimento de §17.7 se repite con esta física:** `runs/parasite-gen-l0` y `runs/parasite-gen-l05`, en
secuencia, con 1 500 tareas de vida y 200 de sonda cada uno.

### 17.9 Las dos vidas del crédito, y una revisión externa conciliada (27/11/2026)

`runs/parasite-gen-l0` y `runs/parasite-gen-l05`: la física de §17.8, 4 mundos en `shared`, 1 500 tareas de vida y la
sonda de 200 tareas sobre la población evolucionada.

**Las vidas:**

| | λ = 0 | λ = 0,5 |
|---|---|---|
| Neto contra el gemelo (6 000 tareas × mundo) | +9 | +24 |
| Neto contra el huésped | +8 | −2 |
| Pagos distintos de cero | 463 | 442 |

No se distinguen en rendimiento.

**La diferencia clara es demográfica.** Linajes equivalentes (`1/Σp²`, que distingue 30 linajes parejos de 30 con uno
que domina) en la tarea 1 500, por mundo:
- **λ = 0:** 12,9, 2,4, 3,6 y 7,3. En dos mundos un solo linaje controlaba más de la mitad de la población (57 % y
  51 %).
- **λ = 0,5:** 24,1, 16,7, 17,1 y 14,0. Ningún linaje pasa del 17 %.

Los cuatro mundos van en la misma dirección: con crédito por el canal, la descendencia se reparte entre muchos más
linajes.

**La compuerta de publicación, descompuesta por linaje.** Rango entre mundos de su media:

| | Media sobre la población | Mismo peso por linaje |
|---|---|---|
| λ = 0 | 0,28 | 0,08 |
| λ = 0,5 | 0,08 | 0,06 |

- La dispersión de λ = 0 era casi toda demográfica: un linaje dominante con una compuerta extrema arrastraba la media
  de su mundo (en el mundo 1, 0,66 sobre la población y 0,52 por linaje).
- En las dos poblaciones, la media por linaje se queda en ~0,5, el valor de partida: ninguna muestra selección
  direccional sobre publicar.
- La estabilidad de la compuerta con crédito se explica por la diversidad, no por selección sobre la comunicación.

**Correcciones aceptadas de la revisión:**
- «~100 bits por mundo» confundía sucesos con información. Hubo ~460 pagos distintos de cero por tratamiento; un pago
  cero también mueve la línea base y puede ajustar el código, y cuánta información útil lleva la secuencia depende de
  lo que permita predecir sobre las acciones que conviene repetir.
- **No cambiar dos cosas a la vez.** El crédito ya coincidió con más diversidad. Imponer además una cuota por linaje
  impediría saber si la diversidad sirve para resolver tareas o sólo para sostener más variantes.
- **La sonda describe poblaciones que siguen adaptándose:** entre tareas de sonda, la vida sigue recibiendo pagos.
- **Un efecto de escala no se descarta:** más individuos pueden ampliar la variedad de soluciones aunque no añadan
  verificaciones por tarea. Más mundos pequeños cuestan filas del huésped y de sus gemelos, así que conservar el total
  de individuos no conserva el coste.

**El siguiente cambio, uno solo: el pago graduado.**
- El pago pasa a ser la diferencia entre mundo y gemelo en la log-probabilidad que el huésped asigna a la respuesta
  correcta completa (con forzado del maestro), con una escala de pago fijada en desarrollo para que la economía siga
  siendo comparable. Sigue siendo un veredicto del mundo, que es quien conoce la respuesta (§7.1).
- El criterio final sigue siendo el acierto exacto en generación libre. Así se detecta el caso en que el mundo aprende
  a mover logits, cobra más y sigue contestando mal.
- La pregunta: ahora que el crédito preserva más diversidad, ¿una señal de pago más informativa convierte esa
  diversidad en mejores decisiones?

### 17.10 El crédito, fijado y en los kernels; el prefijo compartido, leído una vez (27/11/2026)

**El crédito por el canal es parte de la física:** `channel_credit = 0,5` por defecto. Con `0` se recupera la física
anterior; una prueba comprueba que, entonces, la elegibilidad es exactamente la acción propia.

**En los kernels:**
- **En el hook,** `_shared` calcula por cada lector de su propio mundo qué parte de lo que leyó viene de este token
  (`cov`), acumula el precio de cada ranura por (mundo, capa) antes de la escala de la cota (una suma atómica por tile)
  y guarda los pesos de escritura de cada emisor.
- **Tras el forward,** una operación diminuta aplica a esos precios la escala de cada capa y la suma desplazada sobre
  las capas posteriores.
- **En el cierre del tick,** `_live` calcula la contribución de cada individuo: su acción conservada más el crédito
  que le llega.
- **Resultado:** desaparece el cálculo en PyTorch posterior al forward (~3,7 ms por tick). La referencia en PyTorch se
  queda para la CPU y las pruebas, y la paridad de los kernels se comprueba con el crédito activo.

**El prefijo compartido** (`system_prefix`, `cached` por defecto; `lived` es la física anterior):
- **Qué es:** el comienzo que la plantilla de chat pone a toda tarea, el mensaje de sistema y la apertura del turno del
  usuario: unos 30 de los ~110 tokens de una tarea de tablas.
- **Cómo se detecta:** como lo que comparten dos tareas distintas, así que vale para cualquier plantilla.
- **Cómo se lee:** una sola vez, por el huésped solo, en un único forward, con los hooks desactivados; su caché se
  guarda. Cada tarea copia esa caché y empieza sus ticks en su primer token propio.
- **Qué cambia en la física:** los mundos no viven esos tokens. No llevan información de la tarea, pero el clima no
  los ve, y hay ~25 % menos ticks por tarea. Los costes por tick y la edad máxima en ticks equivalen ahora a más tareas
  (una generación de ~120 tareas pasa a ~160).
- **Pruebas:** los ticks empiezan tras el prefijo; nadie envejece mientras se lee; el huésped responde igual con la
  caché que leyendo el prefijo token a token; el prefijo se lee una sola vez.


**Las dos sondas completas** (200 tareas cada una, tras 1 500 de vida, 4 mundos, semilla 11, física de §17.8 con el
prefijo vivido). Cada celda da rescates frente a daños y el cambio medio del margen por tarea:

| | frente a silenciado | frente a barajado |
|---|---|---|
| λ = 0 | 29 / 24, −0,000 ± 0,026 | 35 / 22, −0,023 ± 0,025 |
| λ = 0,5 | 23 / 29, −0,010 ± 0,024 | 24 / 27, −0,040 ± 0,020 |

La diferencia emparejada (crédito menos sin crédito) es −0,010 ± 0,031 frente a silenciado y −0,017 ± 0,030 frente a
barajado. El crédito no hace útil lo que el canal transmite: su único efecto robusto sigue siendo demográfico (§17.9).
La siguiente palanca propuesta, sin aprobar, es un pago graduado: la log-probabilidad de la respuesta correcta en el
mundo menos en su gemelo, con la generación exacta como criterio final.

**Velocidad medida** (27/11, 4 mundos compartidos con gemelos, física de §17.8, 25 tareas tras 5 de calentamiento,
población nueva):

| prefijo | λ | s/tarea | ticks/tarea | ms/tick |
|---|---|---|---|---|
| vivido | 0,5 | 2,38 | 136 | 17,5 |
| cacheado | 0,5 | 2,09 | 112 | 18,6 |
| cacheado | 0 | 1,82 | 112 | 16,2 |

Las vidas medían 3,4 s/tarea con λ = 0,5 (crédito en PyTorch) y 3,0 con λ = 0. Con el crédito en los kernels y el
prefijo cacheado, λ = 0,5 baja a 2,09 s/tarea (−39 %). La comparación con las vidas es aproximada: allí la población
estaba evolucionada y la medida incluía el registro. El prefijo quita un 18 % de los ticks, no el 25 % estimado. El
crédito cuesta ahora ~2,4 ms por tick.

### 17.11 Un tick que no pregunta nada al dispositivo (27/11/2026)

**Por qué.** Hacen falta muchas ejecuciones y una tarea costaba ~2 s con 4 mundos. El perfil de un tick, desde
primeros principios, contra el suelo (el forward de Qwen solo, 9 filas, capturado: 5,9 ms):
- el tick real costaba 18–20 ms: dos tercios en el mundo, no en el modelo;
- `after_forward` preguntaba al dispositivo varias veces por tick (`nonzero` en movimientos, cruces, nacimientos y
  muertes; `.item()` en la semilla) y lanzaba ~200 kernels desde Python: el tick estaba limitado por la CPU;
- el hook de cada capa eran ~30 operaciones pequeñas (cota, gemelo, ruido de C3, estado compartido);
- la difusión del campo materializaba los 16 vecinos de cada nodo (228 MB por tick con 16 mundos);
- con 9 filas la GPU está ociosa: 33 filas cuestan 1,7 veces lo que 9, no 3,7;
- la sonda repetía cada tarea tres veces, una por rama, con gemelos que no cobran.

**Qué cambia, en orden. La física es la misma.**
1. **La caché del huésped** se ajusta a la tarea más larga del stream más la respuesta (`host.cache_length`: 192 en
   lugar de 512). Abarata el forward un 20–30 %. Cambia el redondeo de la atención, así que una vida no es
   comparable bit a bit con la de antes.
2. **Física por mundo.** Todo parámetro que no da forma al estado (`STRUCTURAL`: capacidad, cupo del nodo,
   especies, ranuras, repoblación, prefijo) puede tomar un valor por mundo. `World` acepta una lista de `Physics`, y
   la línea de órdenes `--set clave=v1,v2,...`, un valor por mundo. El manifiesto guarda un valor, o la lista donde
   difieren (`describe`). Los kernels leen una fila de parámetros por mundo (`KERNEL_PARAMS`). Así, condiciones de un
   mismo experimento viven lado a lado en un lote, emparejadas por tarea.
3. **El azar con clave.** Cada sorteo es función de (semilla, tick, clave de quien sortea, para qué, columna). En
   CUDA viene de Philox, en un lanzamiento de Triton; en CPU, de un hash. La clave de un individuo es la de su mundo
   por N más su lugar en él, así que una copia de un mundo con su clave sortea lo mismo que el original. No hay
   estado de generador: el reloj (`clock`) y el siguiente uid viven en el dispositivo.
4. **Un tick de máscaras de tamaño fijo.** Movimientos, cruces, nacimientos, muertes y repoblación:
   - se calculan para todas las ranuras con máscaras, sin preguntar cuántos hay;
   - cada recién nacido toma sus valores de su petición (`_birth`);
   - las ranuras libres se asignan por rango dentro del mundo (`_free_slots`), y las parejas, con el mismo orden que
     `pairs` (`_pairs`);
   - la ocupación de los nodos se cuenta una vez por tick y se mantiene al día en cada movimiento, nacimiento y
     muerte.
5. **El tick entero, un solo grafo CUDA.** La decisión, el forward con sus hooks y todo lo de después. El bucle solo
   escribe el token, su posición y la fase, y reproduce el grafo. La silenciación de la auditoría vive en el
   dispositivo (`muted`), así que un grafo capturado la ve.
6. **Kernels:**
   - el hook de cada capa son dos lanzamientos: la ronda compartida y la cota (`_bound`: suma lo publicado al
     estado, acota, copia la fracción en C3 y en el gemelo, y escribe la perturbación en el lote del huésped, en su
     sitio);
   - el clima y el campo son un lanzamiento cada uno, sin materializar vecinos;
   - el código, la traza, la memoria y la lectura de los recién nacidos se hacen solo para ellos (`_newborn`), con
     los mismos sorteos que la referencia.
7. **La sonda en un lote.** Antes de cada tarea de sonda, los mundos se copian tres veces en un segundo lote, sin
   gemelos (`copy_worlds`). El bloque *shared* lee su estado, *silent* nada y *shuffled* el de la copia del mundo
   siguiente. El lote responde una sola vez y la vida sigue sin restaurar nada. Dos huéspedes cuelgan del mismo
   modelo y se turnan (`Host.enabled`).
   - Las copias son las mismas vidas salvo el redondeo de la multiplicación de matrices del huésped, que depende de
     la fila que ocupa cada copia en el lote: ~10⁻⁷ relativo en las acciones del primer tick (medido en CPU).
   - Antes las ramas repetían las mismas filas y eran idénticas bit a bit. Ahora hay un suelo de redondeo común a
     las tres ramas; queda pendiente medirlo en una sonda nula con el modelo real.
   - De paso se corrigió un fallo latente: con el prefijo cacheado el primer tick no es t = 0, y la sonda leía las
     acciones del «tick 0», que nunca llegaba. Las sondas de §17.9 usaron el prefijo vivido, así que no les afectó.

**Medido** (s/tarea, tareas de tablas reales, λ = 0,5, prefijo cacheado, física de §17.8, mismas condiciones):

| mundos | antes | tick sin sincronizaciones (hash en PyTorch) | + Philox en Triton | + hook, clima, campo y nacimientos en kernels |
|---|---|---|---|---|
| 4 | 2,01 (0,50 por mundo) | 2,66 | 1,55 | 1,21 (0,30 por mundo) |
| 8 | 2,35 (0,29) | 4,18 | 2,06 | 1,46 (0,18) |
| 16 | 3,51 (0,22) | 7,14 | 2,97 | 1,92 (0,12) |

- Por mundo y tarea, de 0,50 s (4 mundos, antes) a 0,12 s (16 mundos, ahora): unas 4 veces más trabajo por segundo.
- Quitar las sincronizaciones, por sí solo, empeoró las cosas: el tick pasó a estar limitado por la GPU, y el hash
  de 64 bits en PyTorch costaba 1–3 ms por sorteo. Con Philox en Triton, cada sorteo cuesta ~0,08 ms.
- **Pruebas:**
  - un tick capturado es la misma vida que el ejecutado paso a paso: mismos vivos, nacimientos y uids;
  - el hook fusionado añade lo que devuelve `perturb`, con C3, gemelos y mundos terminados;
  - el kernel de recién nacidos hace los códigos de la referencia;
  - la ocupación se mantiene igual que si se contara;
  - una copia con su clave sortea lo mismo;
  - los parámetros varían por mundo, y la estructura se rechaza si difiere;
  - las ramas que leen igual responden igual (salvo el redondeo), y cada una lee lo que debe.

### 17.12 Una simulación que no espera al dispositivo, y la exploración sin guardar (27/11/2026)

**Principios.**
- **Lo ideal es que la GPU no espere nunca a la CPU en toda la simulación.** §17.11 lo cumplía dentro del tick, pero
  no entre ticks ni entre tareas: la generación preguntaba en cada token si quedaba alguien respondiendo, el
  veredicto se juzgaba como texto en la CPU, y el registro de cada tarea hacía decenas de lecturas (el censo).
- **Los individuos no existen como matrices.** Eso se mantenía: W(s, c) se genera en registros a partir de las
  bases del mundo y de las diagonales de la especie. Lo único por individuo que se escribía en VRAM y se volvía a
  leer era la exploración del tick.

**Qué cambia. La física es la misma.**
1. **El veredicto, en el dispositivo** (`Host.judge`). Comparar ids de tokens no basta: Qwen tiene tokens que mezclan
   espacio y respuesta, como `' -'` o `'-\n'`. Por eso:
   - cada token lleva dos hashes polinómicos (módulo 2³¹−1) de su texto, entero, sin espacio delante, sin espacio
     detrás y sin ambos;
   - el texto recortado de la respuesta se compone en la GPU desde el primer token con algo que no es espacio hasta
     el último, y se compara con el hash de la respuesta;
   - el pago y `end_task` se quedan en el dispositivo;
   - `Host(verify=True)` juzga además el texto en la CPU y falla si discrepan. Con Qwen, sobre 1 680 respuestas, no
     hubo ninguna discrepancia.
2. **El fin de la respuesta se ve un tick tarde.** Cada tick de generación copia de forma asíncrona si queda alguna
   fila activa, y la CPU espera al tick anterior cuando el siguiente ya está en cola. La GPU nunca queda ociosa y
   se lanza como mucho un tick de más.
   - Ese tick no cambia nada, ni siquiera el reloj: `clock += running.any()`.
   - Así el resultado no depende de cuándo lo vea la CPU, y es idéntico al de parar a tiempo.
3. **El registro de cada tarea se escribe mientras corre la siguiente.**
   - El censo se calcula en el dispositivo y vectorizado (`census_tensors`: vivos, especies y linajes distintos por
     ordenación, medias, capas); `census_rows` lo convierte al llegar.
   - El libro de cuentas va igual (`ledger_tensors`).
   - Todo viaja en copias asíncronas a memoria fijada (`Pending`), y la vida y la sonda lo escriben en el
     `meanwhile` de la tarea siguiente, cuando ya están en cola sus ticks de prompt.
   - Los ids del prompt y de la respuesta suben desde memoria fijada.
   - Las únicas esperas que quedan son las de los checkpoints y las instantáneas, cada 100 tareas.
4. **La exploración no se guarda.** `_decide`, `_shared` y `_live` la vuelven a sortear con Philox por (semilla del
   tick, clave, columna) por el gen de exploración. `fused.exploration` la hace explícita solo para pruebas.

**Medido con Qwen** (λ = 0,5, prefijo cacheado, física de §17.8):
- El tiempo de pared coincide con el de GPU: ~112,8 ticks por tarea × 11,0 ms de tick capturado = 1,24 s, frente a
  1,25 s/tarea medidos con 4 mundos.
- Con 16 mundos, 113 × 18,2 ms = 2,05 s, frente a 2,06 medidos.
- Ya no queda tiempo de CPU en el camino crítico. Lo que falta está en el propio tick, con todos los mundos activos:

| pieza | 4 mundos | 16 mundos |
|---|---|---|
| forward sin hooks | 4,9 ms | 7,1 ms |
| coste de los hooks (en el camino crítico del forward) | +3,1 ms | +3,4 ms |
| `after_forward` | 2,6 ms | 7,0 ms |

(Las medidas por piezas de §17.11 se tomaron con los mundos ya terminados y subestiman el tick; las de tareas reales
de su tabla son válidas.)

**Pruebas:**
- el veredicto del dispositivo es el del texto, con tokens que mezclan espacio, signo y dígitos;
- una vida verificada con `verify` no discrepa;
- un tick sin mundos activos no cambia nada;
- la exploración que dibujan los kernels es la de la referencia.

### 17.13 `after_forward` con 16 mundos (27/11/2026)

Medido por etapas, cada una capturada en su grafo, con todos los mundos respondiendo. `after_forward` costaba 8,0 ms y
crecía con los mundos. Cambios, sin tocar la física:

- **Paso individual (`_live`): de 1,95 a 0,19 ms.**
  - Lee y escribe solo a los vivos (antes, las ranuras libres, la mitad de la capacidad, se leían y reescribían).
  - Puntúa los 16 vecinos solo de quien quiere moverse, y como un tile (individuos × vecinos), con un solo sorteo
    vectorizado y un argmax; el bucle desenrollado de 16 sorteos agotaba los registros.
  - Suma los costes por tile antes de la suma atómica en float64: antes eran 131 000 atómicas sobre 16
    direcciones.
- **Difusión del campo: de 1,1 a 0,5 ms.** El depósito se suma al campo antes de difundir, en lugar de leerse en cada
  vecino. La tabla de vecinos va en int32 y el tiling (128 nodos por programa, un mundo) se eligió midiendo.
- **Cruces: el emparejamiento, de 0,67 a 0,04 ms.** En lugar de ordenar todas las ranuras, cada candidato toma un
  sitio en la tabla de su nodo (como mucho `node_cap` vivos) y se empareja con los de su especie de esa tabla. El
  orden es el mismo que el de la ordenación (por ranura), así que las parejas son idénticas, y un test lo compara.
- **Nacimientos: de ~0,4 a 0,18 ms.** `_newborn` escribe todos los campos del recién nacido en un lanzamiento (antes
  eran unas 25 operaciones sobre todas las ranuras). Un test lo compara con la escritura de referencia.

| | antes | ahora |
|---|---|---|
| `after_forward`, 16 mundos | 8,0 ms | 3,9 ms |
| tick, 16 mundos | 18,2 ms | 14,9 ms |
| tarea, 16 mundos | 2,06 s (0,129 por mundo) | 1,69 s (0,105 por mundo) |
| tick, 4 mundos | 11,0 ms | 9,8 ms |
| tarea, 4 mundos | 1,25 s | 1,11 s |

Lo que queda del tick con 16 mundos:
- forward de Qwen: 7,0 ms;
- hooks: +3,4 ms, en el camino crítico del forward;
- `after_forward`: 3,9 ms (repoblación 0,85, difusión 0,5, movimientos 0,46; el resto, piezas de menos de 0,3);
- decisión: 0,5 ms.

Los hooks son ahora la pieza más grande que no es el modelo.

### 17.14 Los hooks (27/11/2026)

En los hooks, con 16 mundos activos, la ronda compartida (`_shared`) costaba 3,0 ms en las 24 capas y la cota
(`_bound`) 0,27. Están en el camino crítico del forward.

- **El marco de especie en 32 bits.** `_signed_scale` se llama siete veces por individuo en cada ronda. Hacía el hash
  con multiplicaciones de enteros de 64 bits y dividía en float64, dos cosas lentas en una GPU de consumo.
  - Ahora el hash va en `uint32`: sus productos dan la vuelta módulo 2³², como hacían las máscaras de la
    referencia.
  - La conversión va en float32: escalar por 2⁻³² es exacto.
  - El marco es idéntico bit a bit al de `genome.signed_scale`, y un test lo exige.
  - La ronda baja de 2,5 a 1,4 ms (la decisión también lo usa).
- **Tile y warps de la ronda, medidos:** 16 individuos con 4 warps (antes 32 con 4).
- **Intento descartado:** recorrer los tiles de cada segmento con pocos programas, para no programar 512 tiles vacíos
  por mundo y capa. El compilador de Triton de esta máquina se rompe (segfault) con un bucle de tiles que contiene
  productos de matrices y sumas atómicas.

| | antes | ahora |
|---|---|---|
| hooks, 16 mundos | 3,3 ms | 1,6 ms |
| tick, 16 mundos | 14,9 ms | 13,0 ms |
| tarea, 16 mundos | 1,69 s | 1,48 s (0,093 por mundo) |
| tick, 4 mundos | 9,8 ms | 7,8 ms |
| tarea, 4 mundos | 1,11 s | 0,88 s |

Desde el principio de §17.11: 2,01 s/tarea con 4 mundos (0,50 por mundo) a 0,88 s (0,22), y con 16 mundos 0,093 s
por mundo y tarea. El forward de Qwen solo (7,0 ms con 33 filas) es ya más de la mitad del tick.

### 17.15 Validaciones con Qwen: una simulación determinista (28/11/2026)

**Sonda nula.** Tras 300 tareas de vida (4 mundos, física de §17.8, λ = 0,5, prefijo cacheado), 100 tareas de sonda
con las tres ramas en silencio: tres copias de los mismos mundos, con el mismo azar y leyendo nada, tendrían que ser
las mismas vidas.
- **Primera medida:** difirieron 22 de 800 respuestas y 20 veredictos, y los márgenes hasta 1,9 (percentil 90: 0,375).
  Las acciones del primer tick eran idénticas: la divergencia crecía tick a tick.
- **No venía de Qwen:** filas idénticas de un lote dan logits idénticos sea cual sea su posición.
- **Venía de la simulación, que no era determinista:** las mismas 5 tareas desde un mismo estado daban respuestas
  distintas. Las sumas atómicas en coma flotante de los kernels (la perturbación de cada nodo, lo publicado al estado
  compartido, el precio del crédito, el depósito de señales) dependen del orden en que el dispositivo suma, y la
  dinámica caótica amplifica ese redondeo.
- Esto rompía dos principios: que entre ramas de la sonda solo difiera lo que se lee, y que una vida se repita y se
  reanude igual.

**Arreglo:**
- Toda suma que alimenta la dinámica se hace en punto fijo de 64 bits (`_fx`). La suma de enteros da lo mismo en
  cualquier orden.
  - La perturbación por nodo, lo publicado por capa y el depósito, con resolución 2⁻³².
  - El precio del crédito, con 2⁻²⁴.
  - La cota y el pliegue al estado compartido convierten de vuelta, en un orden fijo.
- Las sumas por mundo (reparto del pago, libro de cuentas, censo) se hacen por filas, no con atómicas.
- Lo publicado y lo leído se suman en punto fijo por capa y se acumulan capa a capa.
- **Resultado:** la misma vida dos veces desde un estado es idéntica bit a bit (test `Determinism`). En la sonda nula,
  0 de 800 respuestas, 0 veredictos y márgenes idénticos. El coste no cambia: 300 tareas en 268 s, ~0,89 s/tarea.

**Sonda de punta a punta.** Por la línea de órdenes: 40 tareas de vida y 30 de sonda, con checkpoint cada 25, y
después reanudada desde el último. Las 20 tareas rehechas dejan registros idénticos campo a campo, en la vida y en la
sonda, y el manifiesto guarda cómo se ejecutó (`execution`: azar con clave, tick capturado, ramas en un lote, caché
ajustada).

**Uso del hardware** (RTX 3080 Ti, 4 mundos, una muestra por segundo):

| | mediana | nota |
|---|---|---|
| GPU ocupada | 100 % | siempre hay un kernel en marcha: la CPU no frena |
| controlador de memoria | 27–28 % | |
| reloj SM | ~1 900 MHz | de 2 100; 1 935 → 1 875 al calentarse |
| potencia | 255–268 W | de 400 |
| VRAM | 3,3–3,7 GB | de 12 |
| temperatura | 72–83 °C | |

- La GPU no espera nunca, pero usa poco ancho de banda y poca potencia: los kernels son pequeños y limitados por la
  latencia, no por el rendimiento. Con 4 mundos el lote es de 9 filas.
- Hay sitio para muchos más mundos por lote: VRAM, ancho de banda y potencia sobran, y por mundo y tarea ya bajaba de
  0,22 s con 4 mundos a 0,093 con 16.
- El reloj baja algo con la temperatura.
- La CPU del proceso no pudo medirse: el `python.exe` del entorno virtual es un lanzador, y el intérprete real es un
  proceso que el muestreador no encontró.

### 17.16 Pendiente de rescate: canal compartido y crédito hacia atrás con señal direccional (03/12/2026)

La auditoría del historial muestra que la conclusión nula de §17.9–§17.10 (`−0,010 ± 0,031` frente a silenciado) no
refutó la arquitectura de `shared_slots` + `channel_credit`, sino su primer evaluador:
1. el reparto del pago usaba elegibilidad sin signo (`|a_eff|`), que `SPEC-PARASITOS-RECIPROCIDAD` demostró después
   incapaz de seleccionar incluso sin canal (convirtiendo el crédito devuelto a los emisores en ruido);
2. el pago contra gemelo aleatorio introdujo un 55 % de cambios de pago sin cambio real de veredicto (§17.6);
3. la regla de 3 factores sobre ~4 000 individuos recibía una única señal binaria por tarea;
4. el pago graduado propuesto en §17.10 nunca se llegó a ejecutar sobre el motor determinista completado en §17.15
   (0,093 s por mundo-tarea con 16 mundos).

**Pendiente:**
- **Prioridad 1 (sustituto rápido con crédito direccional):** rescatar `shared_slots` + `channel_credit` con signo
  sobre `G_free` en `parasite_ps1.py`, especificado en [SPEC-PARASITOS-CANAL-SINERGIA](SPEC-PARASITOS-CANAL-SINERGIA.md).
- **Prioridad 2 (verificación en vivo):** si `CS0`–`CS2` pasan, ejecutar finalmente la vida con pago graduado sobre
  el motor determinista de §17.15 (CS3).
