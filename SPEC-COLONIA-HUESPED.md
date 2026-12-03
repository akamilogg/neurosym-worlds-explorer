# SPEC · La colonia y su huésped: conexiones que la colonia aporta a Qwen

Estado (01/12/2026): **validada por el usuario; P0, P0b, P2a y C1 a primer orden hechos (§12–§28.6); hoja de ruta vigente en §29.6.**
- Nace de una revisión externa, conciliada en §9.
- Reescrita con la indicación del usuario sobre qué simbiosis espera (§1).
- Una segunda revisión, conciliada en §11, elige el mismo acoplamiento y precisa P0.
- Continúa [SPEC-COLONIA-EN-RED](SPEC-COLONIA-EN-RED.md) §16.10–§16.11 y
  [SPEC-ECOSISTEMA-PARASITOS](SPEC-ECOSISTEMA-PARASITOS.md).

Cumple [SPEC-VALIDEZ-MEDIDA](SPEC-VALIDEZ-MEDIDA.md).

## 1. La simbiosis que se busca

**El usuario:** se espera que se formen colonias interconectadas.
- Tienen núcleos en parte especializados, lo bastante grandes o con redes lo bastante profundas como para interpretar
  señales de forma inteligente.
- Hacen y mantienen conexiones estables cuando mantenerlas resulta económicamente beneficioso, porque, para la tarea a
  la que se expone el huésped, el parásito le aporta conexiones adicionales, refuerza las que tiene o crea atajos.

Hasta ahora, de la organización de la colonia sólo se beneficiaba su propio núcleo. Con la ley de disipación, una red
en anillo conectada mantiene en la base entre 20 y 37 individuos por tick más que la misma red cortada
(SPEC-COLONIA-EN-RED §16.10).

**La pregunta nueva:** ¿puede la red que una colonia mantiene para transportar energía ser también una red de
conexiones para Qwen, y le importa a Qwen?

Por qué ahora, antes de perfeccionar el anillo:
- Una estructura que sirve para transportar energía entre parches puede no importarle nada a Qwen.
- Una estructura poco viable sin huésped podría sostenerse si el huésped devuelve recursos donde sus miembros le
  sirven. Exigir primero una colonia autónoma y duradera podría seleccionar para un problema distinto.

## 2. Lo que ya existe

- **El grafo es el de Qwen.**
  - Los nodos son las neuronas intermedias de las MLP de Qwen2.5-0.5B (la entrada de `down_proj`).
  - Toda arista une la neurona *i* de la capa *l* con la *j* de la capa *l* ± 1, por la conductancia de los pesos
    (`qwen05-24L-k8`).
  - El hábitat del mundo 46 va de la capa 0 a la 10. El parche base está en las capas 1–3, el del medio en 4–6 y el
    lejano en 7–9.
  - En el anillo, la ruta de entrada **baja** una capa por salto (8 → 3) y la de salida **sube**.
- **Cómo se perturba al huésped** (SPEC-ECOSISTEMA-PARASITOS §5.5): sumando a la activación de un nodo. En cada capa,
  la perturbación total se proyecta a `‖Δ_l‖ ≤ β·‖h_l‖`.
- **La comunicación dentro del token, capa a capa** (SPEC-ECOSISTEMA-PARASITOS §17.5): en el hook de la capa *l* se lee
  lo que publicaron en ese mismo token las capas anteriores. Lo publicado se une al terminar la capa, así que el
  resultado no depende del orden.
- **La tarea:** el valor vigente frente al archivado (`archived4`, `archived8`).
  - Qwen acierta el 50% y el 62,5%, y las tareas están al filo de cambiar.
  - Se miden el acierto y el margen `logit(vigente) − logit(archivado)`.
- **La sonda ramificada, el pago contrafactual frente al huésped solo** (la fila 0 del lote), **la simulación
  determinista en punto fijo** y las copias emparejadas de la colonia.

## 3. El acoplamiento: la colonia como conductos

**La ley propuesta: un conducto conduce en la medida en que se mantiene.**
- **La conductancia adquirida** de una arista *u → v* del hábitat es la energía que la colonia hace pasar por ella:
  `k_uv`, media exponencial, con tiempo `τ`, de lo cedido por esa arista por tick. La colonia ya lo mide (`edge_flow`,
  SPEC-COLONIA-EN-RED §6).
- Sin flujo, el conducto se apaga con el tiempo. Mantener una conexión es mantener el flujo, y eso cuesta lo que la ley
  de disipación cobra: el mantenimiento de los cuerpos y la pérdida por salto.
- **La señal, durante el forward del huésped, en cada token:**
  - el individuo de un nodo *u* de la capa *l* lee la activación normalizada `z_u` de su neurona (el clima de los
    parásitos, §4.1);
  - lo que llega a *u* por conductos se suma a esa lectura y se transmite con ella;
  - por cada conducto *u → v* hacia la capa *l* + 1 (**hacia delante**), *v* recibe `κ · k_uv · s_u` en ese mismo
    token, siempre que haya un individuo vivo en *v* que lo escriba;
  - por un conducto hacia la capa *l* − 1 (**hacia atrás**), lo que llega se escribe en el token siguiente. Cada salto
    hacia atrás cuesta un token: dos saltos llegan en *t* + 2. La memoria se reinicia entre preguntas.
- **Lo que esto es, y lo que no** (§11, punto 2):
  - **Es una vía adicional de señal:** retransmite la información observada en un sitio del huésped por un camino
    paralelo a sus transformaciones normales.
  - Una cadena que sube *l* → *l* + 1 → *l* + 2 sigue pasando por las capas en orden. Su novedad no es saltárselas,
    sino llevar la señal por un camino propio.
  - **No es, sin más, «reforzar».** El sustrato elige los vecinos por el valor absoluto de productos de pesos
    (`|W_gate·W_down| + |W_up·W_down|`, `substrate.py`). Una arista fuerte señala dos coordenadas que pueden
    interactuar, pero pierde el signo y no mide el efecto para un texto concreto. Sumar en destino una activación puede
    amplificar, compensar o distorsionar la influencia original.
- **La escritura:** lo que recibe *v* se suma a la activación de su neurona. La cota por capa `β·‖h_l‖` es la de los
  parásitos.
- **Lo que no hay en el piloto:** ni un signo ni una ganancia por individuo, ni proceso en los núcleos. El conducto es
  un cable. Que los núcleos interpreten la señal (redes del genoma que la transforman, núcleos grandes o profundos) es
  el paso siguiente (§6). El piloto pregunta primero si los cables que la colonia mantiene llegan al huésped.

Por qué así:
- Se mantiene la indicación de que la conducta emerja de la física: nadie decide conectar a Qwen. La colonia conecta
  donde transporta.
- Las conexiones que le importan a la colonia y las que le importan a Qwen pasan a ser **las mismas aristas**. Si
  después Qwen paga por las que le sirven (§6), mantenerlas puede salir a cuenta, que es la simbiosis de §1.

Alternativas descartadas para el piloto:
- una huella sin transporte (cada individuo perturba su neurona según su reserva), que no aporta conexiones;
- una acción libre del genoma, que llega en §6.

## 4. El piloto P0: ¿llegan al huésped los conductos que la colonia mantiene?

**El mundo:** la ley de disipación a igual coste (*m₀* 0,25, suelo 1, `basal_flux` 0,02, contraste 0,9). El anillo
conectado (e) y el cortado (ex) divergen ahí (SPEC-COLONIA-EN-RED §16.10).
- El anillo va de las capas 1–3 (base) a la 8.
- Su mitad de salida **sube** de capa: una vía paralela de las capas tempranas a las tardías dentro del token.
- Su mitad de entrada **baja**: es una recurrencia.

**Las copias, desde un mismo checkpoint `t₀` de la colonia:**

| copia | qué permite averiguar |
|---|---|
| Qwen solo | qué hace el huésped sin la colonia |
| colonia conectada (e) | qué aportan los conductos que la colonia mantiene |
| la misma colonia con la conexión cortada en `t₀` (ex) | cuánto depende eso de mantener el intercambio: sin flujo, los conductos se apagan con `τ` |
| conductos barajados: las mismas `k` en aristas al azar del hábitat, entre los mismos individuos | si importa la geometría: dónde están los conductos, o sólo cuántos hay |
| **contenido permutado:** la misma colonia congelada, los mismos residentes y conductancias, pero la señal de origen tomada de otra tarea comparable (misma capa, fase y destinos; norma aplicada igualada) | **si importa qué información viaja por ellos.** Es el control más importante: una mejora podría venir de la energía inyectada en ciertas neuronas aunque lo transmitido fuera irrelevante |
| ruido de la misma norma por capa | si importa la señal transportada o sólo el tamaño de la perturbación |

Las tres preguntas son distintas:
- **el contenido:** conectada frente a contenido permutado, con la misma estructura;
- **la geometría:** conectada frente a conductos barajados;
- **mantener el intercambio:** conectada frente a cortada, que dice cuánto cambia la interfaz cuando la colonia deja
  de sostenerlo.

La comparación de contenido se hace primero sobre el margen vigente–archivado **en tokens idénticos**: la primera
posición en que difieren los dos valores, bajo un prefijo común, como en la sonda de los parásitos. Después, sobre la
respuesta generada.

**Cuándo preguntar.**
- Tras el corte, los conductos de (ex) se apagan con `τ` y su población diverge. Se sondea en varios Δ (por ejemplo
  200, 500, 1 000 y 2 000 ticks).
- En cada Δ se registra lo que hace comparables las copias:
  - individuos vivos, por capa;
  - la suma de las `k` hacia delante y hacia atrás;
  - la norma de lo escrito y la fracción de β usada por capa;
  - la energía que cruzó la frontera de la región.
- La ventana informativa es aquella en que el corte ya cambió los conductos y las poblaciones siguen siendo
  comparables. Así se distingue «la red importa» de «hay menos actuadores».

**Las preguntas:**
- 200 tareas de `archived4` y `archived8`, reservadas por hash.
- Aparte, un conjunto de calibración en el que se fijan `κ`, `τ` y el Δ principal antes de tocar las reservadas.
- Durante una tarea la colonia está congelada (una sonda desde un estado) y los conductos se evalúan token a token.

**Medidas, por tarea y copia:**
- respuesta, veredicto y margen `logit(vigente) − logit(archivado)`;
- rescates y daños frente a Qwen solo;
- **por parejas, conectada frente a cortada, en la misma tarea:**
  - respuestas que cambian;
  - diferencia de margen (media con error estándar, prueba de signos);
  - rescates y daños de una frente a la otra;
- la parte del efecto que viene de la vía hacia delante, dentro del token, y la de la recurrencia: una sonda con sólo los
  conductos hacia delante y otra con sólo los de hacia atrás.

**Cómo se lee.** Que cambie una respuesta pesa poco por sí solo:
- el cable puede desplazar una y otra vez el margen sin cruzar el umbral de decisión;
- puede producir muchos rescates y daños por azar, sin dejar nada que la selección aproveche.

| resultado | qué significa |
|---|---|
| ni el contenido ni la geometría mueven el margen | los conductos de la colonia no alcanzan al huésped por esta vía |
| el contenido o la geometría mueven el margen, pero el efecto no se repite | hay alcance, pero nada que la selección pueda usar |
| **variación reproducible entre configuraciones de la colonia:** al cambiar qué conductos se mantienen, o qué llevan, cambia de manera medible el efecto sobre Qwen, y parte de esa diferencia se repite en las tareas reservadas | **la condición para pasar a P1** |
| además, la conectada mejora a Qwen frente a Qwen solo, a los barajados, al contenido permutado y al ruido | estos conductos, colocados sin mirar al huésped, ya le sirven. Es poco probable, y P0 no lo exige |

## 5. Lo que hay que construir para P0

Sin cambiar la física de la colonia:
1. **La conductancia adquirida:** la media exponencial de `edge_flow`, con `τ`, en el propio tick y sin leer al host.
2. **Un ejecutor de sondas:**
   - toma de cada copia congelada las `k`, la ocupación y el paso de nodo local a (capa, neurona) del huésped;
   - en el pre-hook de `down_proj` de cada capa, lee las `z` y escribe hacia delante lo que llega por conductos de la
     capa anterior en ese token, y hacia atrás lo que se guardó en el token anterior;
   - proyecta por capa;
   - pone en un mismo lote Qwen solo y todas las copias;
   - devuelve respuestas, veredictos y márgenes;
   - reutiliza `parasite_world.tasks` (familias, verificador, particiones) y la caché estática.
3. **El lanzador de P0:** la vida de la colonia hasta `t₀`, las copias y el corte, las sondas en cada Δ y el registro
   de §4.

**Tests:**
- sin conductos, el lote da exactamente lo que da Qwen solo;
- un conducto hacia delante escribe en la capa siguiente en el mismo token, y uno hacia atrás en el siguiente token;
- dos saltos hacia atrás llegan en *t* + 2, y la memoria se reinicia entre preguntas;
- el contenido permutado conserva capa, fase, destinos y norma aplicada;
- una cadena que sube *n* capas lleva la señal *n* capas en un mismo forward;
- sin individuo en el destino no se escribe;
- la proyección por capa se cumple;
- dos copias idénticas dan respuestas idénticas;
- la sonda no cambia el estado de la colonia;
- tras un corte, `k` decae con `τ`.

**Parámetros que hay que fijar antes del run, con las tareas de calibración:** `τ` (proponemos un periodo, 2 000
ticks), `κ` (que la cota β se alcance sólo con los conductos más fuertes), el Δ principal y la normalización de `z` (la
de los parásitos).

**La colonia del piloto:** la referencia sin máscara (f) de SPEC-COLONIA-EN-RED §16.11. Conserva la estructura conocida
y el ejecutor de Qwen no tiene que saber qué es el anillo. Se comprueba en los checkpoints elegidos que da la misma
trayectoria que (e).

## 6. Después (cada paso con su validación)

- **Antes de P1, la libertad mínima de variar las conexiones** (de RN2), sin exigir todavía que una colonia emerja de
  fundadores dispersos. Con residentes inmóviles, una ruta fija y una sola política, el pago podría limitarse a
  mantener más cuerpos sobre el mismo circuito. Para que el pago pueda decidir qué conexiones sobreviven o reaparecen,
  tiene que haber conexiones distintas entre las que elegir.
- **P1, cerrar el ciclo:**
  - una población recibe energía contingente a su contribución a Qwen (el pago contrafactual, repartido entre los
    individuos de los conductos por lo que escribieron);
  - otra recibe la misma secuencia de pagos, desacoplada de sus acciones.
  - Se pregunta si el vínculo entre servir al huésped y obtener recursos hace que se mantengan, se reparen o vuelvan a
    aparecer conductos que le sirven: **conexiones estables cuando mantenerlas sale a cuenta**.
- **P2, núcleos que interpretan:** la señal que pasa por un nodo la transforma la red del genoma del individuo (signo,
  ganancia, combinación de lo que llega), con núcleos densos o redes con bucle (`loops`) como procesadores. Esto es
  «redes más profundas para interpretar señales».
- **Que la colonia forme la red por sí sola** (RN2 de SPEC-COLONIA-EN-RED), ya con el huésped como fuente de
  recursos.

## 7. Lo que sigue en paralelo

La cobertura del anillo (SPEC-COLONIA-EN-RED §16.10).

## 8. Riesgos

- **Una tensión que conviene tener a la vista:** una ruta puede valer mucho para Qwen precisamente cuando la colonia
  tiene poco que transportar por ella, y entonces su `k_uv` decae aunque el enlace tenga valor computacional. P1 es
  donde se comprueba si el retorno del huésped hace viable sostenerla.
- **Un cable que suma la activación de una neurona temprana a una tardía puede ser sólo ruido estructurado para
  Qwen.** Por eso las copias barajada y de ruido, y por eso P0 no espera utilidad, sino alcance y variación.
- **Pocos individuos** (un anillo de unos 80 frente a los ~4 000 de los parásitos): la cota la pone β, pero la
  perturbación se concentra en pocas neuronas. Se registran cuántas escriben.
- **`τ` y Δ** deciden si se mide la red o el número de individuos. Por eso hay varios Δ y el registro de
  comparabilidad.
- **El hábitat del mundo 46 está en las capas 0–10.** Que esas capas importen para esta tarea no está garantizado. Lo
  dirá el ruido de la misma norma.

## 9. Revisión externa que origina esta spec, conciliada (30/11/2026)

**Propuesta del usuario:** empiezan a aparecer estructuras que podrían beneficiarse de la dinámica de la simbiosis,
es decir, probarse contra los beneficios potenciales de un huésped.

**La revisión propone abrir ya una línea pequeña con el huésped. Aceptado, con sus decisiones:**
1. la tarea del valor vigente frente al archivado, con acierto y margen;
2. una colonia colocada como instrumento, porque en el piloto se pregunta por la utilidad y no por la formación;
3. Qwen solo, colonia conectada y conexión cortada (se añaden los conductos barajados y el ruido);
4. cortar desde un mismo checkpoint y preguntar cuando el corte ya cambió el intercambio y las poblaciones siguen
   siendo comparables, registrando los individuos activos y la magnitud de la perturbación;
5. el pago del huésped apagado en el piloto, distinguiendo «nunca cambia» de «rescates y daños que se compensan»;
6. después, pago contingente frente a pago desacoplado;
7. la cobertura en paralelo.

**El acoplamiento lo fija la indicación del usuario de §1:** la colonia aporta conexiones, refuerzos y atajos por los
conductos que mantiene. Sustituye a la huella involuntaria de la primera versión de esta spec, que no aportaba
conexiones.

## 10. Decisiones para el usuario

1. **El acoplamiento de §3:**
   - la conductancia adquirida por el flujo de energía;
   - la señal como activación transportada por cable;
   - hacia delante, en el mismo token; hacia atrás, en el siguiente.
2. **El alcance:** P0 con el pago apagado, y P1 y P2 después.
3. **El mundo del piloto:** el anillo de la ley (*m₀* 0,25, suelo 1, basal 0,02).

## 11. Segunda revisión externa, conciliada (30/11/2026)

**Su elección: los conductos mantenidos por flujo como línea principal.**
- La huella por reserva es viable y más barata, pero responde a algo ya explorado en parte: si una población puede
  sesgar la respuesta de Qwen. En un mismo estado congelado, propone casi la misma perturbación para preguntas
  distintas.
- Los conductos tienen una geometría que viene de la historia de la colonia y un contenido que cambia con el texto
  actual. Un positivo mostraría que una estructura mantenida por la colonia puede mediar una influencia funcional
  entre regiones de Qwen: un precursor comprobable de los núcleos especializados de §1.
- La infraestructura existente lo favorece: el huésped ya permite leer y escribir en `down_proj`, ya hay ejecución por
  capas y sondas por tarea.

**Correcciones, aceptadas:**
1. **Un control que rompe el contenido del cable conservando su destino:** el contenido permutado entre tareas
   comparables. Barajar aristas prueba la geometría; esto prueba la información. Primero sobre el margen en tokens
   idénticos, después sobre la respuesta (§4).
2. **Qué es «reforzar» y qué es «atajo».** El sustrato pierde el signo (`|W·W|`) y no mide el efecto funcional. Una
   cadena sigue pasando por las capas en orden. P0 se describe como una vía adicional de señal; los saltos hacia atrás
   cuestan un token cada uno, con un test para *t* + 2 y para el reinicio entre preguntas (§3, §5).
3. **La condición para pasar a P1:** no que cambie una respuesta, sino una variación reproducible entre
   configuraciones de la colonia que en parte se repita en las tareas reservadas. Sin exigir una mejora media en P0.
   `κ`, `τ` y Δ se fijan con tareas de calibración aparte (§4, §5).
4. **La tensión entre flujo y valor computacional**, a la vista (§8). **Antes de P1, la libertad mínima de variar las
   conexiones** (§6).

**Sus decisiones:**
- el acoplamiento de §3, con la huella por reserva como control opcional para medir cuánto explica la mera
  distribución de cuerpos;
- sólo P0, sin pago ni acción nueva del genoma;
- el anillo de la ley (*m₀* 0,25, suelo 1, basal 0,02), con la referencia sin máscara;
- el mundo 46 original, para comprobar después si el acoplamiento se generaliza;
- P0 antes de ampliar la cobertura.

Coinciden con lo propuesto en §10. Pendientes de la validación del usuario.

## 12. P0: lo construido (30/11/2026)

- **La conductancia adquirida** (`ColonyWorld.enable_conduction(tau)`, `conduct`, `conduits(world)`):
  - una media exponencial, por mundo, nodo y vía, de la energía cedida por esa vía en cada tick;
  - viaja con las copias (`WORLD_STATE`);
  - `conduits` da las vías entre dos nodos distintos y ocupados que tienen conductancia.
- **Los conductos para el huésped** (`colony_world/host_link.py`, `Conduits`), un mundo como lo maneja
  `parasite_world.host.Host`:
  - la fila 0 es Qwen solo; cada una de las demás, una configuración;
  - en el pre-hook de `down_proj` de cada capa se escribe lo que llega (de la capa anterior en este token, de la
    siguiente en el token anterior), multiplicado por la dispersión de la neurona y proyectado a `β·‖h_l‖`;
  - después se lee `z` y se envía `z` más lo llegado por los conductos;
  - modos: `own`; `none` (sin conductos: graba las `z` de Qwen solo); `permuted` (los mismos conductos con las `z` de
    la tarea de dos antes, de la misma familia, alineadas por el final del enunciado, con la norma aplicada igualada a
    la de la fila conectada); `noise` (denso, con esa misma norma);
  - `reset()` vacía la memoria de los conductos entre preguntas;
  - funciones auxiliares: `conduit_edges`, `shuffled_edges` (las mismas `k` en vías al azar entre nodos ocupados) y
    `directed` (sólo las que suben o sólo las que bajan).
- **El lanzador** (`tools/host_probe.py`):
  - la colonia (f) de la ley (*m₀* 0,25, suelo 1, basal 0,02, contraste 0,9, el anillo de 13 nodos), dos copias con
    los mismos sorteos;
  - en `t₀` = 6 000 (el comienzo del periodo 3, parche 2 encendido, base apagada), la segunda copia queda con la región
    basal aislada;
  - sondas en Δ = 200, 500, 1 000 y 2 000 ticks;
  - filas: grabadora, conectada, cortada, barajada, contenido permutado, ruido, sólo hacia arriba y sólo hacia abajo;
  - `z` normalizada por la media y la dispersión de Qwen solo sobre las tareas de calibración;
  - `κ` fijado con 20 tareas de calibración: con κ = 1, el percentil 90 de lo que la fila conectada escribiría sobre la
    cota pasa a ser 1;
  - capas enganchadas: 0–10, el hábitat.
- **El informe** (`tools/host_p0_report.py`): por Δ, las tres preguntas y cada fila frente a Qwen solo, en margen y en
  respuestas; y la repetición, la correlación entre calibración y reservadas del desplazamiento de margen de cada
  configuración.
- **Tests** (`tests/test_colony_host.py`, 6), todos en verde:
  - hacia arriba se escribe en el mismo token y hacia abajo en el siguiente, y dos saltos hacia abajo llegan dos
    tokens después;
  - una pregunta nueva empieza sin nada en los conductos;
  - la cota y las normas igualadas se cumplen;
  - la fila permutada lleva la señal de la otra tarea por los mismos conductos;
  - en el huésped, las filas sin conductos responden como Qwen solo y dos filas gemelas igual (hasta 10⁻⁵ en el
    margen: el redondeo por posición en el lote);
  - no queda memoria entre preguntas;
  - la conductancia sigue al flujo y se apaga sin él.

**Decisiones tomadas al construir:**
- **`τ` = 200 ticks y no un periodo.** Con un periodo, los conductos de la copia cortada apenas se apagarían en los Δ
  sondeados: se mediría la mortalidad antes que la red. Con 200, al llegar a Δ = 500 la conductancia de las vías
  cortadas ha caído a menos del 10%.
- **El huésped, en float32 y no en bf16.** En bf16, los márgenes salen cuantizados a pasos de unos 0,06, demasiado
  gruesos para los efectos que se buscan.
- **Al probarlo en corto** (`t₀` 600, Δ 200), la copia cortada salía idéntica a la conectada: en ese momento no
  cruzaba energía la frontera de la base. De ahí `t₀` = 6 000, cuando el anillo alimenta a la base.

**Dos fallos del primer lanzamiento, encontrados al ejecutarlo:**
- **Un corte aplicado después de capturar el grafo CUDA no entraba en él:** el grafo reproduce las ramas de Python que
  estaban activas al capturarlo, así que la copia cortada seguía igual que la conectada.
  - Arreglo general: el mundo lleva un `graph_version`, que suben `block_edges`, `enable_conduction`,
    `enable_origin`, `assign_roles` y `shuffle_signals`, y el `Ticker` captura de nuevo cuando cambia.
  - Hay un test.
  - Los runs anteriores no se vieron afectados: cortaban antes de la primera captura.
- **`TaskStop` cerraba el shell, pero no el Python que lanzaba:** el run se quedaba vivo en la GPU. Hay que terminarlo
  aparte.

## 13. Tercera revisión externa (del ejecutor de P0), conciliada (30/11/2026)

**Su veredicto:** P0 conecta la colonia con Qwen y la sonda corre de punta a punta, pero sus resultados todavía no
sirven para decidir si pasar a P1. El run en marcha se detuvo. Las cuatro correcciones, aceptadas y comprobadas:

1. **La señal podía crecer sin límite dentro de un ciclo.** Se acotaba lo escrito, pero se retransmitía `z` más lo
   llegado, que conservaba la señal anterior a la cota. La revisión lo reprodujo en CPU: valores no finitos en el tick
   63, incluso con β = 0,05. Eso prueba el defecto del ejecutor, no que ocurriera en el run de Qwen.
   - → Lo que se envía se satura: `S·tanh((z + llegado)/S)`, con `S` = 3 en unidades de `z`. Lo que recorre un
     conducto queda acotado por `κ·k·S`.
   - → El run se detiene ante cualquier valor no finito.
   - → Test: un ciclo durante 600 tokens.
2. **El control de contenido cambiaba dos cosas a la vez.** La fila conectada lee a un Qwen sobre el que la colonia ya
   actúa; la permutada leía una grabación de Qwen solo en otra tarea.
   - → Dos reproducciones por los mismos conductos: **Qwen solo en la propia tarea** (la grabadora en directo, en el
     mismo token) frente a **Qwen solo en otra tarea**.
   - → La pregunta de contenido es esa pareja. La conectada en vivo frente a la reproducción de la propia tarea mide
     aparte lo que añade actuar sobre el huésped en tiempo real.
3. **Igualar normas podía romper la cota de la fila de control:** se acotaba y después se reescalaba a la norma de la
   conectada. En la prueba corta, el ruido llegó a 1,0011 veces su cota.
   - → Las filas comparadas comparten un objetivo admisible: el mínimo de sus normas ya acotadas.
   - → El ruido toma la norma de la conectada sin pasar de su propia cota.
   - → Se registra cuántas veces una fila supera su cota tras la última operación.
   - → Test con activaciones deliberadamente desiguales.
4. **La calibración no fijaba de forma fiable la intensidad ni la ventana.**
   - `κ` se aplica en cada salto, y en un ciclo también en tokens posteriores, así que el efecto no es lineal. Con el
     `κ` de la prueba corta, una capa tocaba la cota en el ~99% de los ticks.
   - Las reservadas se evaluaban en el primer Δ antes de calibrar los demás, y no se registraba un Δ principal.
   - → **El orden nuevo:**
     - la colonia corre hasta todos los Δ;
     - el **Δ principal** se elige sólo con la colonia: copias comparables (vivos y en la región, al menos 0,8 de la
       conectada) y conductancias más separadas;
     - **`κ`** se busca con las tareas de calibración, midiendo la saturación con el `κ` candidato ya aplicado y
       buscando que el 10% de lo escrito toque la cota;
     - corren todas las tareas de calibración en todos los Δ;
     - el manifiesto fija `κ` y el Δ principal;
     - sólo entonces se evalúan las reservadas.

**Lo que mantiene la revisión:** el diseño del anillo y la física. La prueba decisiva, ya corregida: con los mismos
cuerpos, las mismas aristas y la misma intensidad admisible, ¿cambia el margen de Qwen cuando los cables transportan
información de esta pregunta en vez de la de otra?

**El tick del huésped, capturado (30/11/2026, a petición del usuario).**
- Las sondas corren como un grafo CUDA por tick, como los parásitos (`Host(capture=True)`, opción `--no-capture`).
- Para eso, `Conduits` guarda en la GPU, en búferes creados una vez y cambiados en el sitio, todo lo que cambia de un
  token a otro:
  - el índice del token;
  - la grabación de la grabadora y la de la otra tarea, con su desplazamiento;
  - un banco de ruido sorteado de antemano.
- `state()` y `restore()` las conservan durante el calentamiento de la captura.
- Lo que llega a una neurona se suma en punto fijo (2⁻²⁴, enteros de 64 bits): da lo mismo en cualquier orden, como
  en §17.15 de los parásitos.
- Las estadísticas y la búsqueda de `κ` siguen sin capturar: son pasadas cortas que leen al host.
- **Test:** con captura, tres tareas dan exactamente las mismas respuestas, márgenes y registros que sin ella. Pasan
  los 9 tests de `test_colony_host`.
- Al capturar apareció un último punto que preguntaba al dispositivo dentro del tick (una indexación booleana del
  grupo de normas): ahora son índices fijos.
- **Kernels de Triton propios para los conductos, todavía no:** primero se mide con la captura puesta si el tiempo va
  al forward de Qwen o a los hooks.

## 14. P0: resultado (30/11/2026)

**El run** (`runs/colony-host-p0`: `p0.json`, `report.txt`, `log.txt`):
- la colonia (f) de la ley, cortada en `t₀` = 6 000;
- Δ de 200, 500, 1 000 y 2 000;
- **Δ principal = 1 000**, elegido sólo con la colonia: en 2 000 la copia cortada ya no es comparable (20 vivos frente
  a 86, ninguno en la región);
- **`κ` = 101,1**, buscado con las tareas de calibración: el 8,6% de lo escrito toca la cota;
- 50 tareas de calibración y 200 reservadas, Qwen en float32 y el tick capturado;
- 1 769 s en total, a ~1 s por tarea con 10 filas.

Qwen solo acierta 98 de las 200 reservadas.

**En las reservadas** (diferencia de margen `logit(vigente) − logit(archivado)` por tarea, error estándar y prueba de
signos):

| comparación | Δ 200 | Δ 500 | **Δ 1 000 (principal)** | Δ 2 000 |
|---|---|---|---|---|
| **contenido** (reproducción de la propia tarea − de otra) | +0,003 ± 0,002 (p 0,03) | **+0,009 ± 0,003 (p 0,003)** | +0,007 ± 0,007 (p 0,12) | +0,007 ± 0,009 (p 0,57) |
| en vivo − reproducción de la propia tarea | +0,001 (p 0,57) | +0,004 (p 0,32) | +0,007 ± 0,003 (p 0,05) | +0,006 (p 0,25) |
| geometría (conectada − barajada) | −0,013 (p 0,05) | **+0,024 ± 0,006 (p < 0,001)** | +0,011 ± 0,010 (p 0,57) | +0,021 (p 0,67) |
| **mantener** (conectada − cortada) | 0,000 (p 0,78) | +0,006 ± 0,002 (p 0,05) | **+0,017 ± 0,007 (p 0,003)** | +0,017 ± 0,008 (p 0,01) |
| frente al ruido de la misma norma | +0,007 (p 1) | +0,021 ± 0,006 (p 0,007) | +0,029 ± 0,013 (p 0,05) | +0,021 (p 0,02) |
| conectada − Qwen solo | 0,000 | +0,014 | +0,023 ± 0,008 | +0,025 |

- **Las respuestas casi no cambian:** como mucho 5 de 200 por fila y Δ, con rescates y daños parejos (en Δ 1 000, la
  conectada: 0 rescates y 2 daños).
- El efecto está en el margen: centésimas de logit, a favor del valor vigente.
- **La repetición:** el desplazamiento de margen de cada configuración (32: 8 filas × 4 Δ) en las tareas de calibración
  frente a las reservadas da **r = 0,79**.

**Lo que se lee:**
1. **Los conductos que la colonia mantiene llegan a Qwen, de forma medible y reproducible, pero diminuta.**
   - Desplazan el margen unas centésimas de logit hacia el valor vigente.
   - Cortar la conexión reduce ese efecto (Δ 1 000: +0,017, p 0,003).
   - Lo que cambia entre configuraciones se repite de un conjunto de tareas a otro (r = 0,79).
   - Ninguna configuración cambia de forma apreciable las respuestas.
2. **El contenido importa poco.** Llevar la información de esta pregunta en vez de la de otra mueve el margen
   +0,003–0,009. Es significativo en Δ 200 y 500, no en el principal. Casi todo el efecto depende de dónde y cuánto
   se escribe, no de lo que se transporta.
3. **Mantener la conexión importa sobre todo porque mantiene la magnitud:** la copia cortada escribe mucho menos (lo
   escrito sobre la cota, sumado por capas: 0,55 frente a 3,0 en Δ 1 000). La comparación de mantener no iguala la
   norma; la de contenido sí.
4. **Casi todo viene de los conductos que bajan de capa** (la recurrencia: «sólo hacia abajo» desplaza +0,03–0,04 en
   calibración). Los que suben llevan poca conductancia en esta colonia.

**Frente al criterio de §4:**
- Se cumple la condición débil para P1: hay variación reproducible entre configuraciones de la colonia, y se repite
  en las reservadas.
- Pero es casi toda de magnitud y posición. La parte de contenido es pequeña y no aparece en el Δ principal.
- No hay utilidad media para Qwen (ni se esperaba).

## 15. Cuarta revisión externa (del resultado de P0), conciliada (30/11/2026)

**Su veredicto, aceptado:** P0 es válido como demostración de acoplamiento. Mantener conectada la colonia cambia la
preferencia de Qwen entre el valor vigente y el archivado: en el Δ principal, conectada − cortada da +0,0165 ± 0,0067,
a favor en 120 de 197 tareas.
- Sigue abierto cuánto aporta la información que circula.
- No hay mejora de acierto: Qwen solo, 98/200; con la colonia conectada, 96/200 (dos daños, ningún rescate).
- Sus cifras se recalcularon desde los registros por tarea y coinciden con §14. La revisión pasó los 9 tests y no
  encontró ningún exceso de la cota en las cuatro ventanas.

**Correcciones a la lectura de §14:**
- **«Casi todo es magnitud» no está demostrado.** El corte cambia a la vez la intensidad (3,04 frente a 0,55 escrito)
  y la distribución. Lo respaldado es que mantener la conexión cambia lo que recibe Qwen. Para atribuirlo a la
  magnitud hay que comparar las dos a igual intensidad.
- **El contenido no queda resuelto en el Δ principal** (+0,0073 ± 0,0073, 109 a favor y 86 en contra). El positivo en
  Δ 500 se conserva como pista secundaria.

**Tres puntos del instrumento, aceptados y comprobados:**
1. **«En vivo − reproducción propia» mezclaba la realimentación con la intensidad.** La reproducción propia bajaba su
   norma al mínimo compartido con la donante; la fila en vivo conservaba la suya (3,04 frente a 2,44 en Δ 1 000).
   - → Dos filas nuevas a una norma común: «en vivo, igualada a su reproducción» y «reproducción de esta tarea,
     igualada a la de en vivo».
   - → Por lo mismo, otras dos para mantener a igual intensidad: «conectada, igualada a la cortada» y «cortada,
     igualada a la conectada».
   - El contraste de contenido conserva sus dos filas.
2. **La donante coincidía en familia, pero no en el orden de las tablas.** Cada tarea sortea si la tabla vigente va
   primero o segunda, y la donante era la de dos posiciones antes.
   - **Comprobado, desglosando las reservadas de P0 por orden.** Con donante del orden opuesto, el contraste es grande
     y cambia de signo: +0,049 si en la propia tarea la vigente va primero, −0,024 si va segunda (Δ 1 000). Con
     donante del mismo orden se queda en ±0,01. En los otros Δ el patrón es el mismo, y en calibración es más
     irregular.
   - El contraste de contenido de P0 estaba dominado por ese desemparejamiento.
   - → La donante es ahora la última tarea anterior de la misma familia **y el mismo orden de tablas**.
3. **El calibrador podía guardar un `κ` propuesto sin medir** si agotaba sus seis intentos. En este run sí se midió el
   elegido.
   - → Ahora se guarda el `κ` medido más cercano al objetivo.

**`r` = 0,79 mide que el patrón experimental se repite, no variación aprovechable por la selección:** sus 32
observaciones mezclan ruido, geometría barajada, reproducciones y ablaciones de dirección, en cuatro momentos de una
misma colonia. Para pasar a P1 hace falta mostrar que **configuraciones que la propia población puede producir o
mantener** dan diferencias que también se repiten.

## 16. P0b: ¿una conexión en vez de otra da una ventaja que se conserva? (propuesta, sin implementar)

**La pregunta**, la de la revisión: si elegir o mantener una conexión en vez de otra produce una ventaja para Qwen
que se conserva en preguntas nuevas. Si aparece, hay algo concreto que el pago del huésped pueda favorecer en P1.

**Se mantienen** Qwen, la tarea, la física, la colonia de §12, el instrumento corregido (§15) y el orden de §13
(calibración, manifiesto, reservadas).

**Las configuraciones alcanzables por la colonia,** fijadas antes del run:
- **Los tramos que la población puede dejar de mantener:** el anillo tiene tres tramos (la ruta de entrada desde el
  parche 2, la ruta desde el parche 1 y el camino de salida). Cada uno de los 2³ = 8 subconjuntos de tramos mantenidos
  es una configuración: los no mantenidos se cortan en `t₀` y sus conductos se apagan con `τ`, como en el corte de P0.
- **Réplicas de la colonia:** la misma ley y el mismo anillo con otras claves de sorteo (2–3), que dan otra ocupación
  y otras conductancias.
- En total, unas 16–24 configuraciones, todas sondeadas en el Δ principal elegido como en §13.

**Las comparaciones, a igual intensidad:** todas las configuraciones escriben con una norma común admisible por capa y
token (el mínimo de sus normas acotadas), para que una diferencia entre ellas no sea sólo de cantidad. Además, sin
igualar, como en P0.

**El criterio, fijado antes de mirar las reservadas:**
- con las tareas de calibración se ordenan las configuraciones por su desplazamiento de margen frente a Qwen solo;
- en las reservadas se mide:
  1. la correlación del desplazamiento entre las dos particiones, a través de las configuraciones;
  2. la diferencia entre la mejor y la peor mitad según la calibración, con error estándar emparejado por tarea;
- **pasa** si las dos son positivas y la segunda se sostiene (prueba de signos por tarea) a igual intensidad;
- el contenido, con donantes emparejados por orden de tablas, se informa igual que en P0.

**Lo que costaría:** con el tick capturado (~1 s por tarea con 10 filas), unas 24 configuraciones en lotes de ~12
filas y 250 tareas, en torno a una hora.

## 17. Quinta revisión externa, conciliada: P0b por lotes y un sustituto que hay que validar (30/11/2026)

**El rendimiento, medido** (tick capturado, segundos por tarea): Qwen más 1 fila sin conductos, 0,715; más 9 filas
sin conductos, 0,911; más 9 con conductos, 0,921; más 25 con conductos, 1,213; sin captura, 9 con conductos, 6,65.
- El forward de Qwen token a token domina y está limitado por la latencia.
- Activar los conductos añade 10 ms por tarea en ese lote: poco margen para justificar ahora una reescritura en Triton.
- La revisión matiza: decir que unos kernels «no acelerarían nada» va más allá de la medida, que no separa memoria,
  cómputo y lanzamientos. Pero no hace falta resolverlo para decidir: **la mejora demostrada está en el lote**
  (25 filas en 1,213 s frente a tres pasadas de nueve).

**Las decisiones de la revisión, aceptadas:**
1. **P0b exacto y por lotes, primero.**
2. **Igualar todas las configuraciones al mínimo de sus normas está mal:**
   - una configuración sin conductos en una capa silencia esa capa para todas;
   - y la puntuación de cada una dependería de qué otras comparten lote.

   → **La utilidad de cada configuración se mide a su intensidad natural.** La igual intensidad responde a otra
   pregunta (si importan la colocación o el contenido a igual escritura), sólo para parejas fijadas de antemano, y
   registrando en qué capas y tokens escriben las dos.
3. **Primer test: el resultado no depende del lote.** Las mismas filas en un lote de 9 y en uno de 25 dan, en cada
   comparación, lo mismo dentro de la tolerancia numérica.
4. **El mismo margen para todos los ejecutores:**
   - se fuerza, tras el enunciado, el prefijo común de los dos valores hasta el primer token que los distingue, y el
     margen se lee ahí; con P0 quedaba NaN si la generación se apartaba antes;
   - el acierto en generación libre se mide aparte.
5. **Tres ejecutores, no dos:**
   - el exacto en vivo, la referencia final;
   - **la reproducción con margen exacto:** por tarea se cachean las activaciones de Qwen solo que leen los conductos,
     cada configuración calcula fuera del modelo sus escrituras, y se inyectan en un forward exacto de la secuencia
     completa;
   - el sustituto lineal (Σ gradiente × escritura).

   Si el sustituto discrepa de la reproducción exacta, falla la linealización. Si los dos concuerdan entre sí y
   discrepan del vivo, lo que importa es la realimentación. Para que la reproducción sea exacta, las escrituras y sus
   cotas tienen que salir de la traza cacheada, y su referencia token a token tiene que aplicarlas igual.
6. **El sustituto sirve si escoge a los que merecen una evaluación exacta**, aunque se equivoque en la magnitud. Se
   valida:
   - con el margen forzado;
   - sobre variación que la colonia pueda producir (topologías y conductancias, a la intensidad de producción y al
     menos a una menor), midiendo cuántos de los mejores según lo exacto sobreviven a la criba;
   - midiendo el ahorro de punta a punta: la caché por tarea y la confirmación exacta incluidas;
   - desarrollándolo con P0 y decidiendo con tareas nuevas, porque las reservadas de P0 ya se han mirado.
7. **Los kernels de Triton de los conductos, para después.**

**P0b, tal como se implementa** (sustituye a §16):
- **Configuraciones:**
  - el anillo tiene tres tramos disjuntos: la ruta desde el parche 1 (1023, 1471, 1737, 1821), la ruta desde el
    parche 2 (980, 1360, 1815, 2200, 2432) y el camino de salida (1273, 1502, 1980, 2265);
  - cada uno de los 8 subconjuntos de tramos mantenidos es una configuración: en `t₀` se cortan las vías que tocan un
    tramo abandonado, y sus conductos se apagan con `τ`;
  - por 3 réplicas de la colonia con otras claves: **24 configuraciones**, todas en el mismo lote.
- **Parejas a igual intensidad**, fijadas de antemano y en cada réplica:
  - contenido (la reproducción de la propia tarea frente a la de otra, con donante de la misma familia y el mismo
    orden de tablas) sobre el anillo completo;
  - mantener (anillo completo frente a todo cortado);
  - se registran los tokens y capas en que escriben las dos.
- **Fijados de P0, antes del run:** `t₀` = 6 000, Δ = 1 000 (el principal de P0, elegido con la colonia) y `κ` = 101,1.
- **Tareas nuevas:** 100 de calibración (`traces`, desde la 50) y 200 reservadas (`confirmation`, desde la 200).
- **Dos pasadas:** el margen forzado, que es la medida, y la generación libre, para el acierto.
- **El criterio, fijado antes:**
  - con la calibración se ordenan las 24 configuraciones por su desplazamiento de margen frente a Qwen solo, a
    intensidad natural;
  - en las reservadas tienen que darse dos cosas:
    1. una correlación positiva entre particiones;
    2. que la mejor mitad supere a la peor tarea a tarea (media emparejada mayor que 0, prueba de signos con p < 0,05).
- **El prototipo de caché**, con la reproducción exacta y la lineal sobre las mismas escrituras, se desarrolla después
  con los datos de P0.

## 18. P0b: resultado (30/11/2026)

**El run** (`runs/colony-host-p0b`: `p0b.json`, `report.txt`):
- 24 configuraciones más 12 filas de parejas y la grabadora, en un solo lote de 38 filas;
- 100 tareas de calibración y 200 reservadas, todas nuevas;
- 980 s, con el margen forzado y la generación libre.

**Un fallo de diseño, encontrado al leerlo: las tres réplicas son idénticas.** Las claves de sorteo eran distintas,
pero la colonia de referencia no sortea nada que importe: los papeles fuerzan quedarse y ceder, y los hijos nacen en
el nodo del padre. Hay **8 configuraciones distintas, no 24**. El criterio se recalcula sobre las 8. Para tener
réplicas de verdad hay que variar algo que la colonia de referencia sí haga variar: la colocación de los fundadores,
o el anillo.

**Las 8 configuraciones** (desplazamiento del margen forzado frente a Qwen solo; tramos mantenidos: desde el parche 1,
desde el parche 2, salida):

| tramos | calibración | reservadas | conductancia total |
|---|---|---|---|
| 1 1 1 | +0,016 | +0,041 | 0,111 |
| 0 1 1 | +0,018 | +0,043 | 0,109 |
| 1 1 0 | +0,015 | +0,027 | 0,069 |
| 0 1 0 | +0,015 | +0,028 | 0,067 |
| 1 0 1 | −0,000 | −0,000 | 0,003 |
| 0 0 1 | −0,000 | −0,000 | 0,003 |
| 1 0 0 | −0,000 | −0,000 | 0,001 |
| 0 0 0 | −0,000 | −0,000 | 0,000 |

**El criterio fijado de antemano se cumple**, también con las 8 distintas:
- correlación entre particiones r = 0,98 (rangos 1,0);
- la mejor mitad supera a la peor en las reservadas: +0,035 ± 0,006 (122 a favor y 78 en contra, p = 0,002).

**Pero la variación es casi toda de magnitud:**
- El desplazamiento sigue a la conductancia total que se mantiene: correlación 0,97 en calibración y 0,998 en las
  reservadas.
- Lo decide sobre todo mantener **la ruta desde el parche 2**: sin ella, la conductancia de esta colonia es casi nula
  en Δ 1 000.
- Mantener la salida añade conductancia y efecto (+0,014).
- La ruta desde el parche 1 apenas cambia nada.

**Las parejas a igual intensidad:**
- **Contenido** (la propia tarea frente a otra del mismo orden de tablas, sobre el anillo completo): −0,001 ± 0,008 en
  calibración (41 a favor y 55 en contra) y +0,013 ± 0,006 en las reservadas (104 frente a 92, p 0,43). **No queda
  establecido.**
- **Mantener a igual intensidad no informa:** iguala a la intensidad de la configuración cortada, casi nula (+0,0001).
  Fue un error de diseño de la pareja: hay que igualar a una intensidad que las dos alcancen.

**El acierto en generación libre no cambia:** Qwen solo, 59/100 y 103/200; las configuraciones, 58–59 y 103–104.

**Lo que se lee:**
- **Hay variación alcanzable y reproducible.** Una población que mantiene una conexión en vez de otra (aquí, la ruta
  desde el parche 2) mueve de forma repetible el margen de Qwen en preguntas nuevas.
- **Esa variación es de cantidad, no de información:** cuanto más conductancia se mantiene, más se desplaza el margen
  hacia el valor vigente, y la información de la propia pregunta no se distingue de la de otra.
- **Para el pago de P1 hay algo que favorecer** (mantener conductancia donde mueve el margen), pero sería seleccionar
  «empujar más», no conexiones que interpreten. Lo segundo sigue pendiente de P2 (núcleos que transforman la señal) o
  de una colonia con más conductancia hacia arriba.

## 19. P2: núcleos que interpretan la señal (propuesta, sin implementar)

**Por qué P2 y no P1 tal cual.** P0b mostró que la variación que la colonia puede producir sobre Qwen es de cantidad:
más conductancia mantenida, más desplazamiento del margen (correlación 0,998). Un pago en P1 seleccionaría «empujar
más». La simbiosis que busca el usuario (§1) pide núcleos que **interpreten**: que lo que una colonia escribe en Qwen
dependa de lo que lee, y no sólo de cuánto conduce. Con un cable, la señal sólo se suma, saturada. P2 da a cada
individuo la posibilidad de transformarla.

**La primitiva nueva, y por qué.**
- Hasta ahora el individuo no percibe al huésped ni decide qué hace con la señal: es la física del conducto la que la
  lleva.
- Para que un núcleo interprete hace falta lo mínimo: que el individuo **perciba** la señal de su nodo (la activación
  normalizada de su neurona y lo que le llega por conductos) y **decida** qué envía y cuánto escribe.
- Son **dos percepciones** (la `z` de su neurona y lo llegado) y **dos salidas** (lo que envía por sus conductos y la
  ganancia con que escribe). Se añaden aparte, como las de presencia (§17.8 de las colonias), así que las vidas
  anteriores no cambian.
- El cable de P0 es un caso particular: envía `z` más lo llegado y escribe con ganancia 1.

**Dónde está el «núcleo grande o profundo»:**
- en un nodo viven hasta 4 individuos, y lo que escriben y envían se suma;
- una región densa y conectada es un procesador de varias capas del propio grafo;
- la red de cada individuo puede tener bucle (`loops`, §17.14 de las colonias), y eso le da profundidad sin más
  genoma.

No se añade nada más: ni memoria de la señal entre tokens aparte de los conductos que bajan, ni atención.

**El tiempo:** durante una tarea la colonia sigue congelada salvo esto. En cada token y capa, la red de cada individuo
de esa capa se evalúa con sus percepciones de siempre, congeladas, más las dos nuevas. Son unas 90 redes pequeñas por
fila y token: poco frente al forward de Qwen.

**Las fases:**
- **P2a, expresividad** (como RN2 en la colonia): ¿existe un genoma con el que esta colonia interpreta?
  - Una búsqueda evolutiva corta sobre los códigos de sus individuos: un desplazamiento común de 64 valores sobre el
    código propio de cada uno, de modo que siguen siendo distintos.
  - La aptitud es el margen forzado medio en tareas de calibración, a intensidad natural y con la cota β.
  - Cada generación cabe en un lote: unos 32 candidatos por fila.
  - Si el sustituto lineal resulta válido (§17), se usa como criba y el ejecutor exacto como juez.
- **Criterio de P2a**, fijado antes y en tareas reservadas nuevas:
  1. la colonia hallada desplaza el margen más que el cable con su misma geometría;
  2. **el contenido importa:** a igual intensidad, la información de la propia tarea supera a la de otra con el mismo
     orden de tablas (media emparejada mayor que 0, prueba de signos con p < 0,05);
  3. el acierto en generación libre, rescates frente a daños, se informa aparte.
- Lo que separa interpretación de sesgo: un genoma que sólo empuje hacia el valor vigente pasa el punto 1 y no el 2.
- **P2b:** si P2a encuentra interpretación, cerrar el ciclo (P1) con esas primitivas: pago contingente frente a pago
  desacoplado, con la libertad mínima de variar las conexiones.

**Riesgos:**
- **Sobreajuste a las tareas de calibración:** por eso hay reservadas nuevas y el control de contenido.
- **Una búsqueda en 64 dimensiones con tan poca señal** (márgenes de centésimas) puede no encontrar nada. Su tamaño
  y su presupuesto se fijan antes.
- **La ganancia de escritura podría llevarlo todo a la cota β:** ahí la variación vuelve a ser de cantidad. Por eso el
  criterio exige el contenido a igual intensidad.

**Decisiones para el usuario:**
1. las primitivas (dos percepciones y dos salidas) y su justificación;
2. qué se busca en P2a (un desplazamiento común del código, o códigos por individuo);
3. la aptitud (el margen forzado medio) y el criterio.

## 20. El sustituto lineal: prototipo y validación (30/11/2026)

**Qué es** (`tools/host_surrogate.py`):
- Por tarea, una vez: Qwen solo lee el enunciado con el prefijo común forzado en un único forward de toda la
  secuencia, y guarda en cada capa enganchada y cada token `h` (la entrada de `down_proj`) y el gradiente del margen
  forzado respecto a ella.
- Después, los conductos de cualquier colonia corren fuera del modelo sobre esa traza: `Conduits.perturb` alimentado
  con el `h` de Qwen solo, con la semántica de reproducción y las cotas de la traza.
- Su efecto estimado es Σ gradiente × escritura.

**La validación**, sobre las 8 configuraciones de P0b a su intensidad y a la mitad (16), con las 100 tareas de
calibración de P0b (`runs/colony-host-surrogate`):

| comparación | correlación |
|---|---|
| margen de Qwen solo: forward completo frente al ejecutor token a token | 0,99999999998 (diferencia máxima 5·10⁻⁵) |
| sustituto frente a reproducción exacta, por tarea y configuración (1 600 celdas) | **0,997** |
| sustituto frente a reproducción exacta, por configuración | **0,9998** |
| sustituto frente a en vivo, por configuración | 0,9996 |
| reproducción exacta frente a en vivo | 0,9999 |

- **Las 4 mejores configuraciones según lo exacto son las 4 mejores según el sustituto.**
- El sustituto sobreestima la magnitud un 6%; a la mitad de intensidad la clava (+0,0097 frente a +0,0094).
- **En este régimen, la linealización vale, y la realimentación de leer al Qwen perturbado no cuenta**: la
  reproducción y el vivo coinciden.

**El tiempo, que todavía no gana:**
- La caché cuesta 0,13 s por tarea.
- El sustituto cuesta 0,117 s por configuración y tarea, frente a 0,045 s del ejecutor exacto por lotes.
- El prototipo recorre en Python los ~1 400 pasos (token × capa) de cada tarea, con unas 10 operaciones por paso: el
  coste es por paso, casi independiente del número de configuraciones.
- **El potencial está en evaluar muchas a la vez:** con 1 000 candidatos en un mismo paso, el coste por tarea sería
  parecido al de ahora (~2 s), unos 0,002 s por configuración y tarea, unas 20 veces menos que el exacto.
- Capturar ese bucle en un grafo CUDA (o fusionarlo, éste sí, en un kernel) bajaría el coste por paso.

**Límites:**
- Se validó con los cables de P0 y las tareas de calibración de P0b, que ya se habían mirado.
- Para usarlo como criba en P2 hay que repetir la comprobación con los procesadores de P2, que transforman la señal
  de forma no lineal, y con tareas nuevas.
- Mientras las escrituras sigan acotadas por β, lo esperable es que la respuesta siga siendo lineal en ellas.

## 21. P2a: lo construido (30/11/2026)

**Validada por el usuario:**
- las dos percepciones y las dos salidas;
- las dos búsquedas: el desplazamiento común del código, que llamo A, y un código por individuo, que llamo B. La
  aproximación lineal es lo bastante rápida para probar ambas;
- el criterio de §19.

**Las cabezas** (`Conduits(head=…)`, filas con `heads`):
- Cada individuo tiene una red propia, generada desde su código con un `Generator` del mundo, aparte de su red de
  colonia.
- Entradas: 1, la `z` de su neurona, lo que le llegó por conductos, su energía sobre el almacén, `tanh` de lo recibido
  sobre el almacén, y su profundidad.
- Salidas: lo que envía, `S·tanh(o₀)`, y la ganancia con que escribe lo llegado, `2·σ(o₁)`.
- En un nodo se promedia lo que deciden sus individuos, sumado en punto fijo.
- Las filas sin cabezas son el cable, sin cambios: pasan los 11 tests anteriores.
- `set_codes` cambia los códigos en el sitio, así que un tick capturado lee los nuevos.
- 3 tests nuevos: lo enviado es lo que decide la cabeza; códigos nuevos cambian la decisión; con cabezas, el tick
  capturado da lo mismo que sin capturar. Son 14 en total.

**La búsqueda** (`tools/host_p2a.py`):
- **La colonia:** el anillo completo de P0 en `t₀` + Δ, con 90 individuos y 35 conductos.
- **El sustituto** (§20), con cada token de la tarea capturado en un grafo y reproducido una vez por token.
  - Capturar la tarea entera desplegada eran ~90 000 nodos y se quedaba sin memoria.
  - Todos los candidatos de una generación son filas de la misma reproducción.
- **La estrategia evolutiva**, con pares antitéticos, rangos centrados y Adam:
  - A: σ 0,1, sobre 64 valores;
  - B: σ 0,05, sobre 90 × 64 valores;
  - 16 pares por generación, 16 tareas de búsqueda por generación, 60 generaciones;
  - las tareas de búsqueda son de la partición `life`, nunca usadas antes (100).
- **El juez, exacto,** sobre 200 reservadas nuevas (`confirmation` desde la 400):
  - filas: el cable; las cabezas con sus propios códigos; la mejor de A y la mejor de B; la reproducción de cada una,
    para comprobar de nuevo el sustituto; y su pareja de contenido a igual intensidad, con donante del mismo orden de
    tablas;
  - con el margen forzado y la generación libre.
- **En la prueba corta**, con cabezas, el sustituto frente a la reproducción exacta da r = 0,998–0,999.

**El sustituto en un kernel de Triton** (`colony_world/surrogate_kernel.py`, `CompactSurrogate`), a petición del
usuario.
- **`torch.compile` no sirve en este entorno:** torch 2.5.1 espera Triton 3.1 y está instalado `triton-windows` 3.2,
  así que inductor falla al importarse. Los kernels escritos a mano sí funcionan con esa versión.
- **Sólo importan las neuronas que tocan los conductos:** sus extremos, y los individuos que viven en ellos. Un
  individuo en otro sitio no recibe nada ni tiene por dónde enviar.
  - Cada tarea se cachea compacta: por token, `z` y el gradiente en esas neuronas, y β por la norma de cada capa, que
    es lo único denso que necesita la cota.
  - En el anillo de P2a son 27 neuronas, y en ellas viven los 90 individuos.
- **Las cabezas se pliegan por candidato antes del lanzamiento:** con el código fijo, su red es
  `tanh(b + a·z + c·llegado)` seguida de dos productos escalares.
- **Un programa por candidato y tarea** recorre él solo todos los tokens y capas, con el estado en registros. Una
  generación entera es un lanzamiento.
- **Test:** coincide con el sustituto de PyTorch (`Conduits`), con cabezas y cable (tolerancia relativa 10⁻³). Son 15
  tests en `test_colony_host`.
- **Velocidad:** 1,1 ms por configuración y tarea, frente a 11 ms del sustituto en PyTorch y 45 ms de Qwen exacto.
  - Una generación (34 filas × 16 tareas) pasa de unos 15 s a 0,6 s.
  - En la prueba corta, 10 generaciones en 1 s.
- **El valor de las cabezas con sus códigos propios coincide exactamente** con el obtenido antes por la vía de PyTorch
  (−0,0380).
- **P2a se relanza sólo con la variante A,** a petición del usuario.

## 22. P2a, variante A: resultado (30/11/2026)

**El run** (`runs/colony-host-p2a`: `p2a.json`, `log.txt`):
- 583 s en total. La búsqueda (60 generaciones × 32 candidatos × 16 tareas) duró 4 s, frente a unos 15 minutos con
  el sustituto en PyTorch, con los mismos valores generación a generación.
- El resto es el juicio exacto y la validación.

**La búsqueda, en las tareas de búsqueda:** el centro de A desplaza el margen +0,109, frente a +0,035 del cable y
−0,065 de las cabezas con sus códigos propios.

**El juicio, exacto, en 200 reservadas nuevas:**

| criterio | resultado |
|---|---|
| (1) la mejor de A mueve el margen más que el cable | **+0,071 ± 0,014** (130 tareas a favor y 70 en contra, p = 3·10⁻⁵): **se cumple** |
| (2) el contenido importa: la propia tarea frente a otra del mismo orden de tablas, a igual intensidad | **−0,004 ± 0,002** (90 frente a 106, p = 0,28): **no se cumple** |
| (3) acierto en generación libre | Qwen solo 113/200, cable 112, la mejor de A 113 |

**El sustituto, comprobado otra vez** en tareas nuevas y con las cabezas halladas: frente a la reproducción exacta,
r = 0,993, con medias +0,092 (sustituto) y +0,094 (exacto). Queda validado como criba también con procesadores no
lineales.

**Lo que se lee:**
- **La búsqueda encontró el atajo que el criterio estaba preparado para detectar:** un genoma que empuja el margen
  hacia el valor vigente casi tres veces más que el cable, sin depender de la información de la pregunta. Es un
  sesgo, no una interpretación, y no cambia una sola respuesta.
- **El motivo es la aptitud.** El margen medio premia cualquier empuje en la dirección del valor vigente. En
  `archived4/8` esa dirección es siempre la misma (la respuesta correcta es siempre la de la tabla vigente), así que
  empujar sin leer basta.
- **Para que la selección premie interpretar, la dirección correcta tiene que depender del contenido:**
  - **Tareas en que la pregunta cambia de sentido:** la misma familia, pero preguntando a veces por la tabla archivada.
    Así un empuje fijo hacia «lo vigente» acierta la mitad de las veces y falla la otra mitad, y sólo leyendo la
    pregunta se gana.
  - **O una aptitud contrastiva:** el margen con el contenido de la propia tarea menos el margen con el de otra, a
    igual intensidad. Con ella, un sesgo puntúa cero.
  - Con cualquiera de las dos, el criterio (2) sigue siendo el juez.
- **La variante B** (un código por individuo) queda sin probar en este run, a petición del usuario.

## 23. Sexta revisión externa (de P2a, A), conciliada: escenas preguntadas en los dos sentidos (30/11/2026)

**Correcciones a §22, comprobadas en `p2a.json`:**
- **La mejor de A sí cambió respuestas.** Frente a Qwen solo, 8 textos distintos, con 2 rescates y 2 daños; frente al
  cable, 5, con 2 rescates y 1 daño. Retiro «no cambia una sola respuesta».
- **No hay que mezclar los cocientes de búsqueda y de reservadas.** En las reservadas, el desplazamiento de A frente a
  Qwen solo (+0,0927) es 4,2 veces el del cable (+0,0220). La cifra más informativa sigue siendo la diferencia
  emparejada, +0,0706.
- Lo que el sustituto confirmó (r = 0,993) es que predice entre tareas el desplazamiento de un candidato. **Falta
  comprobar que ordena bien candidatos distintos y parecidos.** Se añade en este run.

**El run con preguntas en los dos sentidos, sin emparejar** (`runs/colony-host-p2a-flip`):
- Se paró antes del juicio para adoptar el diseño de la revisión.
- Las búsquedas sí terminaron, y dejan una pista, no un resultado: el cable ya no mueve nada en las tareas de búsqueda
  (−0,0006), como cabía esperar si su efecto era empujar hacia la tabla vigente, y aun así A llega a +0,064 y B a
  +0,060.

**El diseño nuevo, aceptado** (`tasks.PAIRED`, `tools/host_p2a_pairs.py`):
1. **Escenas en pareja** (`archivedp4`, `archivedp8`):
   - las tareas 2j y 2j + 1 de una familia comparten las tablas, su orden y la clave, y preguntan una por la tabla
     vigente y otra por la archivada;
   - la pareja pertenece a una sola partición y entra junta en cada lote de búsqueda;
   - comprobado: misma escena, respuestas intercambiadas y enunciados idénticos salvo la palabra de la instrucción.
2. **La aptitud:** la mejora media frente al cable en la pareja completa, con cada margen orientado hacia la respuesta
   pedida. Un empuje fijo hacia una tabla gana en una pregunta lo que pierde en la otra.
3. **Dos capacidades, medidas por separado y a igual intensidad:**
   - **seguir la instrucción:** la misma escena preguntada al revés como donante. Si lo que viaja ayuda a elegir
     tabla, cambiarlo baja el margen;
   - **la información de la escena:** el control de antes, con la misma instrucción, familia y orden, pero otra
     escena.
   - Para eso `Conduits` admite varias donantes a la vez (`slot` por fila, `reset(partners=…)`). Hay un test.
4. **El juicio:**
   - la mejora frente al cable por escena (la media de la pareja), con su error estándar sobre escenas y una prueba de
     signos;
   - cada dirección por separado;
   - A y B en el mismo lote exacto, y B − A escena a escena.
5. **El sustituto, comprobado** por pregunta frente a la reproducción exacta de cada ganadora, y además ordenando 8
   candidatos (4 por variante: el centro, dos vecinos y la mitad del camino) como los ordena la reproducción exacta.
6. **Lo que se juzga, fijado antes:** (1) mejora frente al cable por escena; (2a) seguir la instrucción; (2b) la
   información de la escena; cada uno con media > 0 y prueba de signos p < 0,05.

**Lo que dirá:**
- Si B gana a A y además pasa el contraste de instrucción, hay una razón concreta para investigar la especialización.
- Si las dos sólo suben el margen agregado, la siguiente palanca es la aptitud o el acoplamiento, no más capacidad.

## 24. P2a con escenas en pareja: resultado (30/11/2026)

**El run** (`runs/colony-host-p2a-pairs`: `p2a_pairs.json`, `log.txt`): 100 escenas de búsqueda y 100 reservadas
(200 preguntas cada una), A y B. Cada búsqueda duró 4,6 s; el run entero, 839 s.

**En la búsqueda** (mejora frente al cable sobre todas las preguntas): A +0,041, B +0,042; las cabezas con sus códigos
propios, −0,023.

**El juicio, exacto, en las reservadas:**

| | A | B |
|---|---|---|
| (1) mejora frente al cable, por escena | **+0,035 ± 0,005** (75 a favor y 25 en contra, p = 6·10⁻⁷) | **+0,035 ± 0,005** (79 frente a 21, p = 4·10⁻⁹) |
| preguntando por la vigente / por la archivada | +0,023 / +0,047 | +0,044 / +0,027 |
| (2a) seguir la instrucción | +0,0012 ± 0,0015 (116 frente a 84, p = 0,028) | +0,0008 ± 0,0003 (116 frente a 84, p = 0,028) |
| (2b) la información de la escena | −0,002 ± 0,001 (95 frente a 105, p = 0,53) | −0,000 ± 0,001 (p = 0,53) |
| acierto libre (Qwen solo 103, cable 104) | 104 (frente al cable: 3 rescates, 3 daños) | 105 (4 rescates, 3 daños) |

- B − A, por escena: +0,000 ± 0,002. **Dar un código a cada individuo no añade nada.**
- **El sustituto ordena los 8 candidatos exactamente como lo exacto** (Spearman 1,0, también dentro de cada variante),
  y predice cada ganadora pregunta a pregunta (r = 0,993 y 0,995, medias casi idénticas). Validado como criba también
  entre candidatos parecidos.

**Lo que hacen, comprobado después:**
- **Ya no es un sesgo hacia una tabla:** mejoran en las dos direcciones.
- **Es amplificar la preferencia que Qwen ya tiene.** Separando por si Qwen solo acierta en el margen:

  | | Qwen solo acierta (112) | Qwen solo falla (88) |
  |---|---|---|
  | A frente al cable | +0,153 (87 a favor y 25 en contra) | −0,115 (30 frente a 58) |
  | B frente al cable | +0,173 (86 frente a 26) | −0,140 (26 frente a 62) |

  La colonia lee el estado de Qwen y empuja en la dirección en que Qwen ya se inclina. Como Qwen acierta algo más de la
  mitad, la media sale positiva, pero no aporta información correcta: los rescates y los daños se compensan.
- **Seguir la instrucción pasa la prueba de signos por los pelos, con medias diminutas** (+0,001). Además, A y B
  coinciden en el signo en 152 de 200 preguntas, así que el patrón parece venir de la estructura del enunciado más que
  de lo que aprendió cada una. No lo cuento como establecido.

**Lo que se lee:**
- Cambiar la tarea quitó el sesgo hacia una tabla, y la búsqueda encontró el siguiente atajo: reforzar a Qwen.
- Para premiar que la colonia aporte algo, **la aptitud no puede premiar reforzar.** Una opción que lo consigue sin
  premiar todavía lo que se quiere detectar: la mejora frente al cable medida por igual en las preguntas que Qwen solo
  falla y en las que acierta (la media de las dos medias). Un amplificador puntúa entonces cerca de cero (+0,15 y
  −0,12), y sólo gana quien rescata más de lo que daña. Con el sustituto, la búsqueda cuesta segundos.
- Más capacidad (B) no ayudó: la palanca es la aptitud.

## 25. Séptima revisión externa, conciliada: pagar por cruzar el umbral (01/12/2026)

**Correcciones a §24, comprobadas en `p2a_pairs.json`:**
- **La media equilibrada no quita el atajo:** aplicada a las 200 preguntas, A sigue sacando +0,019 y B +0,017.
  Sigue pagando por dar más confianza a decisiones que ya eran correctas. Queda como diagnóstico, no como aptitud.
- **«Amplifica», sin el «sólo»:** el cambio frente al cable sigue al margen inicial de Qwen (correlación 0,60 en A y
  0,69 en B) y tiene su mismo signo en 145 y 148 de 200 preguntas. Predomina la amplificación.
- **Dos cifras de acierto que no hay que mezclar:** 112 es elegir el valor por el margen forzado; 103 es generar la
  respuesta exacta.
- **Seguir la instrucción, contado por escenas** (las dos preguntas de una escena son donantes una de la otra): A
  58/42 (p = 0,13), B 63/37 (p = 0,012). Queda abierta una señal pequeña en B. Que A y B coincidan en el signo no dice
  de dónde viene.

**La aptitud nueva** (`--fitness crossing`): por pregunta, `1[m_candidata > 0] − 1[m_cable > 0]`, con *m* el margen de
la respuesta pedida (el de Qwen solo, de la traza, más el desplazamiento que estima el sustituto). Un rescate vale +1,
un daño −1, y un empuje que conserva la decisión, 0: un amplificador puro puntúa cero.
- Aplicada a las ganadoras de §24 sin gastar GPU: A +1 (3 rescates, 2 daños), B +2 (4 rescates, 2 daños).

**Lo que se mantiene:** el juez final es Qwen exacto (rescates y daños en elección forzada y en generación libre), la
media equilibrada como diagnóstico, los dos contrastes de contenido como pruebas independientes, y escenas reservadas
nuevas (`confirmation` desde la 800). Primero A; B sólo si A rescata más de lo que daña.

**La dificultad prevista, los empates, medida antes de gastar un juicio** (búsquedas cortas con `--no-judge`):
- Con 8 escenas por generación (16 preguntas), en muchas generaciones ningún candidato cruza el umbral. La búsqueda
  apenas tiene señal y acaba con unos 2 cruces netos más que las cabezas con sus códigos propios, sobre 200 preguntas:
  dentro del ruido.
- La amplificación sí desaparece: la mejora media frente al cable pasa a ser negativa (−0,02).
- Lo siguiente, como sugiere la revisión: más escenas por generación (el kernel lo permite) y escenas de búsqueda cerca
  del umbral (`--enrich`, sólo en la búsqueda). También hay que comprobar si el sustituto predice bien los cruces cerca
  de cero, que es otra cosa que ordenar por el margen medio. El juicio lo registra.
- **Con más escenas por generación sí hay señal** (búsqueda enriquecida: las 100 escenas más cercanas al umbral de 400):

  | escenas por generación | cruces netos frente al cable (200 preguntas de búsqueda) | candidatos que cruzan por generación | mejora media |
  |---|---|---|---|
  | 8 | +2 sobre las cabezas sin buscar | 0 en muchas generaciones | −0,02 |
  | 50 | **+10** (cabezas propias: 0) | los 32 | +0,015 |
  | 100 | +9 (cabezas propias: 0) | los 32 | −0,000 |

  La mejora media se queda cerca de cero: la búsqueda ya no amplifica. Se juzga A con 50 escenas por generación y 100
  generaciones, en 100 escenas reservadas nuevas (`confirmation` desde la 800) con su distribución original
  (`runs/colony-host-p2a-cross`).

## 26. P2a, A con fitness por cruces: resultado (01/12/2026)

`runs/colony-host-p2a-cross`: 100 generaciones, 50 escenas por generación de las 100 más cercanas al umbral (de 400);
juez en 100 escenas reservadas nuevas (200 preguntas, `confirmation` desde la 800) con su distribución original.

| medida (escenas reservadas) | A buscada frente al cable |
|---|---|
| elección forzada: rescates / daños | **0 / 0** (frente al huésped solo, 0 / 0) |
| generación libre: rescates / daños | 0 / 1 (aciertos: huésped 97, cable 98, A 97) |
| media equilibrada (diagnóstico) | +0,0071 |
| mejora por escena | +0,012 ± 0,004 (63/37, p 0,012); pregunta por el actual −0,016, por el archivado +0,040 |
| instrucción por escena | 42/58 (p 0,133); siguiendo la instrucción −0,0003 (p 0,002, en contra y despreciable) |
| información de la escena | −0,0002 (101/99, p 0,94) |
| sustituto | signos 200/200, 24/24 cerca del umbral; r 0,986 con la reproducción exacta; ordena los 8 candidatos igual (Spearman 1) |

**Lectura.**

- **A no rescata más de lo que daña en preguntas nuevas.** Según el criterio de la revisión (§25), B no se prueba.
- **Por qué no cruza: escala.** El desplazamiento frente al cable tiene una mediana de 0,14 logits y un máximo de 0,93.
  En cambio, la mediana del |margen| del huésped solo es ≈1,5. En las reservadas hay 3 preguntas con |m|<0,1, 7 con
  |m|<0,2 y 24 con |m|<0,5. Los +10 cruces de la búsqueda venían de un conjunto enriquecido cerca del umbral. Con la
  distribución natural, aunque se generalizasen, se esperarían unos pocos, y no aparece ninguno: cerca del umbral el
  empuje tampoco va hacia la respuesta pedida. (Corregido el 01/12: una primera lectura tomó la columna equivocada del
  JSON —`margin` lleva delante al huésped solo— y daba 0,09 y 0,55.)
- **Lo que queda es el mismo sesgo de siempre.** Empuja hacia la respuesta "archivado" sin leer la escena ni la
  instrucción. Es magnitud, no interpretación.
- **El instrumento es sólido.** El sustituto acierta todos los signos, también cerca del umbral, así que el resultado
  negativo no se debe a la medida.

**Conclusión.** Con este acoplamiento (escritura acotada por β‖h‖) y estas tareas, las cabezas de la colonia no cambian
decisiones de Qwen. Las palancas posibles son tres, y ninguna está validada:

1. Tareas en las que Qwen esté de verdad cerca del umbral (familias más difíciles, p. ej. `archivedp8`, o elegir la
   familia por su distribución de márgenes).
2. Más presupuesto de escritura (β, ganancia) o conductos en capas más influyentes. Es magnitud: hay que vigilar que no
   reaparezca la amplificación.
3. Pedir a la colonia una información que Qwen no tenga en el contexto (el donante como canal). Esto cambia la pregunta
   de P2.

## 27. La puerta del sustituto: validar antes de seleccionar (propuesta, 01/12/2026, pendiente de validar)

**El problema.** El sustituto lineal (§20, §21) está validado en un sitio concreto: las familias del valor archivado,
escrituras acotadas por β‖h‖, los cables de P0 y las cabezas de P2a cerca de sus códigos. Fuera de ahí nadie lo ha
medido. Una búsqueda que selecciona con él en otro régimen puede elegir por un error del instrumento sin que nadie lo
note. Es el caso de SPEC-VALIDEZ-MEDIDA Y4 (una medida que no puede decidir se rechaza antes de gastar) y Y7 (el
instrumento que falla lo dice y no cuenta).

**La regla.** Ninguna búsqueda selecciona con el sustituto sin una puerta aprobada para su régimen. La puerta mide el
sustituto contra lo exacto en ese régimen, emite un veredicto (pasa, falla o sin potencia) y lo deja escrito. La
búsqueda lo lee antes de arrancar.

**El bucle abierto, medido también con cabezas** (01/12). En vivo, las cabezas leen la activación del Qwen ya
perturbado, incluida la que han causado ellas, y eso es lo que juzga el juez. La reproducción (y el sustituto) les da la
del Qwen solo. En los tres juicios de P2a la diferencia entre las dos es pequeña:

| run | r vivo/reproducción | media vivo / reproducción | mayor diferencia por pregunta | mediana del desplazamiento |
|---|---|---|---|---|
| P2a A (`colony-host-p2a`) | 0,998 | +0,093 / +0,094 | 0,065 | 0,135 |
| en pareja A (`-pairs`) | 0,9993 | +0,042 / +0,041 | 0,041 | 0,170 |
| en pareja B (`-pairs`) | 0,9996 | +0,042 / +0,042 | 0,036 | 0,161 |
| cruces A (`-cross`) | 0,998 | +0,023 / +0,024 | 0,040 | 0,134 |

En media la realimentación no pesa. Por pregunta sí puede pesar: hasta un 30–50 % del desplazamiento típico. Pero el
signo del margen final sólo cambia entre vivo y reproducción en 0, 1, 0 y 0 preguntas (de 200). Que la diferencia
crezca con escrituras mayores es plausible, pero no está medido. Por eso la puerta lo mide (§27.2) y no lo da por
supuesto.

### 27.1 El régimen: qué tiene que coincidir

La puerta vale para una **clave de régimen**. Si cambia cualquiera de sus partes, hay que pasarla otra vez:

| parte | por qué cambia la validez |
|---|---|
| familia de tareas y su objetivo (qué margen, entre qué respuestas) | el gradiente y la curvatura son de cada tarea; sin un objetivo escalar no hay sustituto |
| distribución de las tareas (natural o enriquecida cerca del umbral, `--enrich`) | el acierto de signo importa donde hay preguntas cerca del umbral |
| conductos: capas, aristas, κ, β, saturación, cota de la ganancia | fijan el tamaño de las escrituras, y la linealización depende de él |
| clase de cabeza (cable, cabezas con `Generator`, p de entradas) | la no linealidad de la cabeza entra en la escritura |
| radio de validez: la distancia máxima a los códigos propios que se ha medido | la búsqueda se aleja; fuera de lo medido no hay garantía |
| versión del código del sustituto y de los conductos (hash de `surrogate_kernel.py`, `host_link.py`) | un cambio de semántica invalida lo medido |

### 27.2 Qué mide

**Tareas:**
- 100 preguntas (50 escenas en pareja cuando la familia es en pareja) de la partición de búsqueda, en un tramo de índices
  que la búsqueda no usa;
- con la misma distribución que tendrá la búsqueda (enriquecida si ella lo está);
- nunca de la partición reservada (`confirmation`), que queda intacta para el juez (Y5).

**Candidatos** (≥ 16):
- el cable;
- las cabezas con sus códigos propios;
- perturbaciones aleatorias de los códigos a tres radios: σ de la búsqueda, 3σ y el radio de validez que se quiere
  declarar;
- en una puerta de salida, los ganadores (§27.4).

**Comparaciones:**

| comparación | qué comprueba | umbral propuesto |
|---|---|---|
| sustituto frente a reproducción exacta, por tarea y candidato | la linealización | r ≥ 0,95 |
| pendiente de esa recta (magnitud) | que no infle ni encoja el efecto | entre 0,8 y 1,25 |
| reproducción exacta frente a en vivo (subconjunto de 20 preguntas) | el bucle abierto: que leer al Qwen ya perturbado no cuente | r ≥ 0,98 |
| orden de los candidatos por su fitness media (sustituto frente a exacto) | que la selección elija lo mismo | Spearman ≥ 0,9, y el mejor del sustituto entre los 2 mejores de lo exacto |
| signo de la decisión, 1[m₀ + desplazamiento > 0], en las celdas cercanas al umbral (\|m₀\| < 2 × el mayor desplazamiento exacto medido) | lo que paga la fitness por cruces | acierto ≥ 95 % |

- Los umbrales son propuestas. Lo medido en §20, §22 y §26 queda holgadamente por encima: r 0,986–0,997, signos
  200/200 y 24/24, Spearman 1.
- Según la fitness que vaya a usar la búsqueda, la puerta exige unas filas u otras:
  - **media o equilibrada:** linealización, magnitud, bucle abierto y orden;
  - **por cruces:** además, el signo cerca del umbral.

### 27.3 El veredicto

- **Pasa:** todas las filas exigidas cumplen.
- **Falla:** alguna fila exigida no cumple. Pierde respaldo usar el sustituto para ordenar candidatos en ese régimen,
  y la búsqueda con sustituto no arranca. El juicio exacto (vivo) sigue siendo evidencia válida: el veredicto es del
  sustituto, no del experimento (§27.7). El informe dice qué fila falló y con qué valor.
- **Sin potencia** (Y4). Hay dos casos:
  - **Para medir el signo:** menos de 30 celdas cercanas al umbral. En la búsqueda, la fitness por cruces no se puede
    usar en ese régimen; la media sí, si sus filas pasan.
  - **Para el juez:** se cuentan las preguntas reservadas que el mayor desplazamiento medido podría cruzar, es decir las
    de \|m₀\| menor que ese desplazamiento, contando sólo m₀ del huésped solo, que no es un dato de selección. Si son
    menos de 10, el juez no puede decidir sobre rescates y daños y se avisa antes de gastar. En §26 este aviso habría
    salido antes de los 15 minutos del juez: sólo 3 preguntas reservadas con \|m₀\| < 0,1.

La puerta queda escrita en `runs/<puerta>/gate.json`, con la clave, las métricas, el veredicto, la fecha y los hashes.
Una puerta aprobada se reutiliza mientras la clave coincida.

### 27.4 Durante y después de la búsqueda

- **Radio.** La búsqueda conoce el radio de validez de su puerta. Si el centro de la búsqueda se aleja más que eso de los
  códigos propios, se detiene y lo dice. No se recorta en silencio.
- **Puerta de salida.** Al terminar, los ganadores pasan la misma comparación en las tareas de la puerta. Las
  comprobaciones que el juez ya hace en las reservadas pasan a ser parte del veredicto del run, no un informe aparte:
  signos del ganador, orden de los 8 candidatos, sustituto frente a reproducción exacta. Si fallan, el resultado del run
  queda marcado como no válido para decidir, aunque el juez exacto haya corrido.
- **La generación libre** no la cubre el sustituto: cambia el camino de tokens. Siempre la juzga lo exacto.

### 27.5 Lo que habría que construir (no se toca código hasta validar)

- `tools/surrogate_gate.py <out> --family ... --conduits <run P0> [--enrich N] [--fitness mean|crossing] [--radius r]`:
  - calcula la clave;
  - corre las comparaciones con el ejecutor exacto por lotes y el kernel;
  - escribe `gate.json`.

  Coste estimado: unos minutos (100 preguntas × ~16 candidatos en reproducción exacta, más 20 en vivo).
- `host_p2a.py` y `host_p2a_pairs.py` exigen `--gate <dir>`. Comprueban que la clave coincida y que el veredicto valga
  para su fitness, vigilan el radio y escriben la puerta de salida en su resultado.
- Tests:
  - una clave distinta se rechaza;
  - un régimen sintético con β grande, donde la linealización se rompe, falla;
  - pocas celdas cerca del umbral dan "sin potencia";
  - una puerta aprobada se reutiliza sin volver a correr.

### 27.6 Preguntas para validar

1. **Umbrales:** ¿valen los de la tabla, o se prefieren más estrictos?
2. **¿Se permite saltarse la puerta?** Opción: `--ungated` para explorar, con el run marcado como no válido para
   decidir. La alternativa es no permitirlo nunca.
3. **Radio de validez:** ¿se declara a mano en la puerta, o la puerta lo busca sola, ampliando el radio hasta que una fila
   falle?

### 27.7 Octava revisión externa, conciliada: que la evolución pueda descubrir a quien aprovecha su efecto (01/12/2026)

**Comprobado en el código y los JSON:**

- **Qué percibe un individuo y cuándo** (`host_link.Conduits.perturb`).
  - En la llamada de una capa, la cabeza lee dos cosas: la `z` de su fila de Qwen y lo que le acaba de llegar por los
    conductos. Con eso decide qué envía y con qué ganancia escribe. Sólo después se aplica la escritura.
  - En esa misma llamada no ve la consecuencia de lo que va a escribir. Sí ve la de escrituras anteriores cuando
    llegan a una activación que la colonia lee después: otra capa del mismo token o tokens siguientes. Es una
    causalidad local y con demora, coherente con la física buscada.
  - En reproducción y en el sustituto, la dinámica interna de los conductos se conserva: siguen recibiendo y
    retransmitiendo. Lo único abierto es el trayecto colonia → activaciones de Qwen → nueva lectura de la colonia.
- **En P2a no hay energía por la tarea.**
  - El juez corre con `pay=False`; quien usa la aptitud es la estrategia evolutiva externa, para mover los códigos.
  - Corrijo lo que dije en la conversación ("el resultado les llega como energía entre generaciones"): eso es el
    diseño del ecosistema, no lo que hace P2a.
  - Son tres mecanismos distintos:
    1. observar una consecuencia local (en vivo, sí);
    2. seleccionar un genoma (la ES, con el sustituto);
    3. cobrar energía por mantener una conexión (pendiente: es el experimento de simbiosis).
- **Cambios de signo entre vivo y reproducción:** 0, 1, 0 y 0 preguntas en los cuatro juicios. Para estas ganadoras,
  estas tareas y esta intensidad, el bucle abierto ha sido una aproximación razonable. Lo que los datos no dicen es
  cuánto valdría la realimentación para candidatos que la búsqueda nunca eligió.
- **Matiz a §26.**
  - De las 24 preguntas con |m₀| < 0,5, Qwen solo estaba en el lado incorrecto en 13. En 6 de ellas, la ganadora movió
    el margen hacia la respuesta correcta, pero ninguna llegó a cruzar.
  - Frente al cable: 21 preguntas cercanas, 11 incorrectas, 5 mejoradas, ninguna cruzada.
  - Por tanto hubo corrección parcial de algunos errores, que no llegó a convertirse en rescates. Eso pesa en la decisión
    entre investigar la dirección de la señal, su magnitud o ambas.
  - **Pero 6 de 13 es lo que daría el azar** (prueba de signo, p 0,71). Comprobado sobre todas las preguntas:

    | dónde estaba Qwen solo | n | la ganadora empuja hacia la respuesta correcta | p (signo, una cola) |
    |---|---|---|---|
    | equivocado, cerca del umbral | 13 | 6 | 0,71 |
    | acertando, cerca del umbral | 11 | 6 | 0,50 |
    | equivocado, todas | 90 | 41 (46 %) | 0,83 |
    | acertando, todas | 110 | 72 (65 %) | < 0,01 |

    Frente al cable el patrón es el mismo: 39/90 y 66/110. La ganadora empuja hacia lo correcto cuando Qwen ya acierta,
    y no cuando falla. Es la amplificación de §24, más débil, no una corrección. Las 6 preguntas no son un indicio de
    que la colonia corrija errores; para eso tendría que superar el 50 % en las preguntas que Qwen falla.

**Lo que se añade a §27:**

1. **El veredicto de la puerta es del sustituto** (§27.3, ya cambiado). Para la fitness por cruces, la puerta mide
   también cuántos rescates y daños exactos (en vivo frente al cable) recupera el sustituto. Un 95 % de acuerdo en el
   signo puede coexistir con perder todos los cruces si casi ninguna decisión cambia. Fila nueva: de los cruces exactos,
   cuántos predice el sustituto, y cuántos cruces predice que no ocurren. Se exige un mínimo de cruces exactos para
   tener potencia.
2. **Selección periódica en vivo, con dos vías de entrada.**
   - Cada N generaciones se evalúan en vivo, con el ejecutor exacto y en tareas de búsqueda (nunca en las reservadas):
     - **los k mejores del sustituto;**
     - **una muestra de los descartados**, estratificada para cubrir comportamientos distintos (por ejemplo, por
       rangos de fitness del sustituto y por distancia al centro).
   - Lo medido en vivo decide quién se conserva y desde quién sigue la búsqueda: el centro de la ES puede moverse a un
     candidato que destaque en vivo.
   - Un candidato que mejora en vivo entra en un **archivo en vivo**, y sus descendientes se evalúan en vivo en las
     revisiones siguientes. Sin eso, el filtro del sustituto lo volvería a eliminar en la generación siguiente.
3. **Medir el valor de reaccionar.**
   - Para cada genoma evaluado en vivo, y en la misma escena, se registran la **aptitud en vivo** y la diferencia
     **aptitud en vivo − aptitud en reproducción exacta**.
   - Interesan los candidatos cuya ventaja en vivo se repita en escenas nuevas y que además ayuden al huésped. Una
     diferencia grande también puede salir de que la reproducción funcione especialmente mal, y eso no es reaccionar.
   - El sustituto en lazo cerrado sólo se construye cuando esas evaluaciones encuentren ventajas repetibles que el
     sustituto abierto ordene mal.

**Lectura.** No hace falta dar más información a los individuos: en vivo ya tienen acceso causal local al huésped. Lo que
falta es que la evolución pueda descubrir y conservar a quien aprovecha esa información.

**Lo que habría que construir, además de §27.5:**
- en `host_p2a_pairs.py`, `--live-every N --live-top k --live-sample m`, el archivo en vivo y el registro de vivo y de
  vivo − reproducción por genoma;
- en `surrogate_gate.py`, la fila de cruces recuperados.

Coste: k + m candidatos × las preguntas de una revisión × el ejecutor exacto (unos 0,045 s por configuración y tarea en
lotes). Con k = 4, m = 4 y 100 preguntas cada 10 generaciones, son unos 40 s por revisión. Sigue sin tocarse código
hasta validar.

**Preguntas para validar** (se suman a §27.6):

4. ¿Valen k = 4, m = 4 y una revisión cada 10 generaciones?
5. ¿Puede lo medido en vivo mover el centro de la ES directamente, o sólo decidir qué se conserva en el archivo?


## 28. Novena revisión externa, conciliada: ¿se puede ayudar desde donde vive la colonia, y se puede saber cuándo? (propuesta, 01/12/2026, pendiente de validar)

**Lo que la revisión separa, y se acepta:**

- **Dos mitades de la reciprocidad.**
  - P2a congela la organización y busca códigos con una ES externa; el juez corre con `pay=False`. Prueba si una
    colonia dada puede ayudar a Qwen.
  - No prueba si ayudar a Qwen permite a la colonia mantener una conexión que de otro modo perdería. Esa mitad sigue
    pendiente en la línea de colonias. En la de parásitos sí hubo pago del huésped (SPEC-ECOSISTEMA-PARASITOS).
- **La sospecha principal: el anillo está bien situado para comer, quizá no para ayudar.**
  - El anillo y sus conductos se eligieron por un fenómeno ecológico real: abrir la ruta abastecía al núcleo.
  - Nada en ese criterio exigía que el origen leyera información útil para las tablas, ni que el destino fuera un sitio
    desde el que Qwen pudiera corregir una respuesta. Son dos propiedades independientes, que hemos esperado encontrar
    en la misma ruta.
  - Los datos encajan:
    - en P0b, la conductancia explica el desplazamiento (r 0,998);
    - en P2a, las cabezas mueven el margen y amplifican lo que Qwen ya prefiere (§27.7: 72/110 hacia lo correcto
      cuando acierta, 41/90 cuando falla);
    - los cruces de la búsqueda enriquecida no se trasladan a preguntas nuevas.
- **Por eso, antes de más población, más profundidad de cabezas o más generaciones,** se calibra el mundo, como cuando
  una cadena guionizada comprobó que la energía podía llegar al núcleo (SPEC-COLONIA-EN-RED, roles de referencia)
  antes de pedir a la evolución que la descubriera.

**Compatibilidad con "aprendizaje sólo de fuentes propias".** El oráculo y la sonda de §28.1–§28.2 son instrumentos del
operador para calibrar el mundo, como EP0. Nunca entran en la selección, en la energía ni en lo que percibe la colonia.
Establecen qué es físicamente posible. Lo que la colonia aprenda sigue saliendo sólo del veredicto del mundo.

### 28.1 C1 · ¿Se puede corregir desde ahí? (el oráculo restringido)

**El oráculo restringido.** En preguntas de desarrollo que Qwen solo falla, un oráculo conoce la respuesta correcta y
optimiza una escritura que sólo puede usar lo que la colonia tiene a su alcance:
- las neuronas de destino de los conductos;
- los tokens en que escriben;
- la misma cota por capa y token (β‖h‖).

Los rescates se confirman con Qwen exacto. Parte de EP0 (`parasite_world/oracle.py`), que optimizaba todo el vector de
`down_proj` en todas las posiciones y rescataba las 21 tareas falladas con cualquier β. Aquí se restringe el espacio de
escritura.

**Tres niveles de restricción**, para saber qué limita si falla:

| nivel | qué puede elegir el oráculo | si falla aquí, lo que limita es… |
|---|---|---|
| R0 | todo el vector de `down_proj` en las capas de la colonia (EP0) | la tarea o la cota |
| R1 | un valor libre por (neurona de destino, token), dentro de la cota | el emplazamiento: qué neuronas toca la ruta |
| R2 | la estructura de la colonia: un envío por (origen, token), que se reparte a sus destinos por los conductos, y una ganancia en [0, 2] por destino. La ganancia no puede cambiar el signo | el actuador: cómo está cableada la ruta |

**Primero, a primer orden y gratis.** Con la traza de cada pregunta (los `g` de §20 en las neuronas que tocan los
conductos), el mayor desplazamiento alcanzable en R1 tiene forma cerrada: la cota por el gradiente restringido, en la
norma dual. Basta un recorrido para saber en cuántas preguntas falladas el cruce está al alcance físicamente, antes de
optimizar nada. En R2, a primer orden es un problema pequeño de optimización por pregunta.

**Después, la confirmación exacta.** Optimización por gradiente en R1 y R2, como `oracle.py`, sobre unas 100 preguntas
falladas de desarrollo, con rescates confirmados por decodificación exacta. Control: ruido de la misma norma en las
mismas neuronas.

**Qué decide.** Si incluso conociendo la respuesta apenas hay rescates en R1, hay que cambiar de tarea, de emplazamiento
o de actuador antes de seguir evolucionando cabezas. Si R1 rescata y R2 no, el límite es el cableado: un envío común con
ganancia sin signo.

### 28.2 C2 · ¿Se puede saber qué hacer desde ahí? (la sonda de las lecturas locales)

**La sonda.** En las preguntas que C1 declara corregibles, se pregunta si lo que la colonia lee de verdad antes de
escribir permite elegir una intervención útil en escenas nuevas. Lo que lee la colonia es:
- la `z` de sus neuronas de origen en los tokens ya leídos;
- lo que llega por los conductos.

**Cómo se mide.**
- Se ajusta una sonda simple (lineal) en escenas de desarrollo, que predice desde esas lecturas la escritura del
  oráculo (al menos su signo por origen y token), y se prueba en escenas nuevas.
- Comparaciones:
  - una regla que sólo amplifica la preferencia del huésped: empujar hacia lo que Qwen solo ya prefiere;
  - las mismas lecturas intercambiadas entre escenas (escenas en pareja de §23, misma familia y mismo orden).
- La medida final son los rescates menos los daños en Qwen exacto, aplicando la escritura que elige la sonda.

**Qué decide.**

| C1 | C2 | lectura |
|---|---|---|
| no | — | cambiar de tarea, de emplazamiento o de actuador |
| sí | no | el destino permite corregir, pero las lecturas locales no orientan: cambiar el origen de la ruta, darle memoria o cambiar la tarea |
| sí | sí | la física lo permite y la información está: los sospechosos pasan a ser la selección y el crédito (§27, y la reciprocidad de §28.4) |

### 28.3 Una tarea más cercana al servicio: memoria con demora controlada

**La tarea.** Una familia nueva:
- al principio, una asignación aleatoria de claves a valores;
- después, distractores de longitud controlada;
- al final, la consulta de una clave.

La asignación y la clave varían en cada escena.

**Calibración.** En desarrollo se ajusta la demora hasta una región en la que Qwen solo a veces recupera el dato y a
veces lo pierde. C1 y C2 se pasan también aquí: que una ruta local tenga señal al principio y capacidad de influir al
final.

**El servicio que ofrece a la colonia.** Conservar o retransmitir una distinción que estuvo presente y vuelve a ser útil
después.

**La intervención que lo hace revelador.** Cortar el conducto sólo durante la demora, manteniendo los cuerpos y
devolviendo la escritura para la respuesta.
- Si la mejora desaparece al cortar ese tramo y vuelve con la ruta intacta, mantener la conexión durante un intervalo
  cumple una función para el huésped. Eso es más fuerte que "la perturbación cambia logits".
- Hace falta un corte por ventana de tokens en `Conduits`, que hoy no existe: los cortes actuales son de aristas para
  toda la tarea.

Las tablas del valor archivado quedan como prueba de transferencia.

### 28.4 Después: cerrar el circuito económico (la segunda mitad)

Sólo cuando haya una oportunidad de cooperación demostrablemente accesible (C1 y C2 en sí), sobre una sola conexión que
pueda variar:
- la aportación mejora a Qwen en tareas nuevas (rescates menos daños, frente al cable);
- el retorno contingente a esa mejora permite conservar o reconstruir la conexión más que el mismo pago desacoplado: la
  misma energía total, entregada sin relación con la ayuda.

No se exigen todavía varias colonias ni núcleos especializados. **Una sola ruta que preste un servicio identificable y
persista gracias a él ya sería el primer resultado de simbiosis** de la visión del usuario.

### 28.5 Orden y relación con §27

1. **C1 a primer orden** con el sustituto, sobre las trazas que ya hay (tablas, emplazamiento actual): minutos.
2. **C1 exacto** en R1 y R2. Si da "no", se repiten 1 y 2 con la tarea de memoria antes de tocar nada más.
3. **C2** en lo corregible.
4. **Según la tabla de §28.2:** cambiar el emplazamiento o la tarea, o pasar a la selección en vivo de §27 y a §28.4.

La puerta de §27 y la selección en vivo siguen siendo válidas, pero dejan de ser lo urgente: si C1 da "no" en este
emplazamiento, buscar mejores cabezas ahí no tiene objeto. No se toca código hasta validar.

**Lo que habría que construir:**
- `tools/host_c1.py`: el alcance a primer orden desde las trazas, y el oráculo restringido R1/R2 a partir de
  `oracle.Channel` con máscara de neuronas y tokens;
- `tools/host_c2.py`: la sonda, sus comparaciones y la aplicación exacta;
- más adelante, la familia de memoria con demora en `parasite_world/tasks.py` (sin tocar las familias existentes) y el
  corte por ventana de tokens en `Conduits`.

**Preguntas para validar:**

6. ¿Este orden (C1 → C2 → tarea de memoria → reciprocidad) va antes que construir §27?
7. ¿Los tres niveles R0/R1/R2 del oráculo, o sólo R1 y R2?
8. ¿La sonda de C2, lineal y con la escritura del oráculo como objetivo, o un objetivo más simple, como el signo del
   empuje útil por pregunta?

### 28.6 C1 a primer orden: resultado (01/12/2026)

`runs/colony-host-c1` (`tools/host_c1.py`): 400 preguntas de desarrollo (`life`, archivedp4/p8), con β 0,05, κ 101 y
S 3. La ruta tiene 15 orígenes y 27 destinos (por capa 0, 8, 1, 8, 3, 2, 2, 2, 1, 0, 0). Qwen solo falla 174 preguntas;
la mediana del |margen| es 1,78.

| nivel (primer orden) | falladas alcanzables | acertadas estropeables | mediana del alcance | margen por recuperar / alcance (falladas, mediana) |
|---|---|---|---|---|
| R0: cualquier vector (EP0) | 174/174 | 226/226 | 437 | 0,00 |
| R1: los 27 destinos, valor libre | 172/174 | 222/226 | 6,15 | 0,25 |
| R1 con destinos al azar (mediana de 5) | 172/174 | 223/226 | 6,23 | 0,25 |
| R1 con la norma que escribe el cable | 125/174 | 145/226 | 2,42 | 0,64 |
| **R2: el cableado de la colonia** | **157/174** | 183/226 | 3,34 | 0,45 |
| referencia: el cable (sustituto) | 2 rescatadas | 4 dañadas | \|desplazamiento\| 0,077 | |
| referencia: cabezas con códigos propios | 3 | 3 | 0,102 | |
| referencia: la ganadora de §26 | 7 | 3 | 0,134 | |

El óptimo de R2 nunca queda por debajo del desplazamiento de una referencia (0 de 400): la optimización encuentra al
menos lo que ya hacen el cable y las cabezas.

**Lectura (a primer orden, sin confirmar en Qwen):**

- **El cableado actual tiene palanca de sobra.** Con envíos y ganancias elegidos token a token conociendo la respuesta,
  la ruta real alcanzaría 157 de las 174 falladas. Lo que hace la colonia mueve el margen unas 25–40 veces menos que
  ese óptimo (0,08–0,13 frente a 3,3).
- **El límite no es el cableado** (R2 ≈ R1 en alcance útil), **ni el emplazamiento** (destinos al azar ≈ los del
  anillo), **ni la magnitud** (incluso con la norma que ya escribe el cable, la mejor dirección alcanzaría 125/174). Es
  la **dirección**: saber qué empujar en cada token. Eso es justo lo que pregunta C2.
- **Corregido en §29.3:** los alcances incluyen escrituras en los tokens de las tablas, hechas sabiendo ya la
  pregunta, lo que ninguna colonia causal puede hacer. "El límite es la dirección" queda pendiente del desglose por
  ventanas causales (§29.4).
- **Cautela grande:** son alcances de 2–6 logits, muy por encima del régimen en que se validó el sustituto
  (desplazamientos de 0,1–0,5). La linealización puede sobreestimar mucho. Hasta el paso exacto, esto es una cota
  optimista, no un resultado.

**Siguiente (§28.5, paso 2): C1 exacto.**
1. Aplicar en Qwen, tal cual, la escritura óptima de R2 a primer orden (los envíos y ganancias del óptimo, en bucle
   abierto) y contar los rescates por decodificación exacta. Es barato: un forward por pregunta.
2. Refinar por gradiente en Qwen exacto (como `oracle.py`) con la misma restricción R2, y R1 como contraste.
3. Control: ruido de la misma norma en los mismos destinos.

Si los rescates exactos se acercan a los de primer orden, la física lo permite y C2 pasa a ser la pregunta.

**`host_c1.py` en lote (01/12).** R2 se optimiza con un solo Adam para todas las preguntas, rellenadas a la misma
longitud (el objetivo es separable, así que coordenada a coordenada es lo mismo que una a una). El cable se recorre en
lote sobre la unión de orígenes y destinos, en coma flotante en lugar del punto fijo de `Conduits`.
- **Tiempo:** de 1 179 s a 86 s. De esos 86 s, 40 son cargar el modelo y 44 las trazas de Qwen; el cable y R2 juntos
  tardan unos 2 s.
- **Mismo resultado** (`runs/colony-host-c1-fast` frente a `runs/colony-host-c1`):
  - R0, R1, márgenes y referencias, idénticos;
  - la norma del cable, a 2·10⁻⁷ en relativo;
  - el óptimo de R2, a 10⁻³ en relativo (otra semilla de la optimización);
  - todos los recuentos de la tabla, iguales.

## 29. Décima revisión externa (auditoría completa), conciliada con la hoja de ruta (01/12/2026)

Una revisión de toda la spec, el acoplamiento, el huésped y los lanzadores. Cada afirmación se ha comprobado contra el
código y los datos antes de aceptarla. Las cifras de este apartado son nuestras.

### 29.1 El hallazgo central: A y B escalan los logits sin leer nada

**La tesis de la revisión.** Las cabezas buscadas se comportan como un inyector casi constante: send ≈ ±S y ganancia ≈ 2,
fijados por el sesgo y por las entradas congeladas. Un vector así, escalado sólo por β‖h‖, acaba multiplicando los
logits por (1 + α). Eso empuja +α|m₀| cuando Qwen acierta y −α|m₀| cuando falla: amplifica sin leer z, nunca cruza el
cero, y B no gana a A porque para emitir un vector constante sobran 64 parámetros.

**Lo comprobado:**

| run | ganadora frente a | r(m₀, desplazamiento) | pendiente α | DE residual | contraste de escena: \|media\| (DE) |
|---|---|---|---|---|---|
| en pareja, A | huésped solo / cable | 0,68 / 0,60 | 0,073 / 0,059 | 0,23 | 0,0019 (0,020) |
| en pareja, B | huésped solo / cable | 0,75 / 0,69 | 0,083 / 0,069 | 0,21 | 0,0002 (0,015) |
| cruces, A (§26) | huésped solo / cable | 0,31 / 0,15 | 0,025 / 0,012 | 0,21–0,24 | 0,0002 (0,014) |

- **La fenomenología se confirma.** Con las fitness media y equilibrada, la ganadora multiplica el margen por
  ≈ 1,06–1,08. Lo que lee de la escena apenas cuenta: cambiar toda su entrada por la de otra escena mueve el margen
  0,014–0,020 de DE, frente a 0,29–0,32 de DE del desplazamiento.
- **Con la fitness por cruces casi desaparece el escalado** (α 0,012 frente al cable). Queda un desplazamiento que
  depende de la pregunta (DE ≈ 0,23) pero no de lo leído. Encaja con §27.7: 72/110 hacia lo correcto cuando Qwen
  acierta, 41/90 cuando falla.
- **El mecanismo concreto no está medido.** Que los envíos se saturen, y que el vector constante alinee la escritura
  con −E[h] para bajar la temperatura vía la RMSNorm, es plausible, pero no está comprobado. Además, las escrituras
  están en la entrada de `down_proj` de capas tempranas, y el argumento radial vale en la norma final. Se comprueba
  con dos diagnósticos baratos (§29.4):
  1. la dispersión de send y de la ganancia de las ganadoras entre preguntas y tokens;
  2. la escritura media de la ganadora, inyectada como vector constante en Qwen exacto: ¿reproduce el desplazamiento?

### 29.2 Cuellos de botella físicos

- **El "anillo" es, de hecho, una cadena descendente.** Medido en el estado de P0 (t₀ 6 000 + Δ 1 000, τ 200):
  - 16 conductos suben (capa l → l+1, mismo token), con k total 0,018, casi todos ≤ 0,005;
  - 19 bajan (l → l−1, token siguiente), con k total 0,093; la cadena 8 → 7 → 6 → 5 → 4 → 3 → 2 lleva k 0,012–0,019
    por salto.

  Sin atajos fuertes dentro del token ni bucles cerrados, la señal sólo baja, con un token de retardo por salto.
  - §5 proponía τ = un periodo (2 000).
  - §12 eligió 200 para que los conductos de la copia cortada se apagasen dentro de los Δ. Fue una decisión de
    medida de P0, y aquí cuesta la mitad ascendente.
- **Geometría.** La ruta toca 27 neuronas de las 53 504 de sus 11 capas. Encaja con R0/R1 ≈ 71 en C1, y con que los
  destinos al azar den lo mismo que los del anillo (§28.6): esas neuronas no son especiales.
- **Escala de la tarea.** Qwen se equivoca con confianza (mediana \|m₀\| 1,5–1,8) y la colonia mueve 0,08–0,14.
  Confirmado (§26, §28.6).
- **Actuador.** La ganancia no tiene signo, en (0, 2), y cada origen emite un único escalar a todas sus salidas.
  Confirmado (`host_link.py`).
- **La ventana causal es muy corta.** En `archivedp4/p8` la pregunta ocupa los últimos 16 tokens. La tabla pedida
  (`current` o `archived`, un solo token cada una) aparece 9 tokens antes del final. Una cadena descendente de 5
  saltos tiene un token de retardo por salto: le quedan unos pocos tokens para actuar con la información decisiva.

### 29.3 Errores en el código: veredicto

| # | afirmación | veredicto | gravedad |
|---|---|---|---|
| 1 | `argsort().argsort()` rompe los empates con sesgo en la ES | **Confirmado.** En CUDA el orden de los empates no es estable, pero sí sistemático: con los 32 candidatos empatados, la diferencia media de rangos +ε/−ε es **+0,516** (la revisión decía −0,516; el signo da igual, el sesgo existe). Con dos cubos de empate, las diferencias son ±0,10–0,23 sin señal. Afecta a las búsquedas con fitness por cruces (§25–§26): más ruido y deriva en la búsqueda. No afecta a los juicios exactos en las reservadas. | alta para la ES |
| 2 | θ no se proyecta a la caja del `clamp(-1, 1)` | **Parcial.** \|θ\| máximo 1,04–1,81 en los cuatro runs, no ±3–5. Algunas coordenadas de algunos individuos quedan saturadas, no una deriva masiva. Proyectar es barato y correcto. | media |
| 3 | C1 suma escrituras en todos los tokens, también antes de que exista la pregunta | **Confirmado, y cambia la lectura de §28.6.** Las tablas (~60–115 tokens) van antes de la clave y de la tabla pedida. El óptimo por pregunta escribe ahí sabiendo lo que se preguntará, y ninguna colonia causal puede. | **crítica para C1** |
| 4 | `CompactSurrogate` no filtra las aristas fuera de `layers` | **Confirmado en el código.** Hoy es latente (capas 0–10 cubren el hábitat); fallaría al cambiar de capas. | latente |
| 5 | emparejamiento frágil en `stream`; desalineación de donantes | **Latente.** Con `start` impar o un número impar de escenas por familia, una escena se queda huérfana; nuestros runs usaron valores pares. `current` y `archived` son un token cada uno (comprobado: los pares tienen la misma longitud, desplazamiento 0). El gemelo de instrucción tiene los mismos dos valores y el mismo `kc`. Sólo el donante de otra escena puede diferir en `kc` (12 % de preguntas con decena compartida): un token de desalineación en el contraste de escena. | menor |
| 6 | log del enriquecido; evaluación repetida ×4; `way` sin máscara `valid` en `world.py`; cabecera de la spec | Log: confirmado, imprime el máximo de las dos preguntas. Evaluación ×4 de 33 copias: confirmado, sólo coste. `way`: plausible, por comprobar al arreglarlo; `conduits()` filtra `valid`, así que no toca resultados. Cabecera: confirmada. | menor |

**Corrección a §28.6.** "El límite es la dirección" no se puede afirmar todavía. Los alcances de R1/R2 incluyen
escrituras en los tokens de las tablas, hechas sabiendo ya la pregunta. Hasta desglosar por ventanas causales (§29.4),
el 157/174 es una cota no causal. Lo que sí se mantiene es que el emplazamiento del anillo no es especial: destinos al
azar dan lo mismo.

### 29.4 Lo que se acepta, y cómo entra en la hoja de ruta

1. **C1 ampliado, en un solo run, con la misma traza y sin forwards extra:**
   - **Ventanas temporales:** R0, R1, R1 al azar y R2 sobre todos los tokens (cota no causal), desde la clave (`k{q}`
     de la pregunta), desde la tabla pedida, y sólo el último token.
   - **R2 con ganancia con signo** (−2, 2) frente a la actual (0, 2).
   - **Perfil de ‖g_l‖ por capa en las 24 capas** de Qwen, con unas 20 preguntas: ¿vive la decisión en capas que la
     colonia no alcanza (12–22)?
   - **Saturación de las ganadoras:** la dispersión de send y de la ganancia, y la inyección constante de §29.1.
   - **Estados de colonia alternativos** con conductos vivos en los dos sentidos (τ = 2 000 o una ventana con k
     ascendente apreciable). C1 sobre esos estados dice si el anillo bidireccional abre la ventana causal: atajos
     dentro del token y bucles l ↔ l+1.
2. **C2 directo y diferenciable** (sustituye a la sonda de la escritura del oráculo; responde a la pregunta 8):
   - Sobre el sustituto compacto, en PyTorch con gradiente: se optimizan por gradiente los códigos de las cabezas (A y
     B, con ganancia sin signo y con signo) en trazas de desarrollo, y se miden rescates menos daños en escenas nuevas.
     Los ganadores se confirman en Qwen exacto.
   - Es **causal por construcción:** las cabezas leen z hasta t.
   - Apunta al objetivo del huésped, no a una solución concreta del oráculo, que no es única y puede depender de la
     parte no causal.
   - Es un diagnóstico de existencia del operador, como EP0: los códigos encontrados por gradiente nunca siembran la
     colonia ni entran en su selección ni en su energía.
   - Lectura:
     - si ni con gradiente exacto aparecen rescates que se generalicen, las lecturas de esas neuronas o la arquitectura
       de la cabeza no bastan, y no tiene sentido afinar la ES ni construir §27;
     - si aparecen, hay existencia en el espacio de genomas, y se sabe qué tiene que encontrar la evolución.
   - Hace falta una versión diferenciable del sustituto con cabezas (la de Triton no lo es), a partir de `Wiring` de
     `host_c1.py` y de `Generator.forward`. Hay que comprobar que es diferenciable respecto al código.
3. **Fitness suave para buscar:** φ(m) = σ(m/τ) − σ(m_cable/τ), con τ ≈ 0,3–0,5, para la ES y para C2.
   - No tiene empates.
   - Su derivada cae como e^{−\|m₀\|/τ}: pesa unas 100 veces menos en preguntas seguras (\|m₀\| 1,5) que cerca del
     umbral, así que no premia la amplificación.
   - Es simétrica alrededor de 0.
   - El juez sigue siendo exacto: rescates y daños, 1[m > 0].
4. **La tarea de memoria (§28.3), redefinida:**
   - 1–2 bits de estado al principio, no ocho pares clave-valor: un modo binario, o una clave con 2–4 valores posibles;
   - distractores de longitud ajustable;
   - demora calibrada para que Qwen acierte un 50–70 %, con mediana \|m₀\| ≈ 0,2–0,5;
   - **requisito topológico:** si el distractor dura 30–80 tokens, una cadena descendente olvida en ~5. Hace falta un
     bucle vivo l ↔ l+1 (punto 1, estados alternativos) para que la señal reverbere. Entonces el corte sólo durante
     la demora es una prueba causal limpia.
5. **Reciprocidad (§28.4): pago localizado.** Si el pago de Qwen se reparte por igual a toda la colonia, un conducto
   útil sin comida en su extremo sigue con flujo neto ~0 y se apaga. La energía pagada tiene que entrar en el extremo
   que escribió o leyó, de modo que cree un gradiente que sostenga el conducto útil. El control es el mismo pago,
   entregado sin relación con la ayuda.
6. **Arreglos de código** (§29.3): 1, 2 y 4 con tests; la comprobación de pares en 5; los menores de 6, el de `way`
   comprobándolo antes; la cabecera.

**Lo que se matiza de la revisión:**
- el mecanismo exacto del escalado está por medir (§29.1);
- la deriva de θ es mucho menor de lo que temía la revisión;
- el sesgo de empates tiene el signo contrario, pero es igual de real;
- C1 ya había corrido. Lo que corrige no es un resultado futuro sino la lectura de §28.6.

### 29.5 Respuestas a las preguntas abiertas (propuesta, a validar)

- **6 (orden):** sí, C1 → C2 → memoria antes de §27. Si C1 causal o C2 dicen que no, §27 optimizaría en vacío.
- **7 (niveles de C1):** los tres, más R2 con signo, las ventanas causales y el perfil por capas.
- **8 (C2):** directo sobre el objetivo del huésped, con cabezas diferenciables entrenadas con φ y una sonda lineal como
  contraste; no la escritura del oráculo.
- **1–5 (§27, cuando C1 y C2 den que sí):**
  - se mantienen los umbrales de §27.2 y los cruces recuperados de §27.7;
  - `--ungated` sólo marcando el JSON como exploratorio, nunca en runs de decisión;
  - en la selección en vivo (k = 4, m = 4, cada 10 generaciones), el archivo en vivo actúa como elitismo y
    conservación. Si el centro salta a otro candidato, se reinician los momentos de Adam.

### 29.6 Hoja de ruta, en orden

1. **Arreglos** (§29.3: 1, 2, 4, comprobaciones de 5 y 6) con sus tests. No necesita GPU, salvo los tests.
2. **C1 ampliado** (§29.4.1) sobre el estado de P0 y sobre uno o dos estados bidireccionales. Unos minutos con
   `host_c1.py` en lote.
3. **C1 exacto en la ventana causal:** el óptimo causal de R2, aplicado en Qwen; después refinado por gradiente; con
   control de ruido.
4. **C2 directo** (§29.4.2), con la fitness suave.
5. **Tarea de memoria** de 1–2 bits con un estado bidireccional, y el corte por ventana (§29.4.4).
6. **Reciprocidad con pago localizado** (§29.4.5).
7. **§27** (puerta y selección en vivo), sólo si 2–4 dicen que sí.

### 29.7 Arreglos hechos y C1 ampliado: resultado (01/12/2026)

**Arreglos de §29.3.**
- `colony_world/es.py`:
  - `midranks`: los empates comparten rango; con todos empatados, el paso es nulo;
  - `project`: θ por individuo dentro de [−1, 1] sumado a la base; el desplazamiento común, en [−2, 2];
  - los dos se usan en `host_p2a.py` y en `host_p2a_pairs.py`.
- `CompactSurrogate` descarta, como `Conduits`, las aristas fuera de sus capas.
- `stream` rechaza una familia en pareja con `start` impar o con un número impar de preguntas por familia.
- En `world.py`, `way` se calcula con la máscara `valid`. El test nuevo falla con el código anterior: ningún regalo
  propio llegaba a la columna K, todos caían en la primera ranura inválida. La otra coincidencia del patrón (en
  `move`, con `drafting`) no tiene el error: allí sólo cuentan los movimientos a otro nodo.
- El log del enriquecido y la evaluación del centro: una fila en vez de 33.
- `Conduits.head_log`: registro opcional de lo que deciden las cabezas, sólo para diagnósticos.
- Tests: 5 nuevos (`Fixes`, `KernelLayers`); 117 en verde en total.

**C1 ampliado** (`runs/colony-host-c1x`, estado de P0; `runs/colony-host-c1x-tau2000`, τ = 2 000). Son 400 preguntas
de desarrollo, de las que Qwen solo falla 174. La mediana de tokens que quedan desde la clave es 19, y desde la tabla
pedida, 14 (incluida la plantilla del chat).

Falladas alcanzables a primer orden por ventana (mediana del alcance entre paréntesis):

| nivel | todos los tokens | desde la clave | desde la tabla pedida | último token |
|---|---|---|---|---|
| R0 | 174 (437) | 174 (133) | 174 (105) | 174 (19) |
| R1, destinos de la ruta | 172 (6,2) | 96 (1,8) | 83 (1,4) | 13 (0,21) |
| R1, destinos al azar | 172 (6,2) | 96 (1,8) | 83 (1,4) | 13 (0,22) |
| R1 con la norma del cable | 125 (2,4) | 39 (0,77) | 34 (0,67) | 6 (0,08) |
| **R2** (ganancia en [0, 2]) | 157 (3,3) | 51 (0,96) | **40 (0,79)** | 4 (0,03) |
| R2, ganancia con signo | 159 (3,5) | 51 (1,0) | 41 (0,82) | 4 (0,03) |
| R2 con τ = 2 000 | 164 (3,8) | 59 (1,1) | **45 (0,90)** | 7 (0,08) |
| R2 con signo, τ = 2 000 | 164 (3,9) | 63 (1,1) | 47 (0,92) | 7 (0,08) |

Referencias (sustituto, sobre todos los tokens): el cable rescata 2 y daña 4, con mediana \|desplazamiento\| 0,077;
las ganadoras de §24 y §26 rescatan 4–7 y dañan 3, con 0,13–0,17.

**El perfil de Qwen por capas.** Media de 20 preguntas, R0 por capa:
- con todos los tokens: 51, 35, 36, 35, 39, 44, 46, 47, 51, 50, 49, 49, 44, 35, 31, 21, 12, 9, 7, 7, 5, 4, 2, 7;
- desde la tabla pedida: 11, 8, 8, 8, 9, 10, 11, 11, 12, 13, 13, 13, 12, 10, 9, 8, 5, 4, 3, 3, 2, 2, 2, 7.

Las capas 0–10 de la colonia reúnen el 67 % (todos los tokens) y el 59 % (desde la tabla) de ese alcance. La palanca no
está sobre todo en las capas 12–22.

**Las ganadoras** (50 preguntas):

| cabezas | \|send\|/S > 0,95 | ganancia media (DE) | ganancia > 1,9 | su desplazamiento (sustituto) | su escritura media como vector constante (Qwen exacto) | r entre ambos |
|---|---|---|---|---|---|---|
| códigos propios | 0 % | 0,96 (0,26) | 0 % | −0,025 | −0,019 | 0,96 |
| cruces A (§26) | 0 % | 1,00 (0,39) | 0 % | +0,019 | +0,024 | 0,97 |
| en pareja A (§24) | 1 % | 0,91 (0,43) | 0 % | +0,055 | +0,043 | 0,96 |
| en pareja B (§24) | 1 % | 0,99 (0,30) | 0 % | +0,068 | +0,048 | 0,97 |

**Lectura.**

1. **Causalmente, la ruta conserva palanca, pero mucha menos.**
   - Con escrituras sólo desde la tabla pedida, R2 alcanzaría 40 de las 174 falladas (45 con τ = 2 000), con una
     mediana de 0,8–0,9 logits. Es 6–10 veces lo que mueve hoy la colonia.
   - Esos alcances están mucho más cerca del régimen validado del sustituto que los 3–6 logits de la ventana completa.
   - El 157/174 de §28.6 era sobre todo no causal, como señaló la revisión.
   - En el último token no queda casi nada (4–7). La palanca causal está en los ~14 tokens que siguen a la tabla
     pedida.
2. **El emplazamiento sigue sin ser especial:** destinos al azar dan lo mismo en todas las ventanas. **La ganancia con
   signo apenas añade:** 1–2 preguntas.
3. **El anillo bidireccional ayuda un poco, no mucho.** Con τ = 2 000, la conductancia queda repartida (subida 0,052,
   bajada 0,048, frente a 0,018 y 0,093). En la ventana causal R2 pasa de 40 a 45, y en el último token, de 4 a 7. El
   cable escribe menos (mediana 0,036).
4. **El mecanismo de la revisión no se confirma, pero su fenomenología sí.**
   - Las ganadoras **no** están saturadas: envíos al máximo en el 0–1 % de los casos, ganancia media ≈ 1, ninguna
     cerca de 2.
   - Sin embargo, **su escritura media, inyectada como vector constante en Qwen exacto, reproduce su efecto** pregunta
     a pregunta: r 0,96–0,97, con medias parecidas. También con los códigos propios.
   - Todo lo que la colonia ha hecho hasta ahora equivale a un vector fijo por capa. La variación de lo que envía no
     cambia el efecto. No hay lectura útil, sólo un sesgo.

**Siguiente (§29.6, paso 3): C1 exacto en la ventana causal.**
- En Qwen exacto, aplicar el óptimo de R2 restringido a escribir desde la tabla pedida (bucle abierto) y contar los
  rescates. Después, refinarlo por gradiente con la misma restricción, con control de ruido de la misma norma.
- Se hace en el estado de P0 y con τ = 2 000.
- Si los rescates exactos se acercan a los 40–45 de primer orden, la física lo permite de forma causal, y C2 (§29.4.2)
  pasa a ser la pregunta: si las cabezas pueden dejar de ser un vector constante y leer lo que necesitan.

## 30. Revisión de objetivos, alineada: qué tiene valor, qué lo sabotea y cuál es la pregunta (01/12/2026, pendiente de decisión del usuario)

**Lo que se adopta como objetivo.** El valor de la línea está en un mecanismo de **especialización solo hacia delante
(sin retropropagación), segura y con señal no diferenciable**, sobre un LLM congelado en inferencia masiva.

- **Huésped congelado y escritura acotada (β‖h‖).** Un simbionte que falla o daña nunca toca los pesos base.
- **Genoma ultracompacto,** de decenas a cientos de números:
  - se evalúa por lotes en vivo, como filas extra que apenas añaden latencia (SPEC-ECOSISTEMA-PARASITOS);
  - se criba en masa fuera de línea con el sustituto (`CompactSurrogate`, `host_c1.py` en lote).
- **Economía contrafactual.** Sólo persisten los genomas con rescates netos verificados frente al huésped solo. Eso
  permite nichos de especialistas sin olvido catastrófico.
- **Ciclo criba fuera de línea → verificación en vivo,** con élite y muestra diversa (§27.7).
- **La señal, la del mundo:** un verificador (el veredicto exacto, un test, un esquema), nunca una pérdida
  diferenciable. Es donde la evolución tiene sentido frente al gradiente, y coincide con "aprendizaje sólo de fuentes
  propias".

**La lección que la revisión subraya, y que nuestros datos confirman.** La evolución encuentra el atajo más barato que
permite la física:
- un sesgo hacia `current` (§22);
- un vector fijo por capa (§24–§26). §29.7 lo confirma: la escritura media de las ganadoras, como vector constante,
  reproduce su efecto con r 0,96–0,97, y eso sin saturación. El mecanismo concreto (la RMSNorm) no está comprobado;
  el atajo, sí.

Si el sustrato hace la solución real mucho más cara que el atajo, más generaciones no la encuentran.

**Dos objetivos que hasta ahora iban mezclados:**

| | A · vida artificial en el grafo de Qwen | B · simbiontes evolutivos sobre un LLM congelado |
|---|---|---|
| pregunta | ¿puede una colonia que transporta energía por el grafo \|W·W\| ayudar a Qwen? | ¿puede una población de genomas compactos mejorar un LLM congelado con criba fuera de línea y selección en vivo? |
| interfaz | las neuronas MLP donde la ecología puso la ruta (hoy 27, capas 1–8), ganancia sin signo, un token por salto hacia abajo | donde Qwen computa y decide: puentes de bajo rango en el flujo residual, entre capas elegidas por su efecto, con signo |
| qué la limita | la interfaz la fija la comida, no el huésped | hay que elegir la interfaz y la tarea con medidas |

**Lo que dicen ya nuestras medidas sobre la crítica a la interfaz** (§29.7):

- **El agujero es estrecho.** En la ventana causal, escribir en cualquier dirección de esas capas (R0) alcanza una
  mediana de 105, y en las 27 neuronas de la ruta (R1), 1,4: unas 70 veces menos. Destinos al azar dan lo mismo: las
  neuronas del anillo no son especiales.
- **"El piso equivocado" no se confirma del todo.** En el perfil de Qwen, las capas 0–10 reúnen el 59–67 % del alcance
  y las 11–22, el 32–38 %, con el máximo en las capas 8–10. Las capas tempranas y medias tienen palanca. Lo estrecho
  es tocar pocas neuronas, no el piso.
- **Falta lo decisivo para B:** el alcance de una interfaz **fija** de bajo rango, es decir r direcciones elegidas
  una vez para todas las preguntas, como haría un genoma, con coeficientes por token. Con libertad total por pregunta,
  cualquier interfaz es R0 y no dice nada.

**La propuesta: C1 de interfaces, que arbitra A frente a B con datos.** Es el mismo `host_c1.py`, a primer orden y en
las ventanas causales, en minutos:

1. **Subespacios fijos de rango r** (1, 4, 16) por capa, en la escritura de `down_proj` (equivale a escribir en el
   flujo residual, porque W_down cubre sus 896 dimensiones).
   - Las direcciones se aprenden en una mitad de las preguntas de desarrollo: las principales de g en la ventana
     causal.
   - Se miden en la otra mitad, con la misma cota β‖h‖: alcance = cota × ‖P_r g‖.
2. **Las capas:** tempranas (0–10, las de la colonia), medias y tardías (12–22), y todas.
3. **Las referencias:**
   - las 27 neuronas de la ruta (R1 y R2);
   - el mismo número de neuronas en capas medias y tardías;
   - R0, el techo.

**Qué decide:**
- **Si una interfaz fija de bajo rango alcanza en la ventana causal muchas más falladas que la ruta** (las 40–45 de
  R2), la interfaz es el cuello de botella. Entonces B (o una A cuyos conductos lean y escriban por esa interfaz) es el
  camino.
- **Si no alcanza más,** el límite está en la tarea o en la ventana, y conviene cambiar antes la tarea.

En los dos casos C2 sigue haciendo falta: que algo compacto sepa qué coeficiente poner en cada token.

**Una síntesis posible de A y B,** coherente con §1, que habla de "conexiones adicionales o atajos entre regiones de
Qwen":
- la colonia conserva su ecología: energía, conductos que se mantienen si salen a cuenta, y pago localizado (§29.4.5);
- sus conductos dejan de ser neuronas sueltas y pasan a ser **puentes de bajo rango entre capas**;
- un conducto sería literalmente un atajo nuevo en Qwen, y su conductancia, cuánto se usa.

**La tarea, según la revisión:**
- Qwen cerca del umbral (la memoria con demora de §29.4.4), o un dominio con un verificador automático (JSON con
  esquema, extracción con reglas, SQL con ejecutor, código con tests);
- no tablas en las que Qwen se equivoca o acierta con 1,5 logits de confianza.

**Decisión pendiente del usuario:** A (exprimir la colonia en el grafo MLP con C1, C2 y la memoria), B (abrir la
interfaz a puentes y genomas compactos), o la síntesis. El C1 de interfaces sirve a las tres.

### 30.1 C1 de interfaces: resultado (01/12/2026)

`runs/colony-host-c1-interfaces` (`tools/host_c1_interfaces.py`): primer orden sobre las 24 capas de Qwen. Las
interfaces se aprenden en 100 escenas de desarrollo y se miden en las otras 100 (200 preguntas, de las que Qwen solo
falla 89). La medida comparable entre interfaces es la **fracción de la cota (β‖h‖) que haría falta** para cruzar el
umbral: mediana en las falladas, menor es mejor. Las fracciones pequeñas son además donde el primer orden es fiable;
a cota completa todas las interfaces dan alcances de decenas de logits, sin sentido.

Ventana causal (desde la tabla pedida). Celdas: fracción de la cota necesaria (falladas alcanzables con 1/10 de la
cota, de 89):

| interfaz | capas 0–10 | capas 11–22 | todas |
|---|---|---|---|
| cualquier vector (techo) | 0,016 (89) | 0,023 (89) | 0,009 (89) |
| rango 1, del gradiente de las respuestas | 0,081 (51) | 0,079 (57) | 0,038 (89) |
| rango 4, ídem | 0,037 (85) | 0,047 (85) | 0,020 (89) |
| rango 16, ídem | 0,024 (89) | 0,033 (89) | 0,013 (89) |
| rango 1, de las activaciones de Qwen (sin respuestas) | 1,06 (7) | 1,64 (5) | 0,62 (11) |
| rango 4, ídem | 0,47 (12) | 0,79 (8) | 0,30 (18) |
| rango 16, ídem | 0,24 (22) | 0,39 (12) | 0,15 (34) |
| rango 1, al azar | 1,39 (6) | 1,96 (4) | 0,76 (7) |
| rango 4, al azar | 0,59 (11) | 0,87 (7) | 0,35 (14) |
| rango 16, al azar | 0,28 (18) | 0,41 (12) | 0,16 (29) |
| 27 neuronas sueltas al azar en esas capas (las de la ruta) | 0,84 (8) | 1,30 (6) | 0,87 (7) |

**Un vector constante por capa** (sin coeficientes: un sesgo), aprendido del gradiente de las respuestas en la mitad de
aprendizaje y medido en preguntas nuevas, en la ventana causal:

| escala de la cota | capas 0–10: rescates / daños | capas 11–22 | todas |
|---|---|---|---|
| 1 % | 8 / 0 | 4 / 1 | 8 / 2 |
| 3 % | 10 / 2 | 9 / 2 | 12 / 3 |
| 10 % | 19 / 3 | 12 / 5 | 25 / 5 |

Su desplazamiento correlaciona con m₀ (r 0,55–0,78): amplifica en parte, pero el saldo neto es positivo.

**Lectura (a primer orden):**

1. **Sin saber las respuestas, una interfaz vale lo que sus dimensiones.**
   - 27 neuronas sueltas (unas 2,5 por capa) quedan entre el rango 1 y el 4 al azar.
   - Las direcciones principales de las activaciones de Qwen son sólo un 20 % mejores que el azar.
   - Ni las neuronas del anillo ni el flujo residual tienen nada especial. El alcance crece con la dimensión que se
     toca, más o menos como su raíz.
2. **Las capas tempranas son tan buenas o mejores que las medias y tardías,** en todas las interfaces. El piso no es
   el problema.
3. **La gran palanca es conocer la dirección útil.** Un subespacio aprendido del gradiente de las respuestas necesita
   entre 10 y 35 veces menos cota que uno al azar del mismo rango, y se generaliza a escenas nuevas. Basta un vector
   constante así para rescatar más de lo que daña en preguntas nuevas, con el 1–3 % de la cota.
   - Es el atajo real que la evolución tendría que encontrar.
   - Nuestras búsquedas encontraron otro: un vector que amplifica (§29.7).
4. **Para A frente a B,** lo que da ventaja a B no es el flujo residual en sí, sino que **el genoma pueda elegir sus
   direcciones de escritura**, en lugar de que la ecología las fije en coordenadas sueltas. La síntesis correspondiente:
   las direcciones de escritura de los conductos forman parte de lo que evoluciona.

**Cautelas:**
- Es primer orden.
- Las direcciones del gradiente son conocimiento del operador sobre las respuestas, como el oráculo. Sirven de prueba
  de existencia y de objetivo, nunca se dan a la colonia ni al genoma ("aprendizaje sólo de fuentes propias").
- Codificar 4 864 números por dirección no es un genoma compacto. La pregunta abierta es si una parametrización
  compacta, buscada sólo con el veredicto (cruces exactos o la fitness suave), encuentra direcciones de ese tipo.

**Siguiente, barato:**
- Inyectar en Qwen exacto el vector constante del gradiente, al 1–3 % de la cota, en las preguntas de medida. Si hay
  rescates netos exactos, existe una dirección fija útil.
- Después, la pregunta evolutiva: si una búsqueda con verificador, sobre una parametrización compacta de direcciones
  (por ejemplo, combinaciones de las direcciones principales de las activaciones de Qwen), la encuentra.

### 30.2 La prueba exacta de la dirección fija: resultado (01/12/2026)

`runs/colony-host-c1-constant` (`tools/host_c1_constant.py`):
- Una dirección por capa, aprendida del gradiente de las respuestas en 100 escenas de desarrollo.
- Se escribe en Qwen **exacto** desde la tabla pedida, como f · β‖h‖ · u en cada capa del conjunto y en cada token.
- Se mide en 200 preguntas nuevas (89 falladas, 111 acertadas).
- Control: tres direcciones al azar por capa, a la misma escala.

| capas | f (fracción de la cota) | rescates / daños, exacto | primer orden: rescates / daños (r con el exacto) | al azar (3 sorteos) |
|---|---|---|---|---|
| 0–10 | 0,01 | 8 / 0 | 8 / 0 (1,00) | 0 / 0 |
| 0–10 | 0,03 | 12 / 3 | 10 / 2 (0,97) | 0–1 / 0 |
| 0–10 | 0,10 | **29 / 5** | 19 / 3 (0,72) | 0–1 / 0–1 |
| 11–22 | 0,01 | 4 / 1 | 4 / 1 (1,00) | 0 / 0 |
| 11–22 | 0,03 | 10 / 2 | 9 / 2 (0,99) | 0 / 0 |
| 11–22 | 0,10 | 24 / 7 | 12 / 5 (0,94) | 0–1 / 0 |
| todas | 0,01 | 8 / 2 | 8 / 2 (0,99) | 0 / 0 |
| todas | 0,03 | 17 / 3 | 12 / 3 (0,95) | 0–1 / 0 |
| todas | 0,10 | **50 / 13** | 25 / 5 (0,60) | 0–1 / 0–1 |

**¿Es un sesgo hacia una tabla o una corrección?**

| capas, f | r(m₀, desplazamiento) | desplazamiento medio: falladas / acertadas | preguntas por el actual: rescates / daños | por el archivado: rescates / daños |
|---|---|---|---|---|
| 0–10, 0,10 | −0,02 | +0,87 / +0,67 | 20/50, 4/50 | 9/39, 1/61 |
| 11–22, 0,10 | 0,58 | +0,09 / +1,44 | 16/50, 5/50 | 8/39, 2/61 |
| todas, 0,10 | 0,03 | +2,24 / +1,78 | 31/50, 6/50 | 19/39, 7/61 |

**Lectura:**

1. **Existe una dirección fija que ayuda a Qwen en preguntas nuevas, en exacto.**
   - En las capas tempranas, con el 10 % de la cota (escribir el 0,5 % de ‖h‖ por capa y token), rescata 29 de 89 y
     estropea 5 de 111.
   - Con todas las capas, 50 / 13.
   - Las direcciones al azar a la misma escala no hacen nada.
   - Hasta el 3 % de la cota, el primer orden coincide con el exacto (r 0,95–1,00). Más allá, el exacto rescata más
     de lo que predice.
2. **Es una corrección, no un sesgo de tabla.**
   - Mejora tanto las preguntas por el actual como por el archivado.
   - En las capas tempranas empuja más a las falladas que a las acertadas, sin correlación con m₀.
   - En las capas medias y tardías, en cambio, es sobre todo amplificación (r 0,58; las falladas apenas se mueven).
3. **No hace falta leer nada para ayudar en esta tarea.** Un sesgo fijo bien orientado basta. El problema de nuestras
   colonias no era la falta de lectura: su sesgo apuntaba mal. Amplificaba porque sólo podía escribir en 27 coordenadas
   fijadas por la ecología, y esa búsqueda lo premiaba.
4. **Cautelas:**
   - La dirección es conocimiento del operador (el gradiente de las respuestas): prueba que existe, no un método, y
     nunca se da al genoma.
   - Se generaliza a escenas nuevas de las mismas familias. No está probado en otras tareas.
   - Una dirección por capa son 4 864 números: no es un genoma compacto.

**La pregunta evolutiva que queda** (B, o la síntesis con direcciones de escritura evolutivas): ¿puede una búsqueda
guiada sólo por el veredicto, sobre una parametrización compacta de la dirección, encontrar una dirección de este tipo?

Antes de construirla conviene medir, sin GPU nueva, **cuánto de la dirección útil cabe en cada parametrización
compacta candidata**:
- las k direcciones principales de las activaciones de Qwen por capa;
- las filas de W_down o de la matriz de salida (unembedding) asociadas a los tokens de la tarea;
- un subespacio al azar.

Si cabe poco, la búsqueda no puede encontrarla, por buena que sea la selección.

### 30.3 Cuánto de la dirección útil cabe en una parametrización compacta: resultado (01/12/2026)

`runs/colony-host-c1-fit` (`tools/host_c1_fit.py`). Para cada base de k direcciones por capa se mide la mejor
dirección que permite, es decir la proyección de u sobre su espacio. Se da qué parte del efecto medio de u conserva
(a primer orden, en 200 preguntas nuevas) y sus rescates y daños. Ninguna de estas bases conoce las respuestas.

| base por capa | capas 0–10: efecto conservado | rescates / daños al 3 % de la cota | √(k/dim), lo que daría el azar |
|---|---|---|---|
| u (referencia) | 100 % | 10 / 2 | — |
| espacio de filas de W_down (896) | **100 %** | 10 / 2 | — |
| 16 al azar en ese espacio | 13 % | 3 / 0 | 0,13 (896) |
| 64 al azar en ese espacio | 26 % | 5 / 0 | 0,27 |
| 256 al azar en ese espacio | 53 % | 8 / 1 | 0,53 |
| activaciones de Qwen, k 16 / 64 / 256 | 7 / 13 / 26 % | 1 / 3 / 5 (0 daños) | 0,06 / 0,11 / 0,23 (4 864) |
| al azar, k 16 / 64 / 256 | 6 / 11 / 23 % | 1 / 3 / 5 (0 daños) | ídem |
| direcciones de los tokens de la tarea (20), a través de W_down | 10 % | 1 / 0 | 0,15 |

Con todas las capas, las proporciones son las mismas.

**Lectura:**

1. **La dirección útil vive entera en el espacio de filas de W_down,** como cualquier gradiente en ese punto. Por
   capa importan 896 dimensiones (las del flujo residual), no 4 864. Lo que se escriba fuera de ese espacio no tiene
   efecto.
2. **Ninguna base "natural" se alinea con ella mejor que el azar.**
   - Las direcciones principales de las activaciones de Qwen conservan lo mismo que k direcciones al azar en 4 864
     dimensiones.
   - Las direcciones de los tokens de la tarea, algo menos que el azar en el espacio de filas.
   - La mejor base sin respuestas es el azar dentro del espacio de filas, y conserva √(k/896).
3. **La compacidad no bloquea, porque la cota sobra.** Bastan 64 coeficientes por capa en una base al azar del espacio
   de filas (704 números en las capas 0–10) para conservar un 26 % del efecto. Como la dirección útil sólo necesita
   el 1–10 % de la cota, multiplicar la escala por 4 recupera el efecto completo (por ejemplo, el 12 % de la cota
   equivale a u al 3 %). Las direcciones ortogonales que sobran no hacen nada: las direcciones al azar no movieron
   nada en §30.2.
4. **Así, la pregunta evolutiva es concreta:** con un genoma de unos 700 números (coeficientes sobre una base al azar
   fija, que es parte del mundo y no conocimiento) y sólo el veredicto, ¿se encuentra una dirección con rescates netos
   en preguntas nuevas?
   - A primer orden, la fitness media es lineal en los coeficientes, así que una ES debería encontrar la dirección
     rápido.
   - La fitness de cruces o la suave no son lineales, pero sí suaves.
   - El juicio exacto ya es barato: un forward con 37 filas por pregunta tarda unos 25 ms, así que se puede buscar
     **en exacto**, sin sustituto, en unos 3 s por generación con 100 preguntas.

**Propuesta B1 · el piloto evolutivo** (pendiente de validar; no se toca código hasta entonces):

- **El genoma:** k = 64 coeficientes por capa, en las capas 0–10. La escritura es f · β‖h‖ · normalize(B_l · c_l),
  con B_l una base fija al azar del espacio de filas de W_down, sembrada por el mundo. f está fijo (por ejemplo, el
  10 % de la cota) o es un gen más, acotado por la cota.
- **Dónde escribe:** en todos los tokens (lo natural para un genoma) frente a desde la tabla pedida (la ventana
  causal de §30.2, que usa la estructura de la tarea). Se comparan las dos.
- **La búsqueda:**
  - una ES con `midranks` y `project` (§29.3), y la fitness suave φ (§29.4.3) sobre los rescates del huésped exacto
    en escenas de búsqueda;
  - con selección periódica de élite en exacto. Si toda la búsqueda es exacta, no hace falta puerta del sustituto
    (§27).
- **El juez:** escenas reservadas nuevas (`confirmation`) en exacto, con rescates y daños frente al huésped solo, la
  generación libre y estos controles:
  - direcciones al azar de la misma norma;
  - el genoma sin buscar;
  - la dirección u del gradiente como techo de referencia, sólo para comparar.
- **Lo que decide:**
  - si la ES encuentra rescates netos que se generalizan, B1 demuestra la parte "especialización hacia delante con
    verificador" del objetivo de §30;
  - después vendría la transferencia a otras familias de tareas, y la síntesis: estas direcciones como lo que escribe
    un conducto de la colonia.

### 30.4 B1 con sustituto: ¿cuánto se pierde cribando fuera de línea? (validada por el usuario, 01/12/2026)

**La pregunta.** El ciclo de §30 consiste en cribar fuera de línea con trazas y luego verificar en vivo. Con una
dirección fija, el sustituto es trivial:
- s_q(c) = f · Σ_l A_{q,l} · ĉ_l, con A_{q,l} = B_lᵀ Σ_t cota · g;
- la base es ortonormal, así que ‖B_l c_l‖ = ‖c_l‖;
- evaluar miles de candidatos es una multiplicación de matrices pequeña, en segundos y sin Qwen.

Pero el sustituto se construye con el gradiente de la respuesta correcta. Con la fitness media, el óptimo tiene forma
cerrada: ĉ_l ∝ Σ_q A_{q,l}, la proyección del gradiente. Además, el primer orden sólo vale hasta el 3 % de la cota, y
no ve la generación libre.

**Qué se compara.** Las mismas preguntas, la misma base y el mismo juez exacto de B1, con las dos ventanas:
1. la ES de B1 sobre el sustituto, al 3 % y al 30 % de la cota;
2. la forma cerrada (la proyección del gradiente);
3. la ES en exacto de B1.

Para cada dirección juzgada:
- los rescates y daños exactos, en elección forzada y en generación libre;
- la predicción del sustituto en las reservadas frente al exacto (correlación y signo), a cada escala;
- los cosenos entre las direcciones.

**Qué decide:**
- **si el sustituto lleva al mismo sitio que la búsqueda exacta,** la criba fuera de línea basta en este régimen;
- **si la ES sobre el sustituto no supera a la forma cerrada,** con trazas y respuestas conocidas no hace falta
  evolución. Su papel queda donde no hay gradiente: el veredicto sin respuestas conocidas, la generación libre y los
  nichos;
- **si lo elegido con el sustituto no aguanta el exacto al 30 % o en libre,** hace falta la verificación en vivo,
  como en §27.7.

### 30.5 B1: resultado (01/12/2026)

`runs/colony-host-b1` (`tools/host_b1.py`): genoma de 704 números, búsqueda evolutiva en Qwen exacto sin gradiente,
guiada por el margen hacia delante (§30.8) (100 generaciones, 50 preguntas por generación, unos 14 s por generación) y juez exacto en 200 preguntas
reservadas nuevas (`confirmation` desde la 1 200). Qwen solo acierta 109 en elección forzada y 96 en generación libre.

**Escritura en todos los tokens** (la variante que no usa la estructura de la tarea). Rescates / daños frente a Qwen
solo:

| dirección | fuerza (fracción de la cota) | elección forzada | generación libre | actual / archivado (forzada) |
|---|---|---|---|---|
| **buscada (sin gradiente)** | 0,1 | **14 / 1** | **13 / 1** | 10/0, 4/1 |
| **buscada** | 0,3 (la de la búsqueda) | **29 / 3** | **30 / 3** | 16/2, 13/1 |
| **buscada** | 1,0 | **66 / 21** | **69 / 24** | 25/11, 41/10 |
| sin buscar (genoma inicial) | 0,3 | 2 / 4 | 2 / 5 | — |
| 3 genomas al azar | 0,3 | 3–7 / 0–3 | 4–7 / 1–9 | — |
| gradiente de las respuestas (referencia) | 0,1 | 50 / 9 | 48 / 13 | 22/5, 28/4 |
| ídem | 0,3 | 76 / 26 | **45 / 60** | — |
| ídem | 1,0 | 49 / 45 | **0 / 96** | — |

**Escritura desde la tabla pedida:** la buscada da 12 / 0 (0,1), 23 / 2 (0,3) y 54 / 23 (1,0) en elección forzada, y
11 / 0, 22 / 2 y 53 / 36 en libre. Los controles quedan en 0–5 / 0–5.

La dirección buscada tiene coseno ≈ 0,1 con la del gradiente en cada capa. La base al azar de 64 sólo permitía ≈ 0,26
(§30.3), así que la búsqueda llegó a una dirección distinta que también funciona.

**Lectura:**

1. **Primer resultado positivo de la línea.**
   - Una búsqueda sin gradiente, guiada por el margen hacia delante (§30.8), sobre un genoma de 704 números, encuentra una escritura fija que rescata en
     preguntas nuevas mucho más de lo que estropea: 29 / 3 al 30 % de la cota, frente a 2 / 4 del genoma sin buscar y
     3–7 / 0–3 de los genomas al azar.
   - El efecto se mantiene en generación libre, que la búsqueda nunca midió: 30 / 3.
   - Mejora tanto las preguntas por la tabla actual como por la archivada: no es un sesgo de tabla.
2. **La búsqueda es más robusta que el gradiente.** La dirección del gradiente rescata más en elección forzada, pero a
   fuerza media o alta destroza la generación libre (45 / 60 al 0,3; 0 / 96 al 1,0). La dirección buscada en exacto
   mantiene la generación libre sana incluso al 1,0 (69 / 24). Es la ventaja de evaluar en el huésped real frente a
   optimizar un margen a primer orden.
3. **Escribir en todos los tokens funciona mejor que desde la tabla pedida** (29 / 3 frente a 23 / 2). El genoma no
   necesita conocer la estructura de la tarea.
4. **El sobreajuste fue leve.** En la búsqueda, el máximo fue 32 / 3 (generación 70) y el final 25 / 5. En las
   reservadas, 29 / 3.

**Cautelas:**
- una sola familia de tareas (las tablas emparejadas) y una sola semilla de la base;
- falta la transferencia a otras tareas, y repetir con otras semillas;
- las pruebas de significación sobre rescates frente a daños no se han hecho aún. 29 frente a 3 es claro, pero conviene
  calcularlas.

### 30.6 B1 con sustituto: resultado (01/12/2026)

`runs/colony-host-b1-surrogate` (`tools/host_b1_surrogate.py`): las mismas preguntas, la misma base y el mismo juez
exacto que B1.
- Las trazas tardan 65 s. Cada búsqueda sobre el sustituto tarda **0,2–0,3 s**, frente a ~23 min de la búsqueda exacta
  de B1 (unas 5 000 veces más rápido). Todo, con el juez, tarda 277 s.

Escritura en todos los tokens. Juicio exacto en 200 preguntas reservadas; entre paréntesis, la predicción del sustituto
para las mismas preguntas:

| dirección | juzgada al 0,1: forzada | juzgada al 0,3: forzada | al 0,3: libre | r sustituto–exacto al 0,3 (signos) |
|---|---|---|---|---|
| forma cerrada (proyección del gradiente en la base) | 20 / 2 (16 / 2) | **41 / 6** (31 / 3) | 43 / 11 | 0,75 (183/200) |
| ES sobre el sustituto al 0,03 | 15 / 2 | 33 / 7 (29 / 7) | 35 / 9 | 0,95 (194/200) |
| ES sobre el sustituto al 0,3 | 15 / 1 | **34 / 4** (39 / 5) | **38 / 4** | 0,98 (190/200) |
| ES exacta de B1 | 14 / 1 | 29 / 3 (29 / 3) | 30 / 3 | 0,96 (198/200) |
| sin buscar | 2 / 1 | 2 / 4 | 2 / 5 | 0,99 |

Con escritura desde la tabla pedida el orden es el mismo: forma cerrada 30 / 3, ES sobre el sustituto 19 / 3–4, ES
exacta 23 / 2.

Cosenos entre direcciones (mediana por capa): las dos ES sobre el sustituto, 0,81–0,97 entre sí; con la forma cerrada,
0,28–0,35; con la ES exacta, 0,18–0,26; la forma cerrada con la ES exacta, 0,40–0,43.

**Lectura:**

1. **Cribar fuera de línea con el sustituto no pierde nada en este régimen, y es ~5 000 veces más barato.** La ES sobre
   el sustituto al 0,3 rescata 34 / 4 (libre 38 / 4), algo más que la ES exacta (29 / 3; libre 30 / 3). Dentro de la
   base, el sustituto predice bien incluso al 30 % de la cota: r 0,95–0,98, con 190–198 de 200 signos acertados. Con
   la dirección completa del gradiente ya no era así (§30.2), porque una dirección restringida a la base tiene menos
   fuerza efectiva por unidad de cota.
2. **Con trazas y respuestas conocidas, la evolución apenas aporta sobre la forma cerrada.**
   - La forma cerrada rescata más (41) pero daña más, sobre todo en libre (11).
   - La ES con fitness suave daña menos (4) a cambio de algunos rescates menos.
   - La ventaja de la evolución queda donde §30.4 la situaba: donde no hay gradiente (un veredicto sin respuesta
     conocida, la generación libre) y en el perfil de daños que impone la fitness.
3. **La ES exacta de B1 no supera al sustituto en estas preguntas,** pero es la única que no usa ni trazas ni
   gradientes: sólo forwards del huésped con la escritura puesta. Sí usa el margen frente al token competidor, no
   sólo el veredicto (§30.8). Por eso sigue siendo el resultado de fondo de B1 (§30.5).
4. **Hay muchas direcciones útiles.** Las cuatro se parecen poco entre sí (cosenos 0,2–0,4) y todas rescatan.
5. **Corrección a §30.5, punto 2.** Que el gradiente completo destroce la generación libre se debe sobre todo a su
   fuerza efectiva: es unas 4 veces más fuerte por unidad de cota que una dirección dentro de la base. La proyección
   del gradiente dentro de la base, al 0,3, no la destroza (43 / 11). Aun así, la ES exacta al 1,0 (libre 69 / 24) sigue
   siendo más sana que el gradiente completo a una fuerza efectiva parecida (0,3: libre 45 / 60).

**El ciclo de §30 queda probado en pequeño:** criba fuera de línea con trazas en segundos, verificación exacta en vivo
sobre preguntas nuevas, y una búsqueda sin gradiente que también funciona sin trazas.

**Siguiente (por validar):**
- significación (prueba de signo de rescates frente a daños) y otras semillas de la base;
- transferencia a otras familias de tareas, y una tarea con verificador sin respuesta única;
- la síntesis con la colonia: direcciones como éstas escritas por conductos que se mantienen si compensan (§29.4.5).

### 30.7 Significación y semillas (01/12/2026)

**Prueba de signo** (`tools/b1_stats.py`). Entre las preguntas reservadas cuya decisión cambia frente a Qwen solo, se
compara si son más los rescates que los daños; bajo la hipótesis nula, cada cambio es un rescate con probabilidad ½.
Escritura en todos los tokens, al 30 % de la cota:

| dirección | elección forzada | p (una cola) | generación libre | p |
|---|---|---|---|---|
| ES exacta de B1 (sin gradiente) | 29 / 3 | 1,3·10⁻⁶ | 30 / 3 | 7·10⁻⁷ |
| ES sobre el sustituto | 34 / 4 | 3·10⁻⁷ | 38 / 4 | 3·10⁻⁸ |
| forma cerrada | 41 / 6 | 9·10⁻⁸ | 43 / 11 | 7·10⁻⁶ |
| sin buscar | 2 / 4 | 0,89 | 2 / 5 | 0,94 |
| al azar 0 / 1 / 2 | 5 / 3, **7 / 0**, 3 / 2 | 0,36 / **0,008** / 0,5 | 5/9, 7/1, 4/2 | — |

Con escritura desde la tabla pedida, la ES exacta da 23 / 2 (p 10⁻⁵).

**Uno de los tres genomas al azar sale algo positivo** (7 / 0, p 0,008; corrigiendo por tres comparaciones, 0,024).
Algunas direcciones al azar ayudan un poco por suerte, y por eso hay que repetir con otras semillas de la base.

**Semillas** (en marcha):
- ES sobre el sustituto con 5 bases nuevas (semillas 47–51), escritura en todos los tokens y juez exacto al 0,1 y al
  0,3;
- ES exacta con 2 bases nuevas (47 y 48).

Cada semilla cambia la base al azar, el genoma inicial y los genomas de control.

**Semillas: resultado.** Escritura en todos los tokens, al 30 % de la cota; rescates / daños en 200 preguntas reservadas
nuevas (entre paréntesis, generación libre):

| semilla de la base | ES exacta (sin gradiente) | ES sobre el sustituto | forma cerrada | sin buscar |
|---|---|---|---|---|
| 46 | 29 / 3 (30 / 3) | 34 / 4 (38 / 4) | 41 / 6 | 2 / 4 |
| 47 | **33 / 3 (35 / 3)** | 29 / 2 (29 / 2) | 42 / 7 | 8 / 1 |
| 48 | **36 / 3 (36 / 3)** | 33 / 3 (35 / 3) | 44 / 7 | 4 / 5 |
| 49 | — | 31 / 3 (35 / 3) | 42 / 6 | 3 / 4 |
| 50 | — | 38 / 3 (39 / 3) | 47 / 9 | 7 / 0 |
| 51 | — | 33 / 3 (35 / 3) | 44 / 8 | 2 / 4 |

- **La ES exacta** da p ≤ 1,3·10⁻⁶ en cada una de sus 3 semillas, tanto en elección forzada como en libre. Al 0,1 de la
  cota da 14–15 / 0–1.
- **La ES sobre el sustituto** da p ≤ 4·10⁻⁷ en cada una de sus 6 semillas.
- **Los controles:** sin buscar, 2–8 / 0–5; al azar (3 por semilla exacta), 3–7 / 0–3. Dos de nueve controles salen
  algo positivos (7–8 / 0–1). Algunas direcciones al azar ayudan un poco, pero siempre muy por debajo de la búsqueda.
- **Todas mejoran las dos clases de pregunta,** por la tabla actual y por la archivada.

**Conclusión de B1.** En esta familia de tareas, la especialización hacia delante de un LLM congelado con un genoma
compacto, buscado sin gradiente con la señal hacia delante del margen, funciona y es reproducible:
- 29–36 rescates frente a 3 daños de 200 preguntas nuevas, con la base que sea;
- el mismo efecto en generación libre, que la búsqueda no mide;
- la criba fuera de línea con el sustituto llega a lo mismo en segundos.

Lo pendiente es la transferencia a otras familias, una tarea con un verificador sin respuesta única, y la síntesis
con la colonia.

### 30.8 Undécima revisión externa (de B1), conciliada (01/12/2026)

**Lo que se acepta tal cual.**
- B1 es el primer positivo claro y replicable de la línea. Sus cifras están comprobadas: nuestros p son de una cola;
  los de la revisión, de dos colas.
- Al 100 % de la cota, la generación libre da 69 / 24: +45 aciertos netos de 200 (+22,5 puntos), sin calcular ningún
  gradiente en Qwen.
- El cuello de botella de P2a era la interfaz de 27 coordenadas fijas, no la evolución (§30.1–§30.3).

**Corrección de formulación (aceptada, y ya aplicada en §30.5–§30.7).** B1 no se guía "sólo por el veredicto":
- La fitness φ = σ(m/τ) − σ(m₀/τ) usa el margen forzado m = logit(correcta) − logit(competidora). Usa logits continuos y
  conoce el token competidor.
- B1 no calcula gradientes, es puro orden cero (sólo forwards), pero su señal es el margen, no el 0/1 de un
  verificador.
- El nombre correcto es "sin gradiente, guiada por el margen hacia delante".
- Si la búsqueda despega también con el veredicto binario puro (el acierto exacto en generación libre) está por medir
  (B1-bin, abajo). Es la pregunta que importa para un proveedor que sólo tiene un verificador externo (tests, SQL,
  JSON).

**Lo que se matiza.**
- **"La fitness suave recortó los daños a un tercio."** La comparación forma cerrada (43 / 11) frente a ES (38 / 4 y
  30 / 3) mezcla dos cosas: el método (proyección del gradiente frente a búsqueda) y la fitness (margen medio frente
  a φ). Es plausible, pero no está aislada. Se aísla barato: la misma ES sobre el sustituto, con fitness media frente a
  φ, y juez exacto.
- **"Se recorta casi todo lo demás"** vale sólo para esta familia y esta interfaz.

**Las comprobaciones que pide, y cómo se hacen.**

1. **¿Corrección real o calibración posicional?** El reparto actual/archivado no descarta un sesgo de posición:
   primera frente a segunda tabla. Un vector que empuje siempre hacia la primera tabla rescataría por igual preguntas
   por el actual y por el archivado, porque la mitad de cada una tiene la respuesta en la primera tabla.
   - **Los JSON de B1 no guardan el margen por pregunta**, sólo los recuentos. Hay que volver a juzgar con los
     `theta.pt` guardados (semillas 46–48): unos minutos.
   - La tabla 2×2: pregunta (actual / archivado) × posición de la tabla pedida (primera / segunda). En cada celda:
     acierto y m₀ medio de Qwen solo; desplazamiento medio, rescates y daños de B1 al 0,1, al 0,3 y al 1,0; y lo mismo
     por familia (p4 / p8).
   - **Lectura:**
     - si empuja hacia una posición y en contra de la otra, es un **calibrador de posición**: un rescate útil, pero
       un ajuste de umbral;
     - si rescata errores en las dos posiciones, es una **dirección que mejora la lectura** de Qwen, un resultado más
       fuerte.
2. **Daño colateral en otras tareas.** Una escritura fija en todos los tokens está siempre encendida.
   - Se evalúan los mismos `theta.pt` al 0,1, al 0,3 y al 1,0 sobre las demás familias que hay en `tasks.py`:
     - `linear` (f(x, y) lineal; sólo generación libre, porque no hay token competidor);
     - `archived4/8` sin pareja;
     - `archivedq4/q8`.
   - Se miden rescates y daños frente a Qwen solo.
   - **Lectura:**
     - si daña `linear`, es la prueba de que un vector global no basta en un servidor real y de que hacen falta
       cabezas que lean y decidan cuándo actuar (B2), y nichos (B3);
     - si no daña, la ventana del 10–30 % es aún más limpia.
3. **B1-bin: la búsqueda con veredicto binario puro.** La misma ES, con fitness = acierto exacto en generación libre
   menos el de Qwen solo, y rangos medios para los empates.
   - Con caché de claves y valores: un prellenado y unos pocos pasos de decodificación por pregunta. Hace falta que
     `Writer` escriba también en los pasos de decodificación (secuencia de 1 token).
   - Coste estimado: 1,5–2 veces B1, unos 45 minutos con la ventana de todos los tokens.
   - Intermedio barato: 1[m > 0] en elección forzada. Sigue usando el token competidor, pero no el margen continuo.

**El camino después** (se acepta el orden de la revisión, que coincide con §29.6 y §30):
- **B2 · un simbionte que lee.** Un genoma compacto que lee unas pocas proyecciones de h y modula su escritura: una
  compuerta g(v · h_l) · u_l, o un puente de bajo rango l → l′.
  - Prueba estrella: un lote mixto (archivedp + `linear`, o dos tareas cuyas direcciones útiles chocan).
  - Un vector fijo tiene que sacrificar una tarea por la otra; uno que lee puede activarse sólo cuando le toca. Ahí el
    control de contenido permutado (§23) debería dar por fin positivo.
  - Spec aparte antes de construir.
- **B3 · devolver la ecología sobre la interfaz que funciona.**
  - Una población con pago contrafactual (rescates menos daños frente a Qwen solo), localizado en el extremo que
    escribe (§29.4.5), frente al mismo pago desacoplado de la ayuda.
  - Si los genomas o conexiones útiles sobreviven con el pago contrafactual y desaparecen con el desacoplado, es la
    primera demostración de simbiosis evolutiva con un LLM congelado (§28.4).

**Orden propuesto** (pendiente de validar):
1. auditoría (2×2, por familia, daño colateral), con los `theta.pt` que ya hay: minutos;
2. aislar la fitness con el sustituto (media frente a φ): minutos;
3. B1-bin: ~45 min;
4. spec de B2;
5. B3.

### 30.9 Auditoría de B1 y aislamiento de la fitness: resultado (01/12/2026)

**1. B1 es un calibrador de posición, no una mejora de la lectura** (`runs/colony-host-b1-audit`,
`tools/host_b1_audit.py`). Se vuelven a juzgar en exacto los genomas de las tres semillas, en las 200 reservadas de
B1. Las cifras son por semilla 46 / 47 / 48; rescates / daños en elección forzada:

| tabla pedida en el prompt | n | Qwen solo: acierto (margen medio) | B1 al 0,1 | B1 al 0,3 | B1 al 1,0 | desplazamiento medio al 0,3 |
|---|---|---|---|---|---|---|
| primera | 100 | 23 % (−1,11) | 14–15 / 0 | 29–34 / 0 | 62–70 / 1 | +1,13 a +1,25 |
| segunda | 100 | 86 % (+2,05) | 0 / 0–1 | 0–2 / 3 | 2–5 / 20–28 | −0,34 a −0,42 |

Por pregunta, por el actual: primera 16–19 / 0 y segunda 0–1 / 2. Por el archivado: primera 13–15 / 0 y segunda 0–2 / 1.
Por familia (p4, p8) el patrón es el mismo.

- **Qwen tiene un sesgo fuerte hacia la segunda tabla,** la más reciente.
- **Las tres direcciones buscadas empujan siempre hacia la primera.** Todos sus rescates vienen de las preguntas cuya
  tabla pedida va primera, y todos sus daños, de las que la tienen segunda.
- Es la hipótesis de la revisión: **un calibrador del sesgo de posición.** Es un ajuste de umbral útil (el saldo neto
  es claramente positivo, porque Qwen se equivoca mucho más en una posición que acierta en la otra), pero no mejora el
  circuito de recuperación.
- **Corrige §30.2 y §30.5.** "Mejora las preguntas por el actual y por el archivado, así que es una corrección y no un
  sesgo" era incompleto: es un sesgo de posición, no de etiqueta. Lo más probable es que la dirección del gradiente de
  §30.2 sea también, en buena parte, este mismo calibrador.

**El daño colateral en otras familias** (100 preguntas nuevas por familia; rescates / daños en generación libre al 0,3,
por semilla):

| familia | Qwen solo, acierto en libre | B1 al 0,3 | B1 al 1,0 |
|---|---|---|---|
| `archived4` (tablas sin pareja) | 49 % | 17–21 / 0 | 27–36 / 5–9 |
| `archived8` | 43 % | 12 / 0 | 25–37 / 9–14 |
| `archivedq4` | 54 % | 14–15 / 0–1 | 33–35 / 11–17 |
| `archivedq8` | 46 % | 8–10 / 4–5 (n.s.) | 24–33 / 15–20 |
| `linear` | **1 %** | 1–2 / 0 | 0–1 / 1 |

- El calibrador **se transfiere a las demás tareas de tablas,** que tienen el mismo sesgo de posición.
- **`linear` no informa:** Qwen sólo acierta el 1 %, así que no hay nada que estropear. Para medir el daño colateral
  hace falta una tarea en la que Qwen sea competente y que no tenga nada que ver con tablas.

**2. Aislar la fitness** (`runs/colony-host-b1-fitness-s46..48`). ES sobre el sustituto al 0,3, juicio exacto al 0,3,
por semilla:

| fitness | forzada | libre | desplazamiento medio |
|---|---|---|---|
| φ suave (B1) | 34 / 4, 29 / 2, 33 / 3 | 38 / 4, 29 / 2, 35 / 3 | +0,24 a +0,30 |
| margen medio | 30 / 3, 31 / 3, 30 / 3 | 28 / 5, 29 / 4, 28 / 5 | +0,56 a +0,68 |
| forma cerrada (§30.6–§30.7) | 41–47 / 6–9 | 41–44 / 7–12 | +1,0 a +1,25 |

- **La fitness suave ayuda poco:** en generación libre, algunos rescates más y 1–3 daños menos.
- **La mayor parte de la diferencia frente a la forma cerrada la pone la fuerza efectiva.** La forma cerrada es el
  óptimo exacto del margen medio y empuja 4 veces más fuerte; la ES no llega a ese óptimo en 100 generaciones.
- La revisión atribuía a la fitness el recorte de daños, y sólo lo explica en parte.

**Lectura de conjunto:**
- La especialización hacia delante funciona, pero lo que encontró en esta familia es el atajo más barato: corregir el
  sesgo de recencia de Qwen.
- Un vector fijo no puede hacer más que calibrar. Para mejorar la recuperación de verdad, o para no estropear la otra
  posición, hace falta un simbionte que lea y actúe según la entrada (B2).
- Las tablas son además una tarea mala para B2: el atajo de la posición siempre estará disponible.
- **Para B2 hacen falta dos tareas:**
  - una tarea sin sesgo de posición explotable, o en la que la posición se equilibre por construcción (las dos
    posiciones con el mismo acierto de Qwen);
  - una tarea competente y ajena, para medir el daño colateral y la necesidad de leer.

### 30.10 Duodécima revisión externa (de la auditoría), conciliada, y propuesta de B2 (01/12/2026, pendiente de validar)

**1. B1 es algo más que un calibrador de posición (comprobado).** Cada escena tiene las dos preguntas: una con la tabla
pedida en primer lugar y otra en segundo. Un calibrador puro (+c en una posición, −c en la otra) daría una suma cero
por escena. Con los márgenes por pregunta de la auditoría:

| genoma | suma Δm₁ + Δm₂ por escena (DE) | escenas con suma > 0 | p (signo) | parte de posición (Δm₁ − Δm₂)/2 | parte común (Δm₁ + Δm₂)/2 |
|---|---|---|---|---|---|
| semilla 46, 0,3 | +0,79 (0,60) | 95 / 100 | 10⁻²² | +0,74 | +0,40 |
| semilla 47, 0,3 | +0,75 (0,54) | 93 / 100 | 3·10⁻²⁰ | +0,80 | +0,37 |
| semilla 48, 0,3 | +0,84 (0,59) | 94 / 100 | 2·10⁻²¹ | +0,83 | +0,42 |
| las tres, 1,0 | +2,4 a +2,6 | 90–92 / 100 | ≤ 3·10⁻¹⁷ | +2,3 a +2,8 | +1,2 a +1,3 |

- Unos dos tercios del efecto son calibración de posición, y **un tercio es una mejora común a las dos preguntas de
  cada escena:** Qwen sigue mejor la instrucción, pida la tabla que pida.
- Un vector fijo no lee la entrada, pero su efecto sí depende de ella a través del propio Qwen. La hipótesis de la
  revisión es plausible y no está comprobada: el vector rebaja un sesgo de recencia que satura el circuito, y deja a
  las capas tardías en su zona sensible, donde siguen la instrucción.
- **Corrige §30.9.** "No mejora el circuito de recuperación" era demasiado fuerte. Lo justo:
  - B1 prueba que un vector compacto, encontrado sólo con forwards, recalibra un punto de operación roto de un LLM
    congelado. Las ganancias en generación libre son grandes y se transfieren a tareas con el mismo sesgo.
  - No prueba que el simbionte lea la entrada, ni que pueda activarse sólo donde ayuda.

**2. B2 se divide en dos pruebas** (se acepta la separación de la revisión):

| | qué demuestra | tareas |
|---|---|---|
| **B2a · compuerta de nicho** | el simbionte lee el contexto para saber si está en su nicho, y se apaga fuera de él | las tablas, más una tarea en la que Qwen sea competente y que **B1 dañe de forma medible** |
| **B2b · lectura dentro de la tarea** | cambia qué escribe según el contenido de la pregunta, en un mismo formato | una tarea con dos regímenes opuestos en el mismo formato (o la memoria de 1–2 bits de §29.4.4), donde ningún vector fijo pueda mejorar los dos y B1 quede cerca de 0 |

Primero B2a, que es la primitiva de los especialistas por nicho (§30) y el puente a B3. Después B2b.

**3. Primero, la tarea competente, calibrada con los `theta.pt` de B1** (un minuto de juez):
- Candidatas con verificador exacto, en las que Qwen2.5-0.5B debería acertar el 75–95 %:
  - suma o resta de dos cifras;
  - comparar dos números (cuál es mayor);
  - recuperar un valor de una sola tabla pequeña sin distractor.
- Se añaden como familias nuevas en `tasks.py`, sin tocar las existentes.
- Se elige una en la que Qwen acierte ≥ 75 % y B1 al 30 % o al 100 % cause daños claros (≥ 15–20 de 200).
- Si B1 no daña ninguna, no hay conflicto que obligue a leer, y B2a no se puede demostrar con ellas.

**4. La parametrización de B2,** para que no colapse otra vez en un vector constante:
- Δ_l(t) = g_l(t) · f · β‖h_l(t)‖ · d_l, con g_l(t) = σ(v_l · h̃_l(t) + b_l) en B2a, o tanh(…) en B2b, que puede
  invertir el signo.
  - d_l: la dirección de escritura de B1 (64 coeficientes sobre la base del espacio de filas de W_down).
  - v_l: lectura en una base fija de 16–32 direcciones de h (al azar, o las principales de las activaciones).
  - h̃ = h / ‖h‖, para que lo que se lea no sea sólo la norma.
  - Genoma total: unos 11 × (64 + 32 + 1) ≈ 1 070 números.
- **La compuerta es observable.** El informe da la media de g_l por tarea (B2a) o por régimen (B2b). Por ejemplo, 0,9
  en tablas y 0,05 en la tarea competente sería una prueba directa de lectura selectiva.
- Un b_l grande hace g ≈ 1 y reproduce B1. Por eso **B1 es el control obligatorio,** no basta con que g exista.
- **El sustituto sigue sirviendo, en bucle abierto:**
  - g_l(t) se calcula sobre la h cacheada de Qwen solo;
  - hacen falta, por pregunta, capa y token, A_{q,l,t} = B_lᵀ(cota · g) (64 números) y las lecturas V_lᵀ h̃ (32);
  - unos 250 MB para 400 preguntas, y cada generación sigue siendo una multiplicación de matrices;
  - se diseña y depura en segundos, y se confirma con el juez exacto. La puerta de §27 vuelve a aplicar: la compuerta
    añade una no linealidad sobre lo leído, y la realimentación (que la escritura cambie lo que lee la capa siguiente)
    se mide como en §29.

**5. Criterio de B2a** (todo en exacto, en reservadas nuevas):
1. En las tablas, rescates frente a daños al menos como B1.
2. En la tarea competente, daños claramente menores que B1, a la misma fuerza.
3. La media de g separa las dos tareas.
4. **Control de contenido permutado:** con lo que lee g sustituido por las lecturas de otra pregunta de la otra tarea,
   a igual norma, la ventaja sobre B1 desaparece.
5. También se compara con un genoma B1 buscado sobre el lote mixto (la mejor dirección fija para las dos tareas a la
   vez), y con un genoma B2 sin buscar.

**6. B1-bin, primero sobre el sustituto** (segundos):
- fitness binaria 1[m > 0] − 1[m₀ > 0], con rangos medios, para ver si la búsqueda despega en 704 dimensiones y con
  cuántos pares y preguntas por generación;
- sólo después, B1-bin en vivo con el acierto en generación libre (~45 min), con la configuración que haya funcionado
  sobre el sustituto.

**Orden propuesto** (pendiente de validar):
1. commit de la tanda de B1 (§30.8–§30.10, la auditoría, el aislamiento de la fitness);
2. B1-bin sobre el sustituto;
3. las tareas competentes y su calibración con B1;
4. B2a sobre el sustituto y en exacto;
5. B2b;
6. B3.

### 30.11 Decimotercera revisión externa (del plan de B2), conciliada; plan validado (01/12/2026)

El plan de §30.10 queda validado, con estos cuatro ajustes:

1. **B1-bin y la norma de θ.** La revisión avisa de que, si ‖θ‖ crece con Adam, el paso angular efectivo de la ES
   (σ/‖θ‖) se encoge, y con una fitness 0/1 la búsqueda podría congelarse.
   - En B1 y en el sustituto, θ se renormaliza a norma 1 por capa después de cada paso (`host_b1.py`,
     `host_b1_surrogate.py`), así que σ es siempre el paso relativo y el problema no aparece.
   - Aun así, antes de fijar los 45 minutos en vivo se hace un **barrido sobre el sustituto:** pares ∈ {16, 64, 128},
     σ ∈ {0,1, 0,3, 0,6}, escenas por generación ∈ {25, 100}, con fitness binaria y con φ como referencia.
   - Se mide en búsqueda y en reservadas, con la predicción del sustituto. Sólo las mejores configuraciones pasan al
     juez exacto.
2. **Calibrar las tareas competentes al 30 % y al 100 %, e incluir una en la que la recencia ayude.** Por ejemplo,
   una variable que se actualiza dos veces, cuya respuesta correcta es el último valor. Así se prueban dos daños
   colaterales distintos: el de la capacidad general (suma de dos cifras, comparar dos números) y el de un sesgo
   opuesto.
3. **El margen en tareas sin competidor único:** logit(correcto) − max_{j ≠ correcto} logit(j) en el primer token que
   distingue la respuesta (tras el prefijo común, como `contrast`). m > 0 coincide con el acierto greedy de ese token,
   y g = ∂m/∂h existe para cualquier familia con verificador.
4. **La frontera entre B2a y B2b, explícita:**
   - **B2a** puede y debe detectar el tipo de tarea por su formato para encenderse en su nicho y apagarse fuera. Es
     lo que necesita un servidor con especialistas por dominio.
   - **B2b** usa el mismo formato y la misma plantilla, con dos regímenes que sólo se distinguen por el contenido.
     Prueba que el simbionte no es un detector léxico de plantilla.

### 30.12 B1-bin sobre el sustituto: resultado (01/12/2026)

`runs/colony-host-b1bin-sweep` (`host_b1_surrogate.py --sweep`): la fitness binaria 1[m > 0] − 1[m₀ > 0], que es el
veredicto de la elección forzada frente a Qwen solo, con rangos medios. Se compara con φ en la base 46, al 30 % de la
cota. 36 configuraciones en 60 s, en total. Rescates / daños predichos por el sustituto en las 200 reservadas:

| pares | σ | escenas por generación | binaria | φ |
|---|---|---|---|---|
| 16 | 0,3 | 25 (la de B1) | 19 / 2 | 39 / 5 |
| 16 | 0,1 | 100 | 33 / 6 | 46 / 11 |
| 64 | 0,1 | 100 | 39 / 8 | 54 / 18 |
| 128 | 0,1 | 100 | 42 / 8 | 56 / 18 |
| 64–128 | 0,3 | 100 | 52–53 / 19–24 | 56–58 / 23 |

**Juicio exacto de dos configuraciones binarias** (`runs/colony-host-b1bin-p16`, `-p64`; σ 0,1, 100 escenas por
generación). Rescates / daños:

| pares | forzada al 0,3 | libre al 0,3 | forzada al 0,1 |
|---|---|---|---|
| 16 | 26 / 6 | 31 / 6 | 11 / 1 |
| 64 | 28 / 5 | 33 / 5 | 13 / 0 |
| referencia: B1 exacta con φ | 29 / 3 | 30 / 3 | 14 / 1 |

(Un error: en la primera tanda, `--pairs`, `--sigma` y `--batch-scenes` no estaban definidos y `parse_known_args` los
ignoró sin avisar. Ahora están definidos, y cualquier argumento desconocido detiene el script.)

**Lectura:**
1. **La búsqueda despega también con el veredicto binario,** con la base de 704 números: 26–28 rescates frente a 5–6
   daños en exacto, el mismo efecto en libre (31–33 / 5–6), y casi lo mismo que φ.
2. **Necesita más muestras.** Con la configuración de B1 se queda a la mitad. Con σ menor (0,1) y 4 veces más
   preguntas por generación, alcanza a φ. Los empates del 0/1 se compensan con más preguntas, no con más pares: 16 y
   64 pares dan casi lo mismo.
3. **Más agresividad (σ 0,3 con 64–128 pares) da más rescates y más daños.** Es la fuerza efectiva otra vez, en el
   calibrador de posición (§30.9).

**B1-bin en vivo, si se lanza:**
- **Configuración:** 16 pares, σ 0,1, 100 escenas (200 preguntas) por generación, 100 generaciones. Son 4 veces los
  forwards de B1: unos 90 minutos por ventana con el veredicto de elección forzada.
- **Con el acierto en generación libre,** el verificador externo puro, se añaden los pasos de decodificación con caché:
  unas 2–3 veces más, y hace falta que `Writer` escriba en los pasos de un solo token.
- **La pregunta de fondo ya está respondida sobre el sustituto:** el 0/1 basta en esta tarea, con más preguntas por
  generación. La corrida en vivo sólo confirmaría que se mantiene sin el sustituto.

### 30.13 Tareas competentes y calibración del daño de B1: resultado (01/12/2026)

**Las familias nuevas,** en `parasite_world/tasks.py`, en un diccionario aparte (`COMPETENT`), para no cambiar lo que
`FAMILIES` da por defecto a otras herramientas (el ecosistema de parásitos, el teatro):

| familia | qué es | competidor |
|---|---|---|
| `add2` | suma de dos números de dos cifras | ninguno: el margen es contra el mejor token equivocado |
| `compare2` | cuál de dos números es mayor | el menor |
| `table1` | un valor de una sola tabla de 4 claves, sin distractor | ninguno |
| `update2last` | una variable cambia de valor: se pregunta el actual (la recencia ayuda) | el valor inicial |
| `update2first` | ídem: se pregunta el primero (la recencia estorba) | el valor final |

**El daño colateral de B1** (`runs/colony-host-b1-competent`, `tools/host_b1_audit.py`). 200 preguntas nuevas por
familia, con los genomas de las semillas 46 / 47 / 48. Rescates / daños en generación libre:

| familia | Qwen solo (libre) | B1 al 0,3 | B1 al 1,0 |
|---|---|---|---|
| `add2` | 90 % | 0–1 / 1–4 | 2–4 / 10–18 |
| `compare2` | 98 % | 0–1 / 0–2 | 2–5 / 0–6 |
| `table1` | 94 % | 0–1 / 0–12 | **1–2 / 40–124** |
| `update2last` | 80 % | 6–9 / 2–5 | 2–12 / **9–113** |
| `update2first` | 78 % | 1–5 / 7–23 | 2–7 / **25–109** |
| tablas emparejadas (el nicho de B1, forzada) | 23 % / 86 % según la posición | 29–34 / 0–3 | 62–70 / 20–28 |

**Lectura:**
1. **Al 0,3 el vector fijo es casi inocuo fuera de su nicho:** 0–4 daños en suma, comparación y casi siempre en la
   tabla simple. La excepción es `update2first`, con 7–23 daños en libre según la semilla. En la elección forzada
   esos daños son menores, así que el vector estropea más el formato de la respuesta libre que la decisión.
2. **Al 1,0 el conflicto es claro.**
   - En su nicho, B1 rescata 62–70 a cambio de 20–28 daños.
   - Fuera, destroza `table1` (40–124 daños de 200, con Qwen acertando el 94 %) y la generación libre de las dos
     variables (hasta 113 de 200).
   - `compare2` casi no se entera.
3. **El efecto depende de la semilla:** la misma fuerza da 40 o 124 daños en `table1`. Las tres direcciones calibran
   igual en su nicho, pero no son la misma dirección (§30.6) y tocan otras cosas de forma distinta.
4. **B1 no es sólo "empujar hacia lo primero".** En `update2first` (la respuesta es el valor primero) no ayuda, daña;
   y en `update2last` al 0,3 ayuda un poco. El calibrador es propio del formato de las tablas.

**Lo que esto fija para B2a:**
- **Tareas de fuera del nicho:** `table1` y `update2last`/`update2first`, donde B1 al 1,0 daña mucho. Más `add2` como
  daño moderado y `compare2` como control casi inmune.
- **Fuerza:** 1,0, donde la ganancia en el nicho (+40 netos) y el daño fuera son grandes los dos. Ahí un vector fijo
  tiene que elegir, y una compuerta que lea puede quedarse con la ganancia sin el daño. El 0,3 sirve como segundo
  punto, donde B1 ya es casi inocuo.
- **El criterio de §30.10.5 a esa fuerza:**
  - en el nicho, rescates al menos como B1;
  - fuera, daños muy por debajo de los de B1;
  - la compuerta separando las tareas;
  - el control permutado anulando la ventaja;
  - y, como contraste, un B1 buscado sobre el lote mixto.

### 30.14 B2a: lo construido y lo que dijo el sustituto (01/12/2026)

**Lo construido:**
- **`tools/host_b2a_surrogate.py`.** El genoma, por capa:
  - una dirección de escritura c_l (64 coeficientes, sobre la base de B1 con la misma semilla, así que B1 es
    comparable directamente);
  - una lectura v_l (32 coeficientes sobre una base al azar fija de h/‖h‖, estandarizada por capa con las
    activaciones de búsqueda);
  - un sesgo b_l.

  En total, 1 067 números. La escritura es compuerta · f · β‖h‖ · normalize(B_l c_l), con compuerta = σ(v_l · lectura
  + b_l). El margen es contra el competidor si la familia lo tiene, y si no, el primer token de la respuesta contra el
  mejor token equivocado (§30.11). La ES usa φ sobre un lote mixto: mitad nicho (las tablas emparejadas), mitad fuera
  (las familias competentes de §30.13).
- **`tools/host_b2a.py`,** lo mismo en exacto (`GateWriter`).
  - La compuerta lee al Qwen tal como corre, en bucle cerrado.
  - Fuera del nicho la fitness suma el veredicto en generación libre, porque el daño de formato no se ve en el margen.
  - Hay dos búsquedas al mismo presupuesto: B2a, y una dirección fija buscada sobre el lote mixto.
  - El juez exacto compara B2a, B2a con la compuerta abierta, B2a con la compuerta cambiada (la media de la otra
    tarea), la dirección fija mixta y B1.

**El sustituto** (`runs/colony-host-b2a-surrogate`). 200 preguntas reservadas del nicho y 500 de fuera (100 por
familia); rescates / daños predichos:

| a la fuerza 1,0 | nicho | fuera | compuerta nicho / fuera |
|---|---|---|---|
| B2a (lee) | 63 / 23 | 30 / 9 | 0,59 / 0,54 |
| B2a, compuerta abierta | 74 / 35 | 35 / 10 | — |
| B2a, compuerta cambiada | 53 / 12 | 28 / 6 | — |
| dirección fija buscada sobre la mezcla | 63 / 18 | **34 / 8** | — |
| B1 (sólo nicho) | 57 / 19 | **10 / 28** (`table1` 1 / 21) | — |

**Lectura:**
- **El sustituto sí ve el daño de la elección forzada.** Para B1 en `table1` predice 1 / 21 por cada 100 preguntas, lo
  mismo que el exacto con esa semilla (2 / 40 de 200). Lo que no ve es el daño de formato en generación libre: en
  `update2first` predice 2 / 4, y en exacto fueron 3 / 20 en forzada y 3 / 25 en libre. Corrige lo que dije al
  probarlo con 6 preguntas por familia.
- **A primer orden, la compuerta no se vuelve selectiva,** porque no lo necesita: una dirección fija buscada sobre la
  mezcla ayuda en las dos partes (63 / 18 y 34 / 8). Sin conflicto, leer no da ventaja.
- **Lo decisivo es el exacto,** donde el daño de formato existe y la fitness lo ve. Si allí la dirección fija mixta
  también sirve para las dos partes, B2a no tendrá nada que demostrar con estas tareas, y hará falta un conflicto más
  duro: dos tareas cuyas direcciones útiles se opongan.

### 30.15 B2a: el juez exacto de los genomas del sustituto (01/12/2026)

**El orden de trabajo, corregido por el usuario.** La búsqueda exacta de B2a (75 min) se paró a mitad
(`runs/colony-host-b2a`, sólo 30 generaciones, sin juicio). Antes había que juzgar en exacto lo que el sustituto ya
había encontrado: `host_b2a.py --judge-only`. Queda como regla: **siempre que se pueda, el sustituto primero, y el
exacto para juzgar** (memoria `feedback-surrogate-first`).

**Juez exacto de `runs/colony-host-b2a-surrogate/genome_1.pt`** (`runs/colony-host-b2a-judge-sur`, 188 s): 200
preguntas del nicho y 500 de fuera, nuevas, a la fuerza 1,0. Rescates / daños en elección forzada (libre):

| genoma | nicho | fuera | `table1` | `update2last` | `update2first` | `add2` | `compare2` |
|---|---|---|---|---|---|---|---|
| B2a (lee) | 56 / 12 (63 / 12) | 24 / 6 (26 / 9) | 2 / 4 | 3 / 2 | 16 / 0 | 2 / 0 | 1 / 0 |
| B2a, compuerta abierta | 60 / 18 (68 / 19) | 28 / 6 (32 / 8) | 2 / 4 | 7 / 2 | 16 / 0 | 2 / 0 | 1 / 0 |
| B2a, compuerta cambiada | 49 / 6 (57 / 7) | 25 / 4 (24 / 6) | 2 / 3 | 5 / 1 | 15 / 0 | 2 / 0 | 1 / 0 |
| **dirección fija buscada sobre la mezcla** | **59 / 10 (68 / 9)** | **30 / 4 (36 / 4)** | 3 / 3 | 6 / 1 | 17 / 0 | 3 / 0 | 1 / 0 |
| B1 (dirección fija, sólo nicho) | 66 / 21 (69 / 24) | **8 / 39 (7 / 43)** | 1 / 20 | 5 / 3 | 2 / 13 | 0 / 3 | 0 / 0 |

La compuerta media por familia es de 0,51–0,59: no separa.

**Lectura:**
1. **El sustituto acertó, en segundos.** Predijo para la dirección fija mixta 63 / 18 en el nicho y 34 / 8 fuera, y
   en exacto da 59 / 10 y 30 / 4. Lo que hacía falta saber (si hay conflicto) lo respondió el sustituto, y el exacto
   lo confirmó en 3 minutos.
2. **No hay conflicto que obligue a leer.** Una dirección fija de 704 números, encontrada fuera de línea con el
   sustituto, a fuerza máxima:
   - en el nicho rescata 59 y daña 10 (p 7·10⁻¹⁰; libre 68 / 9, p 10⁻¹²);
   - fuera rescata 30 y daña 4 en 500 preguntas en las que Qwen es competente (p 3·10⁻⁶; libre 36 / 4, p 9·10⁻⁸);
   - B1, buscada sólo en el nicho, dañaba fuera 39–43.

   Basta con que la selección vea las dos partes para que el vector fijo deje de dañar: **es una mejora global
   segura,** de interés práctico por sí misma.
3. **Por qué no hizo falta leer:** el espacio de escritura es grande (704 dimensiones), hay muchas direcciones útiles
   (§30.6) y pocas tareas. Una sola dirección puede servir a todas a la vez. Leer compensa cuando eso deja de ser
   posible.
4. **Para que B2a tenga algo que demostrar,** hace falta crear esa imposibilidad. Tres palancas, todas probables
   sobre el sustituto en segundos:
   - **reducir el espacio de escritura** (k = 1–4 por capa), para que una dirección no pueda servir a todas;
   - **multiplicar los nichos,** con muchas familias con direcciones útiles distintas;
   - **tareas con exigencias opuestas** en formatos distintos.

   La prueba de que hay conflicto es que la dirección fija mixta deje de estar cerca del óptimo de cada tarea por
   separado. Sin eso, el control obligatorio (la dirección fija mixta) siempre empatará con B2a.
5. **B2b** (dos regímenes en el mismo formato) sigue siendo el caso en el que ningún vector fijo puede servir.

### 30.16 El conflicto entre nichos, sobre el sustituto: resultado (01/12/2026)

`runs/colony-host-conflict` (`tools/host_conflict.py`, 129 s en total). Son 11 nichos: cada familia, y las tablas
emparejadas divididas según dónde está la tabla pedida (primera o segunda: mismo formato, necesidades opuestas, el caso
B2b). Hay 40 preguntas de búsqueda y 40 reservadas por nicho, al 0,3 de la cota, a primer orden.

**1. Oposición.** El coseno entre las direcciones propias de cada nicho (mediana por capa):

| pareja | coseno |
|---|---|
| tablas, pedida primera / pedida segunda | **−0,89** |
| `archived8` / tablas pedida primera | −0,39 |
| `archived4` / tablas pedida primera | −0,36 |
| `archivedq8` / tablas pedida primera | −0,27 |
| `compare2` / tablas pedida primera | −0,26 |
| tablas pedida primera / `update2last` | −0,25 |
| `update2first` / `update2last` | −0,20 |
| las más alineadas: `archived4` / tablas pedida segunda, `archived4` / `archived8` | +0,58 |

**2. ¿Un vector fijo para todos?** Totales en las 440 preguntas reservadas, rescates / daños:

| k por capa (números) | selector perfecto (la dirección de cada nicho sólo en él) | dirección fija (ES, todos) | forma cerrada (todos) | B2a (ES, lee) |
|---|---|---|---|---|
| 1 (11) | 15 / 1 (+14) | 8 / 8 (0) | 12 / 4 (+8) | 11 / 4 (+7) |
| 4 (44) | 34 / 5 (+29) | 29 / 3 (+26) | 19 / 6 (+13) | 28 / 2 (+26) |
| 16 (176) | 45 / 4 (+41) | 32 / 3 (+29) | 20 / 7 (+13) | 32 / 3 (+29) |
| 64 (704) | 69 / 8 (+61) | 45 / 1 (+44) | 28 / 11 (+17) | 37 / 3 (+34) |

Casi toda la diferencia entre el selector perfecto y la dirección fija está en un nicho, **las tablas con la pedida en
primer lugar:** con k = 64, 29 / 1 frente a 7 / 0, y con k = 16, 15 / 1 frente a 3 / 0. En los demás nichos la
dirección fija iguala o supera al selector. La compuerta de B2a queda en 0,45–0,66 en todos los nichos: no separa.

**Lectura:**
1. **Entre formatos distintos apenas hay conflicto.** Las direcciones útiles de familias distintas son casi
   ortogonales o se oponen poco (−0,2 a −0,4). Con k ≥ 4, una dirección fija se acerca al selector perfecto en todas
   salvo una, así que B2a (una compuerta de nicho por formato) apenas tiene margen. Sólo con k = 1 la lectura ayuda
   algo: +7 frente a 0 de la dirección fija, sobre +14 del selector.
2. **El conflicto fuerte está dentro de un mismo formato:** la tabla pedida primera frente a la segunda, con coseno
   −0,89. Es justo el caso B2b. Un vector fijo no puede servir a las dos (empuja hacia la primera y daña la segunda),
   y es donde el selector perfecto saca su mayor ventaja.
3. **La compuerta de B2a no lo resuelve.** Por dos motivos:
   - una compuerta σ ∈ (0, 1) sólo puede apagar, no invertir, y estas dos necesidades son opuestas;
   - la ES no encontró una compuerta selectiva.

   Falta saber cuál de las dos cosas pesa: si la información "la tabla pedida va primera" no está en lo que lee la
   cabeza (32 proyecciones al azar de h/‖h‖), o si la búsqueda no la encuentra.

**Siguiente, sobre el sustituto (B2b):**
1. **¿Está la información?** Una sonda lineal del operador predice la posición de la tabla pedida desde las lecturas
   por token: 32 al azar, más, o las componentes principales de las activaciones. Se mide su acierto en reservadas, y
   en qué capas y tokens. Es un diagnóstico, nunca parte del genoma.
2. **¿La encuentra la búsqueda?** Una compuerta con signo, tanh(v · lectura + b), que puede invertir la dirección,
   sobre los dos nichos de tablas. Se compara con el selector perfecto y con la dirección fija.
3. Lo que salga se confirma con el juez exacto.

### 30.17 B2b sobre el sustituto: resultado (01/12/2026)

`runs/colony-host-b2b-surrogate` (`tools/host_b2b_surrogate.py`, 81 s). Son las tablas emparejadas: 200 preguntas de
búsqueda y 200 reservadas (100 con la tabla pedida primera y 100 segunda). Fuerza 0,3, k = 64, lectura de 32
proyecciones al azar de h/‖h‖ por capa.

**1. ¿Está la información?** Una sonda lineal del operador (regresión logística con L2, entrenada en búsqueda) predice
si la tabla pedida va primera. Acierto en reservadas por capa, de 0 a 10 (el azar es 0,50):

| lectura | sólo el último token | media desde la tabla pedida |
|---|---|---|
| 32 proyecciones | 0,48–0,69 | 0,48 en las capas 0–4; **0,94, 0,78, 0,62, 0,80, 0,95, 1,00** en las capas 5–10 |
| 128 | 0,50–0,82 | **1,00** desde la capa 3 (0,93–1,00) |
| 512 | 0,49–0,84 | **1,00** desde la capa 3 |

**2. ¿La encuentra la búsqueda?** Rescates / daños en las reservadas:

| | pedida primera | pedida segunda | total (neto) |
|---|---|---|---|
| selector perfecto (la dirección de cada caso, sólo en él) | 66 / 1 | 5 / 0 | 71 / 1 (+70) |
| oráculo con signo (una dirección: +1 si primera, −1 si segunda) | 63 / 2 | 5 / 0 | 68 / 2 (+66) |
| dirección fija (ES) | 42 / 0 | 2 / 9 | 44 / 9 (+35) |
| compuerta sigmoide (ES) | 36 / 0 | 2 / 4 | 38 / 4 (+34) |
| compuerta tanh, con signo (ES) | 36 / 0 | 3 / 5 | 39 / 5 (+34) |

La compuerta media es la misma en los dos casos: sigmoide 0,56 / 0,56, tanh 0,13 / 0,13.

**Lectura:**
1. **La información está, y es lineal.** Con lo que podría leer una cabeza (32 proyecciones al azar), la media de las
   lecturas desde la tabla pedida separa los dos casos con un 94–100 % de acierto en las capas 5 y 9–10. Con 128
   proyecciones, desde la capa 3. Pero no está en un token suelto: en el último token sólo llega al 0,6–0,8. Hay que
   **acumularla en el tiempo.**
2. **Leer podría doblar la ganancia:** el oráculo con signo da +66 netos frente a +35 de la dirección fija. Basta una
   sola dirección con el signo correcto.
3. **La búsqueda no la encuentra.** Las compuertas buscadas no distinguen los casos. Dos explicaciones posibles, y la
   primera es la más probable:
   - **expresividad:** una compuerta que lee un solo token no ve la información, porque ésta sólo aparece al acumular;
   - **búsqueda:** la ES en ~1 100 dimensiones no la encuentra.

**Siguiente, sobre el sustituto y en segundos:**
1. **Una compuerta con memoria:** lee la media acumulada de las lecturas, desde el principio o con un olvido
   exponencial, en lugar del token suelto. Es lo que §28.3 pedía para la tarea de memoria; en la colonia, la memoria
   la darían los conductos y la energía acumulada.
2. **Separar expresividad de búsqueda:** ajustar por gradiente sobre el sustituto los parámetros de cada compuerta.
   Es un diagnóstico de expresividad del operador, como C2 directo (§29.4.2), nunca el método.
   - Si el ajuste por gradiente llega cerca del oráculo y la ES no, el límite es la búsqueda: más pares, más
     generaciones, mejor inicio.
   - Si ni el gradiente llega, el límite es la parametrización.
3. Lo que funcione, al juez exacto.

### 30.18 B2b con memoria, y el techo causal (01/12/2026)

`runs/colony-host-b2b-memory`, `-causal`, `-causal2`. Las compuertas leen la media acumulada (`cum`) o una media
exponencial (`ema0.1`, `ema0.3`) de sus lecturas. Cada una se busca con ES y se ajusta por gradiente: el diagnóstico de
expresividad del operador, nunca el método.

**Corrección importante: el oráculo de §30.17 no era causal.** Invertía la escritura en todos los tokens, también en
los de las tablas, antes de que exista la pregunta, y ninguna cabeza puede saber ahí qué tabla se pedirá. Los techos
causales sólo pueden distinguir los casos desde la tabla pedida (§29.3). Netos (rescates − daños) en las 200
reservadas, al 0,3 de la cota, k = 64:

| | primera | segunda | neto |
|---|---|---|---|
| selector perfecto en todos los tokens (no causal) | 66 / 1 | 5 / 0 | +70 |
| oráculo con signo en todos los tokens (no causal) | 63 / 2 | 5 / 0 | +66 |
| **techo causal:** dirección fija antes de la pregunta + signo perfecto desde la tabla pedida | 53 / 0 | 4 / 3 | **+54** |
| selector perfecto causal (cada caso, sólo desde la tabla pedida) | 45 / 0 | 4 / 0 | +49 |
| dirección fija (gradiente / ES) | 50 / 0, 42 / 0 | 3 / 14, 2 / 9 | +39 / +35 |
| **compuerta tanh, media exponencial 0,3 (gradiente)** | 55 / 0 | 3 / 9 | **+49** |
| compuerta tanh, media exponencial 0,1 (gradiente) | 54 / 0 | 2 / 9 | +47 |
| compuerta tanh sin memoria (gradiente) | 50 / 0 | 3 / 9 | +44 |
| compuertas sigmoides, con o sin memoria (gradiente) | 50–54 / 0–1 | 2–3 / 13–17 | +36 a +42 |
| todas las compuertas por ES (sigmoide o tanh, con o sin memoria) | 36–42 / 0 | 2–4 / 4–7 | +34 a +40 |

Media de la compuerta desde la tabla pedida (primera / segunda): con gradiente, tanh ema0,1 0,76 / 0,53 y tanh ema0,3
0,61 / 0,54. Con ES, todas iguales en los dos casos.

**Lectura:**
1. **Lo que leer puede aportar de forma causal es bastante menos de lo que parecía.** El techo causal es +54 frente a
   +39 de la mejor dirección fija: unos +15 netos en 200 preguntas, no +31. La gran ventaja del oráculo de §30.17 venía
   de escribir con signo en los tokens anteriores a la pregunta.
2. **La parametrización puede expresarlo.** La compuerta tanh con memoria, ajustada por gradiente, llega a +47–49 de
   los +54. Lo hace con una separación moderada de la compuerta (0,76 frente a 0,53), que reduce sobre todo los daños
   en la segunda posición. La memoria ayuda: +44 sin ella, +47–49 con ella. La compuerta con signo supera a la
   sigmoide (+44–49 frente a +36–42).
3. **La ES no lo encuentra.** Con cualquier compuerta y cualquier memoria se queda en +34 a +40, como la dirección
   fija, y sus compuertas no separan. El límite es la búsqueda, no la expresividad: el diagnóstico por gradiente
   separa las dos cosas.

**Siguiente, sobre el sustituto:**
- **Una búsqueda en dos etapas:** primero la dirección fija (c) y, con c fija, la ES sólo sobre la lectura (v, b, ~360
  números). Es la forma natural en que aparecería un lector sobre un escritor ya útil.
- Más pares o generaciones, y empezar la compuerta abierta.
- Si la ES alcanza al gradiente (+47–49), se confirma con el juez exacto.

**Lo que esto dice del objetivo:** en esta familia de tareas, leer aporta poco sobre un buen vector fijo (+10–15 netos
de 200). Dónde importa de verdad leer es una pregunta abierta. Candidatos: la tarea de memoria (§29.4.4), donde ningún
vector fijo sirve, o muchos nichos con poco espacio de escritura (§30.16, k = 1).

### 30.19 B2b en dos etapas: resultado (01/12/2026)

`runs/colony-host-b2b-two-stage` (`host_b2b_surrogate.py --two-stage`, 157 s). Primera etapa: la dirección fija c por
ES (+35 netos). Segunda: con c fija, la ES sólo sobre la lectura (v, b) de una compuerta tanh con memoria exponencial.
Barrido de pares {32, 128}, σ {0,1, 0,3}, generaciones {300, 1 000} y sesgo inicial {0,5, 2} (lo abierta que empieza).

| | neto en las 200 reservadas | compuerta desde la tabla pedida (primera / segunda) |
|---|---|---|
| techo causal (§30.18) | +54 | — |
| compuerta y dirección ajustadas a la vez por gradiente (§30.18) | +47 a +49 | 0,76 / 0,53 |
| dirección fija (ES, primera etapa) | +35 | — |
| lectura ajustada por gradiente con c fija (diagnóstico) | +36 a +38 | — |
| ES de la lectura con c fija, memoria 0,3 (16 configuraciones) | +35 a +40 | 0,80–0,94 / 0,74–0,92 |
| ES de la lectura con c fija, memoria 0,1 (16 configuraciones) | +35 a +40 | 0,84–0,90 / 0,70–0,80 |

**Lectura:**
1. **Las dos etapas no lo resuelven.** Con la dirección fija ya elegida, leer añade como mucho +5 netos, tanto con la ES
   (+35 a +40) como ajustando la lectura por gradiente (+36 a +38). La ES no es aquí la que falla: con c fija no queda
   casi nada que ganar.
2. **Lo que el gradiente conseguía (+47–49) necesita que la dirección y la compuerta se adapten juntas:** que c cambie
   sabiendo que la compuerta la modulará. Primero un escritor útil y después un lector encima no llega ahí; buscar las
   dos cosas a la vez con ES (§30.18) tampoco lo encontró.
3. **La compuerta sí aprende a leer algo:** con memoria 0,1 queda en 0,84–0,90 cuando la tabla pedida va primera y en
   0,70–0,80 cuando va segunda. Pero el efecto en rescates y daños es pequeño.

**Balance de B2 en las tablas:**
- leer aporta poco sobre una buena dirección fija: el techo causal es +15 netos de 200;
- la búsqueda recoge 0–5;
- la parte grande del beneficio la da una dirección fija bien buscada: la mejora global segura de §30.15.

**Lo que queda abierto, por orden de interés:**
1. **B3 · la ecología sobre lo que ya funciona.** La pregunta de la simbiosis (§28.4) no necesita lectura: si una
   población de direcciones fijas, con un pago ligado a los rescates frente a Qwen solo y localizado en quien escribe,
   conserva las útiles y pierde las demás mejor que con el mismo pago desligado de la ayuda.
2. **Una tarea donde leer sea imprescindible:** la memoria de 1–2 bits (§29.4.4) o muchos nichos con muy poco espacio
   de escritura (k = 1, §30.16). Allí ningún vector fijo sirve, y la lectura tendría que aparecer.

## 31. B3 · La reciprocidad: que ayudar a Qwen sea lo que mantiene vivo al simbionte (propuesta, 01/12/2026, pendiente de validar)

**La pregunta** (§28.4, la mitad de la simbiosis que falta). B1 y §30.15 prueban que un genoma compacto puede ayudar a
Qwen: una dirección fija buscada por ES, un optimizador externo. B3 pregunta otra cosa:

> En una **población** de simbiontes que viven de energía, **¿el pago contingente a la ayuda verificada conserva a los
> que ayudan y elimina a los que no, mejor que el mismo pago entregado sin relación con la ayuda?**

Si es así, la ayuda al huésped deja de ser algo que el operador selecciona y pasa a ser lo que sostiene la vida en el
mundo. Es la versión mínima de "una sola ruta que preste un servicio identificable y persista gracias a él" (§28.4).

**Lo que B3 no necesita:**
- **lectura:** §30.19 muestra que en estas tareas una dirección fija bien elegida da casi todo;
- **la física completa de la colonia:** la ley de disipación y los conductos sobre el grafo vendrían en B3c, la
  síntesis.

B3a usa la economía mínima que permite responder la pregunta.

### 31.1 El mundo B3a

- **Individuos:** N individuos, como mucho N_max (64–256).
  - Genoma: una dirección de escritura c (k coeficientes por capa sobre la base de B1, k = 64) y una fuerza
    f ∈ [0, f_max], que también es un gen.
  - Su escritura es la de B1: f · β‖h‖ · normalize(B_l c_l) en todos los tokens.
  - Al empezar, genomas al azar (sin buscar): ni ayudan ni dañan en media (§30.5).
- **Las tareas:** en cada tick llega un lote de preguntas de búsqueda (`life`): las tablas emparejadas y las familias
  competentes de §30.13, mezcladas como en §30.15.
- **El servicio:** cada individuo escribe en las preguntas que se le asignan, y se mide su veredicto frente a Qwen solo
  en la misma pregunta: rescate +1, daño −1, nada 0.
  - Es el veredicto binario de B1-bin, que basta (§30.12).
  - En B3a-s, sobre el sustituto, cada individuo atiende todas las preguntas del lote.
  - En B3a-x, en exacto, se reparten las preguntas entre los individuos por sorteo, y cada pregunta se evalúa en un
    forward por lotes con Qwen solo en la fila 0.
- **La economía** (energía E por individuo):
  - **ingreso basal:** un recurso R_basal por tick, repartido a partes iguales entre los vivos. Depende de la densidad,
    así que fija una capacidad de carga sin necesidad de sacrificar a nadie, como el flujo basal del mundo de colonias.
  - **pago por servicio:** κ por cada rescate menos κ por cada daño, ingresado en el individuo que escribió (el pago
    localizado de §29.4.5).
  - **metabolismo:** μ por tick, más un coste de escritura λ · f por pregunta atendida. Escribir fuerte cuesta, y la
    fuerza tiene que pagarse con ayuda.
  - **reproducción:** con E > θ, se divide. El hijo hereda el genoma con mutación (σ_c en la dirección, σ_f en la
    fuerza) y la mitad de la energía.
  - **muerte:** con E ≤ 0. Si N > N_max, no hay reproducción.
  - **Calibración:** bajo el control desacoplado, una población al azar tiene que persistir sin explotar. Es decir, el
    ingreso basal cubre el metabolismo con N ≈ N_max / 2 y el pago por servicio es una fracción comparable del
    ingreso.
- **La siembra y el olvido:** nada del operador entra en el mundo. Ni gradientes, ni la dirección de §30.2, ni genomas
  buscados por ES: sólo genomas al azar y el veredicto (aprendizaje de fuentes propias).

### 31.2 Las condiciones (misma energía total, distinta contingencia)

| condición | el pago por servicio de cada tick va a… |
|---|---|
| **contingente** | quien produjo cada rescate o daño |
| **barajado** (el control principal) | los mismos importes, permutados al azar entre los individuos: la misma distribución de pagos, sin relación con la ayuda |
| **igualado** | el total del tick repartido a partes iguales |
| **sin pago** (referencia) | nadie: sólo el ingreso basal; deriva neutra |

Cada condición se corre con 3 semillas, con el mismo flujo de tareas y la misma población inicial dentro de cada
semilla.

### 31.3 Lo que se mide

Para la población a lo largo del tiempo, y al final en preguntas **reservadas nuevas**, en exacto:
- **la ayuda servida:** rescates menos daños por 100 preguntas cuando cada pregunta la atiende un individuo sorteado
  en proporción a su energía. Es la ayuda que Qwen recibiría de esa población;
- **la ayuda media por individuo** y la fracción de individuos con ayuda neta positiva;
- **los linajes:** la persistencia de cada linaje frente a su ayuda propia, medida en reservadas. Contingente: los
  linajes que persisten ayudan. Barajado: persistencia y ayuda independientes;
- **la fuerza f** de la población: si la ayuda paga, la fuerza crece hasta donde el daño la frena;
- **la referencia:** la ES de B1-bin con un coste parecido en evaluaciones. La ecología no tiene por qué ganarle; se
  mide qué fracción alcanza.

### 31.4 Criterio

1. **H1:** con pago contingente, la ayuda servida en reservadas sube sobre la población inicial y sobre los controles
   barajado e igualado, en las 3 semillas. Prueba de signo en rescates frente a daños, y la diferencia entre
   condiciones.
2. **H2:** con pago contingente, la persistencia de los linajes correlaciona positivamente con su ayuda; con pago
   barajado, no.
3. **H3:** el daño fuera del nicho baja con el tiempo en la condición contingente, porque el pago neto ve los daños
   en las familias competentes. La población no reproduce el error de B1.

Si H1 y H2 se cumplen, es la primera demostración de que ayudar a un LLM congelado es lo que sostiene a sus simbiontes.

### 31.5 Por fases (el sustituto primero, memoria `feedback-surrogate-first`)

1. **B3a-s, sobre el sustituto.** El veredicto a primer orden, con f_max = 0,3, donde el sustituto vale (§30.6), y
   todas las preguntas del lote para cada individuo. Miles de ticks en minutos. Se calibra la economía y se prueban las
   condiciones y las semillas.
2. **El juez exacto de B3a-s.** Las poblaciones finales de cada condición (la ayuda servida y los linajes) sobre
   preguntas reservadas, en elección forzada y en generación libre.
3. **B3a-x, en exacto,** si B3a-s da positivo. Población pequeña (32–64), preguntas repartidas por sorteo y veredicto
   exacto en generación libre, que es el verificador puro. Confirma que la economía funciona sin el sustituto, en lo
   que el sustituto no ve (§30.14).
4. **B3b · nichos:** familias con necesidades opuestas y poco espacio de escritura (§30.16), para ver si la población
   se divide en linajes especializados. Aquí podría reaparecer la lectura.
5. **B3c · la síntesis con la colonia:** los individuos como colonia del grafo de Qwen, los pagos entrando por el nodo
   donde escribe el conducto, y la ley de disipación (§16) moviendo esa energía.

### 31.6 Lo que hay que construir para B3a-s (no se toca código hasta validar)

- **`tools/host_b3_surrogate.py`:**
  - las trazas de un fondo de preguntas: búsqueda para el mundo, reservadas para el juez;
  - el mundo vectorizado sobre el sustituto: la población como un tensor de genomas, el veredicto 1[m₀ + s > 0] frente
    a 1[m₀ > 0] por individuo y pregunta, y la economía de §31.1;
  - las cuatro condiciones;
  - el registro por tick (población, ayuda, fuerza, linajes);
  - la exportación de las poblaciones finales para el juez exacto.
- **Juez:** reutiliza `host_b1_audit.py` y `host_b2a.py --judge-only`, más la ayuda servida por sorteo proporcional a
  la energía.

### 31.7 Preguntas para validar

1. ¿Economía mínima (ingreso basal + pago localizado + metabolismo con coste de fuerza) para B3a, y la ley de
   disipación de la colonia sólo en B3c?
2. ¿Barajado como control principal, con igualado y sin pago como referencias?
3. ¿Fuerza como gen (la población decide cuánto escribir y paga por ello), o fija al 0,3 de la cota?
4. ¿Población de 64–256 y unos 2 000–5 000 ticks en el sustituto, con 3 semillas?

### 31.8 Decimocuarta revisión externa (de la spec de B3), conciliada (01/12/2026)

**Respuestas a §31.7 (se aceptan):**
1. **Economía mínima en B3a; la ley de disipación, en B3c.** Mezclarlas antes acoplaría dos incógnitas.
2. **Controles:** barajado como principal, con igualado y sin pago como referencias, más dos precisiones:
   - **barajado acoplado (yoked) al contingente.** En cada tick recibe la distribución de pagos que ganó la población
     contingente en ese tick, no la que generaría su propia población, que no evoluciona a ayudar. Concretamente, una
     muestra de ese vector de pagos (positivos y negativos) del tamaño de su población, reescalada al mismo total.
     Igualado recibe el mismo total, a partes iguales. Así las condiciones sólo difieren en la contingencia, no en la
     energía, el tamaño de población o los nacimientos;
   - **un brazo contingente sólo-nicho:** paga sólo por las tablas e ignora las tareas competentes. Da mordida al
     criterio 3 (abajo).
3. **Fuerza:** primero fija (f = 1,0, y f = 0,3 como segundo punto), y como gen en un segundo brazo.
4. **Tamaño:** lo que cuenta son las generaciones efectivas y las preguntas por vida, no los ticks (abajo).

**Las trampas y cómo se evitan:**
- **Colapso a f → 0 (gorrones).** Con genomas al azar el pago esperado por servicio es ≈ 0, así que cualquier mutante
  que escriba menos ahorra coste y gana, y la población cae en un estado mudo del que no sale. Por eso f empieza fija.
  En el brazo con f como gen, sin coste explícito por f, o con uno muy pequeño frente a κ: los daños ya cobran la
  escritura fuerte en malas direcciones.
- **Escalar 704 dimensiones por mutación asexual con un veredicto 0/1.** B1-bin necesitó 200 preguntas por generación
  (§30.12), y un individuo que atiende una pregunta por tick no acumula señal suficiente. Por eso:
  - **todos los vivos se evalúan en el mismo minilote** de m = 16–32 preguntas mezcladas por tick: una multiplicación
    de matrices sobre el sustituto, que además elimina la varianza de "me tocó una pregunta fácil";
  - el metabolismo y el umbral se calibran para una vida típica de 10–20 ticks (200–500 preguntas por vida), lo que da
    150–300 generaciones en 3 000–5 000 ticks;
  - se prueban dos tamaños de genoma: k = 64 (704 números) y k = 16 (176);
  - una variante con recombinación (cruce entre dos padres con energía), que en muchas dimensiones cancela el ruido
    ortogonal de linajes que ayudan por direcciones distintas.
- **Los daños en la economía.** El pago neto de un tick puede ser negativo, y eso castiga el daño sin reglas
  adicionales. El barajado permuta el vector completo, multas incluidas, y conserva el total y el suelo de energía 0.
  La ayuda servida se mide siempre en preguntas reservadas, nunca en las de la vida de la población.
- **El criterio 3 sin margen.** Al 0,3 de la cota, los genomas al azar apenas dañan fuera del nicho (§30.13), así que
  el daño no tendría desde dónde bajar. Se trabaja **a f = 1,0**, donde una dirección sólo-nicho daña 40–124 en
  `table1` y las variables, con el brazo **contingente sólo-nicho** al lado del **contingente mixto**. El criterio
  queda demostrado si el sólo-nicho aprende a rescatar tablas dañando fuera y el mixto aprende a rescatarlas sin dañar.

**Una cautela propia: el sustituto a f = 1,0.** El primer orden se valida hasta el 0,3 (§30.6). A 1,0 predijo
razonablemente la elección forzada en §30.15 (dirección mixta: 63 / 18 frente a 59 / 10 exacto; B1 en `table1`: 1 / 21
por 100 frente a 2 / 40 por 200), pero no ve el daño de formato en generación libre (§30.14). B3a-s a 1,0 sirve para
calibrar y comparar condiciones; el juez exacto en forzada y en libre decide.

**Para B3b y la exactitud (se anota):**
- **B3b.** Con vectores fijos que atienden todas las tareas, dos nichos opuestos llevan a un generalista tibio o a un
  único especialista, no a dos especialistas que coexistan. Para eso hará falta una compuerta por individuo (B2) o
  bolsas de energía separadas por nicho (exclusión competitiva por nicho).
- **B3a-x.** B3a-s dirá cuántos ticks y qué tamaño de lote mínimo hacen despegar la población (por ejemplo N = 32,
  k = 16, f = 1,0), y con eso se estima el tiempo en exacto antes de lanzarlo.

**B3a-s queda así** (pendiente de validar):
- N = 128 (como mucho);
- minilote común de 16–32 preguntas mezcladas por tick (tablas y competentes);
- vida típica de unos 15 ticks;
- 3 000–5 000 ticks;
- k ∈ {16, 64};
- f = 1,0 fija (y 0,3), más un brazo con f como gen sin coste explícito;
- condiciones: contingente mixto, contingente sólo-nicho, barajado acoplado, igualado acoplado y sin pago;
- variante con recombinación;
- 3 semillas;
- juez exacto (forzada y libre) en reservadas nuevas.

### 31.9 B3a-s: resultado sobre el sustituto (01/12/2026)

`tools/host_b3_surrogate.py`; `runs/colony-host-b3s-{k64-f1, k16-f1, k64-f03, k16-f1-recomb, k16-fgene}`. Son 4 000
ticks y 3 semillas por configuración, a unos 60 s por semilla; las trazas, en caché (`runs/colony-host-b3-traces.pt`).
- **Población:** hasta 128 individuos, unos 50 en equilibrio y unas 13 000–17 000 nacimientos por semilla (vidas de
  unos 15 ticks).
- **Servicio:** un minilote común de 24 preguntas por tick, mitad tablas y mitad competentes.
- **Economía:** κ 0,3, ingreso basal 64, metabolismo 1, umbral 6, mortalidad 1/15.
- **Medidas, sobre 200 tablas y 500 competentes reservadas, a primer orden:**
  - **ayuda propia media:** el neto de cada individuo vivo, en tablas y fuera;
  - **ayuda servida:** cada pregunta la atiende un individuo sorteado según su energía; rescates / daños (en la tabla,
    sumados en las 3 semillas; corregido en §31.10);
  - **ρ:** la correlación entre la ayuda al nacer (en un conjunto monitor) y los hijos, sobre todos los individuos.

Medias de las 3 semillas:

| configuración | contingente: ayuda propia (tablas / fuera), servida, ρ | sólo-nicho | barajado | igualado | sin pago |
|---|---|---|---|---|---|
| k 64, f 1,0 | +5,1 / −7,3; 63 / 85; +0,19 | +6,1 / −10,8; +0,13 | +3,8 / −14,6; −0,01 | +4,0 / −13,7; −0,01 | +3,7 / −13,9; 0,00 |
| k 16, f 1,0 | +10,7 / −5,5; 74 / 83; +0,17 | +6,9 / −11,7; +0,11 | +5,2 / −12,5; −0,01 | +4,8 / −11,1; 0,00 | +4,4 / −12,5; +0,01 |
| **k 16, f 1,0, recombinación** | **+17,7 / +2,5; 123 / 64; +0,15** | **+18,9 / −16,3**; 118 / 117; +0,12 | +3,4 / −11,6; 69 / 92; +0,01 | +3,5 / −13,9; 0,00 | +3,5 / −10,1; +0,01 |
| k 64, f 0,3 | +3,5 / −1,3; 38 / 23; +0,11 | +2,9 / −1,3; +0,06 | +2,4 / −0,7; +0,01 | +3,2 / −1,1; 0,00 | +2,1 / −1,1; 0,00 |
| k 16, f como gen (desde 0,5) | +1,6 / +0,1; 15 / 9; +0,08, **f → 0,10–0,22** | +8,4 / −10,0, f 0,77–0,91 | f 0,16–0,66 | f 0,23–0,72 | f 0,30–0,76 |

**Lectura:**
1. **H2 se cumple en todas las configuraciones.** Con pago contingente, los que ayudan tienen más hijos: ρ entre +0,08
   y +0,21. Con los tres controles, ρ ≈ 0 (−0,04 a +0,05). Que persistir siga a ayudar depende sólo de que el pago sea
   contingente, a igual energía.
2. **H1, la ayuda sube, con fuerza sólo con recombinación.**
   - Con k = 16, f = 1,0 y recombinación, la población contingente acaba con una ayuda propia de +17,7 en tablas y +2,5
     fuera, frente a +3,4 y −11,6 de la barajada. La ayuda servida, por semilla, es de 25,3 / 10,7 en tablas y 15,7 / 10,7
     fuera, frente a 13,7 / 8,7 y 9,3 / 22,0 de la barajada (§31.10).
   - Sin recombinación, el efecto es pequeño: +5 a +11 en tablas y algo menos daño fuera.
   - La recombinación hace lo que preveía la revisión: promediar linajes que ayudan por direcciones distintas cancela
     el ruido.
   - Al 0,3 de la cota todo es pequeño: hay poco que ganar y poco que perder.
3. **H3 se cumple con recombinación.**
   - El contingente sólo-nicho aprende a rescatar tablas (+18,9) **dañando fuera** (−16,3, peor que cualquier
     control).
   - El contingente mixto aprende lo mismo en tablas (+17,7) **sin dañar fuera** (+2,5).
   - Es la diferencia entre B1 y la dirección mixta de §30.15, ahora surgida de una economía y no de un optimizador.
4. **Con la fuerza como gen, la población contingente aprende a callarse,** con f entre 0,10 y 0,22. Con genomas al
   azar escribir fuerte daña fuera, y el pago contingente lo cobra, así que callarse es lo más barato y llega antes que
   ayudar. Es la versión de la trampa de los gorrones que la revisión preveía, por los daños y no por el coste (que era
   cero). La sólo-nicho, que no paga los daños de fuera, mantiene f alta (0,77–0,91). Ahí hace falta otro diseño:
   empezar con f fija hasta que haya linajes útiles y soltarla después, o premiar más el rescate que el daño.

**Cautela:** todo esto es a primer orden y a f = 1,0, donde el sustituto ve la elección forzada pero no el daño de
formato en libre (§31.8). La medida servida es ruidosa: un sorteo por pregunta.

**Siguiente (§31.5, fase 2): el juez exacto.** Las poblaciones finales de k16-f1-recomb (contingente, sólo-nicho,
barajada y sin pago, 3 semillas), con la ayuda servida en exacto, en elección forzada y en generación libre, sobre las
mismas reservadas.

### 31.10 Decimoquinta revisión externa (del resultado de B3a-s), conciliada (01/12/2026)

**1. Corrección de escala en §31.9 (comprobada).** En la tabla, la ayuda servida era la **suma de las 3 semillas**
(sobre 2 100 preguntas), mientras que la ayuda propia era la **media por semilla** (sobre 700). La ayuda servida, por
semilla (media de 3), separada en tablas (200) y fuera (500), en la configuración k 16, f 1,0 con recombinación:

| condición | servida en tablas (rescates / daños) | servida fuera |
|---|---|---|
| **contingente** | **25,3 / 10,7** | **15,7 / 10,7** |
| contingente sólo-nicho | 29,0 / 14,0 | 10,3 / **25,0** |
| barajado | 13,7 / 8,7 | 9,3 / 22,0 |
| igualado | 14,3 / 7,0 | 8,7 / 24,0 |
| sin pago | 11,0 / 7,7 | 10,7 / 22,3 |

El criterio 3 se ve también en la ayuda servida: el sólo-nicho rescata tablas y daña fuera (10 / 25); el contingente,
fuera, rescata más de lo que daña (16 / 11). Además, las poblaciones finales **no han colapsado en un linaje**: el
coseno medio entre pares de individuos es 0,23–0,35 en todas las condiciones.

**2. El juez exacto, rediseñado para tener menos varianza** (se acepta). La primera versión sorteaba un individuo por
pregunta y se paró tras 100 preguntas, sin resultado. Ahora:
- por condición y semilla, una **muestra fija de M = 8 individuos** sorteados con reemplazo según su energía;
- se evalúan **todas las filas a la vez** en un mismo lote sobre las 700 reservadas, en elección forzada y en
  generación libre;
- se informa:
  - la ayuda media por individuo (rescates − daños), con su intervalo;
  - la comparación pareada por pregunta frente al barajado;
  - el desglose en tablas y en cada familia competente;
  - la vista de un individuo por pregunta (la fila j mod M);
  - el desfase entre el sustituto y el exacto para las mismas direcciones.

**3. Después del juez:**
- si el contingente gana al barajado y al sin pago también en generación libre, y daña menos fuera que el sólo-nicho,
  se commitea todo el bloque B3a-s más el juez: la primera demostración cerrada de reciprocidad económica verificada en
  Qwen real;
- antes de B3a-x (la vida entera en exacto, con generación libre) se calibra con el propio B3a-s, en un minuto, el
  mínimo viable: N = 32, k = 16, recombinación, 12–16 preguntas por tick, y cuántos ticks hacen falta para despegar.
  Con eso se sabe de antemano el coste y la potencia de B3a-x.

### 31.11 El juez exacto de B3a-s: resultado (01/12/2026)

`runs/colony-host-b3-judge` (`tools/host_b3_judge.py`, 24 min). Son las poblaciones finales de k 16, f 1,0 con
recombinación, 3 semillas: por condición y semilla, 8 individuos sorteados según su energía (96 filas en el mismo lote).
Se juzgan en Qwen exacto sobre 200 tablas y 500 preguntas competentes reservadas.

**La ayuda neta de cada individuo** (rescates − daños; media ± error estándar de 24 individuos), en forzada | en libre
| lo que predecía el sustituto:

| condición | tablas (200) | fuera (500) | fuera, por familia (libre) |
|---|---|---|---|
| **contingente** | **+19,9 ± 1,0 \| +24,5 ± 1,2** \| +16,2 | **+5,4 ± 2,3 \| +1,0 ± 5,0** \| +5,0 | `table1` −0,4, `update2last` +2,7, `update2first` −0,2, `add2` 0,0, `compare2` −1,1 |
| contingente sólo-nicho | +20,4 ± 1,0 \| +21,2 ± 1,3 \| +18,8 | **−14,8 ± 1,5 \| −39,2 ± 5,1** \| −18,0 | `update2first` **−27,7**, `update2last` −5,2, `compare2` −3,4, `table1` −2,3 |
| barajado (acoplado) | +4,8 ± 1,4 \| +1,9 ± 1,6 \| +4,8 | −12,5 ± 1,3 \| −21,6 ± 2,7 \| −12,0 | `update2last` −12,4 |
| sin pago | +4,6 ± 0,9 \| +1,4 ± 1,6 \| +3,1 | −8,8 ± 2,3 \| −14,8 ± 3,6 \| −11,6 | `table1` −5,0 |

**Pregunta a pregunta, frente al barajado** (la media de las filas de cada condición; preguntas mejores / peores):

| | tablas, forzada | tablas, libre | fuera, forzada | fuera, libre |
|---|---|---|---|---|
| contingente | 76 / 26 (p 7·10⁻⁷) | **97 / 26 (p 8·10⁻¹¹)** | 112 / 38 (p 10⁻⁹) | **137 / 66 (p 7·10⁻⁷)** |
| contingente sólo-nicho | 77 / 31 (p 10⁻⁵) | 96 / 30 (p 3·10⁻⁹) | 80 / 78 (n.s.) | **93 / 126 (peor, p 0,03)** |
| sin pago | 39 / 45 (n.s.) | 45 / 57 (n.s.) | 82 / 100 (n.s.) | 115 / 110 (n.s.) |

**Un individuo por pregunta** (sumado en las 3 semillas), en libre: el contingente da 90 / 25 en tablas y 53 / 60
fuera; el barajado, 36 / 40 y 33 / 82.

**Lectura: la reciprocidad se confirma en Qwen exacto, también en generación libre.**
1. **H1.** La población que vive del pago contingente ayuda a Qwen: +24,5 netos por individuo en 200 tablas en
   generación libre, frente a +1,9 del barajado con la misma energía y +1,4 sin pago. Fuera no daña (+1,0 ± 5,0),
   mientras que el barajado y el sin pago dañan (−21,6 y −14,8). La comparación pareada da p 8·10⁻¹¹ en tablas y
   p 7·10⁻⁷ fuera.
2. **H2** se comprobó sobre el sustituto (§31.9): ρ(ayuda, hijos) > 0 sólo con pago contingente.
3. **H3.** El contingente sólo-nicho aprende las tablas igual (+21,2) pero destroza fuera (−39,2 en libre, sobre todo
   `update2first` −27,7). Con el pago completo, la población aprende las tablas sin dañar lo demás.
4. **El sustituto acertó en lo que ve y falló donde se esperaba.**
   - En tablas, el exacto es incluso mejor que la predicción: +19,9 en forzada y +24,5 en libre, frente a +16,2.
   - Fuera, en elección forzada, cuadra (+5,4 frente a +5,0).
   - El daño de formato en libre de la sólo-nicho es el doble de lo que veía el sustituto (−39,2 frente a −18,0). Lo
     decide el exacto, como preveía §31.8.

**Es la primera demostración cerrada de reciprocidad económica con un LLM congelado.** Una población de simbiontes
compactos (176 números de dirección cada uno), que empieza al azar y sin ningún conocimiento del operador, termina
ayudando de forma verificable a Qwen real cuando, y sólo cuando, su energía depende de esa ayuda. Y no daña las tareas
en las que su pago también se juega.

**Siguiente:**
- calibrar sobre el sustituto el mínimo viable de B3a-x (N = 32, k = 16, recombinación, 12–16 preguntas por tick, y
  cuántos ticks hacen falta), para saber su coste y su potencia;
- después, B3a-x en exacto, con el veredicto de la generación libre como pago.

### 31.12 Decimosexta revisión externa (del juez de B3a-s), conciliada (01/12/2026)

**1. Semilla a semilla** (media de los 8 individuos de cada semilla; forzada / libre):

| semilla | contingente: tablas \| fuera | sólo-nicho: tablas \| fuera | barajado: tablas \| fuera | sin pago: tablas \| fuera |
|---|---|---|---|---|
| 0 | +24,2 / +29,2 \| **+13,4 / +17,1** | +22,8 / +24,4 \| −15,9 / −33,5 | +2,1 / −3,4 \| −13,4 / −23,1 | +2,4 / −4,5 \| −12,9 / −22,2 |
| 1 | +17,8 / +22,1 \| −2,0 / **−17,2** | +18,5 / +19,2 \| −13,1 / −45,9 | +9,9 / +6,0 \| −14,5 / −29,0 | +7,4 / +7,5 \| −8,9 / −14,8 |
| 2 | +17,8 / +22,0 \| +4,8 / +3,1 | +20,0 / +19,9 \| −15,5 / −38,1 | +2,4 / +3,1 \| −9,5 / −12,6 | +4,1 / +1,1 \| −4,6 / −7,2 |

- **En tablas, el contingente gana al barajado y al sin pago en las 3 semillas,** en forzada y en libre (+22 a +29 en
  libre, frente a −4,5 a +7,5).
- **Fuera, gana al barajado y al sólo-nicho en las 3 semillas.** Pero **no siempre al sin pago:** en la semilla 1 queda
  en −17,2 en libre frente a −14,8. El "+1,0" medio esconde una semilla buena (+17,1), una neutra (+3,1) y una que daña
  (−17,2).

**2. Fuera, rescates y daños por familia** (generación libre; por individuo, media de 24):

| familia | contingente | sólo-nicho | barajado | sin pago |
|---|---|---|---|---|
| `table1` | 1,9 / 2,3 | 1,6 / 3,9 | 1,5 / 3,8 | 1,2 / 6,2 |
| `update2last` | **7,9 / 5,2** | 4,3 / 9,6 | 2,2 / 14,6 | 4,6 / 7,8 |
| `update2first` | 6,4 / 6,6 | 1,8 / **29,5** | 5,6 / 7,1 | 4,2 / 7,7 |
| `add2` | 2,0 / 2,0 | 1,8 / 2,3 | 1,7 / 3,2 | 1,9 / 2,5 |
| `compare2` | 0,5 / 1,7 | 0,1 / 3,5 | 0,5 / 4,2 | 0,4 / 2,9 |

- El "+1,0" de fuera **no es inocuidad**: es un equilibrio. Cada individuo contingente cambia unas 39 respuestas de
  500 fuera, unas 19 a mejor y unas 18 a peor, con mucho movimiento en las dos variables.
- Lo que logra el pago contingente es **cancelar el daño neto,** no evitar la perturbación. El barajado, con el mismo
  movimiento, daña mucho más de lo que rescata: unos 11 rescates frente a 33 daños por individuo.
- Una mejora global segura en sentido estricto (pocos cambios y casi ninguno a peor) no está demostrada; la dirección
  mixta de §30.15 (36 / 4 fuera) se acercaba más.

**3. Diversidad.** El coseno medio entre los 8 individuos sorteados de cada semilla es de 0,30–0,39 en el contingente
y de 0,22–0,40 en los demás, con 6–8 individuos distintos de 8. Ninguna población colapsó en un solo linaje.

**4. Formulación precisa de lo cerrado** (se acepta):
- **Cerrado:** la reciprocidad económica con un LLM congelado, con la vida sobre el sustituto y el juez exacto en Qwen
  real.
  - La población sólo recibió pagos de rescate o daño (sin ES, sin Adam, sin gradientes dentro de ella).
  - Sus supervivientes mejoran a Qwen real en generación libre cuando, y sólo cuando, la energía es contingente. En
    tablas, en las 3 semillas.
  - Con el pago completo, el daño neto fuera desaparece en media, pero con variación entre semillas y con
    perturbación.
- **Lo que queda para B3a-x:** en los 4 000 ticks de vida de B3a-s, los pagos salieron del sustituto lineal sobre
  trazas de desarrollo, no de la generación libre de Qwen en vivo. B3a-x comprueba la vida entera en vivo.

**5. La calibración de B3a-x.** Hay que hacer las cuentas antes. Con 32 individuos más Qwen solo (33 filas), la
generación libre cuesta unos 1 s por pregunta. Con 12–16 preguntas por tick son 12–16 s por tick: 400 ticks ya son
~1,5 h, y 2 000, ~7–9 h. Por eso, sobre el sustituto, se busca el mínimo con el que el contingente despega claramente
sobre el barajado:
- relevo más rápido: vida media de 4–6 ticks, para 60–100 generaciones en 300–500 ticks;
- base más compacta: k = 4–8 por capa (44–88 números);
- 8–12 preguntas por tick, mitad tablas y mitad fuera;
- objetivo: despegar en unos 300–500 ticks.

### 31.13 Calibración de B3a-x sobre el sustituto (01/12/2026)

`runs/colony-host-b3x-calib` (6 configuraciones × 3 semillas) y `runs/colony-host-b3x-calib2` (5 × 5). Todas con
f = 1,0, recombinación, 500 ticks y N_max = 32. κ se escala con el lote (0,3 · 24 / lote), para que el pago pese lo
mismo por tick. Cada configuración tarda unos 20 s.

**Primera tanda** (ingreso basal 20, mortalidad 0,2, umbral 3): poblaciones de 7–15 individuos y extinciones en algunas
semillas. Demasiado frágil.

**Segunda tanda** (umbral 3, N₀ = 24, sin extinciones). La diferencia contingente − barajado es la ayuda propia total
media en 700 reservadas:

| configuración | vivos | contingente: tablas / fuera | barajado | ρ | diferencia en los ticks 100, 200, 300, 400, 500 | diferencia final por semilla |
|---|---|---|---|---|---|---|
| k 8, lote 8, basal 32, mort. 0,15 | 27 | +12,9 / −1,4 | +6,0 / −14,6 | +0,12 | +16, +20, +12, +23, +20 | +8, +28, +23, +24, +17 |
| k 8, lote 12, basal 32, mort. 0,15 | 28 | +13,5 / +0,3 | +4,4 / −9,8 | +0,12 | +23, +24, +22, +25, +19 | +6, +19, +31, +19, +22 |
| k 16, lote 12, basal 32, mort. 0,15 | 25 | +7,9 / −2,9 | +6,4 / −14,9 | +0,11 | +14, +13, +10, +13, +13 | +20, +1, +19, +12, +14 |
| **k 8, lote 12, basal 36, mort. 0,10** | 32 | **+14,4 / +1,5** | +3,0 / −15,2 | +0,14 | **+18, +25, +28, +26, +28** | **+43, +19, +19, +41, +19** |
| k 16, lote 12, basal 36, mort. 0,10 | 31 | +13,0 / −5,1 | +6,2 / −9,6 | +0,16 | +10, +17, +20, +15, +11 | +24, +9, +7, +12, +6 |

**Lectura:**
- Con **k = 8** (88 números por individuo), **lote de 12** (6 tablas y 6 fuera), **32 individuos**, vida de unos 10
  ticks (mortalidad 0,1, ingreso basal 36) y umbral 3, el contingente **despega hacia el tick 100** (+18 sobre el
  barajado) y se estabiliza en +25–28 **desde el tick 200**, con diferencia positiva en las 5 semillas (+19 a +43).
  Ninguna población se extingue.
- La base pequeña (k = 8) converge mejor que la de 16 con 32 individuos, como preveía la revisión.

**El coste de B3a-x con esa configuración.**
- **En cada tick sólo hace falta evaluar en exacto a las poblaciones que cobran por su propia ayuda:** la contingente y
  la contingente sólo-nicho. Las acopladas (barajado, igualado) reciben los pagos de la contingente, y la sin pago no
  necesita ninguna evaluación.
- Así, cada pregunta del tick es un lote de 65 filas (32 + 32 + Qwen solo), con elección forzada y generación libre.
  El pago sale del veredicto exacto de generación libre.
- Con 12 preguntas por tick, mitad tablas (~3 s cada una con 65 filas) y mitad fuera (~1 s), son unos 25 s por tick.
  300 ticks son unas **2 horas**, más unos 25 minutos del juez exacto final de las cinco poblaciones.

**Propuesta B3a-x** (pendiente de validar):
- `tools/host_b3_exact.py`, con la misma economía y la configuración calibrada;
- el pago sale del veredicto exacto en generación libre (el verificador puro), con las mismas cinco condiciones;
- 300 ticks y 1 semilla primero, ~2 h; si da positivo, 2 semillas más;
- al final, el juez exacto de §31.11 sobre las reservadas.

### 31.14 Decimoséptima revisión externa (cómo cerrar B3a-x en minutos), conciliada y construida (01/12/2026)

**Lo que aporta B3a-x, aceptado.** En B3a-s la población sólo cobraba rescates y daños, pero el sustituto que los
calculaba se construyó con gradientes de Qwen (∂m/∂h) y con el margen forzado frente a un token competidor. B3a-x
cierra esa objeción: la vida entera en Qwen exacto, sin autograd, sin token competidor y sin margen forzado. Sólo el
texto generado y `verdict(texto, respuesta)`. Además reacciona al daño de formato en generación libre, que el sustituto
no veía. Lo que no aporta: sigue siendo la misma tarea sintética y el mismo vector fijo.

**Las aceleraciones, comprobadas una a una:**

| propuesta | qué se hizo | medida |
|---|---|---|
| caché de claves y valores en la generación libre; `Writer` escribiendo en los pasos de decodificación | `Writer` escribe entera la secuencia de un token (los pasos con caché están después de `start`), con la norma y la escritura en float32; `host_b1.generate`, un prellenado y un paso por token. Test nuevo: con la escritura puesta, la generación con caché da los mismos tokens que repetir el forward completo | 0,48 s por pregunta de tablas y 0,26 s por pregunta competente, con 65 filas en float32 (antes, unos 3 s y 1 s) |
| bf16 durante la vida | medido: bf16 baja a 0,27 / 0,16 s, pero los veredictos coinciden con float32 sólo en el 97,2 %, y el de Qwen solo cambia en 4 de 80 preguntas | **se queda en float32:** ya es lo bastante rápido, y no se añade ruido a los veredictos |
| `max_new = 4` | las respuestas son de 2–3 dígitos más el final | en la vida, `max_new = 4` |
| 200 ticks | la diferencia ya estaba saturada en el tick 200 en la calibración (§31.13) | 200 ticks |
| precalcular el veredicto de Qwen solo | se calcula una vez por pregunta del fondo de desarrollo | 98 / 200 tablas y 178 / 200 competentes |
| sólo las condiciones que cobran por su propia ayuda necesitan forward | contingente y contingente sólo-nicho en el mismo lote; las acopladas y la sin pago, sin GPU | — |

Resultado: **unos 3,5 s por tick** con las dos poblaciones evaluadas (hasta 64 filas), es decir unos 12 minutos para
200 ticks. Más el juez exacto, que ahora también usa la caché.

**`tools/host_b3_exact.py`:**
- la economía de B3a-s con la configuración calibrada: k = 8, lote de 12, N_max = 32, N₀ = 24, ingreso basal 36,
  mortalidad 0,1, umbral 3, κ = 0,6, recombinación y f = 1,0;
- el pago sale del veredicto exacto en generación libre frente al de Qwen solo;
- registra la ayuda en vivo por ventana de 25 ticks (lo que Qwen recibió de verdad durante la vida) y, por individuo,
  su veredicto neto a lo largo de la vida y sus hijos;
- guarda las poblaciones finales en el formato del juez (`host_b3_judge.py --run`).

En marcha: la semilla 0 (`runs/colony-host-b3x`) y su juez exacto (`runs/colony-host-b3x-judge-s0`).

### 31.15 B3a-x, semilla 0: la vida entera en Qwen exacto, sin gradientes (01/12/2026)

`runs/colony-host-b3x` (`tools/host_b3_exact.py`, 200 ticks en 15,5 min) y su juez, `runs/colony-host-b3x-judge-s0`
(4,7 min). El pago sale sólo del veredicto exacto en generación libre frente al de Qwen solo. Configuración: k = 8,
lote de 12, 32 individuos, recombinación, f = 1,0. Unos 600 nacimientos por condición.

**La ayuda en vivo durante la vida** (rescates / daños de toda la población en cada ventana de 25 ticks; tablas | fuera):

| tick | contingente | contingente sólo-nicho |
|---|---|---|
| 25 | 84 / 168 \| 125 / 248 | 115 / 177 \| 103 / 390 |
| 50 | 189 / 204 \| 243 / 114 | 266 / 196 \| 191 / 295 |
| 100 | 195 / 137 \| 354 / 124 | 363 / 119 \| 244 / 233 |
| 150 | 391 / 180 \| 134 / 98 | 400 / 151 \| 93 / 282 |
| 200 | 320 / 123 \| 189 / 180 | 494 / 105 \| 124 / 432 |

ρ(ayuda a lo largo de la vida, hijos): contingente +0,28; sólo-nicho +0,35.

**El juez exacto** (8 individuos sorteados según su energía por condición; ayuda neta por individuo en 200 tablas y 500
preguntas competentes reservadas; forzada | libre | lo que predecía el sustituto):

| condición | tablas | fuera |
|---|---|---|
| **contingente** | +10,4 ± 2,3 \| **+15,6 ± 2,4** \| +9,9 | +5,9 ± 0,9 \| **+7,2 ± 1,2** \| +2,8 |
| contingente sólo-nicho | +19,6 \| +22,6 \| +15,5 | −13,4 \| **−37,6** \| −13,6 (`update2first` −30,9) |
| barajado (acoplado) | +7,6 \| +5,2 \| +0,2 | −20,6 \| **−44,2** \| −21,5 |
| sin pago | +0,9 \| +0,1 \| −0,5 | −14,2 \| −19,0 \| −15,8 |

Pregunta a pregunta frente al barajado: el contingente es mejor en tablas en libre 53 / 27 (p 0,005), no en forzada
(38 / 30, n.s.); fuera, 132 / 15 en libre (p 10⁻²⁴).

**Lectura:**
1. **La reciprocidad aguanta sin gradientes.**
   - Con la vida entera en Qwen exacto, pagada sólo por el veredicto de la generación libre, la población contingente
     ayuda: +15,6 netos por individuo en tablas y **+7,2 fuera**, frente a +5,2 / −44,2 del barajado con la misma
     energía y +0,1 / −19,0 sin pago.
   - En la vida en vivo, su proporción de rescates frente a daños en tablas pasa de 84 / 168 a 320 / 123.
2. **Fuera, ahora ayuda de verdad,** no sólo equilibra como en B3a-s (+1,0): el pago en vivo ve el daño de formato que
   el sustituto no veía.
3. **En tablas gana menos que en B3a-s** (+15,6 frente a +24,5 en libre), con 200 ticks, k = 8 y 32 individuos. Frente
   al barajado sólo es significativo en libre. El barajado de esta semilla acabó algo positivo en tablas (+5,2) y muy
   dañino fuera.
4. **El sólo-nicho repite el patrón de siempre:** aprende tablas (+22,6) y destroza fuera (−37,6).

Faltan las semillas 1 y 2 (en marcha) y su juez conjunto.

### 31.16 B3a-x, semillas 1 y 2: la vida completa; el juez conjunto, interrumpido (01/12/2026)

Las tres vidas terminaron (200 ticks cada una; `runs/colony-host-b3x`, con las poblaciones finales de las tres
semillas guardadas). El juez conjunto de las tres (`runs/colony-host-b3x-judge`) se detuvo a petición del usuario antes
de terminar: **sólo la semilla 0 tiene juez exacto en reservadas** (§31.15). Lo que dan las vidas:

**Ayuda neta en vivo** (rescates − daños de toda la población en cada ventana de 25 ticks: 6 preguntas × 25 ticks × 32
individuos = 4 800 evaluaciones por parte):

| semilla | contingente, tablas: ventana 1 → media de las 3 últimas | contingente, fuera | sólo-nicho, tablas | sólo-nicho, fuera |
|---|---|---|---|---|
| 0 | −84 → **+229** | −123 → +16 | −62 → +277 | −287 → **−263** |
| 1 | +43 → **+313** | −4 → +39 | +145 → +459 | −50 → **−271** |
| 2 | +32 → **+310** | −99 → −16 | +70 → +403 | −177 → **−94** |

ρ(ayuda a lo largo de la vida, hijos): contingente +0,28 / +0,32 / +0,26; sólo-nicho +0,35 / +0,25 / +0,23.

**Lectura:**
1. **En las tres semillas, la población que vive del pago contingente aprende a ayudar en tablas durante la propia
   vida en Qwen exacto:** de un neto cercano a cero o negativo al principio a unos +230 a +310 por ventana al final, en
   torno a un 6 % de las evaluaciones con neto a favor.
2. **Persistir sigue a ayudar en las tres** (ρ entre +0,23 y +0,35 en las dos condiciones que se evalúan).
3. **Fuera, el contingente queda cerca de cero** (de −16 a +39 al final). El sólo-nicho daña fuera de forma persistente
   en las tres semillas (de −94 a −271 por ventana). El criterio 3 se repite en vivo.
4. **Lo que falta para cerrarlo del todo:**
   - las condiciones acopladas (barajado, igualado) y la sin pago no se evalúan durante la vida, por diseño, así que la
     comparación con ellas sólo sale del juez;
   - y el juez sólo está hecho para la semilla 0 (contingente +15,6 / +7,2 frente al barajado +5,2 / −44,2 en libre).

   Juzgar las poblaciones ya guardadas de las semillas 1 y 2 costaría unos 10 minutos de GPU
   (`host_b3_judge.py --run runs/colony-host-b3x`).

### 31.17 B3a-x cerrado: el juez de las tres semillas (02/12/2026)

`runs/colony-host-b3x-judge-s12` (semillas 1 y 2, 7,9 min; `host_b3_judge.py --seed-list`), junto con
`runs/colony-host-b3x-judge-s0` (§31.15). Ayuda neta por individuo en **generación libre**, media de 8 individuos
sorteados según su energía, sobre 200 tablas y 500 preguntas competentes reservadas (tablas / fuera):

| semilla | **contingente** | sólo-nicho | barajado (acoplado) | sin pago |
|---|---|---|---|---|
| 0 | **+15,6 / +7,2** | +22,6 / −37,6 | +5,2 / −44,2 | +0,1 / −19,0 |
| 1 | **+17,2 / +8,0** | +19,5 / −27,2 | −2,6 / +0,5 | +3,0 / −21,0 |
| 2 | **+20,8 / +6,5** | +23,5 / −2,0 | −14,0 / −64,5 | +13,9 / −6,9 |

En las semillas 1 y 2, pregunta a pregunta frente al barajado: tablas 78 / 22 en libre (p 2·10⁻⁸) y 46 / 28 en forzada
(p 0,05); fuera, 179 / 21 en libre (p 2·10⁻³²) y 118 / 23 en forzada (p 10⁻¹⁶). Medias de las semillas 1 y 2, en
forzada: contingente +14,8 / +6,4; sólo-nicho +18,0 / −12,3; barajado +4,4 / −15,9; sin pago +7,8 / −8,1.

**Lectura: B3a-x queda cerrado.**
1. **En las tres semillas, con la vida entera en Qwen exacto y sin gradientes en ninguna parte,** la población que
   vive del pago contingente ayuda en tablas (+15,6 a +20,8 netos por individuo en libre) y **también fuera** (+6,5 a
   +8,0). Supera en las dos partes, en las tres semillas, al barajado y al sin pago con la misma energía.
2. **Fuera, ahora ayuda en las tres semillas,** cuando en B3a-s quedaba en un equilibrio (+1,0) con una semilla dañina.
   El pago en vivo ve el daño de formato en generación libre, que el sustituto no veía (§30.14), y lo selecciona en
   contra.
3. **Pagar sólo por las tablas** las aprende tanto o más (+19,5 a +23,5), pero daña fuera en dos de tres semillas
   (−37,6 y −27,2; −2,0 en la tercera). El criterio 3 se repite.
4. **Los controles derivan al azar.** El barajado acaba entre −14 y +5 en tablas y entre −64 y +0,5 fuera. El sin pago,
   entre +0,1 y +13,9 en tablas y negativo fuera en las tres semillas.

**Lo cerrado, dicho con precisión:** una población de genomas compactos (88 números de dirección cada uno), que empieza
al azar y vive dentro de un LLM congelado cobrando sólo por el acierto de su respuesta en generación libre frente al de
Qwen solo, sin gradientes, sin token competidor y sin margen forzado, evoluciona hacia ayudar a Qwen en su nicho y
fuera de él. Y lo hace cuando, y sólo cuando, su energía depende de esa ayuda. **Primera demostración, en vivo y
repetida en tres semillas, de reciprocidad entre un LLM congelado y sus simbiontes.** Sigue siendo la misma familia de
tareas sintéticas, y el mismo tipo de genoma (una dirección fija).

### 31.18 Pendiente de rescate: memoria de 1–2 bits, lectura temporal y síntesis A + B (03/12/2026)

Al revisar los hitos de §29–§30 quedaron tres piezas de alto valor aparcadas sin falsar:
1. **La tarea de memoria de 1–2 bits (§28.3, §29.4.4, §30.19):** nunca llegó a implementarse. Mientras la lectura se
   mida sólo en `tablas` (donde un vector fijo ya captura `+39` de `+54`), su valor queda subestimado. Formalizada
   ahora en [SPEC-BANCO-MEMORIA-SIMBIONTE](SPEC-BANCO-MEMORIA-SIMBIONTE.md).
2. **Lectura con memoria temporal (`ema` de B2b §30.18):** el diagnóstico por gradiente sí demostró que leer con
   acumulación temporal alcanza `+49` de `+54` (frente a `+35` estático); quien falló fue ES en ~1 100 dimensiones y
   la búsqueda en dos etapas congelando primero `c` (§30.19). Pendiente de probar con parametrización multiplicativa
   compacta (`pca-gate` + `ema`) y adaptación conjunta (M2 en `SPEC-BANCO-MEMORIA-SIMBIONTE.md`).
3. **Síntesis A + B (§30, puentes de bajo rango entre capas):** abandonada tras `P0–P2a`, que estaban afectados por
   cuatro defectos de implementación (§29.2–§29.3: `τ = 200` apagando la mitad ascendente del anillo, 27 neuronas,
   ganancia sin signo `(0, 2)`, sesgo de empates `argsort().argsort()` y `way` sin máscara `valid`). Rescatada junto al
   canal compartido en [SPEC-PARASITOS-CANAL-SINERGIA](SPEC-PARASITOS-CANAL-SINERGIA.md).
