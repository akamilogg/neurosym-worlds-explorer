# SPEC · Mundo de colonias: grupos que se forman, persisten y después sirven

Estado (29/11/2026): **la pregunta, reordenada por la auditoría del 29/11** (§1, §16): primero agregación y
persistencia (CG1–CG3), después función. **CO0–CO2 hechos** en `lib/python/colony_world` (§14); CO3 en curso y CO4 sobre el crédito (§14.6–§14.12); el resto de CO4 y CO5, pendientes. Es una línea nueva sobre la fontanería de
[SPEC-ECOSISTEMA-PARASITOS](SPEC-ECOSISTEMA-PARASITOS.md) §17:
- el sustrato extraído de Qwen;
- los kernels de decisión y del paso individual;
- el azar con clave;
- la simulación determinista (§17.15);
- las copias de mundos en un lote (`copy_worlds`).

Cumple [SPEC-VALIDEZ-MEDIDA](SPEC-VALIDEZ-MEDIDA.md): nada se selecciona ni se promueve con una medida que se deje
engañar.

## 1. La pregunta

**¿Bajo qué reglas locales una población inicialmente dispersa forma grupos cuya organización persiste a través del
movimiento de sus miembros, del recambio de individuos o de un cambio en los recursos?** (Auditoría del 29/11/2026,
§16.)

El objetivo es que se formen colonias: que los individuos se agrupen y formen estructuras que se mantengan en el
tiempo. Para qué sirve esa organización es una prueba posterior, no la condición para reconocerla. Tres hitos
sucesivos:

| hito | se da por alcanzado cuando |
|---|---|
| 1. Agregación | desde fundadores dispersos aparecen grupos de vecinos con mayor frecuencia o duración que en mundos comparables donde los individuos responden por separado a la misma comida |
| 2. Persistencia | un grupo conserva continuidad al cambiar la fuente, desplazarse o reemplazar parte de sus miembros; se puede seguir quién se queda, quién entra y qué relaciones o posiciones sobreviven al recambio |
| 3. Función colectiva | interrumpir una interacción concreta deteriora el mantenimiento del grupo o un servicio que presta |

Un ejemplo de servicio, el que la spec planteó primero y queda como prueba del hito 3: ¿puede una población mantener
individuos vivos en una región donde un individuo aislado agotaría su energía antes de que vuelva a haber recursos,
**gracias a una estructura que ella misma construye**?

Si lo consigue, hay una función colectiva medible sin el huésped: el pago por acierto de Qwen vale cero. Es el paso
previo a la simbiosis. Antes de que una colonia aproveche al huésped, la población tiene que formar colonias por su
cuenta, empujada por la física de su mundo y no por una señal del modelo.

**El objeto del experimento es la dependencia colectiva**, no una forma concreta (revisión del 28/11/2026, §15):
- Una población puede migrar junta solo porque todos siguen la misma fuente. Eso no es organización.
- Hay organización colectiva cuando la actividad de unos permite a otros hacer o sostener algo que perderían si esa
  relación se interrumpe.
- La cadena de relevos es el primer ejemplo de esa organización que sabemos poner a prueba, no el único que se busca.
- Las dos preguntas, sucesivas y con respuestas distintas: ¿llega la población a necesitar la organización que ha
  construido? Y, más adelante, ¿puede esa organización prestar un servicio a Qwen?

## 2. Por qué esta línea

En las vidas de [SPEC-ECOSISTEMA-PARASITOS](SPEC-ECOSISTEMA-PARASITOS.md) §17 no se apreció simbiosis.
- La lectura no es que las reglas sean demasiado simples. El mundo ya tiene movimiento por el grafo, señales que se
  depositan, se difunden y decaen, costes individuales y reproducción local.
- Lo que falta es **qué puede conseguir un individuo gracias a la posición y al comportamiento de otros**. Puede seguir
  una señal, encontrar pareja o influir sobre el huésped. Pero no tiene ninguna razón física para quedarse a medio
  camino entre dos regiones cuando en ese punto apenas hay nada para él.
- Ese individuo intermedio es precisamente el que podría convertir dos aglomeraciones en una colonia extendida.
- La energía de aquellas vidas venía solo del veredicto, una señal rara: el 7,5 % de los pares mundo-tarea
  (§17.9–17.10). Aquí la energía es local y continua, así que la geometría tiene consecuencias para quien vive en
  ella.

## 3. Principios

1. **No se premia ninguna forma.** No hay recompensa por ocupar nodos contiguos, conectar las fuentes ni formar
   cadenas. Si la hubiera, habríamos elegido nosotros la solución.
   - El entorno solo da primitivas físicas: recurso, almacén, transferencia con pérdida, movimiento.
   - Que aparezca una solución, y cuál, es el resultado del experimento.
2. **Termodinámica.**
   - La energía entra solo por las fuentes.
   - Sale por el metabolismo, por los costes de actuar y por la pérdida en cada transferencia.
   - Se conserva en todo lo demás.
   - El libro de cuentas lo comprueba en cada tarea (P4 de la spec de parásitos), ahora con fuentes, transferencias y
     pérdidas.
3. **Soluciones rivales admitidas.** La física debe permitir varias soluciones, y ninguna se descarta de antemano:
   - migrar en masa;
   - dividirse y vivir de reservas;
   - sostener una cadena de relevos;
   - individuos lanzadera que van y vienen;
   - recolectores que se mueven y ceden a residentes que se quedan;
   - otra que no hayamos anticipado (§8).
4. **Separar «no puede» de «no lo descubre».** Antes de mirar la evolución, la calibración (§7) fija que un
   individuo aislado no basta y que una estructura puesta a mano sí basta, con el mismo presupuesto. Lo hace en dos
   regímenes: en uno solo cabe organizarse, y en otro también migrar.
5. **Causalidad por intervención.** Una imagen de puntos agrupados no prueba nada: pueden estar juntos porque todos
   encontraron la misma fuente. La prueba es **interrumpir una relación** entre individuos ya establecida y medir qué
   pierde la población (§9). Cada forma de dependencia tiene su intervención, y una vida que ninguna intervención
   afecta se clasifica como estrategia individual.
6. **Sin repoblación automática** durante la medida. Inyectar individuos con energía fresca al bajar del mínimo
   ocultaría justo la diferencia de supervivencia que se busca.
7. **Determinismo.** Las continuaciones de un mismo checkpoint son las mismas vidas hasta la intervención:
   - mismo azar con clave;
   - sumas en punto fijo (§17.15);
   - copias en un lote.

   Lo que difiere entre ellas es la intervención.
8. **El aprendizaje sin veredicto es explícito** (§5.4). Qué experiencia cambia el código de un individuo, y cuándo,
   es parte de la física, no algo heredado sin decir.

## 4. El mundo

### 4.1 Sustrato

- **El grafo:** el de `parasite_world.substrate`. Los nodos son las neuronas intermedias del MLP de Qwen (24 capas ×
  4 864). Cada nodo tiene sus k vecinos más fuertes en la capa siguiente y en la anterior, por la conductancia
  |W_gate W_down| + |W_up W_down|.
- **Las distancias:** las aristas solo unen capas contiguas. Así que la distancia en saltos entre dos regiones es, como
  mínimo, la distancia entre sus capas, y dentro de una capa hay que bajar o subir y volver.
- **Las regiones:** el operador las define por distancia en el grafo (BFS desde un nodo semilla). Así la separación
  entre fuentes, d saltos, es un parámetro explícito y medible.

### 4.2 Sin huésped

En este mundo no se ejecuta el forward de Qwen: el grafo se extrae una vez y la pregunta se resuelve entera en él.
- El tick es la decisión más la física. Sin el forward, que era más de la mitad del tick con 16 mundos (§17.14), el coste
  es solo el de los kernels del mundo.
- Esos kernels están limitados por la latencia y dejan ancho de banda y potencia de sobra (§17.15). Se esperan cientos
  de mundos por lote, y la curva se mide en CO1.
- Las percepciones que venían de las activaciones (norma propia, cambio, media de los vecinos) se sustituyen por las del
  recurso (§5.3). Las demás se mantienen.
- El estado compartido de §17.5 y el crédito de §17.7 se recuperan tick a tick, sin la ronda del huésped: un mecanismo
  de atención sobre lo que la población publicó el tick anterior y un crédito en energía. Cada mundo lleva su canal
  (§14.5).

### 4.3 Recurso y fuentes

- **Recurso:** cada nodo tiene un stock R ≥ 0, que no se difunde. Si se difundiera, el propio recurso haría el
  transporte que la población tiene que descubrir.
- **Disipación:** el stock decae lentamente, a una tasa δ_R por tick. El recurso de una región que nadie aprovecha no
  se acumula sin límite.
- **Fuentes:** dos conjuntos de nodos, A y B, a d saltos uno del otro.
  - Mientras una fuente está activa, inyecta un flujo Φ repartido entre sus nodos.
  - Las fuentes se **alternan** en intervalos de T ticks: mientras A está activa, B está apagada, y al revés.
  - El suministro total por tick es constante.
- **Flujos y conservación:** la energía inyectada entra en el libro de cuentas como `supplied`, y la disipada como
  `dissipated`.

### 4.4 Tiempo

- Un tick es una decisión de cada individuo y un paso de la física.
- Una **época** son 2T ticks: un ciclo de las dos fuentes.
- El número de épocas de una vida se fija para que una estructura tenga tiempo de formarse, perderse y rehacerse
  (CO2).

## 5. El individuo

### 5.1 Lo que no cambia

Se heredan de la spec de parásitos (§6):
- el genoma: semilla de especie y código c;
- los operadores generados en el kernel;
- la herencia, lamarckiana o no según el brazo;
- el movimiento, las señales químicas, el cruce, la reproducción y la muerte.

El aprendizaje en vida no se hereda tal cual: allí cambiaba el código en `end_task(payoff)`, con el pago del veredicto
y una traza de acciones, y aquí no hay veredicto. Su versión sin veredicto está en §5.4.

### 5.2 Lo nuevo

1. **Alimentarse.** Cada tick, un individuo toma del stock de su nodo hasta u_max, con eficiencia η_u. Si en el nodo
   hay varios residentes, el stock se reparte a partes iguales entre los que quieren comer. El reparto se hace en
   punto fijo, en orden de ranura.
2. **Almacén limitado.** La energía de un individuo no pasa de E_max. Lo que comería por encima se queda en el stock,
   no se pierde.
3. **Transferir.** Es la única capacidad social nueva.
   - El individuo cede una fracción τ ∈ [0, 1] de su energía a un nodo vecino, que elige como elige el movimiento: una
     elección de Gumbel sobre puntuaciones propias.
   - La recibe a partes iguales lo que vive en ese nodo. Si no hay nadie, pasa al stock del nodo.
   - Una fracción ℓ se pierde en el camino (`dissipated`).
   - τ y el destino los decide la red del individuo a partir de lo que percibe localmente.
   - Opción (§11): que ℓ dependa de la conductancia de la arista, más baja en las fuertes. Así la geometría de Qwen
     tendría consecuencias físicas.
4. **Acciones (21, `colony_world.ACTIONS`):** moverse y sus tres puntuaciones (stock y dos señales), la fracción a
   ceder y las tres puntuaciones de su destino (stock, energía de los residentes, señal), las dos señales a emitir,
   reproducirse, cruzarse, cuatro de memoria, y la compuerta de publicación con su contenido de cuatro valores
   (§14.5).

### 5.3 Percepciones

Las 21 percepciones de hoy, con estos cambios:
- **Sustituidas:** norma propia, cambio y media de vecinos pasan a ser el stock del nodo, su cambio desde el tick
  anterior y la media del stock en los vecinos ponderada por conductancia.
- **Nuevas:**
  - energía media de los residentes de los nodos vecinos, ponderada por conductancia;
  - energía recibida por transferencia el tick anterior;
  - energía cedida el tick anterior;
  - si su nodo es de fuente (nunca si está activa).
- **Sin reloj de fases:** el individuo no sabe en qué fase está el ciclo. Solo lo deduce de lo que ve.

Son 23 percepciones (`colony_world.PERCEPTS`): las cuatro de memoria, y lo leído del estado compartido (cuatro valores)
con su presencia (§14.5). Las bases del generador cambian de forma,
así que es un genoma nuevo: `colony@1`.

### 5.4 Aprender sin veredicto

Dos condiciones con la misma ecología, como brazos del mismo lote:

1. **Selección.** El código es fijo durante la vida (brazo `c6`: explora, pero el código nunca se actualiza). Solo
   cambia entre generaciones, por mutación, cruce y la muerte de quien no se sostiene.
2. **Plasticidad por el balance propio.** Durante una ventana de `learn_every` ticks, la exploración del individuo se
   acumula en su traza.
   - Al cerrar la ventana, el código se mueve a lo largo de esa traza según la energía que ganó en ella frente a su
     línea base: la regla de tres factores de la spec de parásitos, con el balance como tercer factor.
   - La señal es **privada**: el balance del propio individuo, comido más recibido menos gastado y cedido.
   - **Excluye los traspasos contables de la reproducción.** Lo que un padre entrega a un hijo o a un cruce no cuenta
     como pérdida: si contara, la regla castigaría reproducirse.

Si la plasticidad favorece el acaparamiento (no ceder nunca), es un resultado interpretable sobre el conflicto entre el
beneficio individual y el colectivo, y queda medido frente a la condición de selección.

## 6. Fundadores y vida

- **Población inicial:** N₀ individuos de unas pocas especies, colocados según un **grupo de fundadores**: junto a A,
  repartidos al azar, o en la región intermedia.
- **Réplicas:** cada grupo, con varias semillas, todas en el mismo lote, una por mundo.
- **Mismas reservas al comparar grupos.** Los grupos que se comparan empiezan con la misma energía agregada: si no,
  varias baterías llenas al nacer pueden parecer cooperación.
- **Repoblación:** apagada (principio 6). Una población que se extingue cuenta como resultado.
- **Capacidad de un mundo:** la suficiente para que la reproducción no choque con el techo en el régimen de interés.
  Se ajusta en la calibración y se registra.

## 7. Calibración (CO2)

Se ajustan Φ, T, d, ℓ, δ_R, u_max, E_max, el metabolismo y el coste de moverse. Las referencias se ejecutan con las
reglas físicas de la vida, sin evolución, con el mismo presupuesto de energía. La calibración no debe cerrar de
antemano las alternativas que se quieren observar, así que fija **dos regímenes**:

1. **Régimen de relevos.** Cruzar el corredor de d saltos le cuesta a un viajero más energía de la que lleva:
   - un individuo aislado vive junto a una fuente activa y no atraviesa la mitad apagada;
   - migrar no le sale a cuenta;
   - una cadena puesta a mano, cada miembro cediendo hacia el extremo sin fuente, sostiene vivo ese extremo durante la
     mitad apagada.
2. **Régimen de travesía.** Un viajero cargado sí puede cruzar, pero quedarse aislado durante todo el apagado sigue
   siendo inviable:
   - un individuo que migra a tiempo con el almacén lleno llega vivo a la otra fuente;
   - uno que se queda, no;
   - la cadena a mano también funciona.

   Aquí hay dos salidas físicamente posibles (migrar o sostener una organización), y ver cuál surge dice más de la
   población que verla adoptar la única que cabe.

En los dos:
- Si ninguna cadena puede, la estructura no puede funcionar y hay que cambiar la física.
- Si las referencias se cumplen y la población no lo descubre, el fallo es de descubrimiento, no de física.
- Las calibraciones solo fijan la **viabilidad física**: ningún parámetro se ajusta mirando lo que hace la población
  evolucionada. Los dos regímenes y sus márgenes quedan en el manifiesto.

## 8. Observables

**Los grupos** (hitos 1 y 2, §16), registrados a intervalos cortos (del orden de 50 ticks), no por media época:
- **Grupo:** los vivos de nodos ocupados que están unidos por aristas del grafo (en cualquier sentido), con su
  composición por uid.
- **Duración de un grupo móvil:** un grupo de un instante continúa el del anterior que más miembros comparte con él. Un
  grupo que se desplaza unido conserva su continuidad aunque cambie todos sus nodos.
- **Lugares relevados:** los nodos ocupados de forma sostenida aunque cambien sus ocupantes. Distingue una colonia que
  se mantiene de una sucesión de visitantes.
- **Recambio:** quién se queda, quién entra (de dónde y si es hijo de un miembro) y quién sale o muere. Qué posiciones
  y vecindades sobreviven al recambio.
- **Encuentros:** si dos individuos que se encuentran permanecen juntos más tiempo de lo que lo harían por azar, y si un
  tercero tiene más probabilidad de incorporarse a un grupo que a un nodo vacío comparable.

La persistencia de las rutas que sigue abajo no sirve para esto. Compara los nodos con flujo entre medias épocas: dos
poblaciones distintas que usan el mismo nodo puntúan como persistentes, y un grupo que se desplaza unido puntúa cero.

Por mundo y época:
- **Supervivencia:** vivos en cada región (A, B, intermedia) y por fase.
- **Energía que llega a la región sin fuente:** por transferencia, por migración (individuos que llegan con su
  energía) y por reservas (energía de los que ya estaban).
- **Flujo por las aristas:** energía transferida por cada arista y época. Es la imagen física de una ruta.
- **Persistencia de las rutas:** las aristas con flujo sostenido de una época a la siguiente.
- **Movilidad:** el centroide de la población en distancia a A y a B, y las trayectorias de los individuos que llevan
  energía.
- **Quién sostiene los relevos:** la energía cedida por individuo, la supervivencia de los donantes, su descendencia y
  su linaje. Si todos los donantes desaparecen y la cadena se extingue, hay un problema de cooperación, y aquí se ve
  aislado, sin el ruido del veredicto.

### Clasificación de una vida

Ninguna se premia; solo se nombra. Primero por lo que se observa; después, y solo con una intervención (§9), por la
dependencia:

| estrategia | firma observable | dependencia que lo confirma (§9) |
|---|---|---|
| migración | el centroide sigue a la fuente activa, con poco flujo por transferencia | ninguna: es individual |
| reservas | energía media alta antes del apagado y supervivencia sin flujo | ninguna: es individual |
| cadena | flujo sostenido por las mismas aristas intermedias, con residentes estables | cortar aristas del tramo intermedio |
| lanzaderas | flujo sin residentes estables, con individuos que van y vuelven entre regiones | bloquear la entrega al llegar |
| recolectores y residentes | unos se mueven y ceden, otros se quedan y reciben | bloquear la entrega a los residentes |

Cada vida se clasifica como **individual** (ninguna intervención le afecta más que su control), **colectiva** (alguna
le afecta), **mixta** (convive una estrategia individual con una dependencia) o **todavía sin explicar**: una
organización que no encaja en la tabla. Esta última es un resultado tan válido como los demás, porque el experimento
puede descubrir una solución que el autor no anticipó. La tabla se amplía cuando aparece algo nuevo.

## 9. La prueba causal: interrumpir una dependencia (CO4)

**Para los grupos (hitos 2 y 3, §16), el control social:** desde el mismo checkpoint se deja intacta la comida, y
también las señales que de ella dependan, y solo se perturba la información social local; por ejemplo, barajando entre
nodos comparables las señales que emiten los residentes. Si el grupo del mundo intacto conserva vecinos, o se
recompone, durante más tiempo que su copia de control, hay evidencia de que los individuos contribuyen a mantenerlo.
Las dos continuaciones empiezan con densidad, número de vivos y acceso al recurso comparables.

Para el servicio de abastecimiento remoto, las intervenciones de siempre:

Desde un mismo checkpoint, con una organización ya establecida, salen continuaciones en el mismo lote como copias con
la misma clave. Son idénticas hasta la intervención (§17.15 de la spec de parásitos), así que la diferencia medida es
atribuible a ella y no al ruido.

**Las intervenciones**, cada una con su control de igual magnitud en otra parte:

| intervención | qué bloquea durante K ticks | qué se mantiene | control |
|---|---|---|---|
| corte de aristas | las transferencias por las aristas de un tramo de la ruta | los residentes, vivos y con movimiento | el mismo número de aristas en otra zona de ocupación comparable |
| entrega al llegar | las cesiones de quien llega a la región sin fuente desde lejos | su movimiento y su recolección | las cesiones de un número igual de individuos que no llegan de lejos |
| entrega a los residentes | lo que reciben los que se quedan | lo que ceden los demás, que se pierde como si no hubiera nadie | lo mismo para un número igual de individuos de otra región |

**Qué se mide:** la energía que llega al extremo sin fuente, la supervivencia allí y el tiempo de recuperación. También
se mira si la población reorganiza la dependencia por otra vía: otra ruta, otros portadores.

**Criterio:** una intervención interrumpe el abastecimiento y su control no, más allá de lo que varían las réplicas.
Si además la población la reconstruye por otra vía, hay una organización que presta un servicio y que la población
sabe reparar.

**Réplicas:** se repite desde varios grupos de fundadores y semillas, para saber si es un comportamiento recurrente o
una vida afortunada.

## 10. Después: apéndices y simbiosis

**Apéndices (segunda etapa).** Se introducen solo si se observa su problema. Dos caminos llevan a él:
- **Rutas que se deshacen:** transferencias por las mismas aristas que aparecen una y otra vez, pero se rompen cuando
  uno de sus integrantes se mueve o muere.
- **Lanzaderas que vuelven:** individuos que regresan una y otra vez al mismo punto. Revelan un uso posible de una
  conexión persistente aunque nunca haya existido una cadena de residentes.
- Un apéndice es una conexión persistente que un individuo prolonga un salto invirtiendo energía.
- Transporta más que una transferencia suelta y cuesta mantenerla. Si se deja de invertir, se degrada.
- Varios individuos pueden prolongarla sucesivamente hasta atravesar capas distantes. Su longitud, sus bifurcaciones y
  sus extremos quedan en manos de la población.
- Precedente: los modelos de transporte adaptativo de *Physarum* (Tero et al., 2007) forman redes eficientes acoplando
  flujo, refuerzo local y deterioro de los tubos.

**Orden acordado con el autor (28/11/2026):** primero, si una población evoluciona sobre el grafo de Qwen, sin su
actividad ni su veredicto, hasta formar organizaciones complejas que necesita (CO3–CO5); solo después, si además puede
haber simbiosis. Cuando llegue, el huésped puede volver de dos formas: las fuentes saliendo de las activaciones de Qwen
mientras procesa tareas, o el veredicto como segunda fuente de energía.

**Simbiosis (después).** Pide dos efectos causales observables:
1. que la colonia obtenga ventaja de la actividad real del huésped, como recurso o como señal;
2. que Qwen resuelva mejor alguna tarea con la colonia funcional, y pierda parte de la mejora cuando su organización se
   interrumpe, con una magnitud de perturbación comparable.

Hasta entonces, que una población dispersa llegue a necesitar, y sepa reparar, una organización que sostiene vida a
distancia ya es un resultado propio del proyecto.

## 11. Decisiones abiertas

Fijadas en CO0 como valores por defecto (§14.1); cualquiera se puede variar como condición:

- **Destino de una transferencia:** a los residentes del nodo vecino, como se propone, o al stock del vecino. Lo
  segundo es más simple y convierte el regalo en un bien público. Se pueden probar las dos.
- **Pérdida por conductancia:** ℓ fija, o que dependa de la arista. Con la conductancia, el grafo de Qwen deja de ser
  solo un tablero.
- **Comer:** si comer es una decisión (una salida) o automático cuando hay stock.
- **Especies:** dejar una sola especie al principio reduce las combinaciones y facilita leer las calibraciones.

## 12. Entregas y criterios de aceptación

| fase | qué | acepta cuando |
|---|---|---|
| CO0 | física del recurso, fuentes, comer, almacén, transferencia con pérdida, sin huésped; percepciones y salidas nuevas; libro de cuentas con `supplied` y `dissipated` | tests de conservación (residuo < 1e-3); determinismo bit a bit; sin repoblación |
| CO1 | el tick sin huésped en un grafo CUDA y en kernels, con varios mundos por lote | paridad de los kernels con la referencia en PyTorch; la curva de mundos por lote medida (tick, ms por mundo, ancho de banda) y elegido el tamaño |
| CO2 | calibración en los dos regímenes de §7 (relevos y travesía): individuo aislado, viajero cargado, cadena a mano | los dos regímenes con su margen, registrados en el manifiesto |
| CG1 | observar grupos (§8) en vidas ya registradas y reproducibles: duración de grupos móviles, lugares relevados, recambio, encuentros | medidas sobre las vidas de CO3 sin cambiar su física; los grupos del 137 y del 199 descritos |
| CG2 | piloto de agregación (§16): fundadores dispersos, comida repartida entre varios parches comparables, cambio lento | hito 1 frente a un control donde los individuos responden por separado a la misma comida |
| CG3 | control social (§9) sobre los grupos de CG1 y CG2 | hito 2 evaluado con réplicas, sea cual sea el resultado |
| CO3 | vidas con grupos de fundadores (mismas reservas agregadas) y réplicas, en las dos condiciones de aprendizaje de §5.4 y los dos regímenes; observables de §8 | registros por época; clasificación de cada vida (individual, colectiva, mixta, sin explicar) sin premiar ninguna |
| CO4 | las intervenciones de §9 desde checkpoints, en lote, según la clasificación de CO3 | criterio de §9 evaluado con réplicas; el resultado, sea cual sea, en la spec |
| CO5 (condicional) | apéndices, si CO3 muestra rutas que se deshacen o lanzaderas que vuelven al mismo punto | nueva física con su calibración |

## 13. Riesgos

- **La física elige la solución.** Si los parámetros hacen inviable todo salvo la cadena, la cadena no es un
  descubrimiento. Por eso hay dos regímenes de calibración (§7), y en el de travesía también migrar es viable.
- **El protocolo no reconoce lo que no anticipó.** Por eso la clasificación admite «sin explicar» y la tabla de
  dependencias se amplía cuando aparece algo nuevo (§8).
- **La cooperación no se sostiene.** Ceder energía cuesta al donante, y la herencia puede eliminarlo. Es un resultado
  posible y útil, y lo deja visible el observable de quién sostiene los relevos.
- **Tramposos:** individuos que reciben sin ceder. Quedan registrados por linaje.
- **Escala.** Las estructuras pueden necesitar muchas épocas. Por eso CO1 mide la curva antes de diseñar las vidas, y
  por eso las intervenciones van en lote.

## 14. Implementación (28/11/2026)

### 14.1 CO0

**`lib/python/colony_world/world.py`.** `ColonyWorld` hereda el `World` de los parásitos sin el huésped.
- **Lo que hereda:** las ranuras de capacidad fija, los nacimientos, cruces y muertes con máscaras, el azar con
  clave, las copias (`copy_worlds`) y el determinismo de §17.15.
- **Lo que pone de su parte:**
  - `ColonyPhysics`: los parámetros de §4–§5, con valores por defecto propios y la repoblación apagada (`none`);
  - `regions`: las fuentes A y B, elegidas por la semilla, a `separation` saltos en los dos sentidos del grafo
    dirigido y sin solaparse;
  - 18 percepciones y 16 acciones (`PERCEPTS`, `ACTIONS`): el genoma `colony@1`;
  - el paso `step()`, en el orden de §4.3 y §5.2: fuentes, comer, mantenimiento, ceder, señales, moverse, memoria,
    reproducción, envejecimiento y muerte, decaimiento del recurso, aprendizaje en vida.
- **Sumas:** toda suma de la dinámica va en punto fijo (`_scatter`).
- **Libro de cuentas:** `supplied` y `dissipated`. La energía de un mundo cuenta también el stock de sus nodos.

**Decisiones de §11, como parámetros por defecto:**
- lo cedido va a los residentes del nodo elegido entre los vecinos o el propio, y al stock si no hay nadie;
- la pérdida es fija;
- se come de forma automática, si hay stock y queda sitio en el almacén;
- lo que no cabe en el almacén vuelve al stock del nodo.

**Aprendizaje en vida.** La regla de tres factores de los parásitos, con la energía como señal: cada `learn_every`
ticks, el código se mueve a lo largo de su exploración acumulada, según la energía que el individuo ganó desde la
actualización anterior frente a su línea base.

**Cambios compartidos con `parasite_world`**, sin cambiar su comportamiento (los 80 tests de parásitos siguen pasando):
- `Generator` admite otras dimensiones de entrada y salida;
- `Substrate.save` y `Substrate.load` guardan el grafo sin el modelo
  (`runs/.substrates/qwen05-24L-k8.pt`);
- la repoblación admite `none`;
- los cruces y nacimientos son un método reutilizable (`World._reproduce`).

**Tests** (`tests/test_colony_world.py`, 11):
- geometría de las fuentes;
- genoma propio;
- el sustrato, guardado y cargado;
- conservación con fuentes, comer, ceder y morir;
- alternancia de las fuentes;
- comer acotado por la toma y el almacén;
- lo cedido llega a los residentes o al stock, menos la pérdida;
- sin repoblación un mundo puede extinguirse;
- determinismo en CPU y en GPU;
- una copia vive la misma vida.

Con los de parásitos y el quirófano son 91.

**Prueba de humo sobre el grafo de Qwen** (16 mundos, parámetros por defecto, period 1 000):
- El libro de cuentas cuadra a 1e-5 relativo. El stock va en float32, que acumula ese error a lo largo de miles de
  ticks.
- Con los fundadores al azar o junto a A, las poblaciones de genomas aleatorios se dispersan y se extinguen antes de
  la segunda época: 405 000 movimientos, 66 nacimientos.
- Es el punto de partida de CO2: con estos parámetros ni siquiera quedarse junto a la fuente le sale a cuenta a un
  genoma al azar.
- El tick en PyTorch sin capturar cuesta ~42 ms con 16 mundos: lanzamientos desde Python. Capturarlo y llevarlo a
  kernels es CO1.

### 14.2 Conciliación con la revisión del 28/11/2026 (§15)

El aprendizaje en vida de CO0 restaba al balance lo que el padre entrega al hijo: reproducirse le costaba la mitad de
su energía, así que la regla castigaba reproducirse. Ahora la señal suma de vuelta lo entregado en cruces y
nacimientos durante la ventana (`repro_given`), y un test lo comprueba.

### 14.3 CO1: el tick sin huésped, capturado y en kernels

**Captura.** Sin huésped no queda trabajo de CPU entre ticks. `colony_world.run.Ticker` captura bloques de ticks en
un grafo CUDA y solo los reproduce; la vida capturada es idéntica bit a bit a la ejecutada paso a paso (test). El paso
se dividió en etapas con nombre (`feed`, `upkeep`, `give`, `signal`, `move`, `reproduce`, `die`, `decay`,
`learn_in_life`), con el mismo orden y la misma aritmética, para medirlas y sustituirlas una a una.

**Kernels** (`colony_world/fused.py`, con `kernels=True` por defecto en CUDA):
- **`_decide`:** percepción, exploración, red generada y traza de la exploración en un lanzamiento.
  - Un tile de ranuras libres sale en seguida: con los parámetros por defecto vive ~2–3 % de la capacidad.
  - Sortea la exploración exactamente como `World._n`: Philox por la semilla del flujo, en el desplazamiento
    clave × 64 + columna. Así el kernel y la referencia se comparan con los mismos números.
- **`_learn`:** la actualización del aprendizaje en vida; fuera de su ventana sale en seguida.
- **De la población:** los kernels de la población del mundo de parásitos (emparejamiento por la tabla del nodo, recién
  nacidos), con su propia bandera `World.kernels`.
- **Difusión:** el kernel de difusión de los parásitos para el campo de señales.
- **Memoria:** los búferes del huésped que este mundo no usa (~9 MB por mundo) se liberan.

**Paridad** (tests en GPU frente a la referencia en PyTorch, desde el mismo estado):
- la decisión, incluida la traza;
- el aprendizaje, dentro y fuera de su ventana;
- un paso completo con nacimientos: idénticos los campos discretos, a 1e-5 los continuos;
- un bloque capturado frente al mismo número de ticks en eager.

Con los de parásitos y el quirófano son 96 tests.

**Curva de mundos por lote** (capacidad 4 096, grafo de Qwen, fundadores junto a A):

| mundos | ranuras | ms/tick | µs por mundo y tick | VRAM pico |
|---|---|---|---|---|
| 16 | 65 536 | 3,84 | 240 | 0,48 GB |
| 32 | 131 072 | 6,93 | 217 | 0,92 GB |
| 64 | 262 144 | 12,99 | 203 | 1,81 GB |
| 128 | 524 288 | 25,08 | 196 | 5,19 GB |
| 256 | 1 048 576 | 49,17 | 192 | 8,71 GB |

- **Ganancia:** con 16 mundos, de 24,2 ms eager y 10,96 capturado en PyTorch a 3,84 ms.
- **Escalado:** desde ~32 mundos el coste por mundo es casi constante, unos 0,2 ms por tick. La GPU ya está saturada y
  no hay un punto óptimo que buscar: el tamaño lo deciden la VRAM (hasta ~256 mundos con capacidad 4 096) y el diseño
  del experimento.
- **Lo que queda**, con 64 mundos:

  | etapa | ms |
  |---|---|
  | ceder | 3,1 |
  | señales | 2,9 |
  | reproducción | 2,7 |
  | moverse | 1,9 |
  | comer | 0,8 |
  | decisión | 0,9 |
  | resto | <0,4 cada una |

  - Ceder, moverse y comer siguen en PyTorch sobre todas las ranuras, vivas o no. Unos kernels que solo toquen a los
    vivos, como `_live` en los parásitos, recortarían casi la mitad del tick.
  - Las señales difunden sobre todos los nodos del grafo en cada mundo (116 736 × 16 vecinos), sea cual sea la
    población: es coste físico, no desperdicio.
- **La capacidad:** con ~86 vivos por mundo y 4 096 ranuras, las etapas en PyTorch hacen ~48 veces el trabajo
  necesario. La capacidad es un parámetro físico: la calibración (CO2) dirá cuánta población cabe, y conviene
  ajustarla a eso.

### 14.4 CO2: la calibración

**Instrumento.** `ColonyWorld.script` es del operador, nunca de un individuo evolucionado.
- Unas ranuras actúan por tablas fijas sobre los nodos, una por fase de las fuentes: adónde moverse desde un tick dado
  y a qué nodo ceder qué fracción.
- Esas ranuras comen como cualquiera, y no emiten, no se reproducen ni se cruzan.
- Las tablas se leen en el dispositivo, así que el tick sigue capturado.

**Calibrador** (`colony_world.calibrate`). Las tres referencias de §7 son mundos de un mismo lote sobre una rejilla de
física (240 mundos, 3 ciclos de 2 000 ticks), en el grafo de Qwen con la semilla 11. Las fuentes quedan en las capas 2
y 8, a 6 saltos en los dos sentidos, y el camino más corto de A a B tiene 7 nodos.
- **El que se queda:** un individuo en la semilla de A, con el almacén lleno.
  - Criterio: vive mientras A está activa y muere antes del final de la mitad apagada, con un margen ≥ 0,2 de esa
    mitad.
- **El viajero:** con el almacén lleno, sigue a la fuente activa por el camino más corto en cuanto cambia.
  - El coste del viaje es determinista, d × (coste de moverse + metabolismo).
  - Relevos: ese coste es al menos 1,2 almacenes y el viajero no llega.
  - Travesía: el coste es como mucho 0,8 almacenes y el viajero sobrevive a los tres ciclos.
- **La cadena:** un individuo en cada nodo del camino, cada uno cediendo una fracción τ (0,05, 0,15 o 0,3) hacia el
  extremo sin fuente.
  - Criterio: todos vivos al final, y el eslabón más débil del último ciclo con al menos 0,2 de un almacén.
- **Elección:** los dos regímenes se eligen sobre una misma base (flujo, decaimiento, almacén, pérdida), de modo que
  solo difieran en el coste de moverse.

**Resultado** (`runs/colony-calibration-2`): 6 de 48 puntos son de relevos y 6 de travesía, y los dos regímenes
comparten bases.
- El **decaimiento del recurso** decide si quedarse funciona. Con 0,005, el sobrante del nodo dura lo bastante para
  atravesar la mitad apagada. Con 0,02, el que se queda muere un 30–35 % antes del final.
- El **almacén** es el límite. Con 0,8 el que se queda sobrevive o muere justo al final. Con 0,5 el criterio se
  cumple con margen.
- La **pérdida de transferencia** apenas cambia la cadena en 6 saltos. El eslabón más débil es la cabeza, limitada por
  lo que come (dos nodos del camino son de la fuente). Con ℓ = 0,1 el margen sigue en 0,34.

**Los dos regímenes** (`colony_world.regimes`, versionados). Comparten flujo 0,2, decaimiento 0,02, almacén 0,5,
pérdida 0,1, toma 0,02, eficiencia 0,9, metabolismo 1e-3, periodo 1 000, separación 6 y radio 1:

| | coste de moverse | viaje / almacén | el que se queda | cadena (eslabón más débil) |
|---|---|---|---|---|
| relevos | 0,15 | 1,81 | muere a 0,65 de la mitad apagada | 0,34 de un almacén |
| travesía | 0,02 | 0,25 | igual | igual |

- **La pérdida:** de las tres viables (0,02, 0,05 y 0,1) tomo la mayor, para que transportar cueste de verdad (§3,
  principio 2).
- **Para una vida**, `regimes.physics(nombre)` deja en sus valores de vida lo que la calibración solo fijó para sus
  referencias (capacidad, especies, aprendizaje). Pone el umbral de reproducción en el 80 % del almacén y el de cruce
  en el 70 %, porque reproducirse tiene que caber en el almacén, y da a los fundadores el almacén lleno.

**Límite de las referencias.** El que se queda no busca sobrantes en los otros 16 nodos de su fuente.
- Uno que lo hiciera llenaría el almacén con el sobrante mientras durase: decae al 2 % por tick, así que dura del orden
  de 50–150 ticks.
- Después le quedaría el almacén (0,5 / 1e-3 = 500 ticks), y no llegaría a los 1 000 de la mitad apagada.
- Es el almacén limitado lo que cierra esa salida, no la falta de recurso.

### 14.5 El estado compartido y el crédito, recuperados (28/11/2026)

A petición del autor, se recupera el estado compartido de SPEC-ECOSISTEMA-PARASITOS §17.5. Es, al final, un mecanismo
de atención. Con él vuelve el crédito de §17.7: allí era lo que repartió la descendencia entre muchos más linajes (§17.9),
el indicio de una población más sana. El tablón solo, sin crédito, no lo había hecho.

**La atención** (`ColonyWorld._read`, `_publish`, `commit`):
- **Qué hay en el tablón:** cada mundo tiene `shared_slots` ranuras de cuatro valores, la suma ponderada de lo
  publicado en cada una y su peso.
- **Leer:** al decidir, cada individuo lee el estado que dejó el tick anterior. Sus claves de lectura (el código con su
  exploración, enmarcado por la especie) dan una atención sobre las ranuras; lee la media de cada ranura así ponderada,
  y su presencia (cuánto peso había).
- **Percibirlo:** lo leído y la presencia son percepciones.
- **Publicar:** la compuerta (una acción) por sus claves de escritura, con un contenido de cuatro valores, a un coste
  `publish_cost` (1e-4).
- **Unirse al estado:** lo publicado se une al final del tick, sobre lo que el estado conserva del anterior
  (`shared_decay`). Leer lo del tick anterior es la versión natural sin capas: no hay ronda dentro del tick.

**El canal de cada mundo** (`channels`), las condiciones de un mismo lote:

| canal | lee | publica |
|---|---|---|
| `shared` | su propio estado | sí |
| `silent` | nada | sí |
| `shuffled` | el del mundo siguiente | sí |
| `off` | nada | no |

**El crédito en energía** (`credit_channel`, `channel_credit` = λ, 0,5 por defecto como en los parásitos):
- **Quién paga y cuánto:** quien lee el estado de su propio mundo cede la fracción λ de lo que comió ese tick.
- **A quién va:** a quienes escribieron lo que leyó, en proporción a su peso en las ranuras leídas.
- **Solo escritores vivos:** paga por la parte escrita por alguien que sigue vivo y es el mismo individuo, comprobado
  por su uid. Una ranura reutilizada por un recién nacido no cobra lo que escribió quien murió.
- **Conservación:** la energía pasa de lectores a escritores. Lo que supera el almacén de un escritor vuelve al stock
  de su nodo, y el libro de cuentas lo anota como `credit`, sin crearla ni destruirla.
- **Por qué es la traducción del original:** allí el crédito repartía el pago del veredicto por elegibilidad; aquí no
  hay veredicto, y la ganancia que la información puede ayudar a conseguir es la comida.

**En los kernels:**
- La decisión lee y publica en el mismo lanzamiento: la atención en registros y las sumas por mundo en punto fijo,
  una suma por tile si este cae en un solo mundo.
- El crédito y el cierre del tablón siguen en PyTorch.

**Pruebas:**
- paridad del kernel con la referencia en los tres canales (lo leído, la presencia, la atención, lo publicado y sus
  sumas);
- un paso completo con crédito;
- cada canal lee y publica lo que debe;
- el crédito va a los escritores vivos, en la cantidad esperada;
- una vida con atención y crédito conserva la energía.

Con los de parásitos y el quirófano son 102 tests.

**Coste:** el tick sube de 3,84 a 4,96 ms con 16 mundos y de 13,0 a 16,4 con 64. Casi todo es el crédito en PyTorch
sobre todas las ranuras, y llevarlo a kernels lo recortaría.

**La calibración sigue valiendo:** sus referencias ni publican ni pagan crédito.

### 14.6 CO3: lo que hizo falta para que una vida empiece (28/11/2026)

`colony_world/life.py`: cada condición es un mundo del mismo lote:
- régimen (relevos, travesía);
- aprendizaje (selección, arm c6: el código fijo en vida; plasticidad sobre el balance privado, §5.4);
- canal (estado compartido con crédito λ = 0,5, estado compartido sin crédito, sin estado);
- fundadores (sobre A, en el corredor, en cualquier nodo del hábitat);
- réplicas.

Se registra al final de cada media época (cuando cambian las fuentes) y cada vida recibe una etiqueta observacional
(§8). Que la población dependa de su organización lo muestra CO4, por intervención.

Los primeros ensayos se extinguieron todos. Tres causas, cada una con su arreglo de principio:

1. **Genomas indecisos.** Con los pesos de salida del generador, las salidas de un genoma al azar quedan cerca de
   cero: moverse y ceder salen a la mitad, y cada fundador cede y vaga su energía en decenas de ticks.
   - `output_spread` (4 por defecto) escala las filas de salida para que los logits de genomas al azar tengan esa
     desviación típica.
   - Un genoma al azar decide algo, aunque sea al azar.
2. **Nada que seleccionar antes de que alguien se reproduzca.** Una vida empieza con un **arranque** de `bootstrap`
   épocas:
   - un mundo por debajo del número de fundadores recibe hijos mutados de sus supervivientes, con los padres sorteados
     por su energía;
   - después la repoblación se apaga y empieza la medida.

   El principio 6 prohíbe repoblar durante la medida, no antes.
3. **Un sustrato demasiado grande para una fuente sin gradiente.** Una fuente son 17 nodos en un grafo de 116 736. El
   stock no se difunde (§4.3), así que no hay rastro que lleve hasta ella, y quien se aleja dos saltos no vuelve.
   - Con todo el grafo, y luego con un margen de 2 saltos (6 639 nodos), ninguna vida pasó el arranque: R_A se quedaba
     en su equilibrio sin comer.
   - **El hábitat** (`habitat_margin`) acota el mundo, como una placa de Petri: las dos fuentes y los caminos de una a
     otra como mucho `habitat_margin` saltos más largos que el más corto, en los dos sentidos (el grafo es dirigido).
   - Mover o ceder fuera del hábitat no es válido.
   - Con margen 0 son 122 nodos (los márgenes impares no añaden nodos: las aristas solo unen capas contiguas).
   - El hábitat no elige la solución: la cadena, la migración, las lanzaderas y las reservas caben igual en él; solo
     quita el resto del grafo, donde nada se puede comer.

**El ensayo con margen 0** (36 mundos, una réplica, 8 épocas de arranque y 3 de medida): sobreviven 3 mundos, todos de
travesía y sin canal, cada uno de un solo linaje. La población sigue a la fuente activa: ~45 en ella y ~0 en la
apagada, con un centroide que se desplaza 4 de los 6 saltos.
- Ninguna energía llega a la fuente apagada: quien se va llega cuando la otra ya está encendida.
- Por eso la clasificación mira la migración antes que «no hay vida en la fuente apagada».

**La vida CO3 completa con margen 0** (`runs/colony-co3`: 108 mundos, 10 épocas de arranque y 20 de medida, 15 min):
**las 108 se extinguen** en la primera época de la medida. Durante el arranque:
- la población (~66 por mundo) vive de lo inyectado: ~80 inyecciones y ~120 nacimientos por mundo y media época;
- en la fuente activa hay ~3 individuos por mundo, y su stock se queda en el equilibrio sin comer (9,6 de 10);
- el linaje efectivo cae a 1 en la primera época.

El ensayo de 3 supervivientes de 36 fue suerte. Es el caso de §7 «la población no lo descubre», pero trivial:
1. **No hay escalón.** En los dos regímenes calibrados, la estrategia más simple, quedarse en una fuente y comer, no
   cruza una mitad apagada (principio 4). La siguiente, cruzar o encadenarse, no tiene ningún gradiente que la
   anuncie: el stock no se difunde, y la elección de destino solo ve el stock y las señales de los vecinos. Ningún
   linaje vive una época entera, así que no hay selección acumulada.
2. **El arranque selecciona otra cosa.** Un inyectado nace con un almacén lleno (0,5), por encima del umbral de
   reproducción (0,4). La selección del arranque premia reproducirse al llegar, no comer.

**El contraste de las estaciones** (`contrast`, por mundo): la fuente activa recibe Φ(1+c)/2 y la apagada Φ(1−c)/2.
El suministro total no cambia, y c = 1 es la física de §4.3. Ensayo de 36 mundos con 4 épocas de arranque y 4 de
medida:

| c | mundos vivos | vivos | linajes efectivos |
|---|---|---|---|
| 0 | 36 | 1 443 | 9,4 |
| 0,5 | 36 | 1 324 | 4,5 |
| 0,75 | 30 | 436 | 1,5 |
| 0,9 | 2 | 117 | ~0 |

- Con c ≤ 0,5 hay residentes en las dos fuentes y la pregunta no se plantea: sus etiquetas («recolectores y
  residentes») salen de cesiones minúsculas y no significan nada.
- El umbral de viabilidad está entre 0,75 y 0,9.

### 14.7 La escalera de contraste (28/11/2026, decidida con el usuario)

Una vida sube una escalera de contraste fijada de antemano, sin mirar la población (`life.LADDER`, `--ladder
c:épocas,...`):

| tramo | c | épocas |
|---|---|---|
| arranque | 0,5 | 10 |
| establecerse | 0,5 | 5 |
| | 0,75 | 5 |
| | 0,9 | 5 |
| la medida | 1 | 20 |

- **El último tramo es la medida de CO3**, con la física de los regímenes calibrados.
- **Una sola vida por mundo.** El contraste se cambia en sitio (`cw["contrast"]`), así que los ticks capturados lo leen
  sin volver a capturar.
- **Lo que llega a cada tramo:** cada vida registra el último tramo en que tuvo vivos (`last_stage`), y el resumen,
  cuántas llegan a cada tramo (`survivors_by_stage`).

Así hay un antepasado viable y la presión por transportar crece poco a poco, sin premiar ninguna forma (principio 1).

**Los dos arreglos que la acompañan:**
1. **El arranque:** quien se repone nace con `bootstrap_energy` = 0,5 almacenes. Queda por debajo del umbral de
   reproducción, así que debe comer antes de reproducirse. El libro de cuentas anota la diferencia como `injected`.
2. **La clasificación pide un transporte apreciable.**
   - Lo cedido más lo llevado a la fuente apagada se compara con lo que cuesta vivir allí durante esas mitades: el
     metabolismo por T por los que hay.
   - Por debajo del 10%, la vida es de «reservas», o de «migración» si el centroide se desplaza al menos d/2.
   - Cadena, lanzaderas y recolectores solo con un transporte apreciable.
   - Cada vida registra la fracción (`brought_share`).

**Ensayo** (36 mundos, una réplica, escalera 2-2-2-2 épocas tras 3 de arranque):

| tramo | mundos que llegan |
|---|---|
| c = 0,5 | 36 |
| c = 0,75 | 36 |
| c = 0,9 | 31 |
| c = 1 | 9 |

Al final quedan 2 mundos vivos, los dos de travesía y de «reservas»:
- **Uno, con crédito:** 5 vivos, una fracción traída del 3%, crédito 20.
- **Otro, sin canal y con plasticidad:** 91 vivos y un desplazamiento de 3,8 saltos. Ahora se clasificaría como
  migración.

**La vida completa** (`runs/colony-co3-ladder`, 108 mundos, 45 épocas, 23 min):

| tramo | mundos que llegan |
|---|---|
| c = 0,5 | 108 |
| c = 0,75 | 108 |
| c = 0,9 | 90 |
| c = 1 | 24 |

Al final viven 6. **Los 6 son del canal con crédito**: 6 de 36, frente a 0 de 72 en los demás canales (por azar,
p ≈ 0,001). Hay 3 de relevos y 3 de travesía, 5 con plasticidad, y todos con poblaciones pequeñas: de 5 a 14 vivos y
de 1 a 2 linajes efectivos.

**Repetición con el observable del crédito** (`runs/colony-co3-ladder2`):
- Da las mismas vidas, media época a media época: el determinismo de §14.1 se sostiene en una vida de 45 épocas.
- `credit_in_off` es lo que el crédito paga a quienes están en la fuente apagada. En las 6 vidas cubre entre el 80% y
  el 218% de lo que cuesta vivir allí.
- Las 6 se clasifican como «alimentadas por el canal».
- En 4 de ellas no llega ninguna cesión ni nadie que traiga energía. En las otras 2, las cesiones suman algo más.

**Qué significa:**
- El crédito de §14.5 paga al escritor esté donde esté, sin pérdida y sin coste de moverse. Los que comen en la fuente
  activa leen el estado compartido y pagan a quienes escribieron. Si esos escritores están en la fuente apagada,
  el canal lleva hasta allí la energía de la fuente activa.
- Es una dependencia colectiva real: los de la fuente apagada viven de los lectores de la activa.
- Pero recorre los d saltos sin la pérdida ℓ por salto que la calibración (§7) cobra a una cadena. La calibración no
  contempló el canal, porque sus referencias ni publican ni pagan.
- Falta la prueba causal de CO4: cortar el crédito desde el checkpoint de c = 1 y ver si esas poblaciones mueren.

**Decisión abierta:** ¿el crédito es un transporte legítimo sin distancia, como un mercado de información, o debe pagar
la física del mundo, perdiendo (1−ℓ)^saltos entre lector y escritor? Con el hábitat de 122 nodos, las distancias entre
todos los pares caben en una tabla.

### 14.8 CO4 sobre el crédito, y un crédito que paga la distancia (28/11/2026)

**La intervención** (`colony_world/intervene.py`):
- Se reconstruye el lote de una vida desde su manifiesto, se restaura un checkpoint y cada mundo elegido continúa como
  varias copias en un lote nuevo (`copy_worlds`), con la misma clave.
- **Brazos:**
  - intacto;
  - sin crédito (su parte a 0; el estado compartido se sigue leyendo y escribiendo);
  - bloqueado en la fuente apagada: no se paga a ningún escritor que esté en ella;
  - bloqueado en el resto, como control: solo se paga a los de la fuente apagada.
- `credit_block` es el instrumento del operador, por mundo. El lector paga solo por los escritores a los que se paga.
- Las copias intactas deben repetir la vida original media época a media época. El resumen lo comprueba
  (`intact_matches_life`).

**Resultado** (`runs/colony-co4-credit`): desde el checkpoint en que empieza c = 1, los 19 mundos con crédito que
seguían vivos continuaron 20 épocas en cada brazo:

| brazo | sobreviven |
|---|---|
| intacto | 6 |
| sin crédito | 0 |
| bloqueado en la fuente apagada | 0 |
| bloqueado en el resto (control) | 6 |

Las copias intactas repiten la vida original exactamente, también en un lote de otro tamaño (76 mundos frente a 108).
**La supervivencia depende causalmente del crédito pagado a quienes están en la fuente apagada.** Es la primera
dependencia colectiva probada por intervención en este mundo.

**Un crédito que paga la física del mundo** (`credit_loss`, por mundo):
- Lo que un lector paga a un escritor pierde `transfer_loss` por cada salto entre sus nodos, elevado a `credit_loss`:
  - 0 es el crédito libre de §14.5;
  - 1 pierde lo mismo que una cesión pasada de mano en mano.
- Lo perdido va a `dissipated`.
- **Los saltos entre los nodos del hábitat** (`habitat_hops`) se calculan una vez, moviéndose dentro del hábitat:
  122 × 122 con margen 0.
- **El pago, en dos pasos:**
  - el precio por unidad de peso se suma por mundo y nodo del lector en punto fijo;
  - se lleva a cada nodo de escritor en sumas enteras exactas, por trozos de 8 nodos de lector.

  El resultado no depende del tamaño del lote. Se descartó un matmul en coma flotante: cuBLAS puede elegir otro
  algoritmo según el lote, y las copias dejarían de repetir la vida.
- En la vida es un canal más: `lossy credit`, junto a `credit`, `shared` y `none`.

**Un fallo del arranque, corregido:**
- Un repuesto cuyo padre tenía el nodo lleno caía en un nodo al azar de todo el grafo, fuera del hábitat, de donde no
  podía volver. En la época 10 de `runs/colony-co3-ladder2` era un tercio de la población (2 438 de 7 055).
- `World._random_node` es ahora el punto de extensión: el mundo de colonias sortea dentro del hábitat, y el de parásitos
  sigue sorteando en todo el sustrato, con las mismas tiradas.
- Las vidas anteriores a este arreglo (`ladder`, `ladder2`) arrancaron con esa pérdida.

**Pruebas:**
- el crédito que viaja pierde 0,9^d y lo anota como disipado;
- una vida con ese crédito conserva la energía, y sus copias la repiten;
- los repuestos caen en el hábitat.

En total son 112 tests.

### 14.9 Iterando la física: dónde se rompe la cadena del descubrimiento (28/11/2026)

**La escalera de contraste con cuatro canales** (`runs/colony-co3-ladder3`: 144 mundos, el arranque ya corregido):

| tramo | mundos que llegan |
|---|---|
| c = 0,5 | 144 |
| c = 0,75 | 144 |
| c = 0,9 | 119 |
| c = 1 | 10 |

Al final vive uno solo: de travesía, sin canal y migrando.
- El crédito libre, que en `ladder2` sostuvo 6 vidas, aquí no sostiene ninguna.
- Sobrevivir con c = 1 es raro y muy variable entre ejecuciones (de 1 a 6 vidas de cada 100). Comparar canales
  exigiría muchas más réplicas por condición.

**La escalera de distancia** (`place_b`, `--ladder c:saltos:épocas` o `distance`):
- B se coloca alrededor del nodo a `saltos` movimientos de A por un camino más corto, en sitio: los ticks capturados
  lo leen.
- El hábitat incluye las bolas de todo el camino (190 nodos con margen 0).
- **Ensayos:**
  - de c = 0,5 a 0,9 con B a 3 saltos, se extinguen los 48 mundos;
  - con B a 2 saltos (las bolas se tocan: desde el borde de A se ve el stock de B entre los vecinos), llegan 46 de 48
    a 0,9, 1 a c = 1 con B a 3, y ninguno a B a 4.

**El diagnóstico, siguiendo a los individuos en el cambio de fuente** (desde checkpoints del ensayo, tick a tick):
1. **Nadie se va.** Al apagarse su fuente, ~490 individuos se quedan en ella y mueren de hambre entre 500 y 750 ticks
   después, cuando se acaba el almacén. Solo ~30 de 47 mundos acaban en la otra fuente.
2. **Los supervivientes no son viajeros.** Los que pasan c = 0,9 son residentes que estaban en el sitio correcto. No
   se mueven en todo el ciclo y apenas se reproducen.
3. **La decisión de moverse apenas depende de lo que se percibe.** En la población del arranque:
   - pasar de «con comida» a «sin comida» (stock y stock vecino a 0, cambio negativo, energía al 10%) cambia el logit
     de moverse 0,45 de media, frente a una desviación de 3,4 entre individuos;
   - en el 0,3% de los individuos sube P(moverse) más de 0,3;
   - con genomas al azar, 0,62 frente a 4,3.

   El código del genoma, que modula a bajo rango la red común, decide casi todo. La percepción, casi nada.
4. **El cambio del stock era invisible.** Se medía contra el tick anterior (desviación típica 0,004).
   - Ahora es la desviación respecto a la media del stock en ~100 ticks (`stock_memory`).
   - Por sí solo no cambia el resultado: el 0,3% pasa a 0,3%, y la vida a c = 1 llega a B a 3 saltos y no más.

**Conclusión provisional:** la física es viable (las referencias de §7 la pasan) y el hábitat ya no es el cuello. Lo
que falla es que la red de decisión de un genoma no expresa reglas condicionales del tipo «si se acaba la comida, vete
hacia donde la hay» con una ganancia que la selección pueda encontrar. Sin esa regla no hay migración, y sin
migración, ni relevos ni cadenas que seleccionar.

**La forma de moverse** (`move_choice`):
- `gate` es la de siempre: una puerta (la salida move) decide si moverse, y aparte se elige adónde.
- `place` es una sola elección entre el propio nodo y los vecinos, por los mismos rasgos (el stock y las señales de
  cada uno).
  - El nodo propio se favorece por menos la salida move.
  - Los vecinos, por su parte de la conductancia.
  - Así basta un rasgo, el gusto por la comida, para irse cuando el nodo se vacía y un vecino tiene comida.
- Por sí sola no cambió el resultado del ensayo (1 vida a c = 1 con B a 2 saltos).

**La causa de fondo era el hábitat.** Con margen 0 solo seguía los caminos más cortos entre las semillas de las dos
fuentes:
- 9 de los 17 nodos de A no tenían ningún movimiento dentro del hábitat, y varios de B no podían llegar a A.
- Media fuente era una trampa sin salida: nadie podía migrar, por mucho que «quisiera».

**El arreglo** (`exits`): el hábitat incluye, para cada nodo de cada fuente, un camino más corto hasta la otra fuente,
en los dos sentidos y para cada posición de B en la escalera.
- Es uno por nodo, no todos los más cortos. Con todos, el hábitat crece a 6 255 nodos, y con ~6 600 no vivía nadie.
- Quedan 453 nodos.
- Todo nodo de una fuente llega a la otra en 1 a 6 saltos (6 con B a 6).

### 14.10 El tick, en el grafo del hábitat y con el crédito en un kernel (28/11/2026)

**Medida por fases** (cada fase sola, 50 veces en un grafo CUDA): el tick crecía linealmente con los mundos (7,8 ms
con 48, 21 ms con 144). No era latencia, sino trabajo:
1. **El crédito que viaja** (§14.8) en PyTorch, con productos (B, 8, H, H, 32) por trozos: 27 de los 35 ms del tick
   con 48 mundos y H = 453.
2. **Arrays densos sobre los 116 736 nodos del grafo** (stock, señales, ocupación, media de energía de los vecinos,
   difusión), cuando el mundo es un hábitat de 453.

**Los arreglos:**
1. **`fused._carry`:** un programa por mundo y bloque de 32 nodos escritores.
   - Recorre los nodos lectores en orden fijo, así que las sumas no dependen del lote, y salta los nodos donde nadie
     leyó.
   - Lo que queda tras los saltos se calcula en el kernel: exp(saltos · log keep), con la tabla de saltos (H, H) en
     int32 compartida.
   - La tabla densa en float64 solo se construye para la referencia en CPU.
   - Test de paridad con la referencia.
2. **El mundo vive en el grafo de su hábitat** (`layout`, `restrict`).
   - Las fuentes, el camino de A a B y el hábitat se eligen en el grafo entero. El mundo se construye sobre el subgrafo
     de los nodos del hábitat, en índices locales.
   - Una arista que sale del hábitat es inválida, igual que antes la excluía el hábitat. Se conservan las
     conductancias, las capas y las profundidades.
   - La geometría da las semillas en índices locales y en los del grafo entero (`seed_a_full`, `full_index`,
     `local_of`). `place_b` busca la bola en el grafo entero y la traduce.
   - La calibración y la vida trabajan sobre `w.g`.
   - Una diferencia de dinámica, deliberada: las señales ya no se difunden fuera del hábitat. El mundo es el hábitat.

**Resultado:**

| | antes | después |
|---|---|---|
| tick con 48 mundos | 35 ms (7,8 sin crédito con pérdida) | 2,4 ms |
| tick con 144 mundos | 21 ms (sin crédito con pérdida) | 4,5 ms |
| ensayo de 48 mundos y 18 épocas | 1 259 s | 82 s |

- El reparto con 144 mundos: crédito 1,1 ms, reproducción 0,9, movimiento 0,7, cesiones 0,6, muertes 0,6.
- Tests: el mundo vive en el grafo de su hábitat (cada arista local es una arista del grafo entero, las fuentes son
  los mismos nodos), y el kernel del crédito coincide con la referencia. Son 28 tests de colonias.
- El ensayo de la escalera de distancia con `place` deja ahora 2 mundos vivos con B a 6 saltos.

### 14.11 La vida completa con la escalera de distancia (28/11/2026)

`runs/colony-co3-distance`: 288 mundos, 15 min.
- **Condiciones:** 2 regímenes × 4 canales × 2 aprendizajes × 18 réplicas, fundadores sobre A (`--starts source`),
  `move_choice=place`.
- **Escalera** (`DISTANCE_LADDER`):
  - 10 épocas de arranque y 5 de establecerse, con c = 0,5;
  - 5 épocas con c = 0,75 y 5 con c = 0,9;
  - 5 épocas con c = 1 en cada distancia de B (2, 3, 4 y 5 saltos);
  - 20 épocas de medida con c = 1 y B a 6 saltos.

  Hasta B a 6 saltos, B está a 2 saltos salvo donde se indica.

**Mundos que llegan a cada tramo:**

| | arranque | c 0,75 | c 0,9 | c 1, B 2 | B 3 | B 4 | B 5 | B 6 | vivos al final |
|---|---|---|---|---|---|---|---|---|---|
| relevos (144) | 109 | 89 | 28 | 1 | 0 | 0 | 0 | 0 | 0 |
| travesía (144) | 110 | 98 | 49 | 13 | 9 | 4 | 4 | 4 | 1 |
| crédito (72) | 49 | 34 | 19 | 6 | 2 | 0 | 0 | 0 | 0 |
| crédito con pérdida (72) | 48 | 40 | 12 | 1 | 1 | 0 | 0 | 0 | 0 |
| compartido (72) | 57 | 49 | 15 | 1 | 0 | 0 | 0 | 0 | 0 |
| sin canal (72) | 65 | 64 | 31 | 6 | 6 | 4 | 4 | 4 | 1 |
| selección (144) | 106 | 90 | 40 | 9 | 7 | 3 | 3 | 3 | 1 |
| plasticidad (144) | 113 | 97 | 37 | 5 | 2 | 1 | 1 | 1 | 0 |

**Qué responde:**
1. **Relevos: nada.** Ninguna de las 144 vidas pasa de c = 1 con B a 2 saltos. Donde migrar no es viable, la escalera
   no lleva a ninguna organización.
2. **Travesía: la migración llega, pero es frágil.** 4 de 144 vidas llegan a la física calibrada; 3 se extinguen
   durante las 20 épocas de medida. La que vive (selección, sin canal) tiene 76 individuos de un solo linaje, migra
   (desplazamiento de 3,9 saltos) y trae a la fuente apagada el 0,5% de lo que cuesta vivir allí.
3. **El canal perjudica.** Las 4 vidas que llegan a B a 6 saltos son sin canal: si el canal no influyera, que caigan
   todas ahí tendría p ≈ 0,004. La ventaja aparece desde el arranque (65 de 72 sin canal frente a 48–57 con canal).
   - Publicar cuesta poco: la puerta media es ~0,5, que por `publish_cost` 1e-4 es un 5% del metabolismo.
   - Hipótesis, sin comprobar: las cuatro lecturas y la presencia son entradas muy variables (desviación típica
     0,35–0,47) que diluyen aún más la sensibilidad de la red a la comida (§14.9).
4. **Aprendizaje:** 3 de las 4 llegadas son de selección. Con tan pocas, no se distingue.

### 14.12 Una revisión del 29/11/2026: la calibración de relevos, la elección efectiva y el mundo 199

Una revisión externa de §14.11 propuso, por orden: comprobar si la percepción cambia la acción efectiva; comparar el
mundo 199 con su gemelo 205; separar en una ablación por qué perjudica el canal; y corregir la calibración de relevos
antes de invertir en otra escalera. Se hizo en ese orden, empezando por la calibración.

**1. La calibración de relevos era ilegal.**
- Con B encendida, la cadena de referencia cedía hacia A recorriendo al revés el camino de ida. En el grafo guardado,
  3 de esos 6 pasos no tienen arista: el grafo es dirigido.
- Además, el destino que impone el guion no se comprobaba contra las aristas.
- **El arreglo:**
  - `tables(..., substrate=)` comprueba que cada paso de las tablas sea una arista;
  - un guion con destino imposible no cede ni se mueve;
  - la cadena de referencia es un anillo (`calibrate.ring`): A → B por el camino de ida y B → A por el de vuelta,
    12 miembros, cada uno cediendo al siguiente en las dos fases.
- **Por qué un anillo:** los dos caminos dirigidos solo comparten los extremos. Un residente del camino que no trabaja
  pasaría media época (1 000 ticks) sin ingresos, y su almacén dura 500. En el anillo, la energía de la fuente
  encendida da la vuelta entera.
- **La recalibración** (`runs/colony-calibration-ring`):
  - con transfer_loss 0,1, ninguna fracción cedida mantiene vivo el anillo;
  - solo 0,02 lo consigue, con margen 0,38. Esa es la base nueva (`regimes.BASE`).
  - el resto queda igual: relevos (cruzar cuesta 1,81 almacenes) y travesía (0,25).
- **Consecuencia:** en todas las vidas de §14.6–§14.11 organizarse en relevos era físicamente imposible. Las 0 de 144
  de §14.11 eran «no puede», no «no lo descubre».
- `intervene.rebuild` toma ahora la física del manifiesto, no de los regímenes de hoy, y la vida registra la de cada
  mundo (`per_world`).

**2. La elección efectiva no responde a la comida** (`colony_world/tools/choice_test.py`). Para cada individuo vivo se conservan el genoma,
la energía, la exploración, las señales y los vecinos, y solo cambia dónde está la comida. Las probabilidades son las
de la elección de Gumbel en `place`:

| población | n | out13 > 0 | sesgo por quedarse | P(vecino con comida, recién movida) | respuesta |
|---|---|---|---|---|---|
| fundadores | 18 432 | 12% (media −2,1) | −1,1 | 0,09 | −0,07 |
| fin del arranque | 20 376 | 51% | +3,1 | 0,09 | −0,01 |
| mundo 199, al entrar en la medida | 75 | 32% | +7,3 (los dos) | 0,001 | 0,00 |
| mundo 205, al entrar en la medida | 64 | 28% | +7,3 (los dos) | 0,04 | 0,01 |

La respuesta es lo que sube P(ir al vecino) cuando la comida pasa a estar allí.
- **Los fundadores evitan la comida.** `spread_outputs` escala las salidas para cubrir su rango «sin preferir ninguna
  dirección», pero no las centra, y la red generada arrastra un sesgo.
- **Los supervivientes son casi quietos puros.**

**3. La migración del 199 es una lotería** (`colony_world/tools/track.py`: los mundos 199 y 205 copiados desde `checkpoint-090` en un lote
de dos, que repite la vida media época a media época, y cada individuo seguido por su uid):
- En cada cambio de fuente hay de 17 a 61 individuos en la fuente que se apaga, de 0 a 4 en la que se enciende y de 7
  a 56 entre ellas.
- Se mueve ~60% de los que están en la apagada, pero solo de 0 a 4 por media época llegan a la encendida, con poca
  energía (de 0,003 a 0,15).
- Allí se reproducen sin freno (de 85 a 380 nacimientos por media época) y refundan la población. Los demás mueren en
  la fuente apagada.
- El 205 se extinguió cuando sus últimas llegadas, con 0,02–0,04 de energía, no llegaron a reproducirse.
- No hay ninguna regla del tipo «vete cuando se acaba la comida»: hay dispersión al azar y crecimiento rápido.

**4. La ablación del canal** (`runs/colony-co3-channel-ablation`: 192 mundos, 8 min).
- **Condiciones:** la calibración nueva, los dos regímenes, selección, fundadores sobre A y 24 réplicas.
- **Canales, todos sin crédito:**
  - `shared`: lee y publica pagando;
  - `silent`: publica y paga, sin leer;
  - `free publishing`: lee y publica sin pagar;
  - `none`.

Mundos que llegan a c = 0,9, el primer tramo que separa con muchos mundos (los dos regímenes juntos):

| canal | pasan el arranque | llegan a c = 0,9 |
|---|---|---|
| `none` | 45/48 | 28/48 (0,44–0,71) |
| `silent` | 42/48 | 25/48 (0,38–0,66) |
| `shared` | 44/48 | 12/48 (0,15–0,39) |
| `free publishing` | 36/48 | 7/48 (0,07–0,27) |

- **Lo que perjudica es leer, no pagar.** `silent` (paga y no lee) va como `none`. `free publishing` (lee sin pagar) va
  como `shared`, o peor. Leer da 19 de 96 frente a 53 de 96 sin leer.
- Encaja con §14.9: las lecturas y la presencia son entradas muy variables que la red de un genoma al azar no sabe
  ignorar.
- **Relevos, ya con la física legal:** ninguna vida pasa de c = 1 con B a 2 saltos (1 de 96 llega a ese tramo).
- **Travesía:** llegan a B a 6 saltos 4 vidas `silent` y 1 `none`. Viven al final 2, las dos `silent`:
  - una migra (desplazamiento de 4,1 saltos);
  - la otra se etiqueta «recolectores y residentes»: las cesiones que llegan a la fuente apagada cubren el 41% de lo
    que cuesta vivir allí, para de 1 a 3 residentes. Es una sola vida. Antes de leerla como organización hace falta su
    intervención (bloquear las cesiones que llegan a la fuente apagada, con su control).

## 15. Revisión del 28/11/2026, conciliada

Una revisión externa encontró la spec alineada con la idea de partida, con una reserva de fondo: la pregunta es más
amplia que la prueba que quedaba escrita. La prueba decisiva presuponía una ruta de transferencias con un tramo que
cortar, y los apéndices presuponían cadenas. Si emergía una colonia móvil de recolectores y residentes, el protocolo
habría tenido dificultades para reconocerla.

**Coincido en los tres ajustes:**
1. **Colonia por dependencia.** El objeto del experimento es la dependencia colectiva, y la cadena es su primer
   ejemplo comprobable (§1, principio 5). Cada forma de dependencia tiene su intervención: corte de aristas para una
   cadena, bloqueo de la entrega al llegar para las lanzaderas, bloqueo de la entrega a los residentes. Una vida se
   clasifica como individual, colectiva, mixta o sin explicar (§8, §9). Los apéndices pueden llegar también por las
   lanzaderas que vuelven al mismo punto (§10).
2. **Calibración que no cierra alternativas.** Exigir que el viaje cueste más de lo que se lleva eliminaba de entrada
   la migración y las lanzaderas. Ahora hay dos regímenes, relevos y travesía, y los grupos que se comparan empiezan
   con las mismas reservas agregadas (§6, §7).
3. **Aprendizaje sin veredicto explícito.** Dos condiciones con la misma ecología: selección con código fijo en vida
   y plasticidad por el balance energético privado en una ventana, sin contar los traspasos de la reproducción
   (§5.4). Esto encontró un fallo real en CO0 (§14.2).

**Se mantiene:** el grafo real de Qwen y el pago del huésped a cero en esta etapa.

## 16. Auditoría del 29/11/2026: colonias antes que servicio, conciliada

El usuario precisó su objetivo: favorecer que se formen colonias, que los individuos se agrupen y formen estructuras
que se mantengan en el tiempo. Una auditoría de la spec frente a ese objetivo concluyó que estaba parcialmente
alineada.

**Lo que encaja y se mantiene:**
- los individuos actúan sobre un grafo local;
- la física no paga por formar ninguna figura (principio 1).

**La desviación** estaba en qué contaba como éxito. La spec exigía desde el principio que la organización prestara un
servicio medible, sostener vida donde se apaga una fuente. Entre «se agrupan y persisten» y «prestan ese servicio»
hay un fenómeno que podía aparecer sin que nada lo detectara. Un ejemplo: ocho individuos que se encuentran en el
corredor, permanecen próximos y se relevan durante varios cambios de fuente sin transportar apenas energía. Para el
objetivo sería un avance, y la batería de §8 no lo veía.
- Lo que sí detectaba bien era el mecanismo del mundo 199 (§14.12): unos pocos dispersos llegan por azar a la fuente
  activa y la población se repone allí.
- Su persistencia de rutas (`life.py`, `flow_persistence`) puntúa como persistentes a dos poblaciones distintas en el
  mismo nodo, y con cero a un grupo que se desplaza unido.

**Lo que se concilia:**
1. **La pregunta** (§1) es ahora la de los grupos, con tres hitos: agregación, persistencia y función colectiva. El
   abastecimiento remoto pasa a ser un ejemplo de función del hito 3.
2. **Medir la duración de los grupos es lo primero** (§8, CG1): identidades y vecindad sobre el grafo a intervalos
   cortos, con grupos móviles y lugares relevados.
   - Es solo un cambio de observación, sobre vidas que ya son reproducibles.
   - Puede revelar estructuras antes de introducir adhesión, material sobre aristas o apéndices.
3. **El control de una organización propia** (§9, CG3): la comida y sus señales intactas, y solo la información
   social perturbada (por ejemplo, barajar entre nodos comparables las señales de los residentes). Se empieza con
   densidad, vivos y acceso al recurso comparables.
4. **El mundo 137** (`runs/colony-co3-channel-ablation`, travesía, `silent`, réplica 17, «recolectores y residentes»)
   es lo más cercano al objetivo inmediato. Desde `checkpoint-090`:
   - reconstruir quién está cerca de quién, cuánto tiempo y quién reemplaza a quién;
   - después, comprobar si cortar las cesiones deshace esa organización, además de medir la energía y la
     supervivencia de los receptores.

   Así se distinguen una colonia persistente, un intercambio ocasional y una sucesión de visitantes.
5. **El ajuste de sensibilidad (A)** es una prueba del instrumento. Mejorar el seguimiento de la comida también puede
   dar viajeros solitarios más eficaces. Se da por satisfactorio cuando genomas distintos expresan respuestas tanto al
   recurso como a las señales de otros individuos. Su efecto sobre la formación de grupos se juzga en CG2.
   - **Una medida más, a partir del argumento de pCwOrM/fractal-neural-synthesis (arXiv 2611.32393).** Un mapa de
     genoma a pesos que se quiera recorrer necesita a la vez localidad (un paso pequeño da una conducta parecida) y
     riqueza a toda escala (un paso pequeño abre muchas direcciones, no un plano). Un hash no tiene lo primero; una base
     suave en una ventana pequeña no tiene lo segundo.
   - El método del artículo no nos sirve: tres números en la frontera de Mandelbrot como capa aleatoria fija, frente a
     baselines flojos y sin comparar con ruido multioctava. El criterio, sí.
   - **Se mide sobre nuestro mapa genoma → conducta**, a varias escalas de mutación (σ de 10⁰ a 10⁻⁴):
     - ρ, la correlación entre la conducta del padre y la del hijo;
     - el rango efectivo (exp de la entropía de los valores singulares normalizados) de los cambios de conducta.

     La conducta se mide sobre estados reales: probabilidades de destino, cesión y reproducción.
   - Si las dos medidas son buenas, el genoma no es el cuello y A se queda en centrar las salidas y tratar las
     lecturas. Si alguna falla, se revisa el mapa, y el rival a probar es el ruido multioctava.
6. **El relevo (B)** estudia la cooperación energética y se conserva como prueba de función (hito 3). Para el origen
   de los grupos, primero el piloto de agregación (CG2):
   - fundadores dispersos;
   - comida repartida entre varios parches comparables;
   - un ritmo de cambio lo bastante lento para observar encuentros y separaciones.

   La física actual ya tiene señales locales que emiten los individuos y que influyen en el movimiento (`move`,
   `out[:, 14:16]` sobre el campo). El piloto pregunta si dos individuos que se encuentran permanecen juntos más
   tiempo, si un tercero se incorpora con más probabilidad y si el grupo sigue unido o se recompone cuando cambia el
   parche.

**Orden:** CG1 (observar grupos en las vidas ya hechas, con el 137 y el 199) → A, juzgado por su criterio → CG2 →
CG3. El relevo B, después, como función.

### 16.1 CG1, primera medida (29/11/2026)

`colony_world/tools/groups.py`:
- Copia mundos desde un checkpoint a un lote pequeño. Las copias repiten la vida media época a media época.
- Cada 50 ticks mide los grupos: vivos en nodos ocupados unidos por aristas, dos o más, seguidos por los miembros que
  comparten.
- **El nulo:** en cada instante, los mismos lugares ocupados con las identidades barajadas entre ellos. Así se separa
  la continuidad que da el lugar de la que dan los individuos.
- Mide también si dos miembros de un grupo siguen juntos un tiempo después, frente a la probabilidad de que dos vivos al
  azar compartan grupo.

Diez medias épocas desde la entrada en la medida (`checkpoint-090`) de los mundos 137 y 140 (ablación, travesía,
`silent`) y 199 y 205 (escalera de distancia, travesía, sin canal):

| mundo | grupos de 3 o más: vida mediana, real / nulo | cruzan un cambio de fuente, real / nulo | siguen juntos al cabo de 250 ticks / azar |
|---|---|---|---|
| 137 | 50 / 50 ticks | 10 / 5 | 0,74 / 0,62 |
| 140 | 100 / 50 | 13 / 3 | 0,76 / 0,66 |
| 199 | 100 / 50 | 28 / 19 | 0,74 / 0,40 |
| 205 | 150 / 50 | 30 / 22 | 0,54 / 0,33 |

**Dos clases de grupo:**
1. **La multitud en la fuente.**
   - 35–50 miembros, hasta 2 450 ticks, con recambio enorme: de 200 a 460 miembros distintos, el 80% nacidos dentro.
   - Su continuidad es la del lugar: con las identidades barajadas aparecen multitudes igual de largas.
   - Es concentración alrededor de la comida, la observación inicial de §16, no organización.
2. **Grupos pequeños** (solo en 199 y 205).
   - De 4 a 5 miembros, hasta 1 450 ticks, con poco recambio. Por ejemplo, 9 miembros distintos sin ningún nacimiento,
     en 4 nodos, que cruzan un cambio de fuente y se desplazan 2 saltos.
   - Ninguno pasa de un cambio de fuente: su vida está acotada por la de sus miembros.

**Lo que no se puede concluir todavía:**
- Que los miembros sigan juntos por encima del azar está explicado de sobra por la inmovilidad. En §14.12 los
  supervivientes son casi quietos puros (sesgo por quedarse ~7): dos vecinos que no se mueven siguen siendo vecinos.
- Hace falta el control social (CG3): barajar las señales de los residentes entre nodos comparables, dejando la comida
  intacta.
- Hace falta un control de movilidad: individuos que responden por separado a la misma comida (CG2).
- Las relaciones que sobreviven al recambio de la multitud son las de los lugares (los nodos 167 y 169, ocupados el
  80–89% del tiempo por 64 a 140 ocupantes distintos), no las de los individuos.

### 16.2 A: la prueba del instrumento (29/11/2026)

`colony_world/tools/genome_map.py`. Mundos como los hace una vida (fundadores sobre A, los regímenes calibrados,
`place`), uno por modo de salida, tras 200 ticks:
- **Pruebas emparejadas:** se cambia una sola cosa y se mide cuánto cambia P(elegir el vecino j). Una, comida aquí
  frente a comida recién movida a j. Otra, una señal en j (al nivel del percentil 90 de las señales alrededor de los
  vivos) frente a ninguna.
- **Localidad y riqueza** del mapa genoma → conducta, a varias escalas de mutación.

| | `output_base = shared` (antes) | `code` |
|---|---|---|
| van hacia la comida cuando se mueve (respuesta > 0,3) | 0% (se alejan 2,9%) | 1,8% / se alejan 1,8% |
| van hacia una señal | 23,5% / 0% | 11,5% / 0,9% |
| responden a las dos | 0% | 2,7% |
| ρ con la mutación del mundo (σ 0,02 a 0,03) | 0,999 | 0,99 |
| rango efectivo de los cambios (de 32 hijos), σ de 1 a 10⁻⁴ | 24–28 | 23–27 |

**Lo que dice:**
1. **El mapa genoma → conducta no es el cuello.** Es local (ρ ≈ 0,99 con la mutación del mundo) y rico a toda escala:
   el rango efectivo no cae al reducir σ, a diferencia de lo que el argumento de arXiv 2611.32393 atribuye a una base
   suave.
2. **La base compartida impone la misma preferencia a toda la población.**
   - Las salidas son la red base del mundo más la modulación del código. La capa de salida de la base (W2) da a todos
     los genomas de una especie las mismas preferencias: todos evitan la comida y todos van hacia las señales.
   - **`output_base = "code"`** pone esa capa a cero. Con códigos centrados en cero, cada salida tiene media cero para
     cualquier especie y entrada.
   - `spread_outputs` calibra ahora con la percepción constante «one» a 1, que es lo que vale siempre.
   - No toca los kernels. El modo de antes se conserva para reconstruir las vidas antiguas.
   - Con `code`, las respuestas varían de un genoma a otro, en los dos sentidos, y aparecen genomas que responden a la
     vez a la comida y a las señales. El criterio de A se cumple, pero débilmente.
3. **Seguir la comida es raro en los dos modos.** Las salidas dependen casi solo del genoma: pasar la percepción del
   stock de 0 a 0,83 cambia el sesgo por quedarse y el gusto por la comida en 0,3, frente a una desviación de 5 entre
   genomas. En la elección, el término de la comida (stock ≤ 0,6 por el gusto del genoma) suele pesar menos que el sesgo
   por quedarse.
- Las lecturas del canal no se tocan todavía. CG2 se hace sin canal, que es donde el canal no estorba (§14.12, 4).

### 16.3 CG2: el piloto de agregación (29/11/2026)

`runs/colony-cg2`: 48 mundos, 7 min.
- **Física:** travesía, sin canal, `output_base = code`, `place`.
- **Fundadores:** repartidos por todo el hábitat (`anywhere`).
- **Comida:** dos parches comparables (contraste 0,5: las dos fuentes dan y la rica alterna) con un cambio lento
  (`--set period=4000`).
- **Brazos:**
  - selección con señales (c6);
  - selección sin señales (c7: `social=False`), el control donde cada individuo responde solo a la comida. Este
    brazo nuevo ahorra el coste de emitir, que es pequeño.
- **Réplicas:** 24 por brazo.

Al final viven 23 de 24 mundos en cada brazo (unos 1 060 individuos en total con señales, unos 1 900 sin ellas).
Grupos medidos con CG1 durante 6 medias épocas desde el fin del arranque. Las copias repiten la vida.

| | con señales | sin señales |
|---|---|---|
| vida mediana de los grupos de ≥3 / con las identidades barajadas | 14 600 / 63 ticks | 4 000 / 50 |
| grupo pequeño (<10) más largo por mundo, mediana | **24 000** (toda la ventana) | 2 150 |
| siguen juntos tras 1 000 ticks / azar | 0,99 / 0,21 (×8) | 0,97 / 0,52 (×1,9) |
| nacimientos por individuo y media época | 0,37 | 1,14 |

**Qué son esos grupos.** Unos 3 individuos ocupan un solo nodo de un parche durante toda la ventana. Atraviesan 6
cambios de parche y se renuevan por nacimientos en el sitio (3 miembros distintos por puesto, 7 nacidos dentro). Son
«hogares»: un lugar relevado por una familia, no una colonia que se desplaza. Su permanencia es fácil, porque la comida
no se agota (contraste 0,5). Lo que distingue a los dos brazos es que, con señales, los hogares duran unas diez veces
más y la población se renueva tres veces menos. Pide CG3.

### 16.4 CG3: el control social sobre los hogares (29/11/2026)

`World.shuffle_signals`:
- Antes de cada tick, las señales de cada nodo van a otro nodo de su misma clase: dentro de A, dentro de B o en el
  resto.
- La permutación es una de 64 fijadas de antemano, elegida por el reloj.
- La comida y todo lo demás quedan intactos. Test: dentro de cada clase solo se mueven, y la comida no cambia.

`groups.py --shuffle` continúa cada mundo dos veces desde el mismo checkpoint, intacto y con las señales barajadas. Se
aplicó a los 24 mundos con señales de CG2, desde el fin del arranque y durante 6 medias épocas. Las copias intactas
repiten la vida.

| | intacto | señales barajadas |
|---|---|---|
| grupo pequeño más largo por mundo, mediana | 24 000 ticks | 10 800 |
| vida mediana de los grupos de ≥3 | 15 300 | 4 675 |
| percentil 90 de la vida de los grupos | 24 000 | 5 500 |
| vivos al final, mediana por mundo | 55,5 | 43,5 |

**Comparación por mundo:**
- El grupo pequeño más largo dura más en la copia intacta en 18 de los 24 mundos, menos en 1 y empata en 5. Una prueba
  de signos da p ≈ 10⁻⁴.
- El percentil 90 de la vida de los grupos es mayor en la copia intacta en 19 de 24.
- Los nacimientos no dan una señal clara: las medianas van en un sentido y las diferencias por mundo en el otro.

**Lo que muestra:** con la comida intacta, quitar a las señales su lugar acorta mucho la vida de los hogares. Es la
primera evidencia, por intervención y con su control, de que la información social local contribuye a mantener una
organización (hito 2).

**Lo que todavía no distingue:** en un hogar, la señal de su nodo es sobre todo la que emiten sus propios miembros.
Barajarla rompe a la vez la señal de los otros y la memoria de uno mismo depositada en el nodo (estigmergia de uno
mismo).
- **Siguiente control:** comparar con individuos solos, que no tienen «otros». Si barajar acorta igual la vida de
  quien vive solo, el efecto es de la propia memoria y no social.
- **Otra comprobación:** si las señales llevan información de comida dentro de una misma clase.

### 16.5 ¿Señal de los otros o marca propia? (29/11/2026)

`colony_world/tools/residence.py`, sobre las mismas continuaciones de §16.4 (24 mundos, intacto y barajado; las
copias intactas repiten la vida).
- **Estancia:** el tiempo que un individuo pasa en un nodo.
- **Compañía al empezar la estancia:** «solo» si no hay nadie más en su nodo ni en los nodos vecinos; «acompañado» si
  lo hay.

| | estancia media, intacto / barajado | estancias de ≥1 000 ticks, intacto / barajado | cociente intacto/barajado por mundo, mediana | la intacta es más larga en |
|---|---|---|---|---|
| solo | 7,0 / 3,0 instantáneas | 3,0% / 1,6% | 1,56 | 14 de 19 mundos (p ≈ 0,06) |
| acompañado | 85 / 46 | 60% / 39% | 2,07 | 22 de 24 (p ≈ 4·10⁻⁵) |

**Lo que dice:** barajar las señales acorta también las estancias de quien está solo. Dentro de cada mundo, el efecto
no es mayor en los acompañados de forma fiable: lo es en 10 de 20 mundos (p ≈ 0,59). Lo que §16.4 mostró es que las
señales contribuyen a la permanencia, no que esa contribución sea social. Caben tres explicaciones:
1. La marca propia del individuo en su nodo, que funciona como memoria.
2. La perturbación misma como ruido de entrada, que desordena cualquier decisión.
3. Señales de otros que llegan de más de un salto, porque «solo» solo mira los nodos vecinos.

**Los dos controles que las separan:**
- **Señal constante:** cada nodo recibe la media de su clase, sin información ni ruido. Si la permanencia cae como al
  barajar, lo que importa es la información; si no cae, el efecto del barajado era ruido.
- **Solo la señal propia:** cada individuo percibe únicamente lo que él mismo ha emitido (una media móvil de su
  emisión, en lugar del campo compartido). Si los hogares duran como intactos, basta la memoria propia; si duran menos,
  cuentan los otros.

**El control de señal constante** (`shuffle_signals(constant=True)`, `residence.py --constant`): cada nodo recibe en
cada tick la media de su clase, de modo que se conserva el nivel de la señal pero no su información.
- **Acompañados:** 85 frente a 83,5 instantáneas (cociente por mundo 1,02; la intacta es más larga en 13 de 24 y más
  corta en 11). Sin efecto.
- **Solos:** 7,0 frente a 4,9 (cociente 1,45; 10 de 16 mundos). Débil.

**Conclusión de §16.4–§16.5:** los hogares no dependen de la información de las señales. Con la señal reducida a su
media duran lo mismo. Lo que los acortaba al barajar era la perturbación como ruido de entrada, no la pérdida de lo
que las señales dicen.
- El hito 2 no queda probado.
- La diferencia de CG2 entre mundos con y sin señales (hogares diez veces más largos) se explica mejor por el nivel de
  la señal como entrada de la red, que cambia la conducta de todos, que por una relación entre individuos.
- Con la física actual, la única interacción entre individuos que tiene consecuencias físicas es ceder energía. Nada
  hace que estar cerca de otros importe, ni para bien ni para mal. Sin esa consecuencia no hay nada que seleccionar
  en la agregación.

## 17. Física en la que la cercanía importa (29/11/2026)

El usuario dejó la iteración en manos del agente («aplica principios evolutivos, de teoría de la información… itera lo
más rápido posible»). Esta sección recoge las hipótesis, la física añadida y lo que mostró cada prueba.

**El diagnóstico de §16.5, en dos principios:**
1. **Evolutivo.** La selección solo favorece agruparse si estar cerca de otros cambia la supervivencia o la
   reproducción. Con la física de §4 solo lo cambia la cesión. Comer juntos es puro reparto del stock del nodo, así
   que la cercanía, si algo, cuesta.
2. **Teoría de la información.** Una señal social solo vale lo que informa de algo que importa y que uno no sabe ya.
   Con dos fuentes fijas que alternan con un periodo fijo, la incertidumbre sobre dónde estará la comida es casi nula
   para quien la recuerda. La información de los demás vale poco, y el control de señal constante (§16.5) lo confirma.

**Lo que se añade** (parámetros por mundo, todos a 0 por defecto, así que las vidas anteriores no cambian):
- **Compañía:** los otros que viven en el propio nodo o en los nodos vecinos, hasta `company_cap` (6). Se cuenta al
  decidir, como los perciben.
- `company_relief` r: el metabolismo se divide por 1 + r × compañía. Es calor compartido, menos exposición.
- `hazard` h: cada tick un depredador ataca el entorno de cada nodo con probabilidad h y se lleva a uno de los que hay
  allí. El riesgo propio es h / (1 + compañía), dilución en la manada. No se paga nada: el que se lleva muere con su
  energía, que cuenta como perdida.
- `coop_uptake` a: comer es manipular. Con k otros en el nodo se come a (1 + a·k) / (1 + a·(node_cap − 1)) de la
  tasa. Un nodo lleno come como antes; uno solo, más despacio.
- `patches` P (§17.2): P parches a lo largo del camino de A a B, y cada periodo se sortea cuál está activo, con clave
  por semilla y periodo, así que una vida se repite. Dónde estará la comida pasa a tener entropía (log₂ P bits por
  periodo).

**Sobre el principio 1:** esto no premia ninguna forma. No dice qué figura formar, ni dónde, ni si estable o móvil.
Es una interacción local, como la cesión, con una consecuencia física. Pero favorece la proximidad, y por eso agruparse
deja de ser un éxito por sí solo. **El criterio de éxito se endurece:**
- **Agregación:** compañía lejos de la comida, donde la comida no la explica.
- **Persistencia:** parejas que siguen juntas por encima del azar y, sobre todo, parejas que siguen juntas mientras
  las dos viajan dos saltos o más. Eso no lo da la inmovilidad, y la física no lo paga directamente: requiere
  coordinarse.
- **Dependencia social:** que la agregación o el viaje conjunto caigan con el control de señal constante.

**Instrumentos:**
- `life.py --company 'nombre:k=v;…'`: los brazos de física son una dimensión del plan.
- `CompanyProbe`: cada 200 ticks, en la GPU, la compañía, los que están solos (en total y lejos de la comida), las
  parejas que se mantienen a 1 000 ticks frente al azar y las parejas que se mantienen viajando. Queda en cada fila
  de `halves.jsonl` como `near`.
- `tools/company.py report` (por brazo) y `control` (cada mundo intacto y con señal constante o barajada, desde un
  checkpoint).
- Tests: `Company` en `test_colony_world.py` (recuento, gasto, dilución, manipulación, parches, conservación y
  repetición).

### 17.1 CG4: compañía con la comida fija (29/11/2026)

`runs/colony-cg4-company`: la física de CG2 (travesía, sin canal, `code`, `place`, fundadores repartidos, contraste
0,5, periodo 4 000), seis brazos de 8 réplicas, 10 épocas de arranque y 10 de medida, 6 minutos.
- **Brazos:** base; rebaja de metabolismo (r = 1 y r = 4); depredador (h = 3·10⁻⁴ y 10⁻³); comer en grupo (a = 1).
- **Datos:** medianas por mundo vivo durante la medida (`tools/company.py report`).

| brazo | vivos | compañía | lejos de la comida | compañía lejos de la comida | parejas viajando juntas | presas por individuo y media época |
|---|---|---|---|---|---|---|
| base | 42 | 2,6 | 0,2% | 4,0 | 0 | 0 |
| rebaja ×1 | 70 | 9,7 | 5,3% | 6,2 | 0 | 0 |
| rebaja ×4 | 104 | 10,3 | 5,0% | 7,1 | 0 | 0 |
| depredador | 21 | 2,7 | 0,1% | 3,6 | 0 | 0,37 |
| depredador ×3 | 8 (5 de 8 mundos) | 2,6 | 0 | — | 0 | 1,2 |
| comer en grupo | 65 | 6,9 | 0,4% | 5,0 | 0 | 0 |

**Lo que dice:**
1. **Con la comida fija y siempre presente nadie viaja.** En todos los brazos, el 95–100% vive en los nodos de las
   fuentes y no hay ninguna pareja que se desplace junta. Quedarse es lo óptimo cuando las dos fuentes dan.
2. **La rebaja por compañía sí selecciona agregación.** Multiplica por cuatro la densidad y lleva a un 5% de la
   población a vivir junto a las fuentes, en nodos vecinos, acompañada. Pero son hogares más densos, no grupos que
   se muevan.
3. **El depredador no selecciona agregación: reduce la población.** Con h = 10⁻³ se extinguen 3 de 8 mundos. La
   dilución solo favorece agruparse si uno puede encontrar a los demás, y lo que se ve es una población cada vez más
   pequeña, y por tanto más dispersa, en un círculo vicioso (efecto Allee).
4. **Comer en grupo** da una agregación intermedia.

La pregunta de §17 (grupos que viajan juntos) no se puede plantear con la comida fija: hace falta que haya que
moverse. Pide los parches (§17.2).

**El control de señal constante sobre CG4** (`tools/company.py control`, desde `checkpoint-020`, 6 medias épocas, las
copias intactas repiten la vida): la agregación no cambia sin la información de las señales. Con la rebaja ×1, la
compañía es 10,0 intacta y 10,0 con señal constante; con la rebaja ×4, 10,2 y 10,3, mayor en 4 mundos y menor en 4.
Es apiñamiento en la comida, más denso porque la compañía abarata el metabolismo; no hay información social.

### 17.2 CG5: parches que cambian de sitio (29/11/2026)

`runs/colony-cg5-patches`:
- **Comida:** 3 parches de 17 nodos a 3 saltos uno de otro (A, el centro del camino y B); en cada periodo de 2 000 ticks
  se sortea cuál está activo.
- **Escalera de contraste:** 0,5 → 0,75 → 0,9 → 1, de 8, 8, 8 y 16 épocas.
- **Brazos:** base, rebaja ×1, rebaja ×4 y depredador ×3, 12 réplicas cada uno.

**Resultado: todo se extingue.**
- Con contraste 1 no queda ningún mundo.
- Llegan a 0,9: 0 mundos de base, 8 de rebaja ×1 y 12 de rebaja ×4. Llegan a 1: 0, 1 y 5.
- El depredador ×3 muere en el arranque.
- **En ningún momento hay una pareja que viaje junta, ni siquiera con contraste 0,5.** Las poblaciones son hogares
  inmóviles en un parche que mueren cuando su parche deja de dar.

**El principio que falta: alcance de la información.** Un parche a 3 saltos es invisible:
- La comida solo se percibe en el propio nodo y a un salto (`neighbour_stock`, y el stock de los candidatos al
  moverse).
- Las señales de los individuos tampoco cruzan el hueco. En este grafo, con 8 vecinos por nodo, el campo cae unas 20
  veces por salto se ponga como se ponga el decaimiento, porque cada nodo promedia a sus 8 vecinos y casi todos están
  vacíos.

| decaimiento / difusión | campo medio a 0, 1, 2 y 3 saltos de un emisor (1 500 ticks) |
|---|---|
| 0,1 / 0,2 (el de siempre) | 2,6 / 0,10 / 0,004 / 0,0002 |
| 0,03 / 0,2 | 3,6 / 0,17 / 0,008 / 0,0004 |
| 0,01 / 0,2 | 4,0 / 0,21 / 0,011 / 0,001 |

Sin información a distancia, encontrar el parche siguiente es una búsqueda al azar de 3 saltos con 500 ticks de
autonomía. La selección se queda en la estrategia que no la necesita, quedarse, hasta que el contraste la mata. Que
los individuos se muevan juntos tampoco puede aparecer: nada lleva hasta otro grupo que esté a más de un salto.

### 17.3 Leer las señales como cocientes (ley de Weber)

El campo es pequeño a distancia, pero no tiene ruido. A 3 saltos sigue habiendo un gradiente exacto hacia el emisor:
lo que lo hace invisible es leerlo en escala lineal (el término `out[14] × campo` de la elección). La quimiotaxis
bacteriana resuelve el mismo problema percibiendo el logaritmo de la concentración: responde a cocientes, no a
cantidades, y sigue igual un gradiente débil que uno fuerte.

- `signal_log` f (por mundo): al elegir destino, cada señal de cada candidato se lee como log(campo + f). Con 0, como
  antes.
- Solo cambia dónde va uno, no lo que percibe en su nodo, así que no toca los kernels.
- Test: con f = 10⁻⁴, una señal de 0,003 en un vecino decide la elección; leída tal cual, apenas la cambia.

**La hipótesis (teoría de la información):** la información social vale cuando el alcance de las señales supera al de
los sentidos propios y llega a la distancia entre recursos. Con parches a 3 saltos, sentidos de 1 salto y señales
legibles a 3 o más, quien encuentra el parche activo puede atraer a otros. Con la rebaja por compañía, emitir le
conviene también a quien lo encuentra, porque los que llegan le abaratan el metabolismo: es un mutualismo, no un
altruismo. Si es así, deberían aparecer viajes juntos, y el control de señal constante debería deshacerlos.

**CG6** (`runs/colony-cg6-weber`): la física de CG5 con la escalera 0,5 (4 épocas) → 0,75 (8) → 0,9 (8) → 1 (16).
Brazos: base, lectura logarítmica, rebaja ×4, y rebaja ×4 con lectura logarítmica; 12 réplicas.
- Todo se extingue con contraste 1. Llegan a 1: 0, 0, 5 y 5 mundos.
- Con lectura logarítmica y rebaja aparecen por primera vez parejas que viajan juntas: hasta 12 de media en un mundo
  y medias épocas con 4 a 8. La mediana sigue en 0.
- Los individuos siguen sin abandonar el parche que se apaga.

### 17.4 La red no ve la comida: adaptación sensorial

**La medida** (desde `checkpoint-044` de CG6, contraste 0,75): a cada vivo se le quita la comida percibida (stock 0,
stock cayendo, vecinos sin comida) y se mide cuánto cambia su sesgo por quedarse (−out[0] en `place`).

| brazo | vivos | sesgo por quedarse, mediana | cambio al quitarle la comida, mediana / p90 | pasarían a irse |
|---|---|---|---|---|
| rebaja ×4 | 947 | 8,9 | 0,35 / 2,6 | 0,1% |
| rebaja ×4, logarítmica | 926 | 3,4 | 0,15 / 0,52 | 1,5% |

**La causa: las percepciones están muy descompensadas.** Desviación típica de cada percepción entre los vivos:

| | desviación |
|---|---|
| señales | 3,8 a 4,1, sin acotar |
| memoria | 0,8 a 0,9 |
| stock | 0,36 |
| vecinos con comida | 0,14 |
| cambio del stock | 0,05 |

Las señales saturan la capa oculta y la comida queda ahogada: la información mutua entre lo que se percibe de la comida
y la decisión de quedarse es casi nula. Una estrategia condicional («quédate mientras haya comida») no puede
evolucionar si la red no la puede expresar. Es lo mismo que vio A (§16.2, punto 3) y que entonces se dejó pendiente.

**El principio (Laughlin, 1981: infomax en un sentido):** un sentido con un rango de salida limitado transmite más
información cuando reparte ese rango según la distribución de lo que encuentra. Es la adaptación sensorial: restar el
nivel habitual y dividir por su variación.

- `adapt` a (por mundo): cada percepción, salvo la constante, entra a la red estandarizada por la media y la
  desviación móviles de su mundo entre los vivos, recortada a ±3.
- La media móvil abarca unos 1/a ticks y al principio corre más deprisa (1/k).
- Las sumas van en punto fijo, así que la vida se sigue repitiendo bit a bit.
- Está en el kernel de decisión y en la referencia, con un test que comprueba que coinciden, otro de repetición en la
  GPU y otro de estandarización.
- No elige ninguna conducta: solo hace que lo percibido llegue a la red con la misma escala.

**CG7** (`runs/colony-cg7-adapt`, la física de CG6, adaptación a = 10⁻³ con ganancia 1): **peor.**
- Los mundos con adaptación se extinguen justo al acabar el arranque: 11 de 12 con rebaja y logarítmica, 12 de 12 sin
  rebaja.
- Ni durante el arranque eran viables. Cada individuo cedía 2 a 9 veces su energía por media época (frente a 0,15 sin
  adaptación) y moría a ritmo de 4 a 14 muertes por individuo. Solo la reinyección los mantenía. Un 53–73% vagaba
  lejos de la comida.
- **El principio:** las acciones con coste irreversible (ceder, que es `relu(tanh(out[1]))` de la energía cada tick, y
  moverse) se disparan con cualquier excursión de una entrada que varía. Si la varianza entre estados es del orden de
  la que hay entre genomas, casi ningún genoma puede no ceder nunca. Hacer sensible la red a todo es meterle ruido.

**La prueba del instrumento**, sin evolución: estados reales de CG6 (`checkpoint-044`) y 256 genomas al azar. Se mide
el logit de quedarse.

| percepción | capa oculta saturada | entre genomas | entre estados | quitar la comida: mediana / p90 |
|---|---|---|---|---|
| tal cual | 27% | 6,1 | 3,0 | 0,33 / 1,7 |
| señales con tanh | 1% | 3,9 | 2,1 | 0,45 / 2,3 |
| estandarizada (ganancia 1, CG7) | 4% | 4,3 | 3,7 | 1,7 / 7,8 |
| estandarizada, ganancia 0,5 | 0% | 3,3 | **2,3** | **1,0 / 5,5** |

Con ganancia 0,5, la misma escala con la que se calibraron las salidas, la comida pesa tres veces más que tal cual y la
varianza total entre estados es menor. No se añade sensibilidad: se redistribuye de las señales, que saturaban, a lo
informativo. `adapt_gain` (por defecto 1, como en CG7) → CG8.

### 17.5 CG8: los primeros grupos que viajan (29/11/2026)

`runs/colony-cg8-gain`: la física de CG6 con `adapt_gain` 0,5; 4 brazos de 12 réplicas.

| brazo | llegan a 0,75 / 0,9 / 1 | con contraste 0,75–1: vivos | lejos de la comida | compañía lejos | parejas viajando, mediana (máx.) | siguen juntas a 1 000 ticks / azar |
|---|---|---|---|---|---|---|
| rebaja ×4 + logarítmica | 12 / 12 / 8 | 23–66 | 0–9% | 7–9 | 0 (2–19) | 0,96–1,0 / 0,13–0,28 |
| **rebaja ×4 + logarítmica + adaptación** | 9 / 4 / 2 | **86–462** | **54–85%** | **8–12** | **2,4–15,6 (hasta 51)** | 0,81–0,93 / 0,03–0,07 |
| logarítmica + adaptación (sin rebaja) | 4 / 0 / 0 | — | — | — | — | — |
| rebaja ×4 + adaptación (lineal) | 9 / 6 / 4 | 86–130 | 34–52% | 7,6–10,5 | 0,8–1,6 (hasta 14) | 0,75–0,92 / 0,08–0,10 |

**Lo que cambia:** con adaptación y rebaja aparece por primera vez lo que §17 pedía.
- La mayoría vive lejos de los nodos de los parches, en grupos densos.
- Decenas de parejas siguen juntas mientras las dos se desplazan dos saltos o más.
- La cohesión es entre 10 y 30 veces el azar.
- Un mundo vive hasta el final con contraste 1 (274 individuos, el 78% lejos de los parches).
- Sin rebaja no hay nada: la adaptación sola se extingue.
- Con lectura lineal hay menos viaje que con logarítmica.

**El control de señal constante** (`tools/company.py control`, desde `checkpoint-044`, 8 medias épocas siguiendo la
escalera; las copias intactas repiten la vida):

| brazo (mundos) | siguen juntas / azar, intacto → constante | parejas viajando | compañía lejos de la comida |
|---|---|---|---|
| rebaja + logarítmica + adaptación (4) | 22,4 → 15,9 (baja en 4 de 4) | 5,0 → 4,0 (baja en 3 de 4) | 7,7 → 8,2 (2 y 2) |
| rebaja + adaptación (5) | 9,7 → 8,0 (baja en 4 de 5) | 1,1 → 0,8 (baja en 3 de 5) | 8,1 → 7,3 (baja en 5 de 5) |
| rebaja + logarítmica, sin adaptación (12) | 4,2 → 6,9 (**sube** en 10 de 12) | 0 → 0 | 6,3 → 7,1 |

Es un indicio, no una prueba, porque hay muy pocos mundos.
- Con adaptación, quitar la información de las señales afloja la cohesión en casi todos los mundos.
- Sin adaptación pasa lo contrario: con señal constante sobreviven más (80 frente a 18,5 vivos) y se mantienen más
  juntos. Ahí las señales, leídas en bruto, estorban.

Con pocos mundos supervivientes no se puede concluir: pide CG9, con más réplicas y la medida con contraste 0,9.

### 17.6 CG9: los grupos móviles se replican; no son sociales, son clones en un pasillo (29/11/2026)

`runs/colony-cg9-groups`: la física de CG8, la escalera 0,5 (4) → 0,75 (8) → 0,9 (24, la medida), 3 brazos de 16
réplicas, 8 minutos.

| brazo | vivos al final (individuos) | lejos de los parches | parejas viajando, mediana por medida (máx.) | siguen juntas / azar |
|---|---|---|---|---|
| rebaja + adaptación (lineal) | 4 de 16 (238) | 37–67% | 2–11 (32) | 0,8 / 0,07 |
| rebaja + logarítmica + adaptación | 2 de 16 (318) | 54–69% | 3–17 (27) | 0,8 / 0,05 |
| rebaja + logarítmica, sin adaptación | 3 de 16 (16) | 0–16% | 0 | — |

La adaptación sensorial es lo que separa los hogares inmóviles de los grupos que viajan.

**Controles** (`tools/company.py control`, desde `checkpoint-044`, el inicio de la medida, 38 mundos vivos, 8 medias
épocas; las copias intactas repiten la vida):

| | rebaja + log + adaptación (9) | rebaja + adaptación (13) |
|---|---|---|
| parejas viajando: intacto / señal constante / ciego | 2,2 / 2,8 / 2,9 | 0,5 / 2,0 / 1,0 |
| siguen juntas sobre el azar: intacto / constante / ciego | 9,4 / 9,7 / 11,7 | 8,6 / 11,4 / 10,7 |
| compañía lejos de la comida: intacto / constante / ciego | 8,5 / 8,7 / 9,2 | 6,7 / 7,7 / 7,2 |

El control ciego (`World.blind`, modo `blind`) da señal constante y, además, fija lo que uno percibe de los otros
directamente (`crowd`, `neighbour_energy`) en la media móvil de su mundo. Está en el kernel y en la referencia, con un
test de equivalencia.

**Ni sin la información de las señales ni sin ver a los demás se deshacen los grupos.** El indicio de CG8 no se
replica con más mundos. Lo que los mantiene juntos no es responder unos a otros.

**Lo que los mantiene juntos** (desde el mismo checkpoint, 16 000 ticks, 22 mundos):
- Las parejas que viajan juntas son parientes cercanos (padre e hijo o hermanos) el 31% de las veces, frente al 16%
  de las parejas que solo están cerca.
- Sus genomas están más cerca: distancia de código mediana 0,32, frente a 0,50 entre parejas cercanas y 1,02 entre
  dos vivos al azar.
- El hábitat de margen 0 es un pasillo: la mediana de salidas por nodo es 2, con conductancias casi iguales (el mayor
  reparto, mediana 0,54).

Son **grupos clonales que se quedan juntos**: parientes casi idénticos, nacidos en el mismo sitio, que toman las mismas
decisiones en un pasillo con dos salidas. Es la vía de *quedarse juntos* de la multicelularidad, no la de *juntarse*
(Tarnita et al., 2013).
- Los hitos 1 y 2 se cumplen en sentido débil: hay agregación lejos de la comida y grupos que persisten y viajan.
- Pero no hay cohesión social. Un grupo que se separa por azar no tiene cómo reunirse.

**El principio para el paso siguiente (teoría de la información):** percibir al otro no informa de nada cuando el otro
es una copia de uno en el mismo sitio, porque su conducta ya está predicha por la propia. La información social solo
gana valor si los caminos de parientes se separan por azar y reunirse compensa. Eso pide más entropía de rutas: un
hábitat con más salidas.
- Margen 2: 6 737 nodos, 6 salidas por nodo, frente a 453 y 2 con margen 0 (el margen 1 da el mismo hábitat que el
  0).
- → CG10, con los mismos brazos.

### 17.7 CG10: en un hábitat ancho, los grupos móviles desaparecen (29/11/2026)

`runs/colony-cg10-wide`: CG9 con `--habitat 2` (6 737 nodos, 6 salidas por nodo), 8 minutos.

| brazo | llegan a 0,75 / 0,9 / vivos al final | parejas viajando, mediana (máx.) | lejos de los parches con 0,9 |
|---|---|---|---|
| rebaja + log + adaptación | 4 / 3 / 0 | 0 (2,4 en el arranque) | — |
| rebaja + adaptación | 8 / 3 / 0 (216 individuos a mitad de la medida) | 0–0,8 (8,2) | 3–36% |
| rebaja + log, sin adaptación | 16 / 13 / 4 (8 individuos) | 0 (19,6 en el arranque) | 0% |

Fuera del pasillo, los clones no se mantienen juntos y nada los reúne: no aparece la cohesión social. Esto confirma
§17.6 por el otro lado. Los grupos de CG8–CG9 eran grupos de pasillo.

**Dónde queda:**
- Hito 1 (agregación lejos de la comida): conseguido con la rebaja por compañía.
- Hito 2: grupos que persisten y viajan, conseguido en el pasillo, pero por parentesco y geometría, no por responder a
  los otros.
- La cohesión social, que haría que un grupo dividido se vuelva a reunir, no aparece en ninguna de las físicas
  probadas.

### 17.8 El campo de presencia: la huella de cada uno como física (29/11/2026, propuesta del usuario)

**La propuesta del usuario:** su «sensor magnético», o un mecanismo de atención como un SSM donde todos publican su
estado y leen el del resto. El canal compartido de §14.5 lo intentó, pero como algo que uno *puede* hacer:
- publicar era voluntario y costaba;
- el estado era global, sin posición. Decía qué publicaban otros, no dónde estaban;
- en la ablación de §14.12, leerlo perjudicaba.

Debe ser física del mundo: cada organismo tiene una huella que se refleja en ese estado, y el resto la percibe según su
posición relativa, atenuada con la distancia.

Esto resuelve también los dos fallos medidos hoy:
- **Alcance.** Las señales difusas caen unas 20 veces por salto por la forma del grafo (§17.2). Con un núcleo de
  distancia explícito, el alcance es un parámetro de la física.
- **Uno mismo.** La propia emisión tapaba la de los demás. Con la huella como suma exacta, uno resta la suya y percibe
  solo a los otros.

**La física:**
- **Huella** φ = (1, energía/almacén, parentesco₀, parentesco₁). El parentesco es tanh del código por una proyección
  fija del mundo, así que los parientes dejan huellas parecidas. No se decide ni se paga.
- **Campo** F(n) = Σᵢ φᵢ · exp(−d(nodoᵢ, n)/λ) para d ≤ R saltos, con d la distancia en el hábitat en cualquier
  sentido: `presence_range` λ y `presence_radius` R, estructurales.
- **Cálculo exacto.** Huellas y atenuaciones en punto fijo (1/2¹⁶) y un producto disperso en float64 de enteros por
  debajo de 2⁵³. La vida se repite bit a bit aunque cambie el tamaño del lote.
- **Percepción** (`presence` por mundo; 0: no se percibe), con la propia huella restada exactamente. Cuatro
  percepciones nuevas:
  - `others`: log(1 + otros alrededor);
  - `others_energy`: su energía media;
  - `others_kin`: cuánto se parecen a uno;
  - `others_rise`: cuánto más hay hacia el mejor vecino.
- **Respuesta:** al elegir destino, una salida nueva, `move_others`, pondera log(otros + 10⁻³) en cada candidato (ley
  de Weber). Su signo y su peso los decide el genoma: acercarse o alejarse.
- **Las vidas anteriores no cambian.** Las columnas y la fila nuevas de la red se sortean en un flujo aparte, y la
  calibración de las salidas sortea como antes con las entradas nuevas a 0. Comprobado: CG9 se reconstruye y repite
  su vida.
- El control ciego (`blind`) también apaga la presencia: las percepciones a la media y sin término en la elección.
- **Tests:**
  - uno no se percibe a sí mismo; un individuo solo no percibe a nadie; tres en un nodo se perciben exactamente;
  - el término lleva hacia los otros;
  - el kernel coincide con la referencia;
  - el bloque capturado repite la vida eager.

  45 tests de colonias.
- **Coste** con 48 mundos en el hábitat ancho: 2,8 ms por tick sin campo, 3,6 con R = 2 y 5,3 con R = 3.

**CG11:** el hábitat ancho, donde los grupos clonales se perdían (CG10), con λ = 1,5 y R = 3 (a 3 saltos pesa 0,14).
Tres brazos de 16 réplicas: rebaja + adaptación + presencia; rebaja + adaptación sin percibirla (el control dentro del
lote); y presencia + adaptación sin rebaja (¿aparece la agregación sin que la compañía tenga beneficio?).

**CG11** (`runs/colony-cg11-presence`, 18 minutos): en el hábitat ancho todo se extingue, en todos los brazos (llegan a
0,9: 5, 3 y 0 de 16).
- Mientras viven, los que perciben la presencia forman grupos más densos lejos de la comida (compañía lejos de 12–21,
  frente a 4–8 sin percibirla), pero inmóviles: 0 parejas viajando.
- Presencia sin rebaja: extinción nada más acabar el arranque. Percibir a los otros no sirve si estar juntos no aporta
  nada.
- En 6 737 nodos, encontrar los parches mata antes de que el efecto de la presencia pueda notarse: la variable queda
  confundida con la supervivencia. → CG12, en el pasillo, donde las poblaciones viven y se puede aplicar el control
  ciego.

**CG12** (`runs/colony-cg12-presence-corridor`): el pasillo, λ = 1,5, R = 3, 16 réplicas por brazo.

| brazo | llegan a 0,75 / 0,9 / vivos al final | parejas viajando con 0,75–0,9, mediana |
|---|---|---|
| rebaja ×4 + adaptación + presencia | 9 / 7 / 0 | 0–6,4 |
| rebaja ×4 + adaptación (sin percibirla) | 14 / 13 / 4 (238) | 0,6–11 |
| rebaja ×1 + adaptación + presencia | 8 / 3 / 0 | 0–2,6 |

- El brazo que no percibe la presencia repite exactamente la vida del mismo brazo en CG9. El campo no perturba a quien
  no lo percibe.
- **Percibir la presencia empeora la supervivencia.**

**El control ciego** (desde `checkpoint-028`, el inicio de 0,75, 8 medias épocas; las copias intactas repiten la vida):

| | con presencia (9 mundos), intacto → ciego | sin percibirla (13), intacto → ciego |
|---|---|---|
| siguen juntas sobre el azar | 7,3 → 5,2 (baja en 4 de 9) | 12,3 → 16,9 (sube en 8 de 13) |
| parejas viajando | 0,9 → 0,3 (baja en 4 de 9) | 0,6 → 2,0 |
| vivos | 64 → 40 (baja en 5 de 9) | 142 → 227 |

**Lectura:**
- Donde se percibe la presencia, cegarla tiende a aflojar la cohesión y el viaje conjunto, al revés que donde no se
  percibe. Pero solo en la mitad de los mundos: no es concluyente.
- Percibir a los otros no compensa todavía. Dos explicaciones posibles:
  - las cuatro percepciones nuevas suman varianza de estado, la lección de CG7;
  - en este mundo los grupos viven a menudo lejos de la comida, así que seguir a los otros aleja de ella. La
    información es engañosa mientras la evolución no aprenda a condicionarla, con unas 40–60 generaciones por vida.

### 17.9 CG13: una vida larga, y la atracción que se selecciona (29/11/2026)

`presence_senses` (por mundo): cuántas de las cuatro percepciones de presencia entran a la red. Con 0, el campo solo
actúa en la elección de destino (`move_others`); con 1, solo `others`. Test incluido; 46 tests de colonias.

`runs/colony-cg13-long`:
- **Física:** el pasillo, con rebaja ×4 y adaptación en todos los mundos.
- **Escalera:** 0,5 durante 4 épocas, luego 0,75 durante 60 (en dos tramos de 30, para tener un checkpoint a mitad).
- **Brazos:** control (el campo existe, nadie lo percibe), solo movimiento y una percepción; 16 réplicas.
- 17 minutos.

| brazo | vivos al final | individuos por mundo | lejos de la comida (de la época 35 a la 74) | parejas viajando |
|---|---|---|---|---|
| control | 10 de 16 | 180–236 | 32–49% | 0,2–4,6 |
| solo movimiento | 9 de 16 | 138–217 | 13–31% | 0–1 |
| una percepción | 4 de 16 | 146–222 | 4–35% | 0,1–2,6 |

**La atracción se selecciona.** Se calcula la salida `move_others` de los vivos con sus percepciones reales. En el
control esa salida no hace nada y deriva libre: sirve de línea de base.

| | fin del arranque | época 44 | época 74 |
|---|---|---|---|
| solo movimiento: mediana (mundos que tienden a acercarse) | +1,4 (10/16) | +0,7 (6/10) | +1,1 (7/9) |
| una percepción | +0,8 (10/16) | +1,4 (3/4) | +1,3 (4/4) |
| control (sin efecto, deriva) | −1,8 (3/16) | −2,1 (4/10) | −1,6 (4/10) |

**Pero no se traduce en más cohesión.** Control ciego desde `checkpoint-088`, 10 medias épocas; las copias intactas
repiten la vida.

| brazo | vivos, intacto → ciego | siguen juntas sobre el azar | parejas viajando |
|---|---|---|---|
| control | 179 → 236 (más en 7 de 10) | 15,9 → 20,3 | 1,5 → 2,4 |
| solo movimiento | 133 → 177 (más en 6 de 10) | 13,1 → 15,3 | 0 → 2,0 |
| una percepción | 155 → 223 (más en 3 de 4) | 14,8 → 18,1 | 0,4 → 1,3 |

Cegar a los individuos a los demás no deshace nada. Mejora la supervivencia y la cohesión en todos los brazos, también
en el que nunca percibió la presencia.

**Lectura:**
- En el pasillo, los clones ya van juntos: acercarse a los otros se selecciona, pero no añade cohesión que se pueda
  medir.
- Lo que uno percibe de los otros (`crowd`, `neighbour_energy`, las señales) es sobre todo ruido de entrada que cuesta
  supervivencia, como en CG7.
- Hace falta un mundo intermedio: que separarse sea frecuente (más rutas), pero que se pueda sobrevivir, a diferencia
  de los 6 737 nodos.

### 17.10 Un hábitat intermedio

`habitat_width` (estructural; −1, el de siempre, es `source_radius`): el hábitat llega a todo nodo a ese número de
movimientos de un nodo del camino entre las fuentes.

| anchura | nodos | salidas por nodo, mediana (media) |
|---|---|---|
| 1 (el pasillo) | 453 | 2 (2,6) |
| 2 | 2 712 | 3 (3,8) |
| 3 | 17 657 | 9 (9,2) |

**CG14:**
- **Física:** anchura 2, rebaja ×4 y adaptación.
- **Escalera:** 0,5 durante 4 épocas, luego 0,75 durante 30 (en dos tramos de 15).
- **Brazos:** control y solo movimiento, 24 réplicas cada uno.

**CG14** (`runs/colony-cg14-width2`, 10 minutos):

| brazo | vivos al final | individuos por mundo | lejos de la comida (de la época 20 a la 44) | parejas viajando |
|---|---|---|---|---|
| control | 8 de 24 | 106–118 | 8–21% | 0–0,1 |
| solo movimiento | 8 de 24 | 94–138 | 4–15% | 0 |

Con más rutas no hay grupos que viajen, ni clonales ni sociales. Quien sobrevive lo hace en hogares sedentarios en los
parches, viviendo de lo que reciben los parches apagados (6% cada uno con contraste 0,75). La presencia no cambia
nada.

**Balance de §17.4–§17.10.**
- **Lo estable.** Siempre que se puede sobrevivir quieto, el hogar sedentario junto a la comida es la estrategia
  estable.
- **La movilidad conjunta.** Solo ha aparecido en el pasillo, como flujo de clones.
- **La información sobre los otros.** No ha resultado valiosa:
  - donde los grupos son clones, ya predice uno la conducta de los demás;
  - donde los grupos se separan, la búsqueda de comida mata antes;
  - seguir a otros aleja a menudo de la comida.

  La atracción se selecciona, pero no añade cohesión, y percibir a los otros cuesta supervivencia (CG13).
- **La condición que falta** (información social con valor): que la presencia de otros prediga lo que uno no puede
  saber por sí mismo. Por ejemplo, que quien encuentra el parche nuevo sea visible para los demás y que quedarse quieto
  no sea viable.

### 17.11 Seguir a los que comen: la información social que predice la comida (29/11/2026)

**El principio:** la información sobre los otros vale cuando predice lo que uno no puede saber por sí mismo. Aquí, dónde
está el parche nuevo, a 3 saltos y fuera de los sentidos propios. El número de otros no lo predice: los hogares que se
vacían en un parche apagado también son otros. Su energía sí: quien encontró el parche activo se está llenando, y quien
se quedó en uno apagado se está vaciando. La huella ya lleva la energía.

- `presence_fed` f (por mundo): `move_others` pondera log((1 − f)·otros + f·energía de los otros + 10⁻³) en cada
  lugar. Con f = 1, los que se llenan atraen más que los que se vacían.
- No cambia la red ni la reconstrucción de las vidas anteriores.
- Test: uno bien alimentado en un vecino tira más que dos hambrientos en otro.

**CG15:**
- **Física:** el pasillo, con rebaja ×4 y adaptación.
- **Escalera** más lenta y terminando donde quedarse no es viable: 0,5 durante 4 épocas, 0,75 durante 10, 0,9 durante
  10 y 1 durante 30 (en dos tramos de 15).
- **Brazos:** control (nadie percibe la presencia) y «seguir a los que comen» (`presence` 1, `presence_senses` 0,
  `presence_fed` 1), 24 réplicas cada uno.
- **Predicción:** si la información social sirve, el brazo que sigue a los que comen sobrevive más con contraste 1 y
  viaja más en grupo; y cegarlo lo deshace, sin afectar al control.

**CG15** (`runs/colony-cg15-fed`, 15 minutos):

| brazo | llegan a 0,75 / 0,9 / 1 / al final | parejas viajando con 0,75–0,9, mediana |
|---|---|---|
| control | 23 / 19 / 11 / 3 (uno con 506 individuos, 81% lejos de los parches, 35 parejas viajando) | 1,6–6,0 |
| seguir a los que comen (energía) | 18 / 16 / 8 / 0 | 1,5–5,8 |

**La atracción se selecciona con fuerza.** La mediana de `move_others` entre los vivos (mundos que tienden a acercarse):

| | fin del arranque | contraste 0,5 | 0,75 | 0,9 |
|---|---|---|---|---|
| seguir a los que comen | +2,1 (18/24) | +2,6 (13/18) | +3,1 (12/16) | +4,7 (6/8) |
| control (deriva, sin efecto) | −1,2 (7/24) | −1,6 (6/23) | −0,7 (8/19) | −2,2 (3/11) |

Pero no salva con contraste 1, sino al revés.
- **El principio que falla: la energía es información vieja.** Un hogar grande en un parche recién apagado sigue lleno
  cientos de ticks, y está cerca. Quien encontró el parche nuevo está a 3 saltos, con un peso de 0,14. Seguir la
  energía de los otros lleva al hogar que se apaga: refuerza el sedentarismo.
- **La señal útil es la novedad, la derivada:** quién come ahora.

### 17.12 La huella de quien come

`presence_mark` (estructural): «energy», como hasta ahora, o «eating»: lo que uno comió en el último tick, sobre lo
máximo que se puede comer. Físicamente, quien come huele a comida.
- Cae a 0 el mismo tick en que se acaba la comida y está al máximo donde se encuentra.
- Test: uno hambriento que come tira más que dos llenos que no comen.
- 49 tests de colonias.

**CG16:** CG15 con `presence_mark = eating`.

**CG16** (`runs/colony-cg16-eating`, 15 minutos):

| brazo | llegan a 0,75 / 0,9 / 1 / al final | parejas viajando con 0,75–0,9, mediana de los vivos | lejos de los parches |
|---|---|---|---|
| control | 23 / 19 / 11 / 3 | 1,6–6,0 | 37–54% |
| seguir a quien come | 19 / 14 / 8 / 4 | 2,4–20,4 (máx. 73) | 28–67% |

**Los controles** (desde `checkpoint-048`, el inicio de 0,9, 10 medias épocas; las copias intactas repiten la vida):
- **Ciego:** las parejas viajando del brazo «comiendo» bajan en mediana de 5,9 a 1,2, pero mundo a mundo bajan en 6 y
  suben en 5 de 13. Además, cegar también quita `crowd`, `neighbour_energy` y las señales.
- **Solo sin presencia** (modo `nopresence` de `tools/company.py`: `presence` a 0 en la copia, todo lo demás intacto):
  - el brazo de control queda idéntico (19 de 19 mundos: el control está bien hecho);
  - en el brazo «comiendo», la supervivencia baja en 6 de 14 mundos y sube en 2 (mediana de 65,5 a 45 vivos);
  - el viaje en grupo y la cohesión no cambian.

**Mundo a mundo** (Mann-Whitney sobre la media de cada mundo vivo con 0,75–0,9; las medianas de arriba están infladas
por los pocos mundos grandes que sobreviven):

| | parejas viajando por mundo, brazo / control | p |
|---|---|---|
| CG15 (energía) | 3,1 / 1,4 | 0,18 |
| CG16 (comiendo) | 2,1 / 1,4 | 0,40 |

Las medias épocas vivas tampoco difieren (p de 0,20 y 0,11).

**Lo que queda de §17.11–§17.12:**
- Seguir a los otros se selecciona con fuerza.
- Con la huella de «comiendo» hay indicios de más viaje en grupo y de que quitar la presencia cuesta supervivencia.
- Ningún efecto es significativo con 24 mundos por brazo.
- Con el presupuesto evolutivo de estas vidas (unas 40–60 generaciones, 100–300 individuos por mundo), la cohesión
  social no aparece de forma demostrable.

### 17.13 El estado compartido, local: la proyección de cada uno, ocluida fuera de su alcance (propuesta del usuario)

**La aclaración:** la «red pequeña» de §17.12 era la red de decisión, de 16 unidades ocultas. El canal compartido
estaba apagado en CG4–CG16 (canal `none`), porque en §14.12 leerlo perjudicaba.

**La propuesta del usuario:** antes de desechar el mecanismo de atención o estado compartido tipo SSM, que cada
individuo reciba su propia proyección de ese espacio, ocluida fuera de un radio de acción. Ataca la causa de §14.12: el
estado global mezclaba a todos y daba a cada uno un resumen sin relación con su sitio.

**Canal `local`** (`CHANNEL["local"]` en `life.py`; `local_range` y `local_radius`, estructurales):
- **Escribir es física,** sin decisión ni coste. Cada vivo deja en su nodo sus claves de escritura (del genoma) por lo
  que dijo en el tick anterior (sus salidas `say`).
- **Propagación** con el núcleo exacto del campo de presencia: exp(−saltos/λ) hasta R saltos, en punto fijo y float64.
- **Lectura:** cada uno lee con sus propias claves lo que llega a su nodo, sin su propia aportación (restada
  exactamente). Son las percepciones del canal, `read0`–`read3` y `presence`, así que la red no cambia.
- Sin crédito ni estado global.
- En el kernel de decisión (por mundo) y en la referencia.
- **Tests:**
  - tres en un nodo leen exactamente lo de los otros dos;
  - quien está solo fuera del radio no lee nada;
  - el kernel coincide con la referencia;
  - el bloque capturado repite la vida.

### 17.14 La red en bucle (propuesta del usuario)

Compensar el tamaño de la red haciéndola pasar varias veces sobre sí misma.
- `loops` n (estructural): h ← tanh((z + L·h)·s), n veces.
- z es lo que dan las percepciones y el código, y L una matriz 16 × 16 del mundo, sorteada aparte. Los pesos se
  comparten entre pasadas: más profundidad sin más genoma.
- Con 1, la red de siempre: las vidas anteriores se reconstruyen igual (comprobado con CG16).
- La calibración de las salidas usa la red en bucle.
- En el kernel (bloque 10 de las bases) y en la referencia, con un test de equivalencia.
- 52 tests de colonias.

**CG17**, un diseño 2 × 2 en dos lotes (`loops` es estructural):
- **Física:** la de CG15–CG16 sin campo de presencia: el pasillo, rebaja ×4, adaptación y la escalera hasta 1.
- **Canal:** ninguno o local (λ = 1,5, R = 3).
- **Red:** 1 o 3 pasadas.
- 24 réplicas por brazo.

**CG17** (`runs/colony-cg17-local-loops1` y `-loops3`, 23 minutos cada uno). Mundos de 24 que llegan a cada etapa:

| red | canal | 0,75 | 0,9 | 1 | al final |
|---|---|---|---|---|---|
| 1 pasada | ninguno | 23 | 19 | 11 | 3 |
| 1 pasada | local | 14 | 8 | 1 | 0 |
| 3 pasadas | ninguno | 18 | 8 | 5 | 1 |
| 3 pasadas | local | 13 | 7 | 2 | 0 |

Entre los vivos con contraste 0,9, el canal local da grupos grandes y viajeros (con 3 pasadas, 9–15 parejas viajando y
190–280 individuos). Pero son pocos mundos, el mismo sesgo de supervivencia que en CG16.

**Lectura:**
1. **El canal local cuesta supervivencia, como el global en §14.12.**
   - Lo que se escribe son las salidas `say`, al principio funciones arbitrarias del estado de cada uno. Para quien lee
     es ruido hasta que emisores y receptores coevolucionan una convención, y mientras tanto cuesta: es el arranque en
     frío de la comunicación.
   - En biología, las señales suelen nacer de pistas involuntarias que ya informan («está comiendo») y solo después se
     ritualizan.
2. **El bucle no compensa: con 3 pasadas también cae el brazo sin canal.**
   - Una red con dinámica más rica es, al principio, más sensible a su estado. Es otra vez la lección de CG7: más
     sensibilidad sin significado seleccionado es ruido en acciones con coste.
   - Con el canal, el bucle apenas cambia nada (13/7/2/0 frente a 14/8/1/0).


## 18. Revisión externa del 29/11/2026, conciliada

La revisión analiza la viabilidad desde primeros principios (teoría de la información, algoritmos evolutivos) y con los
runs de §16–§17. **Su veredicto:** seguir.
- Ya hay dos resultados: una física simple genera agregación, y una aparente cohesión se explica entera por parentesco
  y geometría.
- El objetivo siguiente es plausible y comprobable: que, tras separar un grupo, la información generada por sus
  propios miembros aumente causalmente la probabilidad de que vuelva a organizarse.

**Lo que se acepta, con su comprobación en el código:**

1. **El canal local no dice por dónde.**
   - La lectura (`World._local`) es una por individuo, en su nodo. La puntuación de cada destino (`World.move`) usa
     solo el stock, las dos señales y la conductancia de la arista; lo leído cambia los coeficientes, no aparece por
     candidato.
   - Con dos salidas iguales en eso, sus puntuaciones son iguales para cualquier genoma y cualquier número de pasadas.
   - Solo el campo de presencia (`move_others`, §17.8) añade un término por destino, y en CG17 estaba apagado.
   - **Comprobado** (`test_the_local_channel_cannot_say_which_way_and_a_directional_cue_can`, la prueba de la
     bifurcación): un receptor en un nodo y un emisor que come a 2 saltos, detrás de una salida (mundo 0) o de la otra
     (mundo 1), con los mismos sorteos. Con el canal local, las lecturas son idénticas y las 200 elecciones también;
     con el campo direccional de «comiendo», cada mundo va más hacia el lado de su emisor.
   - Sembrar el mensaje con una pista («acabo de comer») resuelve qué significa, no de dónde viene.
2. **El `say` residual de las ranuras reutilizadas.**
   - Un recién nacido (o un reinyectado) escribía en su primer tick el `say` del ocupante muerto, porque `out` solo se
     reescribe al decidir.
   - Corregido: quien no ha decidido aún (edad 0) no escribe. Con test.
   - Cambia las vidas con canal local (CG17), que ya no se reconstruyen exactamente.
3. **La medida pertinente es I(D; M | X):** cuánto reduce el mensaje M la incertidumbre sobre la dirección D que acerca
   al grupo, una vez conocido lo que uno ya percibe, X.
   - Un canal puede informar mucho de densidad o de comida y casi nada de D.
   - Además, la información disponible no es valor realizado. Un decisor ideal nunca pierde por observar más, pero un
     genoma recibe la observación por pesos compartidos, con mutación y en una vida finita, y puede rendir peor hasta
     aprender a usarla o a ignorarla.
   - CG7, CG13 y CG17 son compatibles con una pista potencialmente valiosa cuya adquisición es cara.
4. **Selección de descendencia frente a persistencia de una organización.**
   - Si la rebaja por compañía es la misma junto a cualquiera, la selección favorece la densidad, la reproducción local
     y quedarse en un parche, no mantener un grupo particular ni reconstruirlo.
   - Eso explica que la agregación apareciera antes que la cohesión. Reencontrarse tiene que dar alguna ventaja que
     llegue a los linajes.
   - No hace falta reconocer identidades: una colonia que conserva posiciones o funciones mientras renueva miembros
     también cumple el objetivo.
5. **Accesibilidad evolutiva.**
   - Una pista involuntaria beneficia a la primera mutación del receptor.
   - Una convención arbitraria necesita que coincidan un emisor informativo y un receptor compatible antes de
     beneficiar a nadie.
   - Un archivo de diversidad (búsqueda por novedad, Lehman y Stanley) podría encontrar soluciones intermedias como
     diagnóstico. Pero conservarlas desde fuera cambiaría la pregunta si después se atribuye su aparición a la
     selección del mundo.
6. **Corrección a §17.12–§17.13: no atribuir aún el resultado a un techo de 40–60 generaciones.**
   - Lo que importa es cuántas variantes de conducta aparecen, cuánto se hereda su efecto y cuánta ventaja dejan
     frente a la deriva y los cuellos de botella. Cien individuos casi clonales en un pasillo son muchas menos
     búsquedas independientes de lo que sugiere el censo.
   - La potencia del lote es otra cosa: si una organización apareciera con probabilidad 1% por vida, en 24 mundos se
     vería al menos una vez solo con 1 − 0,99²⁴ ≈ 21%.
   - Más mundos sirven para sucesos raros; más generaciones, cuando hay intermedios viables que acumulan cambios. Son
     inversiones distintas.

**Matiz propio al experimento propuesto:** en una continuación desde un checkpoint, los genomas solo pueden usar las
pistas con las que fueron seleccionados. Comparar sin pista, pista escalar y pista direccional sobre los mismos genomas
mediría su reacción a una entrada nueva, no el valor de la pista. Por eso cada brazo debe venir de vidas evolucionadas
con esa pista:
- sin pista: el control de CG15–CG17;
- escalar: el canal local de CG17;
- direccional: la huella de «comiendo» de CG16.

Su control permuta el origen conservando la intensidad. La política de referencia, en cambio, sí se puede comparar
entre pistas.

**Orden acordado** (antes de otra escalera larga):
1. ~~La prueba de la bifurcación con el código real~~ (hecha, arriba) y la corrección del `say` residual (hecha).
2. **Una política local de referencia**, guionizada como las de la calibración (§7), con los mismos sensores, acciones
   y costes:
   - quedarse mientras se come;
   - al apagarse el parche, ir por la arista con más presencia de quien come;
   - cerca de otros, no separarse.

   Si fracasa, se revisa la física o lo que se puede observar. Si funciona, una búsqueda corta sobre los genomas dirá
   si la red puede expresarla. Solo si las dos cosas funcionan y la selección en vida falla, hay evidencia para
   invertir en diversidad, generaciones o una ecología que pague los primeros reencuentros.
3. **El diagnóstico predictivo** con mundos reservados. Se predicen «dónde habrá comida» y «qué movimiento me acerca al
   grupo tras separarnos» con:
   - las observaciones propias;
   - más el canal;
   - más el canal permutado.

   La reducción de pérdida fuera de muestra estima I(D; M | X). Después se mide cuánto cambia la acción efectiva al
   intercambiar la pista entre dos vecinos.
4. **Separación y reencuentro** desde grupos reales con continuaciones emparejadas:
   - **Perturbación:** dispersar algunos miembros 1 o 2 saltos, dentro del radio y fuera del parche, con el mismo
     desplazamiento en cada copia; más grupos intactos para medir el coste propio de desplazar.
   - **Red:** una pasada.
   - **Medidas:**
     - el tiempo hasta reencontrarse y lo que dura después, frente a parejas comparables en distancia inicial,
       parentesco, densidad y acceso a comida;
     - para admitir el recambio, el tiempo que tarda en recuperarse la organización espacial aunque cambien los UID;
     - por separado, qué fracción de todos los mundos llega a formar un grupo y qué fracción de los grupos formados
       logra repararse.


### 18.1 La política de referencia (29/11/2026)

`World.policy` (por mundo) y `World._policy`: un instrumento del operador, como las tablas de la calibración (§7). Una
regla fija las mismas salidas que fijaría un genoma, a partir de lo que percibe cualquiera:
- se queda mientras hay comida en su nodo (lo que comió en el último tick cubre su metabolismo, o al nodo le queda);
- si no, va a la comida que tenga un vecino;
- si tampoco la hay, según la variante:
  - 2, «explora»: al azar;
  - 3, «sigue a quien come»: por la pista de presencia (`move_others`);
  - 4, «espera a quien come»: se queda hasta que hay pista y entonces la sigue;
  - 5, «exploradores y seguidores»: una ranura de cada cuatro explora y las demás esperan.

No cede, no emite, no publica, no se reproduce ni cruza: mide si esos mismos individuos sobreviven.

`tools/reference.py`:
- 12 fundadores con el almacén lleno en el parche activo, los 3 parches de CG15–CG17, contraste 1 y periodo 2 000.
- Se mide, periodo a periodo, quién vive, la parte que está en el parche activo y su compañía.
- Sin nacimientos, toda pérdida acaba extinguiendo, así que la medida justa es **lo que conserva cada periodo**: los
  vivos al final entre los vivos al principio, en media geométrica.

Una primera versión fijó «hay comida» en comer la mitad del máximo. Un parche de 17 nodos con flujo 0,2 da unos 0,012
por nodo, y repartido entre dos queda por debajo, así que la regla sacaba a los individuos de un parche con comida.
Corregido: comida es cubrir el metabolismo.

**En el pasillo, con almacén 0,5** (lo que conserva cada periodo):

| física | explora | sigue a quien come | espera a quien come | exploradores y seguidores |
|---|---|---|---|---|
| rebaja ×4 | 0,84 | 0,77 | 0,78 | 0,79 |
| sin rebaja, rebufo ×2 (§18.2) | 0,78 | 0,75 | 0,77 | 0,78 |

| con rebaja ×4 | explora | sigue a quien come |
|---|---|---|
| almacén 1 | 0,90 | 0,91 |
| movimiento a 0,01 | 0,89 | 0,89 |

- Ninguna regla supera a explorar. El presupuesto de energía sí pesa: con el almacén al doble se pasa de 0,78 a 0,90.
- La variante anterior «sigue a los otros y a quien come» (huella a medias) mata a todos con la rebaja (0,00). Solo
  con rebufo y sin rebaja iguala al resto (0,72).
- **El principio, I(D; M | X):** en el pasillo, con dos salidas por nodo, la geometría ya fija casi la dirección, y
  explorar a ciegas encuentra el parche como seguir una pista.

**Lo que desvela de CG4–CG17:** la rebaja ×4 con compañía de hasta 6 divide el metabolismo hasta por 25, así que un
grupo quieto con el almacén lleno aguanta unos 12 000 ticks y espera a que vuelva su parche en vez de buscarlo. La
física que favorecía la agregación premiaba también la espera: esto explica los hogares sedentarios.

**En el hábitat intermedio** (anchura 2, 2 712 nodos, 3 salidas por nodo), con rebaja ×4:

| almacén | explora | sigue a quien come | espera a quien come | exploradores y seguidores |
|---|---|---|---|---|
| 1 | 0,69 | 0,68 | 0,31 | **0,77** |
| 2 | 0,88 | 0,85 | 0,86 | 0,83 |

**Repetido con 24 mundos y 16 periodos** (almacén 1). Supervivientes de 12, en media:

| periodo | explora | sigue a quien come | espera a quien come | exploradores y seguidores |
|---|---|---|---|---|
| 4 | 2,0 | 2,9 | 4,5 | 4,2 |
| 8 | 0,3 | 0,6 | 0,3 | 0,6 |

En el periodo 4, exploradores y seguidores frente a explorar: Mann-Whitney p = 0,008.

**Conclusión del paso 2 de §18:**
- En el pasillo, la información social no vale ni para una regla escrita a mano.
- En el hábitat intermedio, con la autonomía justa (almacén 1), sí vale. Esperar a que otro encuentre el parche y
  seguir a quien come duplica los supervivientes en los primeros cambios. Es la dinámica de productores y gorrones del
  forrajeo.
- Esperar sin exploradores fracasa: alguien tiene que buscar.
- Con autonomía de sobra (almacén 2), la ventaja desaparece, porque cada uno puede buscar solo.
- La ventana existe, pero es estrecha, y la física de CG4–CG17 estaba fuera de ella.

### 18.2 El rebufo

`draft` d (por mundo): lo que cuesta un movimiento se divide por 1 + d × los otros que hacen el mismo movimiento (desde
el mismo nodo y por la misma arista) en el mismo tick.
- Viajar juntos cuesta menos, como aves y peces en la estela de otros; esperar juntos no.
- Responde al principio de §18.1: que la ventaja de estar juntos esté en moverse, no en quedarse.
- Test: dos que van juntos pagan la mitad; el tercero, por otra arista, paga entero.
- 54 tests de colonias.

En la referencia, el rebufo sin rebaja deja viable seguir a otros (0,72 frente a 0,10 sin rebufo), pero no supera a
explorar.

**CG18:**
- **Física:** la de §18.1 donde la información vale: anchura 2, almacén 1, rebaja ×4, adaptación y la huella de
  «comiendo».
- **Escalera:** 0,5 durante 4 épocas, 0,75 durante 10 y 0,9 durante 30 (en dos tramos de 15).
- **Brazos:** control (nadie percibe la presencia) y pista (`presence` 1, las cuatro percepciones, `presence_fed` 1),
  24 réplicas cada uno.


### 18.3 CG18–CG18b y anatomía del mundo superviviente (30/11/2026)

**CG18** (física de §18.1, pista con las cuatro percepciones) y **CG18b** (solo el término de movimiento, o una
percepción), mundos que llegan a 0,75 / 0,9 / vivos al final:

| | control | pista, 4 percepciones (24 réplicas) | solo movimiento (16) | una percepción (16) |
|---|---|---|---|---|
| CG18 (24 réplicas por brazo) | 10 / 8 / 7 | 0 / 0 / 0 | | |
| CG18b (16 réplicas por brazo) | 10 / 9 / 6 | | 6 / 3 / 1 | 7 / 6 / 1 |

Percibir a los otros vuelve a costar supervivencia en el conjunto de mundos. Pero el único superviviente del brazo de
una percepción (el mundo 46) es la colonia más grande y estable vista hasta ahora: llena su capacidad (unos 510 de
512), más de 9 000 nacimientos y la sonda le da de 35 a 80 parejas viajando.

**El visor:** `tools/record.py` graba un mundo desde un checkpoint en el formato del quirófano (`lib/python/theatre`:
`serve.py`, `static/viewer.js`).
- **Mapa:** escalado multidimensional de los saltos del hábitat, para que una distancia en pantalla sea una distancia
  en el grafo.
- **Fondo:** el parche activo en naranja y los apagados en azul.
- **Tamaño de cada punto:** lo que come. **Halo:** si se movió.
- **Opciones:** `--nopresence` y `--blind`.
- **Grabaciones** en `runs/theatre-colony-46`, `-46-nopresence`, `-46-blind` y `-12`; configuraciones
  `colonias-46`, `colonias-46-sin-presencia` y `colonias-12` en `.claude/launch.json`.
- **Figura:** `runs/theatre-colony-46/comparison.svg`.

**Anatomía** (desde `checkpoint-078`, 3 periodos, un fotograma cada 10 ticks; el mundo 12 es el mayor superviviente
del control):

| | mundo 46 (una percepción) | mundo 12 (control) |
|---|---|---|
| vivos | 487 | 235 |
| nodos ocupados | 195 | 89 |
| en el grupo conectado mayor | 92% | 79% |
| sobre los parches | 17% | 43% |
| comiendo en cada momento | 8% | 11% |
| se mueven entre fotogramas | 2% | 2% |
| distancia mediana a un parche | 1 salto | 1 salto |

**Ninguno de los dos es un grupo que viaje: es una sola masa conectada, una alfombra pegada a los parches, casi inmóvil
en cada instante, donde come una minoría.**
- **Corrección de lectura:** las «parejas viajando» de `CompanyProbe` dentro de una masa así son recolocaciones dentro
  de ella, no viajes de un grupo. La sonda cuenta parejas que siguen a un salto tras moverse ambas dos saltos, y en una
  masa de 190 nodos eso ocurre sin que nada viaje.
- **Por qué la alfombra es posible:** con la rebaja ×4 y compañía de hasta 6, el metabolismo se divide hasta por 25.
  500 individuos gastan unos 0,02 por tick de un flujo de 0,2.

**Lo que sí hace el mundo 46: la masa entera fluye hacia el parche que se enciende.** Fracción de los vivos a un salto
de cada parche, desde el mismo estado y con los mismos sorteos:

| copia | periodo 0 (se enciende el parche 0): cerca del 0, del inicio al fin | periodo 1 (se enciende el 1): cerca del 1 | comiendo | vivos tras 3 periodos |
|---|---|---|---|---|
| intacta | 0,09 → 0,68 | 0,11 → 0,64 | 26–58 | 484 → 509 |
| sin percibir la presencia | 0,06 → 0,26 | 0,45 → 0,53 | unos 10 | 486 → 324 |
| ciega (además, señales constantes y sin `crowd` ni `neighbour_energy`) | 0,06 → 0,35 | 0,37 → 0,51 | 12–27 | 486 → 275 |
| mundo 12, control, intacto | 0,47 → 0,57 | 0,31 → 0,27 | cae de 41 a 9 | 198 → 261 |

- Al encenderse un parche, los del borde de la masa comen ya en el primer fotograma (49 en el parche 1). Durante el
  periodo, la masa se desplaza hacia él sin romperse: el grupo mayor sigue por encima del 90%.
- Sin la huella de quien come, la masa apenas se desplaza, come un tercio y pierde un tercio de la población.
- El control no se desplaza.

**Es la primera dependencia causal de una organización colectiva respecto de la información generada por sus
miembros:** una colonia que, como un todo, sigue a los suyos que encuentran comida.
- Es un solo mundo: está demostrado dentro de él (copias emparejadas), no que la física lo produzca con
  regularidad (1 de 16).
- La pista es la de §17.12: la huella de lo que se come, percibida con la propia restada y atenuada con la distancia
  (más `others`).

**La búsqueda de expresividad** (`tools/expressibility.py`, sin pista): encontró en 9 generaciones un genoma con el que
sobreviven los 12 fundadores durante 4 periodos, mejor que cualquier regla. Probablemente es la trampa de la rebaja:
un grupo quieto aguanta unos 12 000 ticks y 4 periodos son 8 000. Hay que repetirla con un horizonte de unos 10
periodos. Las condiciones con pista se interrumpieron.


### 18.4 Segunda revisión externa sobre el mundo 46, conciliada (30/11/2026)

**Su valoración:** el mundo 46 cambia la del experimento. Es un caso en que una población densa y conectada aprovecha
causalmente información generada por sus propios miembros para redistribuirse y alimentarse. La intervención muestra
mejor cómo funciona la colonia que cómo mantiene su cohesión.

**Correcciones aceptadas a §18.3:**
1. **El 92% en el grupo mayor es la media de la copia intacta, no un mínimo.** Recalculado sobre los 600 fotogramas
   de cada copia:

   | copia | media | mínimo | al final |
   |---|---|---|---|
   | intacta | 92,2% | 77,7% | 91,2% |
   | sin presencia | 82,1% | 58,2% | 85,5% |
   | ciega | 86,5% | 71,4% | 92,7% |
   | mundo 12 | 78,0% | 48,3% | 94,6% |

   La copia ciega acaba con el 92,7% de sus supervivientes juntos. La pista sostiene más individuos y los sitúa donde
   pueden comer. La gran agrupación también se sostiene sin ella (la rebaja por compañía, la geometría).
2. **El efecto sobre la ingesta varía por periodo.**
   - Ingesta por tick, intacta: 0,089 / 0,107 / 0,157; sin presencia: 0,032 / 0,038 / 0,136.
   - «Come un tercio» vale para los dos primeros periodos. En el tercero, la copia sin presencia recupera buena parte
     de la ingesta, aunque sigue rezagada en población.
   - La grabación sigue la secuencia de parches 0 → 0 → 1. El cambio al 0 coincide con el inicio de la grabación, así
     que contiene una repetición y un único cambio observado entero.
3. **Redacción:** donde §18.3 dice que «la masa entera sigue a los que comen», debe decir que **la distribución de la
   población sigue al recurso y esa respuesta depende de la percepción social de presencia**.

**Los dos análisis que pedía, hechos.**

`presence_move` (por mundo; 1 como siempre): con 0, la pista se percibe pero no entra en la elección de destino.

`tools/track_colony.py` copia un mundo cinco veces desde un checkpoint, con los mismos sorteos:
- ambas (como vivió);
- solo dirección (`presence_senses` 0);
- solo densidad (`presence_move` 0);
- ninguna (`presence` 0);
- ciega.

Guarda cada 10 ticks vivos, UID, padre, nodo y lo comido. La copia «ambas» repite la vida, y «ninguna» repite la copia
sin presencia de §18.3. Datos en `runs/theatre-colony-46/track.json`.

**1. Qué entrada causa el efecto:**

| copia | vivos al final de cada periodo | ingesta por tick | grupo mayor, media |
|---|---|---|---|
| ambas | 486 / 495 / 509 | 0,090 / 0,107 / 0,157 | 0,90 / 0,93 / 0,93 |
| solo dirección | 498 / 492 / 502 | 0,086 / 0,096 / 0,181 | 0,92 / 0,91 / 0,94 |
| solo densidad | 348 / 197 / 127 | 0,021 / 0,014 / 0,071 | 0,80 / 0,73 / 0,32 |
| ninguna | 408 / 307 / 324 | 0,032 / 0,039 / 0,137 | 0,85 / 0,82 / 0,79 |
| ciega | 352 / 252 / 242 | 0,043 / 0,056 / 0,134 | 0,86 / 0,87 / 0,80 |

- **El efecto es entero del término de dirección**, seguir la huella de quien come: con solo él, la colonia rinde
  como intacta.
- **La percepción de densidad sola es peor que nada.** Sin la respuesta direccional con la que coevolucionó,
  desorienta, y la colonia se fragmenta (el grupo mayor cae al 32%).

**2. Quién llega junto al parche nuevo** (a un salto del parche que se enciende, del inicio al fin del periodo):

| copia, cambio | al empezar → al acabar | ya estaban | llegaron moviéndose | nacieron allí (padre allí) | murieron | se fueron |
|---|---|---|---|---|---|---|
| ambas, al parche 0 | 45 → 297 | 33 | 126 | 138 (125) | 12 | 0 |
| ambas, al parche 1 | 55 → 324 | 42 | 111 | 171 (170) | 11 | 2 |
| solo dirección, al 0 | 34 → 276 | 26 | 122 | 128 (120) | 8 | 0 |
| solo dirección, al 1 | 76 → 349 | 69 | 129 | 151 (148) | 6 | 1 |
| ninguna, al 0 | 28 → 78 | 16 | 16 | 46 (46) | 10 | 2 |
| ninguna, al 1 | 137 → 173 | 69 | 6 | 98 (98) | 47 | 21 |

- **La ganancia es mitad migración y mitad nacimientos.** Los nacidos tienen casi siempre al padre ya allí: primero
  llega una ola que se mueve y después se reproduce en el sitio. Las dos lecturas que la revisión distinguía ocurren a
  la vez: la colonia se traslada y crece por el borde que da a la comida.
- **Los que llegan, llegan juntos.** De las parejas de recién llegados que eran vecinas (a un salto) al empezar,
  siguen siéndolo al acabar el 31% y el 27%, frente al 1,4% y el 2,4% de dos recién llegados cualesquiera: entre 11 y
  22 veces el azar. Con solo dirección, el 53% frente al 3% en el cambio al parche 0.
- **Sin presencia apenas llega nadie moviéndose** (16 y 6): la ganancia es casi solo de nacimientos locales, y muere
  mucho más gente junto al parche.

**Lo que queda establecido dentro del mundo 46:**
- La distribución de la población sigue al recurso, y esa respuesta depende de seguir la huella de quien come, una
  información que generan los propios miembros.
- La siguen en olas de vecinos que llegan juntos y después se reproducen allí.
- La densidad percibida por sí sola no la produce.
- Lo que la intervención no muestra es que la cohesión de la masa dependa de esa información: la agrupación se
  mantiene por otros medios.
- Sigue siendo un mundo de 16.
