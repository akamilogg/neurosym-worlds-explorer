# SPEC · La colonia en red: un núcleo que se mantiene y crece por ramas propias

Estado (30/11/2026): **validada por el usuario; RN1 implementado y RN0 hecho (§14); propuesta una ley de disipación (§16), sin validar.** Continúa
[SPEC-MUNDO-COLONIAS](SPEC-MUNDO-COLONIAS.md) §18. Revisada el 30/11:
- **Dos indicaciones del usuario.** El hábitat y la física son los de CG18b exactamente, porque ya dieron resultados
  valiosos y se cambia lo menos posible. Y la conducta debe emerger de la física del mundo, no darse como opción: las
  primitivas son las que permitieron la migración, y cualquier primitiva nueva tiene que justificarse.
- **Dos revisiones externas**, conciliadas en §12 y §13.

Cumple [SPEC-VALIDEZ-MEDIDA](SPEC-VALIDEZ-MEDIDA.md).

## 1. La pregunta

**¿Puede una colonia conservar un núcleo viable mientras explota la periferia mediante una estructura que ella misma
forma y sostiene, de modo que lo que encuentra una rama sostenga a quien vive dentro?**

La imagen de partida, del usuario: hongos que crecen una red de micelio y complementan la red original (el grafo de
Qwen) con la suya. «Dentro» no significa una pared cerrada, sino una función:
- **individuos interiores**, cuyo contacto con el exterior pasa por otros;
- que comen poco o nada directamente;
- que reciben recursos a través de la colonia;
- y que dedican su energía a reproducirse, a conservar el genoma o a sostener la estructura;
- mientras la colonia se extiende hacia fuera para explorar sin abandonar una fuente segura de alimento.

**Lo que añade respecto al mundo 46.** La respuesta observada en el mundo 46 (SPEC-MUNDO-COLONIAS §18.3–§18.4) fue
**desplazar la población hacia el recurso**, siguiendo la huella de quien come. Esta línea busca otra: **quedarse
donde se está y hacer volver el recurso por una rama de relevos**.

**La pregunta del piloto** (§8, RN0): con los sensores y actos del mundo 46, ¿puede una cantidad medible de energía
periférica volver, mediante varios relevos locales, a una base que sigue ocupada, y compensar lo que cuesta
mantenerlos? Si puede, queda bien planteada la que más interesa: si esos relevos llegan a organizarse por sí solos.

**Hitos, en orden.** Están separados para reconocer una rama incipiente aunque aún sea frágil.

| hito | se da por alcanzado cuando |
|---|---|
| 1. Flujo de rama | hay una cadena de relevos (§6): cesiones sucesivas por residentes intermedios, con dirección y orden temporal compatibles, que llevan energía de origen periférico al interior de la región basal (§5). Una lanzadera que cede en el borde no la forma |
| 2. Persistencia de la ruta | ese flujo se mantiene a lo largo de varios cambios de parche o de una fracción grande de la vida de sus ocupantes |
| 3. Continuidad tras sustitución | la misma ruta sigue transportando después de que sus ocupantes sean otros (otros UID): un relevo ocupa el sitio cuando otro desaparece |
| 4. Núcleo financiado por la rama | nacen individuos en la región basal con energía periférica que llegó por una cadena de relevos, separada de la que llegó dentro de un cuerpo o por una sola cesión en el borde (§5, §6), mientras la base sigue ocupada |
| 5. Dependencia | bloquear las cesiones de una arista intermedia de una rama que transporta (§7) reduce la reproducción en la base frente a bloquear una arista comparable que no transporta |
| 6. Reparación | con el bloqueo aún activo, el flujo se restablece por otro camino; se distingue del flujo que reaparece al levantarlo |
| 7. Especialización | aparecen de forma recurrente papeles (reproductor interior, relevo, explorador) cuya retirada hace perder la función que se les atribuye, frente a retirar individuos al azar comparables |

## 2. Lo que dan las primitivas existentes y lo que queda por descubrir

Lo que imagina el usuario se puede plantear con lo que ya existe: moverse, comer, ceder y reproducirse. Que esas
piezas existan justifica el experimento. Que la evolución consiga ensamblarlas es lo que queda por descubrir.

| lo que hace falta | con qué primitiva existente | lo que no da por sí sola |
|---|---|---|
| **Transportar** energía hacia dentro | **Ceder** una fracción a un vecino o al propio nodo, con pérdida `transfer_loss` 0,02 por salto. Una hilera que se cede energía hacia dentro es un conducto hecho de cuerpos, la cadena de relevos de la calibración (SPEC-MUNDO-COLONIAS §7, §14.12), viable con esta pérdida. | **La orientación.** El destino de una cesión se elige por el stock, la energía media, la señal 0 y la conductancia de cada vecino (`World.give`). La huella de quien come orienta el movimiento, pero no entra en la cesión. Seguir la comida ayuda a llegar a la periferia; devolver el recurso exige enviarlo en la otra dirección. Si unas observaciones locales bastan para eso es lo que RN0 tiene que medir (§8). |
| **Llegar** a la periferia | **Moverse** guiado por la huella de quien come, como en el mundo 46. | |
| **Persistir** a través del recambio | **Reproducirse en el sitio**: los hijos nacen junto al padre, y el mundo 46 renovaba así su masa. | Que el hijo ocupe el papel del padre. |
| **Memoria de la ruta** | La huella, las señales y el stock de los nodos. | Ninguna es memoria de ruta por sí sola: la huella se recalcula en cada tick a partir de quienes están, y las señales y el stock decaen con sus propios tiempos. La memoria que se busca es más interesante: un relevo ocupa el sitio cuando otro desaparece y la misma ruta sigue transportando (hito 3). |

**No se añade:**
- una acción «prolongar» o «mantener»;
- conductos como objetos del mundo;
- adhesión;
- transporte que la física haga sola.

Si RN0 mostrara que la solución en red es imposible con estas primitivas, cualquier primitiva nueva se propondría
aparte, justificada desde primeros principios y validada con el usuario. Un fallo de orientación (§8) no basta por sí
solo para justificarla.

**Lo único que cambia en el mundo es la ecología (§4.1),** configurada con los parches existentes. Lo demás son
instrumentos (§5–§7).

## 3. Principios

1. **No se premia ninguna forma.** Ni núcleos, ni ramas, ni ciclos.
2. **Soluciones rivales admitidas**, y la ecología debe hacer que ninguna sea gratis:
   - migrar hacia cada parche;
   - fundar colonias hijas;
   - explorar y volver cargado (lanzadera);
   - ramas de relevos;
   - quedarse en la base.
3. **Lo mínimo.** La física de CG18b sin tocar. Todo parámetro nuevo vale por defecto lo que daba la física de antes,
   así que las vidas anteriores se reconstruyen exactamente.
4. **Termodinámica con origen.** La energía se conserva como hasta ahora, y además se registra su origen (§5). Es
   medida, no física.
5. **Primero la referencia, después la evolución** (RN0 → RN2 → RN3).
6. **Toda afirmación de función, por intervención** sobre copias emparejadas, con su control, sin destruir energía
   que la física no destruiría (§7).

## 4. El mundo

### 4.1 Lo que se conserva y lo único que cambia

**Se conserva la configuración del mundo 46 exactamente**, tomada de su fila del manifiesto de CG18b
(`runs/colony-cg18b-w2s1`, `per_world[46]`):
- el grafo de Qwen con `habitat_width` 2 (2 712 nodos, 3 salidas por nodo);
- almacén 1, flujo total 0,2 por tick, periodo 2 000, 3 parches;
- rebaja por compañía ×4;
- adaptación 10⁻³ con ganancia 0,5;
- presencia con la huella de «comiendo» (λ 1,5, R 3), `presence_senses` 1, `presence_fed` 1 y `presence_move` 1 (el
  manifiesto no lo registra porque el parámetro es posterior: su valor por defecto, 1, es el que vivió);
- `place`, base `code`, sin canal;
- el contraste según la escalera de cada vida (el del manifiesto, 0,5, es el de partida; la medida de CG18b fue con
  0,9).

**Cambia la ecología: la base.**
- **El parche de un extremo del camino recibe siempre una fracción fija `basal_flux` del flujo total.** El resto sigue
  repartiéndose como antes. El total se mantiene en 0,2 por tick.
- **El sorteo de cada periodo no cambia:** sigue siendo entre los tres parches, incluida la base. Excluirla cambiaría
  el control. Cuando sale la base, recibe además su parte sorteada.
- **Con `basal_flux` 0 se recupera exactamente el sorteo original:** las vidas anteriores son esa configuración.
- **A calibrar en RN0:** `basal_flux` y el contraste. Que la base sola sostenga una población pequeña, y que el
  retorno periférico permita algo medible por encima de ella.

### 4.2 Lo que perciben y hacen

Lo mismo que en el mundo 46, sin añadidos: comer, ceder (fracción y destino), moverse (con la huella de quien come) y
reproducirse en el sitio. Perciben `others`, la energía de los vecinos, `received` (lo que me cedieron) y `given`.

## 5. Contabilidad de origen y región basal

Son instrumentos que no cambian ninguna decisión ni ningún sorteo: una vida con contabilidad se reconstruye igual que
sin ella.

- **El origen se asigna al entrar la energía al mundo, por el lugar físico de la inyección,** y la energía lo conserva
  vaya donde vaya. Categorías:
  - basal (todo lo que se inyecta dentro de la región basal, la parte fija y la sorteada);
  - periférico (todo lo que se inyecta fuera de ella);
  - reservas iniciales (los fundadores);
  - inyecciones del arranque.

  Aparte, como segunda etiqueta, se registra qué parte del caudal era fija y qué parte sorteada. La pregunta es si la
  periferia financia al núcleo, y comida que apareció en casa no puede acreditarse a una rama.

  Si alguien deja energía basal en un nodo periférico vacío, sigue siendo basal. La cuenta cierra por categoría.
- **La región basal no contiene nodos de otro parche:** su radio se elige por debajo de la distancia al parche más
  cercano.
- **La fracción viaja en proporción con cada transferencia:** comer (del stock del nodo), ceder, lo que sobra del
  almacén y vuelve al stock, reproducirse (el hijo hereda la de lo que recibe) y el crédito si se usa.
- **La región basal se fija geométricamente antes de cada run:** los nodos a una distancia dada de la base. Se
  registra por separado la energía periférica que cruza su frontera **dentro de un cuerpo** (un individuo que entra) y
  la que cruza **por cesión**. Volver cargado y reproducirse en la base es exploración con retorno, un resultado
  interesante pero distinto de una rama.

## 6. Observables

**Cesiones por arista** (instrumento): cuánta energía y de qué origen, por arista y periodo.

**Cadena de relevos (la rama):** una secuencia de al menos *k* cesiones (con *k* ≥ 2, fijado antes del run) entre
individuos distintos, cada uno **residente** en su tramo (lleva en su nodo o a un salto de él al menos un tiempo fijado
antes del run), con dirección hacia la base y orden temporal compatible (cada cesión ocurre después de la anterior y
dentro de una ventana fijada: la profundidad de relevo caduca si quien la tiene pasa más de la ventana sin recibir
energía relevada; la energía y su retorno se siguen contando, sólo deja de clasificarse como cadena), que lleva
energía periférica al interior de la región basal. Se distinguen tres vías de
retorno, medidas por separado:
- **dentro de un cuerpo:** el que comió entra en la región;
- **por una cesión en el borde:** el que comió vuelve hasta el borde y cede (la lanzadera);
- **por relevos:** la cadena.

La lanzadera es una estrategia útil, y se reconoce como retorno de recursos. Sólo la cadena cuenta como rama. La rama se
mide en tres pasos:
- su aparición (hito 1);
- su persistencia (hito 2);
- su continuidad tras la sustitución de UID (hito 3): quién ocupa cada tramo antes y después, y si son descendientes
  de los anteriores o extraños.

**Interior:** para cada individuo, qué parte de su ingesta come directamente y qué parte le llega por cesiones; su
distancia a la fuente más cercana. La densidad es un indicio, no la prueba.

**Base:**
- su ocupación;
- los nacimientos que ocurren en ella, con la fracción periférica que los financió separada por vía (cuerpo o
  cesión);
- la descendencia total de la población, medida aparte.

**Especialización:**
- perfiles de conducta por individuo: tasas de comer, ceder, moverse y reproducirse;
- su relación con la posición;
- si se mantienen a lo largo de la vida y entre generaciones.

**Visor:** las cesiones por arista sobre el mapa, y los individuos coloreados por la fracción periférica de su
energía.

## 7. Intervenciones y controles

Todas sobre copias emparejadas desde un checkpoint, con los mismos sorteos.

1. **Cortar una rama.**
   - Se bloquean las cesiones por las aristas marcadas **antes de debitar al donante**: la energía queda en su poder.
     Destruirla, o dejarla como stock al otro lado, mezclaría dos causas: impedir la ruta y empobrecer o enriquecer el
     mundo. Con ella en poder del donante se puede observar si la conserva, la gasta de otra forma o encuentra un
     desvío.
   - **Control:** aristas comparables, en ocupación, distancia y edad, que no transportan.
   - **Se mide:** la reproducción y la fracción periférica en la base, la supervivencia en la punta y el flujo.
   - **Para la reparación (hito 6)** se distinguen dos flujos: el que se restablece por otro camino mientras el corte
     sigue activo, y el que reaparece al levantarlo.
2. **Retirar los ocupantes de un tramo** (su energía, contada aparte).
   - **Control:** retirar el mismo número de individuos en otro sitio.
   - **Se mide:** si el tramo se rehace por recambio.
3. **Retirar especialistas.**
   - **Control:** retirar individuos al azar comparables en número, posición y energía.
4. **Quitar la orientación por la huella** (`presence_move` 0, con la densidad `others` intacta) para ver si la rama
   depende de seguir a quien come. `nopresence` se conserva como ablación conjunta. El mundo 46 mostró que las dos
   entradas tienen efectos distintos (SPEC-MUNDO-COLONIAS §18.4).

**Brazos de las vidas:**
- `basal_flux` > 0, lo que se estudia;
- `basal_flux` 0, la ecología de CG18b, donde se espera la migración del mundo 46;
- `basal_flux` > 0 sin cesiones, el control de que el núcleo financiado necesita relevos.

## 8. Fases y criterios de aceptación

**RN0. Calibración con referencias**, como SPEC-MUNDO-COLONIAS §7 y §18.1. Mismos sensores, actos y costes, la misma
energía inicial y los mismos calendarios de parches en todas.

**Las cinco referencias se reproducen, y con la misma regla.** Las referencias actuales no lo hacen: `World.script`
silencia la salida de reproducción y `World.policy` la anula en todas sus políticas. Reutilizadas tal cual, darían cero
nacimientos en todos los brazos aunque la rama transportara. Por eso:
- todas, incluida «solo la base», usan una misma regla reproductiva fija (reproducirse cuando la energía supera un
  umbral), por la salida de reproducción, con el coste y la colocación de la física sin tocar;
- cada hijo sigue la política de su padre. Hoy la marca de guion es de la ranura y no se reinicia al nacer, así que un
  hijo hereda el papel de quien ocupó antes esa ranura. Se corrige: el papel pertenece al individuo, se hereda del padre
  y se borra al morir.

| referencia | qué es | qué mide |
|---|---|---|
| (a) solo la base | se queda y come allí | lo que la base sola sostiene |
| (b1) rama precolocada con ruta guionizada | residentes colocados en una ruta de la periferia a la base, cada uno con una tabla que dice el nodo exacto al que ceder; las aristas, comprobadas | **lo que una rama puede transportar físicamente**: capacidad, pérdidas, coste |
| (b2) rama con política local | la misma colocación, pero cada uno decide si ceder y a qué vecino solo con las observaciones locales existentes (las de `World.give`), mediante una regla fija | **si un individuo puede orientar ese flujo** con lo que percibe |
| (c) migración | se desplaza hacia cada parche, como el mundo 46 | la rival principal |
| (d) lanzadera | explora, come y vuelve a ceder en el borde de la base | la exploración con retorno, sin rama; además, prueba del instrumento |
| (b1x) control emparejado de (b1) | una copia de cada mundo de (b1): los mismos ocupantes, posiciones y sorteos, con la entrega de la ruta en la región bloqueada antes del primer tick | **lo que el transporte vale para el núcleo:** la diferencia (b1) − (b1x). Comparar (b1) con (a) mezclaría el transporte con las plazas libres que deja en la base colocar la rama fuera |

**El canal es el del mundo 46** (su condición en el manifiesto: ninguno, el canal apagado), y quien actúa por regla
(guion, papel o política) no publica ni paga por ello. El run comprueba que nadie publicó.

**Tres lecturas separadas**, sobre los mismos calendarios y presupuestos iniciales:

| lectura | qué mide | con qué |
|---|---|---|
| 1. Viabilidad física | el flujo útil que entrega la ruta: energía periférica que entra en la región basal por relevos, por tick, menos las pérdidas por salto y el mantenimiento de sus ocupantes (su metabolismo) | (b1), y después (b2) |
| 2. Beneficio para el núcleo | los nacimientos en la región basal adicionales, con su fracción periférica y su vía | (b1) frente a su copia (b1x); (a) como referencia de quedarse |
| 3. Competitividad evolutiva | la descendencia total de la población, y aparte la de los ocupantes de la rama | (b1) y (b2) frente a (c) y (d) |

Una rama puede pasar las dos primeras lecturas y perder la tercera. Sería un resultado valioso: una estructura
funcional, y el lugar donde la selección tiene dificultades para conservarla (por ejemplo, ocupantes que sostienen la
base pero no dejan descendencia).

**Prueba del instrumento:** la lanzadera (d) debe puntuar en retorno de recursos (cuerpo o cesión en el borde) y quedar
en cero en flujo por relevos.

**Criterio para seguir:** existe un rango de `basal_flux` y de contraste en el que (b1) pasa las lecturas 1 y 2. La
lectura 3 se informa, no decide.

**Diagnóstico:**
- si (b1) funciona y (b2) falla, el problema es orientar con esa regla local en esa configuración. La conclusión se
  limita a esa regla: no prueba que ninguna regla local pueda;
- si (b1) falla, la física no da una ventana, y se discute con el usuario antes de proponer nada.

En ninguno de los dos casos se añade una primitiva sin ese paso.

**RN1. Lo que hay que construir para RN0**, sin primitivas nuevas:
- `basal_flux`;
- la contabilidad de origen con sus categorías y la región basal;
- el registro de cesiones por arista;
- el bloqueo de aristas que no debita;
- las referencias (a), (b1), (b2), (c) y (d), sobre `World.script` y `World.policy`, con la regla reproductiva común
  y el papel heredado del padre;
- la detección de cadenas de relevos y de las otras dos vías de retorno (§6).

**Tests:**
- antes de comparar estrategias: una referencia alimentada produce un hijo, el hijo sigue la política del padre, y la
  contabilidad registra de dónde salió su energía;
- un mundo que recibe todo el alimento dentro de la región basal: aunque haya cesiones, nacimientos y energía que sale
  y vuelve, la reproducción financiada por energía de origen periférico es cero;
- la lanzadera puntúa en retorno y en cero en relevos; una cadena guionizada puntúa en relevos;
- la conservación por categoría;
- que la contabilidad no cambia la vida;
- que una vida anterior se reconstruye exactamente;
- que con `basal_flux` 0 el sorteo es el original y con más la base recibe su parte siempre;
- que el bloqueo no crea ni destruye energía.

**RN2. Expresividad:** una búsqueda corta sobre genomas (`tools/expressibility.py`, con un horizonte de al menos 10
periodos, por la trampa de la espera de §18.3) alcanza la reproducción en la base de (b1) **por el mismo mecanismo**:
energía periférica que llega por una cadena de relevos (§6). Alcanzar la misma población total migrando, o el mismo
retorno con una lanzadera, no basta, porque serían otras estrategias. Se informan igualmente.

**RN3. Vidas evolutivas** con los brazos de §7. Se miden los hitos 1 a 4.

**RN4. Intervenciones** sobre las vidas con ramas. Se miden los hitos 5 a 7.

**Primera entrega:** RN0 con su instrumentación (RN1). Lo demás, después de ver RN0.

## 9. Riesgos

- **La rebaja por compañía puede anular el compromiso.** Una base densa puede vivir de la fuente basal con un gasto
  diminuto: la alfombra quieta de §18.3. RN0 lo dirá. Si la anula, se propondrá retirarla como cambio aparte.
- **Ceder lo paga quien cede y lo aprovecha otro.** Puede no seleccionarse salvo entre parientes, que es una forma
  admitida: el parentesco local ya existe porque los hijos nacen junto al padre.
- **Un explorador bien alimentado puede reproducirse en el parche** (colonia hija) en vez de alimentar a la base. Es
  una rival admitida.
- **Una cesión mal dirigida es ruido de acción con coste**, la lección de CG7. Es el motivo de que RN2 vaya antes de
  las vidas.
- **La orientación del retorno puede no estar en las observaciones locales** (§2). RN0 lo separa de la viabilidad
  física con (b1) y (b2).

## 10. Decisiones

Propuestas, coincidentes con las dos revisiones (§12, §13). Pendientes de la validación del usuario.

1. **La base:** el parche de un extremo, con una fracción `basal_flux` del flujo total de 0,2, a calibrar en RN0; el
   sorteo, el de siempre entre los tres.
2. **La rebaja por compañía y la percepción:** exactamente las del mundo 46, tomadas de su manifiesto, más
   `presence_move` 1.
3. **El alcance:** RN0 y su instrumentación.

## 11. Después

- **Si RN0 muestra que hace falta una primitiva nueva**, se propone aparte, justificada. Candidatas, de menor a mayor
  cambio:
  - un término de cesión orientado por la huella;
  - un stock más persistente donde se cede a un nodo vacío;
  - adhesión con rotura;
  - conductos como objetos.
- **Frontera con permeabilidad** y **un mundo espacial 2D** para morfología y locomoción. Precedentes: Noguchi y
  Takasu (2001); Purcell, *Life at low Reynolds number*.
- **La traducción a la simbiosis con Qwen:** una estructura sostenida por la colonia que conecta regiones del huésped.

## 12. Revisión externa del 30/11/2026, conciliada

**Su veredicto:** la spec está alineada con la idea del usuario. Avanzar con la calibración, sin «expandir»,
adhesión ni conductos. Cuatro correcciones, todas aceptadas y comprobadas en el código:

1. **RN0 separaba mal lo físico de lo orientable.**
   - La calibración existente coloca a los residentes y les da una tabla con el nodo exacto al que ceder: mide que la
     ruta es físicamente viable, no que un individuo pueda orientarla.
   - La cesión elige destino por el stock, la energía media, la señal 0 y la conductancia (`world.py`, `give`). La
     huella de quien come no entra en ella.
   - → Dos referencias, (b1) guionizada y (b2) con política local, y el diagnóstico de §8.
2. **Un nacimiento financiado por la periferia puede ocurrir sin rama** (explorar y volver cargado).
   - → La región basal se fija antes del run.
   - → Se separa la energía periférica que cruza en un cuerpo de la que cruza por cesión.
   - → La rama se exige como cesiones sucesivas por residentes intermedios.
   - → El origen se asigna al entrar al mundo, con categorías propias para reservas iniciales e inyecciones del
     arranque (§5).
3. **El corte destruía energía.**
   - En el código, una cesión a un nodo vacío queda en su stock, menos la pérdida (`world.py`, `give`), así que
     destruirla mezclaría dos causas.
   - → El bloqueo actúa antes de debitar al donante.
   - → La reparación se mide con el corte activo, frente al flujo que reaparece al levantarlo (§7).
4. **La huella no es memoria de ruta.**
   - Se recalcula en cada tick a partir de quienes están, y las señales y el stock decaen con sus propios tiempos.
   - → La memoria que se busca es la continuidad de la ruta tras sustituir a sus ocupantes.
   - → Los hitos se separan en aparición, persistencia y continuidad.
   - → En §1, «la respuesta observada en el mundo 46 fue…» en vez de «tiene una sola respuesta».

**Sobre las decisiones**, la revisión eligió lo mismo que se proponía:
- base en un extremo, con una fracción del flujo total de 0,2, y con 0 el sorteo original (excluir la base del
  sorteo cambiaría el control);
- la rebaja y la percepción exactas del mundo 46, desde su manifiesto, más `presence_move`;
- la primera entrega limitada a RN0 y su instrumentación, con la misma energía inicial en todas las referencias.

**Añadidos de la revisión:**
- reproducción en la base y descendencia total, medidas por separado;
- igualar la población total del guion no basta para pasar RN2 si se consigue migrando.

## 13. Segunda revisión externa del 30/11/2026, conciliada

**Su veredicto:** la spec está alineada con el objetivo. Conservar la ecología propuesta, incluida la rebaja por
compañía, y proceder con RN0 y su instrumentación tras cuatro correcciones. La mejor decisión del diseño es empezar con
una rama precolocada, que averigua barato si un puente de cuerpos sirve para algo en este mundo. Las cuatro, aceptadas y
comprobadas:

1. **Las referencias no se reproducen.**
   - En el código, los individuos guionizados silencian la salida de reproducción (`world.py`, `begin`: columnas 2 a 5),
     y `_policy` la fija a −30 en todas las políticas, también en la 6.
   - Además, la marca de guion es de la ranura: no se reinicia al nacer, así que un hijo hereda el guion de quien
     ocupó antes la ranura, no el de su padre.
   - → Regla reproductiva común a las cinco referencias, papel heredado del padre, y un test previo (§8).
2. **El origen periférico podía acreditar comida aparecida en casa.**
   - → El origen se fija por el lugar físico de la inyección, y lo fijo y lo sorteado se registran aparte (§5).
   - → Test decisivo: con todo el alimento dentro de la región basal, la reproducción financiada por la periferia es
     cero.
3. **Una lanzadera pasaba el criterio de rama.**
   - → Cadena de relevos con residentes, *k* ≥ 2 y orden temporal compatible, separada de las vías «dentro de un cuerpo»
     y «cesión en el borde» (§6); exigida en los hitos 1 y 4 y en RN2.
   - → La lanzadera es la prueba del instrumento: puntúa en retorno y en cero en relevos.
4. **RN0 mezclaba tres preguntas.**
   - → Tres lecturas separadas: viabilidad física, beneficio para el núcleo y competitividad evolutiva (§8).
   - → Para seguir, la viabilidad y el beneficio. La competitividad se informa, porque perderla localiza dónde la
     selección no conserva la estructura.
   - → «(b1) funciona y (b2) falla» se limita a esa regla local y esa configuración.

**Corrección pequeña:** la intervención sobre la percepción es `presence_move` 0 con la densidad intacta, y `nopresence`
queda como ablación conjunta (§7.4).


## 14. RN1 y RN0 (30/11/2026)

### 14.1 RN1: lo construido

Todo en `lib/python/colony_world/world.py`. Ningún instrumento toca una decisión ni un sorteo.

- **`basal_flux`** (por mundo, 0 por defecto): el parche 0 recibe siempre esa fracción del flujo y el resto se sortea
  como antes. Con 0, el código no cambia de camino.
- **Región basal y rutas** (`set_base(radius)`):
  - los nodos a `radius` saltos (en cualquier sentido) del parche 0; se rechaza si contiene nodos de otro parche;
  - `route_in` (el siguiente nodo hacia la región) y `route_out` (hacia el parche lejano), por la distancia dirigida;
  - `branch_nodes(start)`: las rutas desde unos nodos de salida hasta la región.
- **Contabilidad de origen** (`enable_origin(radius, resident_ticks)`):
  - cada individuo y cada nodo llevan su energía repartida en 12 clases: basal, reservas iniciales, inyecciones del
    arranque y periférica. La periférica, fuera de la región, va por profundidad de relevo (0–3+); dentro, por vía de
    entrada: en un cuerpo, o por cesión con su profundidad;
  - toda transferencia la mueve en proporción: comer, ceder, el rebose al stock, los costes, la descomposición, la
    muerte y la reproducción. En un cruce, el hijo recibe una cuarta parte de cada progenitor;
  - **residente:** quien lleva `resident_ticks` sin alejarse más de un salto del nodo donde se asentó;
  - **profundidad de relevo:** sube en uno con cada cesión de un residente hacia la base. Se conserva si cede alguien
    que no es residente, y vuelve a 0 si la cesión va en otra dirección o si la energía viaja dentro de un cuerpo que
    se mueve. Dentro de la región la clase queda fija;
  - la cadena de relevos de §6 es la energía que entra por cesión con profundidad ≥ *k*. El orden lo da la propia
    marca; la ventana, `relay_window` (§15, punto 3): la profundidad caduca si quien la tiene pasa más de la ventana sin
    recibir energía relevada;
  - `origin_balance()` cierra por categoría; `origin_take()` devuelve lo acumulado y empieza de nuevo. Se acumulan:
    - lo fijo y lo sorteado;
    - los cruces en cuerpo y por cesión, por profundidad, y las salidas;
    - los nacimientos en la región y su energía por clase;
    - los nacimientos según el papel del padre;
    - lo que gastó cada papel;
    - las cesiones por arista, en total y su parte periférica.
- **El corte** (`block_edges`): una cesión por una arista bloqueada no sale, y el donante conserva la energía.
- **Los papeles de referencia** (`assign_roles`, `_roles`):
  - pertenecen al individuo: se heredan del padre y se borran al morir. Ahora la marca de guion de `World.script`
    también se borra al morir;
  - todos se reproducen con la misma regla (siempre que la física lo permite) y nunca se cruzan;
  - papeles: base, base que emite la señal 0, relevo por la ruta (b1), relevo hacia la señal 0 y relevo hacia la
    energía (b2), lanzadera (d) y migrante (c, la política 3).
- **`state()` y `restore()`** guardan también los acumuladores de origen: un bloque capturado es igual que la vida sin
  capturar.
- **Quien actúa por regla no publica** (`quiet`, §15, punto 1).
- **Tests** (`tests/test_colony_world.py`, clase `Network`, 10): los de §8, la ventana, que nadie que actúe por regla
  publique, y la equivalencia del bloque capturado con papeles, contabilidad y corte. Pasan los 64 del archivo.

`tools/network_reference.py` ejecuta RN0, con el control emparejado (b1x) de §15, punto 2.

### 14.2 RN0 (tras la tercera revisión, §15)

Mundo 46 de CG18b: canal apagado y `presence_move` 1. Datos en `runs/colony-rn0/rn0b-f32-r0.json` y `-r1.json`.
- 32 fundadores con energía 1 en todas las referencias;
- `basal_flux` de 0,02, 0,05, 0,1 y 0,2, y contraste de 0,5 y 0,9;
- 3 réplicas y 10 periodos, con el calendario de parches 2, 0, 0, 2, 0, 0, 1, 1, 1, 0;
- la ruta, 9 nodos desde las semillas de los parches 1 y 2;
- relevos que ceden el 5% por tick;
- residencia de 100 ticks, ventana de 100 y *k* = 2;
- la contabilidad de origen cierra con un error de 10⁻⁴.

Las referencias (a), (b1) y (b1x) no tienen nada aleatorio que importe: sus tres réplicas son idénticas.

**Región basal de radio 0** (el parche 0: 17 nodos, 68 plazas):

| lectura | resultado |
|---|---|
| 1. Viabilidad física | **Sí.** Con contraste 0,5, (b1) entrega en la región 0,008–0,010 por tick tras al menos 2 relevos y gasta 0,001 en sus ocupantes. Con contraste 0,9 entrega 0,0014–0,007. Son las mismas 9 aristas en los 10 periodos: los relevos no mueren y la ruta no cambia. |
| 2. Beneficio para el núcleo | **Ninguno.** (b1) − (b1x): 0 nacimientos en la región en los 24 pares, aunque la ruta entregó 28–195 unidades. La base se llena (68) en el primer periodo, en todas las referencias, y desde entonces no muere nadie: con la rebaja por compañía el metabolismo se divide hasta por 25, y sin muertes no hay plazas. La energía que llega rebosa al stock y se descompone. |
| 3. Competitividad | Con 0,1–0,2 de flujo basal, la migración tiene 130–190 nacimientos por periodo (la base y la rama, unos 5). Se extingue con 0,02–0,05 y contraste 0,9. |

Las demás referencias:
- **(b2):** ninguna de las dos reglas locales orienta. Ni hacia la señal 0 ni hacia la energía llega nada por relevos.
  La conclusión vale sólo para esas reglas: la señal cae unas 20 veces por salto y la energía media de los vecinos no
  apunta a la base.
- **(d), la lanzadera:** devuelve 0,002–0,006 por tick con cesiones en el borde. Le cuesta lo mismo o más, porque
  cada paso cuesta 0,02. Nunca puntúa como cadena.

**Región basal de radio 1** (390 nodos): no sirve como calibración. La regla de la base reparte a los hijos por la
región cuando su nodo está lleno, y fuera del parche 0 no hay comida. La base de (a) se extingue hacia el tercer
periodo, y la de (b1) en el segundo. Es un defecto de la regla de referencia, no un resultado del mundo.

**Diagnóstico (§8):**
- (b1) pasa la lectura 1, y no la 2.
- El motivo no es el transporte, sino el riesgo 1 de §9: la rebaja por compañía anula el compromiso. Un núcleo de 68
  individuos se mantiene casi gratis, no muere nadie, y la energía extra no tiene en qué convertirse.
- Según §9, retirar la rebaja se propone como cambio aparte y se valida con el usuario antes de tocarlo.

## 15. Tercera revisión externa (de RN1 y el primer RN0), conciliada el 30/11/2026

**Su veredicto:** la implementación demuestra transporte por una ruta guionizada, pero RN0 aún no sirve para concluir
que beneficie al núcleo ni para pasar a evolución. Cuatro correcciones, todas aceptadas y comprobadas:

1. **RN0 encendía un canal que el mundo 46 tenía apagado.**
   - El manifiesto da al mundo 46 el canal «none», que `life.py` traduce a `off`. El lanzador construía el mundo con
     el canal por defecto, `shared`.
   - Además, la publicación se decide antes de que actúen los papeles y las políticas: quien actuaba por regla pagaba
     lo que publicaba su red. Esto también afectaba a las referencias de SPEC-MUNDO-COLONIAS §18.1, construidas con el
     canal por defecto. Sus cifras incluyen ese coste.
   - → El canal sale del manifiesto. Quien actúa por regla queda callado antes de decidir (`quiet`, en PyTorch y en el
     kernel). Hay un test, y el run se detiene si alguien publica.
   - Se descarta el primer RN0, que sobrevive como `runs/colony-rn0/rn0-f32.json` con ese defecto.
2. **El beneficio para el núcleo se confundía con las plazas iniciales.** En la prueba corta, la base tuvo 45
   nacimientos con la rama y 36 sin ella. La diferencia son las 9 plazas que deja libres colocar la rama fuera. La
   fracción relevada de esos nacimientos fue cero aunque la ruta entregaba energía.
   - → Control emparejado (b1x): copias de (b1) con los mismos sorteos y la entrega cortada desde el primer tick.
     El beneficio es la diferencia entre las dos (§8).
3. **El detector de cadenas no tenía ventana.** Una porción podía recibir una marca, quedarse guardada durante
   periodos y sumar otro relevo mucho después.
   - → La profundidad caduca si quien la tiene (un individuo o el stock de un nodo) pasa más de `relay_window` ticks
     sin recibir energía relevada. El retorno se sigue contando. Hay un test con dos cesiones separadas por una pausa.
4. **El flujo por arista se perdía.**
   - → Cada periodo se guardan las aristas que llevaron cesiones: mundo, origen, destino, energía y parte periférica.
     Así se puede saber si fue la misma ruta o rutas distintas.

## 16. Propuesta: una ley de disipación en lugar de reglas sueltas (30/11/2026)

Estado: **propuesta, conciliada con una cuarta revisión externa (§16.7); pendiente de la validación del usuario, sin
implementar.**

**La indicación del usuario:** no hacer reglas muy específicas, sino una ley general de la física, como la
termodinámica, para el transporte, el consumo y la transformación de energía.

**Por qué ahora:** RN0 (§14.2) mostró que la ruta transporta, pero que el núcleo no gana nada. La rebaja por compañía
divide el metabolismo hasta por 25, sin suelo. Así, una base llena no muere nunca y la energía extra no tiene en qué
convertirse. Es una regla suelta con un efecto que nadie eligió.

### 16.1 Una versión nueva de la física, no un cambio de la anterior

- **CG18b queda como versión reproducible.** La ley es una segunda física del mundo, con su propio interruptor.
- **Apagada, el código da exactamente la física actual** (L0): las vidas anteriores se reconstruyen.

### 16.2 La ley

**La energía nunca aparece ni desaparece: cambia de sitio o se degrada en calor.** Hay tres formas:
- *R*, la energía libre, en el stock de los nodos;
- *E*, la reserva de cada cuerpo;
- *m₀*, la energía incorporada en la estructura de cada cuerpo, la misma para todos.

Lo degradado se acumula como calor *Q*. En cada tick y en cada mundo se cumple una identidad que se puede comprobar:

**Δ[ΣR + Σ(E + m₀) + Q] = la energía que inyectan las fuentes.**

Cada proceso degrada una fracción según su tipo, nunca según quién lo hace ni para qué:

| proceso | qué pasa a calor |
|---|---|
| **Mantener** la energía libre | δ·R por tick: la descomposición actual, 0,02 |
| **Mantener** un cuerpo | μ·(m₀ + E)·[β + (1 − β)·s] por tick. *s* es la superficie expuesta: baja con el contacto, como hoy la rebaja (1/(1 + a·compañía), con el grafo y el contacto actuales como aproximación local al abrigo). **β** es la parte interna, que el contacto no reparte. |
| **Desplazar** un salto | λ·(la masa desplazada): m₀ + E si se mueve un cuerpo, *e* si es una cesión. Mismo λ para los dos. Lo paga quien se mueve o quien cede. |
| **Transformar** | Comer: el stock pasa a reserva con eficiencia η_c, la actual de 0,9. Emitir y publicar: la reserva pasa a calor, como hoy. |
| **Nacer** | Si el hijo nace con reserva *e*, los progenitores entregan en total e + m₀/η_b. El hijo recibe e + m₀, y la diferencia pasa a calor. Quien no puede pagar el cuerpo entero no se reproduce, y el balance no se toca. La misma cuenta vale con uno o con dos progenitores. |
| **Morir** | El cuerpo vuelve al nodo como energía libre: la estructura y lo que quede de reserva, con su origen (basal o periférico). Desde ahí paga, como cualquier stock, la eficiencia de comer y la descomposición. Si el último gasto dejó la reserva negativa, esa deuda se paga con la estructura: vuelve m₀ + E, nunca m₀ entero. |

**Lo que no cambia:**
- la capacidad del cuerpo y la de cada nodo, que son espacio y no energía;
- el grafo, la percepción y las acciones.

**Con los números de CG18b:**
- Con m₀ + E ≈ 1, el coste de moverse (0,02) es λ = 0,02, la misma pérdida que tiene ya una cesión por salto.
- μ = 0,001 es el metabolismo actual de un individuo solo.

Para un individuo aislado, el mundo queda casi igual. Cambian cuatro cosas, y todas salen de la ley:
1. el suelo β de la rebaja;
2. moverse cuesta según la masa;
3. nacer cuesta un cuerpo;
4. morir recicla.

### 16.3 La contabilidad

- La identidad de §16.2 se comprueba como hoy el libro mayor, ahora con *m₀* y *Q*.
- La contabilidad de origen (§5) sigue también a la estructura: el cuerpo del hijo toma las clases de lo que pagaron
  sus progenitores, y un cuerpo muerto devuelve las suyas al nodo.
- **Al activar la ley sobre un checkpoint** (el mundo 46), la estructura de los cuerpos vivos se declara como energía
  estructural inicial en todas las copias. Si no, al morir el primer fundador aparecería en el stock una energía que
  nunca estuvo en el balance.

### 16.4 Lo que la ley permite, y lo que no promete

- **Abre la posibilidad de que una rama beneficie al núcleo. No asegura que se resuelva el bloqueo de RN0.**
- La cuenta de §16 tal como la propuse era incorrecta. «Con β ≈ 0,3, la base pierde unos 0,02 por tick, lo que entra
  por ella» confundía la asignación fija con lo que llega. Con `basal_flux` 0,1, flujo total 0,2 y contraste 0,9, la
  base recibe:
  - 0,0245 por tick cuando está encendido otro parche;
  - 0,191 cuando sale sorteada ella.
- El gasto mínimo es μβ·Σ(m₀ + Eᵢ), que cambia con las reservas.
- **Lo decisivo es cuánto recurso consigue absorber y conservar la población entre la abundancia y la escasez.** Se
  busca un intervalo en que el núcleo con la ruta cortada pierda ocupación durante la escasez, y la copia con la ruta
  abierta conserve parte de ella. Sería un beneficio funcional medible, sin premiar a nadie por formar una rama.

**La medida principal del beneficio cambia.**
- Contar nacimientos puede invertir la lectura: un núcleo sano que pierde menos residentes necesita menos
  nacimientos.
- La medida principal pasa a ser **los individuos-tick vivos en la región basal después del llenado inicial**.
- Aparte se registran los nacimientos, las muertes y la energía recibida por relevos.
- Se aplica a la lectura 2 de §8, siempre con la copia emparejada (b1) − (b1x).

### 16.5 Relevos o lanzadera: misma cuenta, mismo criterio

**La predicción:**
- Una cadena de cinco cesiones con λ = 0,02 hace llegar 0,98⁵ ≈ 0,904 de la carga, antes de mantener a los relevos.
  Cada relevo paga su mantenimiento todo el tiempo.
- La lanzadera paga λ·(m₀ + E) en cada salto de ida y de vuelta, de sus propias reservas. El destinatario puede
  recibir la carga entera y el transporte salir caro para la colonia.
- Que los relevos ganen con flujo continuo y la lanzadera con flujo esporádico sale de esas mismas constantes.

El 65 % que di para la lanzadera no está definido sin fijar *m₀* y un criterio, así que lo retiro.

**El criterio, igual para las dos:** la energía útil entregada en la región y el gasto total de quienes la
transportan, por periodo, con todo lo que pagan (mantenimiento, desplazamientos, pérdidas de las cesiones).

### 16.6 Fases

| fase | qué | criterio |
|---|---|---|
| L0 | La ley y su contabilidad | Con el interruptor apagado, una vida anterior se reconstruye exactamente. Con la ley activa, la identidad de §16.2 cierra cada tick, y la de origen por categoría. Con las fuentes apagadas, en ciclos de nacimiento, muerte y reingestión, la energía aprovechable (ΣR + ΣE + Σm₀) nunca aumenta. Ninguna reserva negativa devuelve un cuerpo entero. |
| L1 | El mundo 46 bajo la ley | Copias emparejadas desde un checkpoint, con la estructura declarada (§16.3): **solo el suelo β**, la ley completa y la física actual. Se mide cuánto cambia la capacidad conocida (seguir el parche por la huella de quien come) y si bastaba con corregir el abrigo excesivo, aparte de lo que añade que construir, mover y reciclar cuerpos obedezcan un mismo balance. |
| L2 | RN0 bajo la ley | Barrido de β, `basal_flux` y contraste. Misma colonia y misma colocación, con la ruta abierta (b1) y cortada (b1x). Medida principal: individuos-tick en la región tras el llenado (§16.4). |
| L3 | Relevos o lanzadera | Se fija la energía total disponible y se varía su reparto en el tiempo: un brazo con flujo continuo y otro con la misma cantidad en pulsos separados. Mismo criterio para las dos estrategias (§16.5). Cualquier resultado vale, también que una gane siempre en el rango probado; no se ajustan parámetros para que ganen por turnos. |

### 16.7 Cuarta revisión externa, conciliada

**Su veredicto:** adoptar la ley como segunda física, con reciclaje de los muertos. Lo valioso es que un puente de
individuos y una lanzadera paguen por lo mismo: mantener estructura y desplazar carga. Aceptado, y con ello:

1. **Afirmación corregida.** La ley abre la posibilidad de un beneficio para el núcleo; no se sabe si resuelve el
   bloqueo (§16.4).
2. **La cuenta de la base, corregida** con la inyección real (0,0245 / 0,191) y el gasto que depende de las reservas
   (§16.4).
3. **Medida principal:** individuos-tick en la base tras el llenado; nacimientos, muertes y energía relevada aparte
   (§16.4).
4. **Un solo balance** con *m₀* y *Q*, que decide el nacimiento, la muerte (con la deuda pagada por la estructura) y la
   estructura inicial de un checkpoint (§16.2, §16.3).
5. **Señales y publicación**, dentro de la misma cuenta; el grafo y el contacto actuales para la exposición *s*.
6. **Eficiencia definida igual para las dos estrategias**, y L3 con energía total fija repartida de forma continua o
   en pulsos (§16.5, §16.6).
7. **CG18b, reproducible; la ley, como versión nueva.** En L1, primero solo el suelo β.
8. **Una corrección mía.** En la conversación dije que esta sección ya estaba escrita, y no lo estaba: la revisión leyó
   bien que la spec acababa en §15.

### 16.8 L0 y L1 (30/11/2026)

**L0, hecho.**
- En `colony_world/world.py`, por mundo: `relief_floor` (β), `structure` (*m₀*; con 0 no hay ley) y
  `build_efficiency` (η_b). λ es `transfer_loss`, tanto para los cuerpos como para las cesiones.
- La estructura entra en `total_energy` y la deuda de un muerto en el libro mayor (`debt`). `declare_energy()` declara
  la energía de una copia hecha desde un checkpoint.
- La contabilidad de origen sigue a la estructura (`orig_S`).
- Se rechaza una *m₀* que no pueda pagar quien puede reproducirse.
- Tests (`DissipationLaw`, 8):
  - un mundo sin la ley vive exactamente igual en un lote que la tiene;
  - la identidad cierra con nacimientos, muertes y reciclaje, sin deuda;
  - con las fuentes apagadas, la energía aprovechable nunca crece;
  - un hijo cuesta su estructura (e = P − m₀/η_b, calor m₀/η_b − m₀) y un muerto devuelve m₀ + E a su nodo;
  - el suelo cobra β + (1 − β)·s;
  - la contabilidad de origen cierra bajo la ley;
  - una copia que declara su energía cierra desde ahí;
  - un bloque capturado es igual que la vida sin capturar.
- Pasan los 72 del archivo.

**Al hacer L0 apareció un defecto previo:** el arranque de `die()` toma por recién puestos a todos los de edad 0, y eso
incluye a los nacidos en el mismo tick. Desde siempre, eso les recarga la energía cuando el arranque está activo. No lo
he tocado, porque cambiaría las vidas anteriores, pero la estructura de la ley sólo se inyecta a quienes pone el
arranque.

**L1:** el mundo 46 de CG18b desde `checkpoint-078`. Siete copias con el mismo estado y los mismos sorteos, 5
periodos; *m₀* = 0,2 y η_b = 0,9 (`tools/dissipation_copies.py`, `runs/colony-law/l1-world46.json`).

| copia | vivos al final de cada periodo | cerca del parche activo al final de cada periodo |
|---|---|---|
| como vivió | 486 / 495 / 509 / 504 / 485 | 0,61 / 0,69 / 0,64 / 0,75 / 0,54 |
| como vivió, sin presencia | 408 / 307 / 324 / 384 / 309 | 0,19 / 0,26 / 0,53 / 0,58 / 0,24 |
| sólo el suelo, 0,1 | 384 / 239 / 222 / 347 / 323 | 0,63 / 0,90 / 0,80 / 0,88 / 0,68 |
| sólo el suelo, 0,3 | 198 / 232 / 10 / 0 / 0 | se extingue en el periodo 4 |
| ley, sin suelo | 512 / 506 / 507 / 506 / 470 | 0,58 / 0,61 / 0,55 / 0,61 / 0,51 |
| ley, suelo 0,3 | 507 / 472 / 363 / 325 / 290 | 0,61 / 0,79 / 0,60 / 0,81 / 0,66 |
| ley, suelo 0,3, sin presencia | 354 / 152 / 263 / 200 / 130 | 0,17 / 0,29 / 0,47 / 0,51 / 0,43 |

**Lo que se lee:**
1. **La capacidad conocida sobrevive** en todas las copias que viven: la población sigue al parche que se enciende. Y
   sigue dependiendo de la huella: bajo la ley con suelo 0,3, sin presencia apenas sigue al parche y pierde población
   más deprisa.
2. **El suelo sólo, sobre la física anterior, es duro.** Con 0,3, el mundo se extingue en cuatro periodos. Con 0,1
   sobrevive con unos dos tercios de la población, más concentrada junto al parche (0,63–0,90 de los vivos a un salto
   al final de cada periodo).
3. **La ley completa con suelo 0,3 sobrevive** (290 en el periodo 5, todavía bajando). **No se puede atribuir a
   reciclar ni a construir:** con *m₀* = 0,2, un cuerpo típico (E ≈ 0,4) pesa unos 0,6. Mantenerlo y moverlo cuesta
   así un 40% menos que en la física anterior (μ y λ multiplican la masa). La comparación no es a igual coste.
4. **Construir un cuerpo frena el recambio:** la ley sin suelo tiene unos 40–100 nacimientos y 100–150 muertes por
   periodo; la física anterior, 80–150 y 160–230.
5. **La contabilidad cierra:**
   - deuda, 0 en todas las copias;
   - una deriva de float32, de unas 4·10⁻⁶ relativas por periodo bajo la ley, unas 3 veces la de la física anterior
     (también tiene deriva).

**Lo que falta decidir antes de L2:**
- **Calibrar la ley a igual coste:** que μ·(m₀ + Ē) y λ·(m₀ + Ē) igualen los costes anteriores para un cuerpo típico.
  Así lo que cambie se deberá a la forma de la ley, no a que sea más barata.
- **La estructura que cabe:** quien puede reproducirse debe poder pagarla, así que *m₀* < η_b·min(umbrales)/2 = 0,315
  con los umbrales de CG18b.

**L1 a igual coste** (`--mass 0,66`: la reserva media en el checkpoint es 0,46, más *m₀* = 0,2):
- μ = 0,001/0,66 y λ = 0,02/0,66 ≈ 0,030. Mantener y mover un cuerpo típico cuesta lo mismo que antes.
- Al ser una sola λ, las cesiones pierden un 3% por salto en vez de un 2%.
- Datos en `runs/colony-law/l1b-world46-equal-cost.json`.

| copia | vivos al final de cada periodo | cerca del parche activo al final de cada periodo |
|---|---|---|
| como vivió | 486 / 495 / 509 / 504 / 485 | 0,61 / 0,69 / 0,64 / 0,75 / 0,54 |
| sólo el suelo, 0,1 | 384 / 239 / 222 / 347 / 323 | 0,63 / 0,90 / 0,80 / 0,88 / 0,68 |
| ley, sin suelo | 509 / 509 / 509 / 499 / 475 | 0,57 / 0,61 / 0,61 / 0,73 / 0,52 |
| ley, suelo 0,1 | 495 / 477 / 382 / 380 / 331 | 0,64 / 0,77 / 0,63 / 0,84 / 0,64 |
| ley, suelo 0,3 | 405 / 374 / 263 / 294 / 238 | 0,70 / 0,86 / 0,82 / 0,93 / 0,77 |
| ley, suelo 0,1, sin presencia | 379 / 195 / 249 / 245 / 170 | 0,12 / 0,18 / 0,61 / 0,54 / 0,36 |

- **La forma de la ley, a igual coste, conserva el mundo 46:** sin suelo vive y sigue al parche como vivió.
- **Con la ley, el suelo deja de ser letal.** Con 0,3 sobrevive (238 en el periodo 5), cuando sobre la física
  anterior se extinguía. Con 0,1 pierde menos población que con el suelo solo. A igual coste, lo que la sostiene es
  la parte nueva de la ley: construir y reciclar cuerpos.
- **Cuanto más alto el suelo, más apretada la población contra el parche** (0,77–0,93 al final con 0,3).
- **Sin la huella apenas sigue al parche:** la dependencia se mantiene.

### 16.9 L2: RN0 bajo la ley, a igual coste (30/11/2026)

`tools/network_reference.py` con `--structure`, `--mass` y `--floor`. La medida principal es la de §16.4:
individuos-tick en la región después del primer periodo, con su reserva, sus nacimientos y sus muertes aparte.
Mismos fundadores (32), ruta y calendario (2, 0, 0, 2, 0, 0, 1, 1, 1, 0) que en §14.2.

**L2a: *m₀* = 0,2, masa típica 0,66** (`runs/colony-law/l2-rn0-law.json`).
- Barrido: `basal_flux` 0,05 y 0,2; contraste 0,5 y 0,9; suelo 0,1, 0,3 y 0,5; 2 réplicas.
- **El núcleo sigue sin morir:** 68 en la región en todos los brazos. (b1) − (b1x) da 0 en individuos-tick, en
  todas las condiciones.
- **El motivo es la propia ley.** El mantenimiento es proporcional a la masa: en la escasez, cada cuerpo gasta su
  reserva y pasa a costar casi sólo su estructura, μ·m₀. Con *m₀* = 0,2, 68 cuerpos cuestan como mucho unos 0,011 por
  tick, y en la escasez entran 0,015. **La base no pierde individuos: adelgaza.** El beneficio de la ruta se vería en
  la reserva de la región, que este run no registró (ya se registra).
- La ruta entrega 0,005–0,009 por tick con contraste 0,5, y 0,001–0,008 con 0,9.

**L2b: *m₀* = 0,3** (casi el límite de 0,315), **masa típica 0,76** (`runs/colony-law/l2b-rn0-law.json`).
- Barrido: `basal_flux` 0 y 0,02; contraste 0,9; suelo 0,5 y 1; 2 réplicas.
- **Ahora todas las referencias se extinguen antes del periodo 10.**
  - El núcleo muere cuando su parche pasa periodos apagado: el 3 (parche 2) o el 6–8 (parche 1).
  - La migración, en 1–2 periodos.
- **La ruta muere en el primer periodo en que su periferia no da comida:**
  - un relevo que cede el 5% por tick y no come paga su estructura sin reponerla;
  - con el parche base encendido en los periodos 1 y 2, los relevos de la ruta mueren de hambre.
- **El primer beneficio medible del transporte es transitorio.** Con flujo basal 0 y suelo 1:
  - la base de (b1x) muere en el periodo 0;
  - la de (b1) sobrevive gracias a los 23,5 que entregan los relevos en ese periodo (el parche lejano estaba
    encendido), crece cuando se enciende su parche, y muere en el periodo 3;
  - (b1) − (b1x): +11 individuos por tick tras el llenado, +45 nacimientos en la región.

**Lo que se lee:**
1. **Bajo la ley hay dos regímenes, y el experimento está entre ellos.** Con estructura barata, el núcleo sobrevive
   adelgazando y el transporte no cambia cuántos viven. Con estructura cara, todo muere, la rama la primera. La
   ventana tiene que buscarse entre *m₀* = 0,2 y 0,3, con el suelo y el flujo basal.
2. **Una rama que sólo transporta hacia dentro no sobrevive a los periodos en que su periferia no da comida.** Sus
   relevos pagan estructura y nada los repone. En un micelio, el núcleo alimenta a la rama en la escasez: el
   transporte va en los dos sentidos.
   - La ley ya contiene la forma general de ese transporte: ceder hacia donde hay menos (difusión por gradiente).
   - La referencia que falta es un relevo que cede hacia el vecino con menos energía, en vez de hacia la base.
   - Es una regla local: una variante de (b2), con el signo de la energía de los vecinos cambiado.
3. **La contabilidad:**
   - origen, cerrada (10⁻⁵–10⁻⁴);
   - libro mayor: hasta 1,4·10⁻² en el peor mundo de 112, tras 20 000 ticks. Más que en L1; no he comprobado si es
     sólo float32 o hay una fuga con papeles y ley. El lanzador ya guarda el residuo relativo por mundo.

### 16.10 L2c: transporte en los dos sentidos, en un anillo (30/11/2026)

**El grafo de Qwen es dirigido, y la ruta de entrada sólo se recorre en un sentido.** De la base sale una sola arista
hacia ella (572 → 1023), y desde 1023 sólo se vuelve a la base. Para que la energía pueda ir y volver hace falta un
**anillo**: la ruta de entrada desde los parches 1 y 2, más la de salida por `route_out`, la del camino A→B
(`ring_nodes`, 13 nodos).

**El relevo difusivo** (`ROLE_DIFFUSE`):
- cede al vecino ocupado más pobre al que tiene arista dentro de la red del operador (el anillo y la región basal);
- sólo si es más pobre, y `diffusion`·(E − e) de la diferencia: transporte a favor del gradiente, en el sentido que
  permitan las aristas;
- en la región basal se reparte como la base;
- la base también difunde, así que el núcleo puede alimentar al anillo y el anillo al núcleo.

Referencias:
- (e): la base y el anillo, difundiendo;
- (ex): su copia emparejada, con todas las aristas entre el anillo y la región cortadas en los dos sentidos.

Hay un test. `diffusion` = 0,1. Pasan los 73 tests del archivo.

Barrido con la ley a igual coste (`runs/colony-law/l2c-m{0.2,0.25,0.3}.json`):
- *m₀* de 0,2, 0,25 y 0,3;
- `basal_flux` de 0, 0,02 y 0,05;
- contraste 0,9; suelo de 0,5 y 1;
- 2 réplicas y 10 periodos.

En cada casilla, individuos por tick en la región después del llenado (media de 2 réplicas):

| *m₀* | basal | suelo | (a) base | (b1) ruta | (b1x) | **(e) anillo** | **(ex) anillo cortado** | (d) lanzadera |
|---|---|---|---|---|---|---|---|---|
| 0,2 | 0 | 1 | 15,9 | 18,7 | 18,7 | **41,4** | **13,9** | 18,7 |
| 0,2 | 0,02 | 1 | 15,3 | 15,5 | 18,6 | **40,9** | **16,6** | 19,1 |
| 0,2 | 0,05 | 1 | 21,7 | 21,7 | 21,7 | **43,1** | **21,6** | 21,7 |
| 0,25 | 0 | 1 | 0,0 | 14,4 | 0,0 | **36,7** | **0,0** | 18,6 |
| 0,25 | 0,02 | 1 | 15,6 | 15,7 | 18,6 | **41,4** | **13,9** | 17,9 |
| 0,25 | 0,05 | 1 | 21,0 | 21,0 | 21,0 | **42,5** | **20,8** | 21,0 |
| 0,3 | 0 | 1 | 0,0 | 11,0 | 0,0 | **36,3** | **0,0** | 16,0 |
| 0,3 | 0,02 | 1 | 15,8 | 18,6 | 18,4 | **39,6** | **13,9** | 18,6 |
| 0,3 | 0,05 | 1 | 20,6 | 20,6 | 20,6 | **41,2** | **20,5** | 20,6 |
| todas | todas | 0,5 | 47–68 | igual | igual | 47–68 (algo menos) | 39–68 | igual |

**Lo que se lee:**
1. **Primer beneficio funcional y repetido del transporte para el núcleo.**
   - Con el suelo 1 (el contacto no abriga nada), el anillo conectado mantiene en la región entre 20 y 37 individuos
     por tick más que su copia cortada.
   - Pasa en las 9 condiciones, con las mismas posiciones, ocupantes y sorteos.
   - El mecanismo, visto periodo a periodo (*m₀* 0,25, basal 0,02): en el periodo 3 (parche 2 encendido, base
     apagada), la base cortada muere, y la conectada recibe 22,7 por el anillo y sobrevive hasta el periodo 6.
2. **No lo hace viable a largo plazo.** En los periodos 6–8 se enciende el parche 1, y el anillo sólo toca 2 de sus 17
   nodos (4 del parche 2). Ya no entrega casi nada, y con el suelo 1 casi todo se extingue: de los 18 mundos de (e) con suelo 1, sólo 4
   llegan al final, con 4 vivos cada uno (basal 0,05, *m₀* 0,2 y 0,25).
   **El beneficio está limitado por cuánta periferia cubre la red**, que aquí fija el operador.
3. **La ruta de un solo sentido (b1) apenas ayuda**: sólo con basal 0, antes de que mueran sus relevos.
4. **Con el suelo 0,5 no hay diferencia.** El abrigo del contacto basta para que la base aguante la escasez
   adelgazando; con *m₀* 0,3 y basal 0,05, el anillo resta un poco, porque la base cede al anillo.
5. **La contabilidad:**
   - el residuo relativo del libro mayor llega a 1,1–1,5·10⁻³ en el peor mundo, tras 20 000 ticks;
   - no lo he localizado: puede ser redondeo en mundos de mucho recambio o una fuga pequeña;
   - el de origen cierra (10⁻⁵).

**Lo que sugiere para la línea:**
- La forma que puede sostener un núcleo en este grafo no es una rama, sino una red en anillo con transporte difusivo
  en los dos sentidos. Su valor crece con la periferia que cubre.
- La siguiente pregunta, antes de la evolución (RN2), es si la cobertura lo hace viable: un anillo que abarque más
  nodos de cada parche, a igual número de fundadores. Que una población construya ese anillo por sí sola sigue siendo
  la pregunta de fondo.

### 16.11 Quinta revisión externa, conciliada (30/11/2026)

**Su valoración:**
- La ley de disipación encaja con el objetivo: sus consecuencias valen para todos, y la física no sabe qué es una
  colonia ni qué individuo hace de puente. El mundo 46 conserva su capacidad bajo ella.
- Lo que hay que vigilar es el anillo: lo coloca el operador y una máscara restringe a quién se cede. Es una buena
  referencia (¿aportaría algo mantener conectada la estructura si existiera?), pero no responde si una población la
  descubre.
- Con *m₀* = 0,3 y suelo 1, el anillo abierto da entre 20,7 y 36,8 residentes basales más que el cortado (comprobado:
  35,8 / 36,8 con basal 0; 25,5 / 25,9 con 0,02; 20,7 / 20,7 con 0,05). La ocupación al final es la misma (0) en las
  tres. Hay beneficio durante la vida, y la persistencia sigue abierta.

**Su propuesta, aceptada:** mantener la física y retirar el andamio, empezando por la máscara: la misma colocación,
pero que cada individuo elija entre todos sus vecinos físicos con su política local.

**Hecho:**
- La red de difusión es ahora por mundo (`diffuse_net`, (B, G)).
- **(f):** el anillo colocado igual, difundiendo sin máscara, a cualquier vecino físico ocupado. Lo ocupado lo muestra
  el campo de presencia y la energía media la lee la propia cesión: sólo usa información local.
- **(fx):** su copia emparejada, con la región basal aislada (todas las aristas que cruzan su frontera, cortadas en
  los dos sentidos).

**Resultado** (prueba corta: *m₀* 0,25, basal 0,02, suelo 1, 2 periodos; `runs/colony-law/smoke-local.json`):
**(f) da exactamente lo mismo que (e), y (fx) lo mismo que (ex).**
- **La máscara no hacía nada.** Los individuos de referencia se quedan quietos y sus hijos nacen en el nodo del padre,
  así que sus únicos vecinos ocupados son los del anillo y la base.
- La estructura la define dónde están los cuerpos, no la máscara.
- El andamio que queda es la colocación inicial y la regla de quedarse quieto.

**Lo siguiente, en el orden de la revisión:**
1. **Quitar la colocación:** que la ruta se forme desde una población dispersa. Para eso hace falta moverse, y una
   regla de movimiento escrita por el operador volvería a ser andamio. Ahí entra RN2: genomas que mueven y ceden con
   sus propias salidas, bajo la ley, buscando a quien difunde.
2. **El rendimiento, después.** Antes de escribir kernels, comparar sobre un mismo lote tres tiempos con trayectorias
   idénticas: como ahora; con las referencias calculando directamente sus acciones (la red se evalúa y luego la regla
   la pisa); y sin la contabilidad detallada. Como dato: 108 mundos × 20 000 ticks en 265 s, unos 8 150
   ticks-mundo/s de extremo a extremo, con captura y registro.

### 16.12 Pendiente de rescate: cobertura del anillo y RN2 (03/12/2026)

El anillo difusivo bajo la ley de disipación de §16.10–§16.11 sigue siendo el único resultado limpio y repetido de
beneficio funcional de una estructura colectiva (`+20 a +37` residentes en 9/9 condiciones, intacto sin la máscara del
operador). Quedó aparcado justo antes de RN2 al pasar a acoplar la colonia a Qwen (`SPEC-COLONIA-HUESPED`).

**Pendiente:**
1. **Cobertura del anillo:** comprobar si ampliar los nodos periféricos que cubre el anillo (a igual número de
   fundadores) convierte el beneficio temporal de §16.10 en viabilidad a largo plazo.
2. **RN2 sin andamio:** quitar la colocación inicial y la regla de quedarse quieto, dejando que los genomas muevan y
   cedan energía bajo la ley de disipación desde fundadores dispersos.
3. **Separar físicas:** no equiparar esta ley de transporte difusivo por gradiente de energía con el impuesto plano `τ`
   en sustituto aditivo evaluado después en `SPEC-PARASITOS-COMPOSICION §14–§15`. Si se vuelve a llevar a Qwen,
   hacerlo con sinergia real ([SPEC-PARASITOS-CANAL-SINERGIA](SPEC-PARASITOS-CANAL-SINERGIA.md)).
