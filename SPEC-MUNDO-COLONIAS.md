# SPEC · Mundo de colonias: estructuras que prestan un servicio

Estado (28/11/2026): **propuesta, sin implementar**. Es una línea nueva sobre la fontanería de
[SPEC-ECOSISTEMA-PARASITOS](SPEC-ECOSISTEMA-PARASITOS.md) §17:
- el sustrato extraído de Qwen;
- los kernels de decisión y del paso individual;
- el azar con clave;
- la simulación determinista (§17.15);
- las copias de mundos en un lote (`copy_worlds`).

Cumple [SPEC-VALIDEZ-MEDIDA](SPEC-VALIDEZ-MEDIDA.md): nada se selecciona ni se promueve con una medida que se deje
engañar.

## 1. La pregunta

¿Puede una población mantener individuos vivos en una región donde un individuo aislado agotaría su energía antes de
que vuelva a haber recursos, **gracias a una estructura que ella misma construye**?

Si lo consigue, hay una función colectiva medible sin el huésped: el pago por acierto de Qwen vale cero. Es el paso
previo a la simbiosis. Antes de que una colonia aproveche al huésped, la población tiene que formar colonias por su
cuenta, empujada por la física de su mundo y no por una señal del modelo.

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
   - individuos lanzadera que van y vienen.
4. **Separar «no puede» de «no lo descubre».** Antes de mirar la evolución, dos calibraciones (§7) fijan que un
   individuo aislado no basta y que una estructura puesta a mano sí basta, con el mismo presupuesto.
5. **Causalidad por intervención.** Una imagen de puntos agrupados no prueba nada: pueden estar juntos porque todos
   encontraron la misma fuente. La prueba es **cortar** una estructura ya formada y medir qué función pierde (§9).
6. **Sin repoblación automática** durante la medida. Inyectar individuos con energía fresca al bajar del mínimo
   ocultaría justo la diferencia de supervivencia que se busca.
7. **Determinismo.** Las continuaciones de un mismo checkpoint son las mismas vidas hasta la intervención:
   - mismo azar con clave;
   - sumas en punto fijo (§17.15);
   - copias en un lote.

   Lo que difiere entre ellas es la intervención.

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
- El estado compartido de §17.5 y el crédito de §17.7 quedan apagados en esta línea: los dos dependían de la ronda
  dentro del token del huésped.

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
- el aprendizaje en vida y la herencia lamarckiana;
- el movimiento, las señales químicas, el cruce, la reproducción y la muerte.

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
4. **Salidas nuevas:** la red añade la fracción a ceder y tres puntuaciones del destino de la transferencia (sobre
   recurso, energía de los vecinos y señal). Con OUT pasando de 18 a 22 sigue cabiendo en los tiles de 32.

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

Con 25–26 percepciones sigue cabiendo en los tiles de 32. Las bases del generador cambian de forma, así que es un
genoma nuevo: `colony@1`.

## 6. Fundadores y vida

- **Población inicial:** N₀ individuos de unas pocas especies, colocados según un **grupo de fundadores**: junto a A,
  repartidos al azar, o en la región intermedia.
- **Réplicas:** cada grupo, con varias semillas, todas en el mismo lote, una por mundo.
- **Repoblación:** apagada (principio 6). Una población que se extingue cuenta como resultado.
- **Capacidad de un mundo:** la suficiente para que la reproducción no choque con el techo en el régimen de interés.
  Se ajusta en la calibración y se registra.

## 7. Calibración (CO2)

Se ajustan Φ, T, d, ℓ, δ_R, u_max, E_max y el metabolismo, buscando el régimen en el que se cumplen las dos
referencias. Las dos se ejecutan con las reglas físicas de la vida, sin evolución, con el mismo presupuesto de
energía.

1. **Individuo aislado.** Un individuo de comportamiento fijo:
   - junto a una fuente activa, vive;
   - en la fuente que se apaga, no atraviesa la mitad del ciclo sin suministro con probabilidad apreciable;
   - si migra, el viaje de d saltos le cuesta más de lo que lleva.
2. **Cadena a mano.** Una cadena de individuos de comportamiento fijo, cada uno cediendo hacia el extremo sin fuente,
   sostiene vivo ese extremo durante la mitad apagada.
   - Si ninguna cadena puede, la estructura buscada no puede funcionar y hay que cambiar la física.
   - Si las dos referencias se cumplen y la población no lo descubre, el fallo es de descubrimiento, no de física.

Las calibraciones solo fijan la **viabilidad física**: no se ajusta ningún parámetro mirando lo que hace la población
evolucionada. El régimen elegido y su margen quedan en el manifiesto.

## 8. Observables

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

### Clasificación de soluciones por observables

Ninguna se premia; solo se nombra:

| solución | firma |
|---|---|
| migración | el centroide sigue a la fuente activa, con poco flujo por transferencia |
| reservas | energía media alta antes del apagado y supervivencia sin flujo |
| cadena | flujo sostenido por las mismas aristas intermedias, con residentes estables en ellas |
| lanzaderas | flujo sin residentes estables, con individuos que alternan entre regiones |

## 9. La prueba causal (CO3)

Desde un mismo checkpoint, con una estructura ya formada, salen tres continuaciones en el mismo lote como copias con la
misma clave:

1. **Intacta.**
2. **Corte intermedio.** Se bloquean durante K ticks las transferencias por las aristas de un tramo de la ruta. Los
   residentes siguen vivos y pueden moverse.
3. **Corte de control.** Se bloquea el mismo número de aristas en otra zona con una ocupación comparable.

Se mide la energía que llega al extremo sin fuente, la supervivencia allí y el tiempo de recuperación. También se mira
si la población abre una ruta por otros nodos.

**Criterio:** el corte intermedio interrumpe el abastecimiento y el de control no, más allá de lo que varían las
réplicas. Si además la población reconstruye la ruta por otra parte, hay una estructura que presta un servicio y que la
población sabe reparar.

**Réplicas:** se repite desde varios grupos de fundadores y semillas, para saber si es un comportamiento recurrente o
una vida afortunada.

Como la simulación es determinista, la continuación intacta y las cortadas son idénticas hasta el corte. La diferencia
medida es atribuible al corte y no al ruido (§17.15).

## 10. Después: apéndices y simbiosis

**Apéndices (segunda etapa).** Se introducen solo si se observa su problema: rutas de transferencia que aparecen una y
otra vez pero se deshacen cuando uno de sus integrantes se mueve o muere.
- Un apéndice es una conexión persistente que un individuo prolonga un salto invirtiendo energía.
- Transporta más que una transferencia suelta y cuesta mantenerla. Si se deja de invertir, se degrada.
- Varios individuos pueden prolongarla sucesivamente hasta atravesar capas distantes. Su longitud, sus bifurcaciones y
  sus extremos quedan en manos de la población.
- Precedente: los modelos de transporte adaptativo de *Physarum* (Tero et al., 2007) forman redes eficientes acoplando
  flujo, refuerzo local y deterioro de los tubos.

**Simbiosis (después).** Pide dos efectos causales observables:
1. que la colonia obtenga ventaja de la actividad real del huésped, como recurso o como señal;
2. que Qwen resuelva mejor alguna tarea con la colonia funcional, y pierda parte de la mejora cuando su organización se
   interrumpe, con una magnitud de perturbación comparable.

Hasta entonces, que una población dispersa construya y repare sola una ruta que sostiene vida a distancia ya es un
resultado propio del proyecto.

## 11. Decisiones abiertas

- **Destino de una transferencia:** a los residentes del nodo vecino, como se propone, o al stock del vecino. Lo
  segundo es más simple y convierte el regalo en un bien público. Se pueden probar las dos.
- **Pérdida por conductancia:** ℓ fija, o que dependa de la arista. Con la conductancia, el grafo de Qwen deja de ser
  solo un tablero.
- **Comer:** si comer es una decisión (una salida) o automático cuando hay stock.
- **Especies:** dejar una sola especie al principio reduce las combinaciones y facilita leer las calibraciones.

## 12. Entregas y criterios de aceptación

| fase | qué | acepta cuando |
|---|---|---|
| CO0 | física del recurso, fuentes, comer, almacén, transferencia con pérdida, sin huésped; percepciones y salidas nuevas; libro de cuentas con `supplied` y `dissipated` | tests de conservación (residuo < 1e-3); paridad del kernel con la referencia en PyTorch; determinismo bit a bit; sin repoblación |
| CO1 | el tick sin huésped en un grafo CUDA, con varios mundos por lote | la curva de mundos por lote medida (tick, ms por mundo, ancho de banda) y elegido el tamaño |
| CO2 | calibración: individuo aislado y cadena a mano, barrido de los parámetros de §7 | régimen en el que el aislado no basta y la cadena sí, con su margen; registrado en el manifiesto |
| CO3 | vidas con grupos de fundadores y réplicas; observables de §8; clasificación de soluciones | registros por época; resumen por solución sin premiar ninguna |
| CO4 | la prueba causal de §9 desde checkpoints, en lote | criterio de §9 evaluado con réplicas; el resultado, sea cual sea, en la spec |
| CO5 (condicional) | apéndices, si CO3 muestra rutas que se forman y se deshacen | nueva física con su calibración |

## 13. Riesgos

- **La física elige la solución.** Si los parámetros hacen inviable todo salvo la cadena, la cadena no es un
  descubrimiento. Por eso la calibración solo exige que el aislado no baste y que la cadena sí, y no descarta la
  migración ni las reservas.
- **La cooperación no se sostiene.** Ceder energía cuesta al donante, y la herencia puede eliminarlo. Es un resultado
  posible y útil, y lo deja visible el observable de quién sostiene los relevos.
- **Tramposos:** individuos que reciben sin ceder. Quedan registrados por linaje.
- **Escala.** Las estructuras pueden necesitar muchas épocas. Por eso CO1 mide la curva antes de diseñar las vidas, y
  por eso las intervenciones van en lote.
