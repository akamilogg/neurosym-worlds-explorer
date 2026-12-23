# SPEC · Sueño generativo por conceptos

**Estado (22/12/2026): piloto terminado. P0, P0.1 y P1 pasan; P2 no pasa (sección 13). Medición posterior: con el estado actual, un predictor más potente tampoco llega (sección 14). El premio conceptual propuesto no reconoce la respuesta correcta en los sueños (sección 15).** La colonia y las dos fases siguen pendientes de aprobación. Está conciliada con la [primera](REVISION-SPEC-SUENO-GENERATIVO-CONCEPTOS.md) y la [segunda](REVISION-2-SPEC-SUENO-GENERATIVO-CONCEPTOS.md) revisión externa (sección 11). Las concreciones y desviaciones del piloto están en la sección 12.

**Punto de partida:** V6 (`cf94d0b`), con el cabezal `ConceptBlockMTPDecoder` integrado en la evolución. Los datos salen de `runs/v6-unified-spiral/gen0/`, de los controles de `mtp_controls/` y de la [réplica externa](runs/v6-unified-spiral/gen0/REVISION_MUNDOS_MTP.md).

---

## 1. La idea que hay que implementar

Definida por el usuario el 21/12, con el aprendizaje en dos fases añadido el 22/12:

1. Si una solución existe y se puede verificar, buscando se llega a ella.
2. El sustituto lineal no escribe al azar: sus pesos guardan qué conceptos van con cuáles. Al escribir en bloques, hay muchos menos huecos que rellenar.
3. El azar lo pone la búsqueda evolutiva, y la colonia aprende una **metapolítica de exploración**.
4. Un cabezal MTP convierte los conceptos en texto verificable, sin pasar por el huésped.
5. La colonia aprende en **dos fases**: primero se aproxima a trazas que ya se sabe que son buenas, por distancia ColBERT entre bloques de concepto. Después busca sin referencia, y su única recompensa es la verificación.
6. Las trazas correctas se consolidan en los pesos. Después se recorren hacia atrás para encontrar los conceptos que llevaron a la solución y sacar la versión directa.

El muestreo on-policy del huésped es otra fuente de rescates, independiente. Se suma, no se sustituye.

**Se prueban dos hipótesis por separado:**

- **H1 · El sustituto.** Partiendo del enunciado, puede generar caminos entre los que hay soluciones verificables. El punto 1 depende de esto: buscar solo sirve si el generador puede llegar a la solución con los intentos disponibles.
- **H2 · La colonia.** Puede aprender a concentrar esos caminos hacia las soluciones correctas y encontrar más con el mismo número de intentos.

---

## 2. Qué hace V6 y qué falta

| Pieza | La idea | V6 hoy | Medido |
|---|---|---|---|
| Punto de partida | El enunciado | La respuesta fallida del huésped, bloque a bloque | Por código |
| Qué lee el cabezal | Conceptos del sustituto | Vector real del huésped + corrección | La corrección es el 48 % de la parte que varía |
| Azar al soñar | Muchos intentos distintos | Ninguno, siempre el token más probable | Por código |
| Colonia | Dirige la exploración | Apenas mueve el sueño | 0,02–0,05, frente a 0,6 del sustituto |
| Mundos | Exploran caminos distintos | Cambian el texto, pero no lo que se resuelve | Textos distintos en 38 de 38 preguntas; los cuatro campeones y la colonia apagada aciertan las mismas (26 comprobadas, sin código) |
| Aprendizaje | Fase A: acercarse a trazas buenas. Fase B: solo verificación | Las dos señales mezcladas: la distancia enseña y el verificador decide al cerrar cada época | La distancia casi no distinguió mundos: ganancia de 0,1256 a 0,1262 en los 24 |
| Verificador | Solo acepta soluciones | Acepta el último número o letra suelta | 4 de los 5 «rescates» no tienen `\boxed{}` |

**Resultado de V6:** el sueño acierta lo mismo que decodificar sin sueño (3 y 2 aciertos, frente a 2 y 3, en GATE y EVO).

---

## 3. Diseño

```text
enunciado ──(huésped, 1 sola lectura)──► H_prompt ──────────────┐
                                            │                   │
                                            ▼                   │
        ┌──► ESTADO del sueño (solo conceptos)                  │
        │            │                                          │
        │            ├──► COLONIA: empuje y cantidad de azar    │
        │            ▼                                          ▼
        └─── SUSTITUTO: siguiente bloque de concepto ──────► CABEZAL ──► tokens

   FASE A   conceptos ──► distancia ColBERT a una traza buena conocida ──► premio
   FASE B   N caminos ──► verificador estricto ──► premio y trazas nuevas
```

El huésped lee el enunciado una vez por pregunta. No vuelve a intervenir hasta el sueño profundo.

### 3.1 Sustituto generador

Sigue siendo **lineal**. Cambia lo que recibe y que ahora tiene azar:

`z[t+1] = normaliza( W·s[t] + P·p + empuje[t] + τ[t]·ruido[t] )`

- `z`: concepto del bloque, en 128 dimensiones. Se define más abajo.
- `s[t]`: estado del sueño, formado por medias móviles de los conceptos anteriores a varias velocidades. Hoy `W` solo ve el bloque anterior y, si se le deja solo, no escribe nada útil (1 acierto de 127).
- `p`: resumen lineal del enunciado, también en 128 dimensiones, para que el sueño sepa de qué pregunta trata.
- `ruido`: azar con la forma de los errores reales del sustituto, ajustada en EVO. Así se desvía en direcciones que el modelo sí recorre, y no en cualquiera.
- `τ[t]`: cantidad de azar. Cada camino guarda su semilla, para poder repetirlo.

**Qué es un concepto.** Cada bloque real se convierte siempre igual:

`z[t] = normaliza( (c[t] − μ_EVO) · U )`

`c[t]` es la media de las activaciones del bloque en la capa de concepto. `μ_EVO` y `U` se ajustan una sola vez, con EVO de entrenamiento y sin el cuarto reservado. V6 centraba cada pregunta con la media de sus propias respuestas, **incluida la buena**, así que parte de la solución se filtraba. Aquí el concepto de un bloque no depende de los bloques futuros ni de otra respuesta de la misma pregunta.

**Principio, final y estado:**

- **Primer bloque.** El estado empieza a cero, así que `z[1]` sale solo del enunciado. Ese primer paso se entrena de forma explícita y también lleva azar.
- **Final.** El sustituto tiene una salida lineal más, que predice si la respuesta termina en ese bloque. En la fase A corta ahí el sueño. En la B se termina cuando el cabezal escribe el fin de texto. El máximo son 512 tokens; si se agotan, el camino cuenta como fallido. La longitud **nunca** se toma de la referencia.
- **Estado.** Depende solo de los conceptos, igual en las dos fases. Tiene un límite: el sustituto no se entera de qué cifras concretas escribió el cabezal. Si eso le hace perder el hilo, el cabezal puede recordar su propio texto (3.2).

Se ajusta por mínimos cuadrados con trazas de EVO, correctas e incorrectas: aquí se aprende a escribir con coherencia, no a acertar.

### 3.2 Cabezal

Se mantienen las 2 capas, `embed_tokens` y `lm_head` congelados, los bloques de 8 tokens y los modos causal y paralelo. Hoy es un cuello de botella: con conceptos reales y respuestas largas conserva 9 aciertos, cuando el huésped cortado a la misma longitud conserva 60.

**Cambia su entrada: de 1.536 a 128 dimensiones**, con una proyección entrenable. Así lee exactamente lo que produce el sustituto y no hay que reconstruir nada a partir de la respuesta real. No está demostrado que 128 basten: el control que dio 10 aciertos frente a 9 conservaba la media y la norma de la respuesta real. Lo decide P1. En el primer bloque, el «concepto anterior» es el resumen del enunciado `p`.

**Versión básica**, la primera que se prueba en P1:

1. **Más trazas.** Se entrenó con 849, muchas de una sola letra. En EVO hay además 6.536 candidatos de la fase 2, 4.413 de ellos de tres bloques o más. Sirven también los incorrectos, porque el cabezal aprende a transcribir.
2. **Más longitud.** De 256 a 512 tokens. Con 256 solo cabe entero el 7 % de las respuestas correctas de math500 en GATE; con 512, el 77 %.

**Mejoras condicionales**, en este orden y solo si la básica no pasa P1:

3. **Memoria de lo escrito.** Hoy solo ve el último token. Vería los últimos 64, para no perder las cifras intermedias.
4. **Conceptos imperfectos.** Entrenar también con conceptos predichos por el sustituto, no solo con los reales.
5. **Bloques de 4 tokens**, solo si lo anterior no basta. Duplica los huecos que rellenar, justo lo contrario de lo que busca la idea.

### 3.3 Colonia exploradora

Se conserva la arquitectura móvil actual: individuos con código semilla que migran por capas y zonas, un espacio de semillas común y mundos que se pueden cruzar.

- **Qué lee.** Hoy lee las activaciones reales de la respuesta fallida. En un sueño que parte del enunciado no existen, así que se predicen linealmente a partir del estado `s[t]`, incluida la norma de activación. Cada individuo sigue viviendo en su capa y su zona. Es una hipótesis: P3 comprueba que esa predicción aporta algo frente a usar la media.
- **Qué hace.** Antes de que exista el bloque siguiente, **empuja** hacia una dirección y decide **cuánto azar** usar. Eso es la metapolítica: hacia dónde buscar y cuándo arriesgar.
- **Con qué fuerza.** Se prueban varias en P3 y se elige una antes de evolucionar.

Esta colonia trabaja en el sueño. Inyectarla en el huésped de día es otra pregunta y queda fuera.

### 3.4 Verificador estricto

Hay tres niveles distintos, que se informan por separado:

| Nivel | Qué exige | Para qué sirve |
|---|---|---|
| **Respuesta aceptada** (matemáticas) | Termina por sí sola, la última `\boxed{}` está cerrada y no vacía, y su contenido es correcto | Premio de la fase B y todos los resultados |
| **Razonamiento coherente** | Además, las igualdades numéricas escritas son ciertas y el texto no le resulta muy improbable al huésped | Diagnóstico |
| **Apta para consolidar** | Las dos anteriores y sin duplicados | Entrenar en el sueño profundo |

- Se elimina el recurso al último número.
- En mbpp no hay caja: el código debe terminar por sí solo y pasar sus pruebas.
- El huésped lee la traza una sola vez y ya en el sueño profundo. El límite de probabilidad se fija en EVO con sus propias trazas correctas.
- **Ningún filtro garantiza que el razonamiento sea válido.** `gsm8k_std:23` tiene la respuesta correcta en su caja y un razonamiento incoherente. Por eso se leen textos de muestra en cada informe.

**Acertar por azar.** Con muchos intentos, alguno acertará de casualidad. Con cuatro opciones y 16 intentos al azar, se acierta alguna vez el 99 % de las preguntas. Por eso la opción múltiple queda **fuera del sueño**, y en lo demás se descuenta así:

`acierto ajustado (K) = Pass@K con la respuesta real − media de Pass@K con las respuestas de las demás preguntas del dominio`

- `Pass@K` vale 1 si alguno de los K primeros caminos es aceptado.
- Las respuestas ajenas son del mismo dominio y partición. Se excluye solo la pregunta evaluada, y las repetidas cuentan tantas veces como aparezcan. Las de GATE-informe y confirmación nunca entran en un premio de entrenamiento.
- Los K intentos se comparan **juntos** con cada respuesta ajena. Se usan todas las del conjunto, las mismas para todos los brazos, así que no hay sorteo.
- Se publican siempre las tres cifras: acierto bruto, azar y diferencia.

---

## 4. Aprendizaje de la colonia: dos fases

Primero se aprende a caminar por donde ya se sabe que se llega, y después a encontrar caminos nuevos. El orden importa: la distancia da señal en **cada bloque**, mientras que el verificador solo dice sí o no al final. Una colonia sin entrenar casi nunca acertaría, así que empezar por la fase B sería seleccionar casi a ciegas.

| | Fase A · Aproximarse | Fase B · Explorar |
|---|---|---|
| **Referencia** | Una traza buena conocida de esa pregunta | Ninguna |
| **Premio** | Distancia ColBERT entre bloques de concepto | Solo acierto ajustado |
| **Azar `τ`** | Bajo y fijo | Lo decide la colonia |
| **Usa el cabezal** | No, todo ocurre en conceptos | Sí |
| **Qué se selecciona** | **Individuos**, por su contribución a la distancia | **Mundos completos** |
| **Cómo aprende** | Ajuste durante la vida, herencia, cruce y migración | Herencia, mutación, migración y cruce entre mundos ganadores |
| **Empieza desde** | Colonias nuevas | Las ganadoras de la fase A |

**Preguntas reservadas.** Antes de entrenar se aparta un cuarto de las preguntas de EVO con solución conocida. Se reparte por dominio. No las ve la fase A, y tampoco el sustituto ni el cabezal. Otro 10 % del EVO de entrenamiento se separa para ajustar el cabezal y elegir `τ`.

### 4.1 Fase A: aproximarse a lo que se sabe bueno

**Trazas de referencia.** Son respuestas correctas del propio huésped, sin maestro externo. En EVO hay 901 preguntas de math500, gsm8k y mbpp que ya acierta, y otras 212 que falla pero para las que el muestreo o las colonias de V6 encontraron una traza buena. Son cifras del verificador de V6 y se recalculan con el estricto. Si una pregunta tiene varias, cuenta la más cercana al sueño.

**Premio.** El sueño parte solo del enunciado, y la traza buena solo entra al calcular la recompensa. Se compara bloque a bloque y, si existe, se resta el parecido con la traza fallida del huésped, como en V6. Cambian dos cosas:

- **En los dos sentidos.** Hoy solo mide si cada bloque de la traza buena aparece en algún punto del sueño. Se añade el contrario: que cada bloque del sueño se parezca a alguno de la traza buena. Así se castiga lo que sobra.
- **Con orden.** ColBERT da el mismo valor aunque se barajen los bloques, en uno o en dos sentidos. Por eso cada bloque se compara solo con los que están a una distancia de hasta el 20 % del recorrido.

**Final de la fase.** Como mínimo 6 épocas. Termina cuando la distancia no mejora en dos épocas seguidas en GATE-selección.

### 4.2 Fase B: explorar sin referencia

**Premio de un mundo.** El acierto ajustado, promediado para K = 1, 2, 4 y 8 con sus 8 caminos. K = 1 premia acertar a menudo; K = 8 premia encontrar la solución aunque sea una vez. La distancia **no interviene**: una solución nueva puede ir por un camino distinto al conocido, y castigarla iría contra la idea. Se registra solo como diagnóstico.

**Por qué mundos completos.** En la fase A se sabe cuánto aporta cada individuo. Un acierto verificado solo dice que el mundo entero funcionó, no quién lo consiguió. Los individuos siguen mutando y migrando, pero sobreviven con su mundo.

**Preguntas.** La mitad son fallos del huésped sin solución tras ocho intentos: 232 en math500 y gsm8k con el filtro mínimo. La otra mitad sale de las preguntas de matemáticas del cuarto reservado, sin enseñar su traza. Cada mitad pesa lo mismo y se publica aparte. Solo cuentan como rescate las que el huésped falla.

**Reglas:**

- En cada generación, todos los mundos reciben las mismas preguntas y las mismas semillas de azar.
- Los empates se deshacen por sorteo con semilla guardada.
- El azar se descuenta con un conjunto fijo de respuestas de EVO, igual para todas las generaciones.
- Si ningún mundo tiene **aciertos brutos**, esa generación no selecciona nada. No basta con mirar el premio: puede ser negativo, y ganarían los mundos que no escriben ninguna respuesta. Tras dos generaciones seguidas así, la fase se para, aunque no haya llegado a las 6 épocas.
- Una época se descarta si empeora **el premio de la propia fase B** en GATE-selección.
- La campeona de la fase A queda congelada como control permanente. Si ninguna época mejora, se conserva esa y se informa.

**Las trazas nuevas** que encuentre pueden servir de referencia en la fase A de la noche siguiente. Así se cierra la espiral.

### 4.3 Común a las dos

- Receta REM que ya funcionó: al menos 6 épocas apiladas multidominio, una de un solo dominio intercalada, y se descarta la época si empeora.
- Mundos y cruces como en V6: 16 mundos, 4 ganadores y 8 cruces.
- Nunca se mezclan los dos premios, así que no hay que fijar a mano ningún peso entre ellos.
- mbpp participa en la fase A. En la B se añade después, porque verificar código a esta escala exige ejecutar miles de programas.

---

## 5. Recorrer la solución hacia atrás

Como cada camino guarda su azar bloque a bloque, se puede probar qué bloques influyen en el acierto y no solo cuáles eran inciertos:

1. Se toma un camino correcto y se localizan sus bloques de más entropía.
2. Se cambia el azar de un bloque cada vez, varias veces, dejando fijo el de los demás.
3. Si la solución se pierde a menudo, el acierto es **sensible** a ese bloque. Que se mantenga no demuestra que sobre.
4. Para saber si sobra hay que quitarlo: se escribe la versión corta y debe volver a pasar el verificador.

La compactación de V6 redujo 28 de 197 trazas y entrenar con ellas no mejoró. Aquí empieza como diagnóstico y solo entra en el entrenamiento si demuestra que ayuda.

---

## 6. Puertas

**Orden:** P0 → P0.1 → P1 → P2 y P4 → **pausa e informe** → P3 → P5 → P6.

Si una falla, **se para y se informa**. Los umbrales son propuestas mías y quedan fijados al aprobar. P1–P5 usan solo GATE-selección (sección 7).

| | Pregunta | Se mide con | Pasa si |
|---|---|---|---|
| **P0** | ¿El verificador rechaza lo falso? | Las 5 trazas de V6, más casos nuevos: cajas vacías, sin cerrar o contradictorias, números sueltos, textos cortados y formas equivalentes | Rechaza las 4 sin `\boxed{}` y todos los casos falsos, acepta los equivalentes y conserva ≥ 95 % de las correctas del huésped, contando solo las revisadas que llevan caja y terminan. Un acierto antiguo por extracción accidental no cuenta como pérdida |
| **P0.1** | ¿Sueña solo desde el enunciado? | Un proceso que recibe únicamente enunciado, semilla y presupuesto. Se borran o intercambian respuestas, referencias, longitudes y medias. Además, en una traza real se cambia el final o la otra respuesta de la pregunta | Conceptos y tokens **idénticos**, una sola lectura del huésped, y los conceptos de los bloques anteriores al cambio no varían |
| **P1** | ¿El cabezal transcribe bien? | Protocolo debajo. Entrada de 128 dimensiones; la de 1.536, aparte, como techo | Con 128 y en modo causal, reconstruye ≥ 50 % |
| **P2** | ¿El sustituto escribe soluciones? (H1) | Protocolo debajo. Preguntas que el huésped acierta, sin colonia | Acierto ajustado con 64 caminos ≥ 20 % y superior a conceptos cambiados y a concepto constante (p < 0,05 en ambos) |
| **P4** | ¿Cuánto cuesta? | Tiempo real de extremo a extremo: lectura, sustituto, cabezal y verificación. La colonia se añade en P3 | No bloquea. Se informa del coste y de los aciertos por minuto antes de seguir |
| **P3** | ¿La colonia está conectada y no destruye? | Colonia apagada, aleatoria y a varias fuerzas, con el mismo azar | Ver debajo |
| **P5** | ¿La fase A enseña algo que se generaliza? | Preguntas no vistas, con la distancia ordenada | Se acerca más a la traza buena que una colonia sin entrenar de igual fuerza (p < 0,05), más que a la de otra pregunta, y P2 no empeora |
| **P6** | ¿La fase B aprende a explorar? (H2) | Sección 7 | Sección 7 |

**Protocolo de P1.** La lista de preguntas es la misma en todas las pruebas:

- **Denominador:** preguntas de matemáticas con tres bloques o más, aceptadas por P0 y terminadas por sí solas en un máximo de 512 tokens. En todo GATE son 154 con el filtro mínimo: 56 de math500 y 98 de gsm8k. Se recalcula en GATE-selección, que será cerca de la mitad.
- **Numerador:** las de esa lista cuya reconstrucción también acepta P0. El cabezal solo ve sus propios tokens anteriores.
- Se dan por separado los dos dominios y los modos causal y paralelo. La prueba a 256 tokens queda como diagnóstico.

**Protocolo de P2.** Antes de ejecutarla se guardan la lista de preguntas, las semillas y `τ`, elegido en EVO. El modo principal es el causal. Todos los brazos llevan el enunciado correcto en el cabezal, el mismo azar y 64 caminos:

| Brazo | Qué comprueba |
|---|---|
| Generador completo | — |
| Conceptos cambiados: los **generados** para otra pregunta del mismo dominio, con el resumen inicial correcto | Si los conceptos aportan algo propio de la pregunta |
| Concepto constante | Si basta el cabezal con el enunciado |
| Sin memoria: se anula `W·s[t]` | Si importa que un bloque lleve al siguiente |
| Sin memoria y reajustado en el mismo EVO | Lo mismo, sin penalizar al modelo por quitarle una pieza |

Los dos últimos **no bloquean**, pero cambian la conclusión. Un sistema sin memoria podría pasar P2 leyendo solo el enunciado. Si la memoria no mejora el resultado, se dirá que el sistema genera respuestas desde el enunciado, y que **sigue sin demostrarse que encadene conceptos**, que es el centro de la idea.

Se publican diferencias emparejadas por pregunta, intervalos y textos cortados. GATE-selección se consulta durante el desarrollo, así que P2 decide si se sigue, no demuestra nada definitivo.

**P2 es una decisión de presupuesto.** Si falla, no demuestra que la idea sea imposible: una colonia entrenada en la fase A quizá podría compensarlo. Se informa y decides tú si se sigue.

**P3 pasa si**, con alguna de las fuerzas:

- cambia la respuesta final en ≥ 10 % de los caminos frente a la colonia apagada;
- los textos cortados no suben más de 10 puntos;
- el acierto ajustado de P2 no baja más de una quinta parte;
- la predicción lineal de las activaciones es mejor que usar la media.

Se publican también las preguntas ganadas y perdidas. El coseno entre mundos queda como diagnóstico: un valor bajo se consigue con simple ruido, y uno alto no impide que cambie la respuesta.

**Sobre el coste.** Con 32 preguntas, 8 caminos y 400 tokens, cada mundo y generación de la fase B son 102.400 tokens: entre 5 y 11 s de cabezal causal, según el lote (19.300 o 9.500 tokens/s medidos). Con el calendario de V6 son 480 evaluaciones, entre 42 y 86 minutos; con seis épocas también en la segunda ronda serían 576, entre 51 y 103. Falta sumar sustituto, colonia y verificación. El calendario se fija al aprobar la fase B. V6 anunciaba entre 25 y 40 veces más velocidad que el huésped; lo medido en causal es de unas 3 a 6, y el 6 es optimista porque compara lotes distintos.

---

## 7. Experimento principal (P6)

GATE se divide al azar en dos mitades antes de empezar: **GATE-selección**, para elegir y descartar, y **GATE-informe**. La colonia evoluciona solo con EVO, y las trazas para entrenar salen solo de EVO.

**Preguntas:** las de math500 y gsm8k que el huésped falla. En todo GATE son 110 con el filtro mínimo: 108 que ya fallaban en V6 y 2 que dejan de contar como aciertos. Esas 2 no tienen los ocho intentos de V6 y se etiquetan aparte. De las 108, quedan 69 sin resolver. La lista se fija con el verificador estricto antes de ejecutar V7.

| Brazo | Qué aísla |
|---|---|
| A+B. Sustituto + colonia con las dos fases | La idea completa |
| Solo A. Colonia que solo se aproximó | Si explorar aporta sobre imitar |
| Solo B. Colonia que solo exploró, con el mismo presupuesto de búsqueda | Si hace falta imitar primero |
| Sin entrenar. Colonia nueva, misma fuerza | Si aprender aporta |
| Sin colonia. Sustituto solo, con azar | Si la colonia aporta |
| Conceptos cambiados. Los de otra pregunta, con el enunciado correcto | Si aportan los conceptos o basta el cabezal |
| Muestreo del huésped, mismo tiempo de GPU, dos veces independientes | Si compensa frente a lo que ya funciona |

El coste de entrenar la fase A se declara aparte.

**Medida principal, fijada de antemano:** diferencia de acierto ajustado con **64 caminos**. Los puntos 1, 4, 16 y 256 se publican como curva descriptiva, usando siempre los primeros caminos de la misma serie.

**Estadística.** La unidad es la **pregunta**: primero se promedian sus 3 semillas y luego se comparan los brazos sobre las mismas preguntas, con prueba emparejada e intervalos. Los resultados se dan por dominio y según hubiera o no solución conocida.

**Contrastes, en este orden.** Si uno no pasa, los siguientes son solo descriptivos:

1. **H1:** sustituto sin colonia > conceptos cambiados.
2. **H2:** A+B > sustituto sin colonia.
3. **Aprender aporta:** A+B > colonia sin entrenar.
4. **Explorar aporta:** A+B > Solo A.
5. **Imitar primero aporta:** A+B > Solo B.

No encontrar diferencia no demuestra que dos brazos sean iguales. Si pasa en 4 o 5, se informa y decides tú.

**Frente al huésped** se publican las preguntas que solo resuelve el sueño, las que solo resuelve el muestreo, las comunes, la diferencia neta y el coste. Como dos muestreos del huésped también difieren entre sí, el sueño solo aporta algo propio si añade más preguntas nuevas que un segundo muestreo.

### Exploración y confirmación

- **Exploración: GATE-informe.** Unas 54 preguntas. GATE ya se usó para elegir y analizar en V6, así que no confirma nada por sí solo.
- **Confirmación: 300 preguntas nuevas que el huésped falle**, apartadas antes de ajustar V7 y sin repetir ninguna ya usada en el proyecto. Se guardan sus identificadores, sus huellas y el criterio de fallo. Con ese tamaño se detectan diferencias de 6 o 7 puntos **si** la desviación de las diferencias por pregunta es de 0,37 a 0,43. Ese dato se estima en la exploración y se publica. Se analizan solas, sin sumarlas a las de exploración, y no se amplía la muestra después de ver el resultado.
- **BLIND no se toca** en esta spec. Ya se usó una vez con V6.

---

## 8. Después, si se confirma

1. **Sueño profundo:** se entrenan los LoRA con las trazas aptas del sueño más las del muestreo, y el filtro actual decide si se conservan. En V6 no pasó: +5 netos con 271 rescates, p = 0,56.
2. **Comparación limpia:** solo muestreo frente a muestreo más sueño, con el mismo número de trazas.
3. **Evaluación ciega** con preguntas nuevas.

---

## 9. Decisiones que necesitan tu sí

**Ahora, para el piloto (P0, P0.1, P1, P2 y P4):**

1. **El sustituto cambia:** sigue siendo lineal, pero gana memoria, enunciado, azar y una salida de final. Su estado no ve el texto escrito (3.1).
2. **El cabezal pasa a leer 128 dimensiones** (3.2). Las mejoras condicionales, como recordar 64 tokens, solo se usan si la versión básica no pasa P1.
3. **La opción múltiple queda fuera del sueño** (3.4). Esos dominios seguirían mejorando solo por muestreo.
4. **Los umbrales y protocolos de P0 a P2** (sección 6).

**Después del piloto, con sus resultados delante:**

5. **La colonia lee activaciones predichas**, no las reales del huésped (3.3).
6. **La fase B selecciona mundos completos**, no individuos (4.2).
7. **Los umbrales de P3 y P5 y el plan de P6.**

Fuera de esta spec: el router, el experto nulo, la retina y el selector de día. No se usan prompts escritos a mano ni un maestro externo.

---

## 10. Archivos previstos

Todo en archivos nuevos. V6 se queda como está para poder comparar.

| Archivo | Contenido | Cuándo |
|---|---|---|
| `lib/python/colony_world/v3/strict_verify.py` | Verificador de tres niveles y acierto ajustado | Piloto |
| `lib/python/colony_world/v3/generative_dream.py` | Sustituto generador, azar, final y caminos repetibles | Piloto |
| `lib/python/colony_world/v3/concept_decoder_128.py` | Cabezal con entrada de 128, a partir del actual; memoria de texto solo si hace falta | Piloto |
| `lib/python/colony_world/tools/v7_generative_dream.py` | Una orden por puerta | Piloto |
| `lib/python/tests/test_v7_generative_dream.py` | Tests, con la prueba de autonomía incluida | Piloto |
| `lib/python/colony_world/v3/two_phase_colony.py` | Fases A y B, distancia ordenada en los dos sentidos | Después |

Cada desviación de esta spec durante la implementación se anota aquí **antes** de ejecutarla, con su motivo.

---

## 11. Conciliación con las revisiones externas

### Primera revisión

Se han repetido sus recuentos de matemáticas y de bloques, y coinciden. Su réplica de los cuatro campeones se cita sin haberla repetido.

| Observación | Qué se hace |
|---|---|
| Generación autónoma sin definir | **Aceptada.** Primer bloque, final, estado y entrada de 128 en 3.1 y 3.2. Puerta P0.1 nueva |
| «128 dimensiones bastan» era prematuro | **Aceptada.** Se retira la afirmación; lo decide P1 |
| La fase B no define cómo reparte el mérito | **Aceptada.** Selección de mundos completos (4.2) |
| Contradicción al revertir la fase B | **Aceptada.** Se decide con su propio premio |
| P3 exigía coseno ≤ 0,90 | **Aceptada.** Se sustituye por cambios de respuesta, cortes y aciertos |
| Fórmula del azar | **Aceptada con un cambio:** se usan todas las respuestas ajenas en lugar de permutaciones al azar |
| Respuesta correcta no es razonamiento válido | **Aceptada.** Tres niveles (3.4). Se añade comprobar las igualdades escritas |
| Barajar no altera la distancia | **Aceptada y comprobada.** La distancia lleva orden desde el principio |
| Rigor de P6 | **Aceptada.** 64 caminos, pregunta como unidad, orden de contrastes y confirmación con preguntas nuevas |
| Velocidad 3× como puerta | **Aceptada.** P4 pasa a ser informativa |
| Los 7 s por mundo no estaban medidos | **Aceptada.** Era una interpolación; ahora se da el intervalo |
| Quitar un bloque no prueba que sobre | **Aceptada.** Sección 5 corregida |
| Piloto hasta P2 | **Aceptada.** Es lo único que se pide aprobar ahora |
| Si P2 falla, la colonia aún podría compensarlo | **Aceptada en parte.** Se para igualmente, pero la decisión de seguir es del usuario |

### Segunda revisión

Recomienda avanzar con el piloto. Se han comprobado su tabla de P1, el centrado de V6 y sus cálculos, y son correctos.

| Observación | Qué se hace |
|---|---|
| P2 podría pasar sin encadenar conceptos | **Aceptada y ampliada.** Control sin memoria. El reajustado, que proponía para después, entra ya en el piloto: es otro ajuste lineal |
| La definición del concepto podía filtrar la respuesta | **Aceptada.** Transformación única con EVO (3.1), y P0.1 la comprueba |
| P1 cambiaba de denominador entre 256 y 512 | **Aceptada.** Lista fija a 512 |
| La memoria de 64 tokens era condicional en un sitio y fija en otro | **Aceptada.** Condicional |
| P2 sin protocolo fijo | **Aceptada.** Lista, semillas, modo y `τ` se guardan antes |
| El premio negativo puede favorecer a mundos sin respuestas | **Aceptada.** Se miran los aciertos brutos |
| 108 o 110 fallos en GATE | **Aceptada.** Los 2 nuevos, etiquetados aparte |
| Los 6–7 puntos dependen de la dispersión | **Aceptada.** El supuesto queda escrito |
| Criterio propio para mbpp | **Aceptada.** Sección 3.4 |
| 480 o 576 evaluaciones | **Aceptada.** Se fija al aprobar la fase B |

---

## 12. Registro de concreciones y desviaciones

Anotadas antes de ejecutarlas. No cambian los umbrales aprobados.

| Fecha | Qué | Motivo |
|---|---|---|
| 22/12 | **Bloques exactos de 8 tokens**, con el último más corto. V6 unía una cola de un token al bloque anterior y luego recortaba a 8 | V6 perdía el fin de texto en esas trazas, y aquí terminar es obligatorio |
| 22/12 | **Vocabulario de salida reducido** del cabezal: los 20.000 primeros tokens de Qwen más los vistos en EVO de entrenamiento. `lm_head` sigue congelado | Entrena y escribe varias veces más rápido. Se mide qué parte de las respuestas de GATE-selección queda cubierta |
| 22/12 | **`p`** se obtiene de la media de las activaciones del enunciado, sin la cabecera fija, y de su último token, proyectadas a 128 | La spec solo decía «resumen lineal» |
| 22/12 | **Memoria:** cuatro medias móviles, con factores 0, 0,5, 0,8 y 0,95 | La spec no fijaba las velocidades |
| 22/12 | **Concepto constante** = concepto medio de EVO **más el mismo azar** que los demás brazos | Sin azar, sus 64 caminos serían el mismo y el control sería demasiado fácil de superar |
| 22/12 | **El cabezal escribe siempre el token más probable.** Los caminos solo difieren por el azar de los conceptos | Así se mide la búsqueda en conceptos y no el muestreo de tokens |
| 22/12 | **Preguntas de confirmación:** 300 congeladas, 246 de math500 y 54 de gsm8k. Sin rastro de su texto en `runs/`; las de gsm8k, desde la fila 6.960 | Algunas ejecuciones antiguas cargaron preguntas sin guardar el texto, y eso no se puede descartar del todo |

---

## 13. Resultados del piloto (22/12/2026)

Datos en `runs/v7-generative-dream/`. Se ejecuta con `python -m colony_world.tools.v7_generative_dream <puerta>`.

| Puerta | Resultado | Umbral | |
|---|---|---|---|
| **P0** | 45 de 45 casos con el verificador corregido (sección 15); rechaza los 4 falsos de V6; conserva 894 de 894 respuestas del huésped; 0 de 885 aceptadas contra otra pregunta | ≥ 95 % | **Pasa** |
| **P0.1** | Conceptos y tokens idénticos sin respuestas guardadas y en un proceso aislado; una lectura del huésped | Idénticos | **Pasa** |
| **P1** | 51 de 79 (65 %). math500, 17 de 29; gsm8k, 34 de 50. Paralelo: 42. Techo con 1.536: 61 | ≥ 50 % | **Pasa** |
| **P2** | Acierto ajustado del **0,7 %** (bruto 4,5 %, azar 3,8 %; antes de corregir el verificador, 1,3 %) en 89 preguntas con 64 caminos | ≥ 20 % | **No pasa** |
| **P4** | 89 preguntas × 64 caminos en 49 s; 42.000 tokens/s | Informativa | — |

P0 falló en su primera ejecución por un error del verificador nuevo, que aceptaba una suma dentro de la caja. Se corrigió y se repitió entera.

### P2 por brazos

Cifras originales. Las corregidas están en la sección 15; ninguna conclusión cambia.

| Brazo | Acierto bruto | Azar | Ajustado | Textos que terminan |
|---|---:|---:|---:|---:|
| Generador completo | 5,6 % | 4,3 % | 1,3 % | 71 % |
| Conceptos de otra pregunta | 3,4 % | 4,4 % | −1,0 % | 71 % |
| Concepto constante | 0 % | 0 % | 0 % | 1 % |
| Sin memoria | 0 % | 0,2 % | −0,2 % | 3 % |
| Sin memoria, reajustado | 0 % | 0,2 % | −0,2 % | 1 % |

- No se distingue de los conceptos de otra pregunta (p = 0,39).
- De 5.696 caminos, 6 dan la respuesta correcta, y los textos leídos no tienen razonamiento.
- La memoria da **forma** al texto, que sin ella casi nunca termina, pero no lo acerca a la solución.

### Dónde se pierde la solución

| Conceptos que recibe el cabezal (79 preguntas) | Aciertos |
|---|---:|
| Reales | 50 |
| Reales, degradados hasta coseno 0,95 | 40 |
| Hasta 0,90 | 30 |
| Hasta 0,80 | 13 |
| Hasta 0,70 | 2 |
| **Cada bloque predicho por el sustituto desde los anteriores reales** (coseno 0,71) | **2** |
| 90 % del camino real y el resto soñado, 64 caminos | 6 |

**Lectura corregida tras la tercera revisión.** El daño se concentra en el bloque que contiene la respuesta. Se sustituyen solo algunos bloques reales por la predicción del sustituto:

| Bloques sustituidos | Aciertos, de 79 |
|---|---:|
| Ninguno | 50 |
| Uno, a mitad de camino | 51 |
| Uno, justo antes de la caja | 33 |
| Todos los anteriores a la caja | 36 |
| **Solo el que contiene la caja** | **1** |

El sustituto sabe que toca dar la respuesta, pero no sabe cuál es. Además **sí hay deriva**: el parecido baja de 0,71 a un paso a 0,59 a dos, 0,50 a cuatro y 0,42 a ocho. El 0,9 es una orientación, no un requisito demostrado.

### Límite de P1

El cabezal transcribe la respuesta final mejor que el razonamiento. El resultado viaja en los últimos bloques: con solo los dos últimos reales ya acierta 19 de 79. Los 7 textos correctos con igualdades comprobables contienen alguna falsa. Esas trazas **no servirían para consolidar**. Los conceptos sí son necesarios: con los de otra pregunta acierta 3, y con uno constante, 0.

### Qué queda abierto

El piloto no ha probado la colonia. Descarta que este sustituto lineal, por sí solo y con 64 intentos, llegue a la solución. La sección 14 mide si el estado que leería una colonia contiene lo que falta.

---

## 14. ¿Está en el estado la información que falta? (22/12/2026)

Medición aprobada por el usuario tras el piloto. Los predictores son instrumentos de medida, no componentes. Se ejecuta con `python -m colony_world.tools.v7_predictor_ceiling`; los datos están en `runs/v7-generative-dream/predictor_ceiling*.json` y `host_next_block.json`.

Cada predictor recibe los bloques anteriores **reales** y predice el siguiente. Todos se entrenan con las trazas de EVO y se eligen en `evo_val`. Se comprobó que ninguno ve el futuro.

| Predictor | Qué ve | Vueltas | Coseno (control) | Respuestas salvadas, de 79 |
|---|---|---:|---:|---:|
| Lineal (piloto) | Estado y resumen de la pregunta | — | 0,704 | 2 |
| **No lineal, mismas entradas** | Lo que leería la colonia | 60 | **0,751** | **0** |
| Historia | Todos los conceptos en orden | 60 | 0,778 | 0 |
| Historia | Igual | 24 | 0,762 | 2 |
| Historia y pregunta completa | | 24 | 0,757 | 1 |
| Lo anterior y texto ya escrito | | 24 | 0,748 | 2 |
| Estado interno del huésped (mitad de las trazas) | Su activación antes del bloque | 24 | 0,810 | 1 |
| *Referencia: el huésped escribe el bloque* | Todo el texto anterior | — | **0,972** | — |

En la referencia, el huésped escribe 16 continuaciones desde el mismo prefijo, a temperatura 0,75. En `evo_val`, cuyas trazas se generaron con azar, da 0,946.

**Soñar desde el enunciado** con el mejor predictor (Historia, 60 vueltas; 89 preguntas, 64 caminos):

| Ruido | Bruto | Azar | Ajustado |
|---:|---:|---:|---:|
| 0,25 | 15,7 % | 12,8 % | 2,9 % |
| 0,50 | 15,7 % | 15,6 % | 0,1 % |
| 0,75 | 15,7 % | 12,5 % | 3,2 % |
| 1,00 | 5,6 % | 7,5 % | −1,9 % |

Los textos terminan mucho más y dan más respuestas, pero casi todo el acierto bruto es azar. El umbral de P2 era el 20 %.

### Conclusiones

1. **El objetivo es alcanzable.** El siguiente concepto está casi determinado por el texto anterior. No falla la definición de los conceptos ni hay demasiadas continuaciones válidas.
2. **La colonia tendría poco margen leyendo este estado.** Con las mismas entradas, el predictor no lineal pasa de 0,70 a 0,75; el cabezal necesitó cerca de 0,9 cuando se degradaron conceptos reales al azar. Es una orientación, no un requisito demostrado: una solución distinta de la guardada también valdría.
3. **Dar más información a un predictor pequeño no basta.** Ni la pregunta completa ni el texto escrito mejoran el resultado. Lo que falta parece ser el **cálculo** que hace el huésped al leer y escribir, no un dato.

### Límites

- Son cotas inferiores, no techos demostrados. Con el doble de trazas el coseno en `evo_val` sube entre 0,01 y 0,02, y con más vueltas también sube algo. No se ha probado con muchas más trazas.
- Los brazos con pregunta y texto solo tienen 24 vueltas, y el de texto se sobreajusta (su mejor vuelta es la 11 de 24). No demuestran que el texto no sirva.
- El brazo con el estado del huésped usa la mitad de las trazas y una sola activación.
- El ruido del sueño se miró en las mismas preguntas de control. Favorece al predictor, y aun así no pasa.

- Los sueños de esta sección se puntuaron con el verificador del piloto, antes de corregirlo (sección 15). El fallo solo podía sumar aciertos falsos.

### Corrección

Al proponer la medición se dijo que, si ningún predictor subía, el problema estaría en cómo se definen los conceptos. La referencia del huésped, añadida durante la medición, lo desmiente.

---

## 15. Conciliación con la auditoría del piloto y con la propuesta de premio conceptual (22/12/2026)

Documentos: [auditoría del piloto](REVISION-PILOTO-V7-SUENO-GENERATIVO.md) y [propuesta de verificador conceptual](PROPUESTA-VERIFICADOR-CONCEPTUAL-ES.md). Scripts en `runs/v7-generative-dream/diagnostics/`.

### Auditoría del piloto

| Punto | Comprobación | Qué se hace |
|---|---|---|
| El verificador acepta cajas mal formadas en gsm8k | Cierto. **También en math500**, que la auditoría no menciona | Corregido: un solo valor, y como mucho un nombre a la izquierda del `=`. Hay 11 casos nuevos en P0 |
| Volver a puntuar | P0: 45 de 45, conserva 894 de 894 y acepta 0 de 885 cruzadas. P1 no cambia: 51, 42, 61 y 49. P2 baja de 1,3 % a **0,7 %**; frente a conceptos cambiados, p = 0,55. El ruido elegido sigue siendo 0,75 | `rescore_report.json`. Los originales se conservan |
| El 0,9 no es un requisito y falta la prueba de un solo bloque | Cierto. Prueba hecha | Sección 13 corregida |
| Opción múltiple en el entrenamiento | Cierto: 185 de 4.184 trazas (146 de MMLU-Pro y 39 de ARC). Fue un descuido y contradice 3.4 | Se filtran antes del próximo entrenamiento. No se repite ahora: P2 queda muy lejos del umbral |
| Al concepto constante lo domina el ruido | Cierto: norma de 0,016 frente a un ruido de 0,52 | Añadir un control normalizado sin ruido si se repite P2 |
| Los conceptos cambiados usan también el ruido de la otra pregunta | Cierto | Igual: usar el ruido de la receptora |
| P0.1 después de P1, solo con 12 preguntas de MATH, y una lectura de calentamiento | Cierto | Queda anotado. El calentamiento no se usa en los sueños |
| El detector de final no está validado en sueños | Cierto: solo se midió en trazas reales | Calibrarlo con sueños antes de usarlo |
| Decodificar en CPU falla en Windows | Corregido: precisión completa en CPU | Las pruebas pasan en Linux; en Windows no se han repetido |

### Propuesta: premiar conceptos y validar en el huésped

La propuesta entrena un lector lineal que extrae la respuesta de los tres últimos bloques y usa su puntuación como premio. Sus cifras coinciden con sus archivos. La prueba siguiente mide si ese lector prefiere la respuesta de la propia pregunta a las de otras. El azar es 0,50.

| Conceptos | Todas las respuestas | Solo las del mismo formato y longitud |
|---|---:|---:|
| Trazas reales correctas (490 preguntas) | 0,935 | 0,909 |
| **Sueños (809 preguntas, 64 caminos)** | 0,588 | **0,506** (de 0,483 a 0,531) |

**En los sueños, el premio solo reconoce el formato de la respuesta, no cuál es la correcta.** Seleccionar mundos con él premiaría escribir números del tamaño adecuado.

También se entrenó con ese premio una política de empuje, por gradiente. Es solo un instrumento: aprende con más facilidad que la evolución.

| | Preguntas entrenadas | Preguntas nuevas |
|---|---:|---:|
| Sin empuje | — | 0,588 |
| Con empuje aprendido | 0,911 | 0,616 |

Memoriza. Al decodificar 62 preguntas de `evo_val` acierta 0, frente a 4 sin empuje, y solo termina el 11 % de los textos, frente al 71 %. El premio sube y el resultado empeora.

| Idea de la propuesta | Decisión |
|---|---|
| Un rescate solo cuenta si la colonia lo consigue en el huésped, generando desde el enunciado | **Aceptada** como recomendación |
| Probar la transferencia antes de evolucionar | **Aceptada** |
| Separar al que puntúa del que genera; cambiar la clave no debe cambiar el sueño | **Aceptada** |
| Guardar la diferencia con y sin colonia, con las mismas semillas | **Aceptada** |
| Seleccionar mundos con el lector sobre los sueños actuales | **Rechazada por ahora**, por la prueba anterior |

**Límites.** La política por gradiente es una sola configuración. No demuestra que ninguna colonia pueda aprender, pero sí que este premio puede subir sin que mejoren las respuestas. El resultado vale para el sustituto actual.

### Consecuencia

Las secciones 13, 14 y 15 apuntan a lo mismo: el sustituto conoce el tema y el formato, pero no calcula la respuesta. Ningún premio leído de sus sueños puede aportar lo que no contienen. La recomendación es que el huésped escriba, la colonia lo dirija bloque a bloque y las dos señales de la sección 4 se midan sobre esos textos. Cambia un componente central de la idea y **requiere aprobación del usuario**.

**Decisión del usuario (22/12/2026): rechazada.** El sueño se mantiene. La continuación propuesta está en [SPEC-ESPIRAL-SUENO-EN-GRAFO](SPEC-ESPIRAL-SUENO-EN-GRAFO.md).
