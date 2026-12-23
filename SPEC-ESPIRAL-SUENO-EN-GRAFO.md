# SPEC · Espiral sobre W con predictor de estado interno aprendido del tráfico

**Diseño vigente · revisión 3.** Esta especificación sustituye la realimentación de conceptos del piloto anterior. La nueva transición de estado y su transferencia están pendientes de implementación y validación. Los resultados de §§2–3 son antecedentes. Si un ejemplo histórico contradice el contrato de §1, prevalece §1.

## 1. Contrato de la arquitectura

**El huésped enseña cómo cambia su estado al trabajar. El predictor aprende a avanzar ese estado en el tiempo. La colonia actúa sobre el grafo W. Los conceptos solo sirven para medir la recompensa.**

```text
DÍA    H_g resuelve peticiones → transiciones internas observadas → búfer de aprendizaje
                                                                        ↓
                                             ajustar predictor temporal y congelar versión
                                                                        ↓
F1     enunciado → estado interno → intervención en W → salto temporal → estado siguiente
                         ↑                                                    │
                         └──────────────── siguiente paso ────────────────────┘
                                copia de estados → lector conceptual → premio de la trayectoria
                                                            ↑
                                       referencias verificadas propias o del maestro
                         ↕ despertares breves para contrastar con H_g
F2     colonia sobre H_g → respuesta libre → verificador real → selección y evolución
                         ↓
       rescates propios verificados → consolidación LoRA → evaluación → siguiente H_g
```

| Componente | Responsabilidad | Información que puede recibir |
|---|---|---|
| Huésped `H_g` | Generar, dar ejemplos de dinámica y determinar la transferencia real | Enunciado, historial causal propio y colonia si corresponde |
| Grafo `W_g` | Fijar pesos, índices y operaciones de las cinco acciones | Estado disponible en el paso actual y acciones de la colonia |
| Predictor temporal `F_θ` | Avanzar el estado interno uno o varios pasos, incluida la memoria necesaria para volver a actuar | Estado propio, resultado de las operaciones sobre W, horizonte, configuración de muestreo y azar causal |
| Colonia | Activar, silenciar, reconectar, crear y escribir | Sensores del estado actual, memoria propia y genoma |
| Lector conceptual `P` | Convertir una copia de la trayectoria en vectores para calcular el premio de F1 | Estados ya producidos. Las referencias y claves quedan en el evaluador |
| Verificador | Determinar la corrección del resultado en F2 y en los despertares | Respuesta terminada y criterio de la tarea |

### 1.1 Condiciones que debe cumplir cualquier implementación

1. **El estado recurrente debe bastar para seguir actuando.** Se realimentan estados internos propios. Queda excluida la ruta `estado → concepto de recompensa → reconstrucción de entrada → W`, aunque se amplíe la dimensión del concepto.
2. **El lector conceptual se puede desconectar.** Con el mismo mundo y azar, retirarlo, sustituirlo por ruido o cambiar las referencias deja idénticos los estados, acciones, memoria, parada y salida generada. Solo pueden cambiar la puntuación y la selección posterior. El predictor se entrena con objetivos internos independientes de P. Los conceptos tampoco alimentan al decodificador de F2.
3. **Una colonia conserva su significado al despertar.** Se ejecutan las mismas operaciones sobre los mismos destinos de W, con una sola máscara funcional. Compartir índices permite trasladar la intervención. La utilidad se comprueba en el huésped real.
4. **El recorrido autónomo empieza en el enunciado.** Ningún bloque posterior lee la continuación real, su longitud, la clave ni acciones futuras grabadas. Se permiten tokens propios si mantienen la velocidad requerida. Un prefijo impuesto solo sirve para diagnósticos locales.
5. **Aprender la dinámica y premiar soluciones son procesos separados.** Los aciertos y errores del tráfico enseñan dinámica. En F1 las trayectorias verificadas proporcionan objetivos de recompensa. En F2 se premia el resultado sin referencia de trayectoria y se conserva la línea base de evolución directa sobre H.
6. **La prueba final es la transferencia.** Comparar la colonia congelada antes de adaptarla, la mejora posterior con igual número de evaluaciones reales y el coste total frente a evolucionar desde cero. El parecido de estados o la velocidad por sí solos no demuestran transferencia.

### 1.2 Decisiones que se conservan

Los grupos de zonas y especialistas surgen sin etiquetas de familia. Las colonias pueden desplazarse por todas las capas, agruparse y crear conexiones. El margen del Modo 1 sigue como control. La calibración intermedia tiene su propio presupuesto. Solo las soluciones propias verificadas por H en entrenamiento alimentan la consolidación. Primero un dominio y un LoRA, después las cuatro arquitecturas y la ES de mezclas estáticas antes de fusionar. Se mantienen los controles frente al azar de [la SPEC anterior](SPEC-SUENO-GRAFO-COMPARTIDO.md).

**Guía para continuar.** El flujo de datos y la transición se definen en §4.0, las recompensas en §§4.1–4.2, la calibración en §4.3 y la consolidación en §§4.4–4.6. Ejecutar primero las pruebas de §5.P, después las de transferencia de §5.T. La lista de comprobación de §7.1 debe acompañar cada nueva ejecución.

## 2. Qué está probado y qué no

Las cifras de esta sección describen versiones anteriores. El nuevo predictor temporal se evalúa con el protocolo de §5.P.

| Pieza | Evidencia | Lectura |
|---|---|---|
| Consolidar trazas sube el suelo | Gen 1: 2.635 → 2.681 de 4.391 a ciegas (+170/−124, p = 0,009), C intacto | Funciona. Es la receta de partida |
| Repetir la vuelta | Gen 2 frente a Gen 1: +100/−97 (p = 0,89) | Se estanca: el daño iguala a los rescates |
| Subir el techo | Pass@4 en Gen 1: 440 → 440 de 600 | El techo todavía no ha subido con esta vía |
| Las colonias encuentran rescates | V6: 271 de 817 fallos. 38 solo con colonias, 37 solo con muestreo, 196 con ambos | Aportan cobertura distinta, no mayor |
| Distancia en el sustituto lineal | V6: 0,1256 → 0,1262 en 24 mundos | Casi no distinguía mundos |
| **Distancia en el grafo real** (nuevo, §3.1) | Correlación 0,32–0,34 con el giro real en la bifurcación. Con la referencia de otra pregunta, 0,03 | La señal existe y es propia de la pregunta |
| **Elegir acciones con esa distancia** (nuevo, §3.1) | 25 aciertos de 92, con 17 rescates y 4 daños. Al azar 26, con 16 y 2 | Leída en una sola bifurcación no elige rescates |
| **Aprender qué zonas sobran** (nuevo, §3.3) | Con el 5 % apagado se conservan 39 de 46 aciertos; al azar, 28 y 30 | La señal existe y se generaliza a preguntas no vistas |
| **Saber qué apagar sin trazas reales** (nuevo, §3.5) | Con el 20 % apagado: 78 de 138 solo con enunciados, 79 con sueños, 96 con 6 trazas reales | La coordenada sale del grafo y del tema. El texto soñado no añade nada |
| **Dónde escribir para rescatar** | Sin medir | Es lo que debe demostrar el sueño (E1c) |
| **Distancia en trazas impuestas** (§3.6) | El contraste mejora en 35/36 pares con la evolucionada y 19/36 con la aleatoria | Diagnóstico sobre continuaciones conocidas. F1 autónoma sigue pendiente |
| **Generación libre** (§3.6) | 232 aciertos de 840, frente a 233 al azar y 234,75 de media del huésped | Sin ventaja demostrada. Faltó evolucionar directamente sobre el huésped como control de F2 |
| **Motor de la colonia móvil de V6** (nuevo, §3.4) | Encaja, pero sus mundos salen casi iguales | Se incorpora con seis cambios |
| **Elegir zonas de una LoRA ya entrenada** (nuevo, §3.2) | Mejora pequeña, dentro del ruido | Recortar después no basta |
| [Distancia al maestro en V3](runs/v3-teacher-distance/summary.json) | En ocho semillas, saldo medio de 22,75 con la señal y 22,625 sin ella al seleccionar entre candidatos guardados | Falta probar si la señal ayuda a descubrir intervenciones durante ES |
| [Puente entre huésped y maestro en V4](runs/v4-gen2-qwen3/bridge_report.txt) | En 80 trazas retenidas, el espacio común de 128 dimensiones recuperó la pareja correcta en el 70 % de los casos. En la prueba de detección de fallos con ese espacio, las AUROC quedaron cerca de 0,5 | Reconocer una traza y saber qué acción la mejora son pruebas distintas |

## 3. Mediciones nuevas

### 3.1 Distancia en el mismo grafo

92 preguntas de matemáticas en las que el huésped falla y existe una traza correcta propia que se separa más tarde. 40 acciones al azar en 4 capas: 28 escrituras y 12 apagados. Se ejecutan las capas reales, se predice el bloque siguiente en 128 dimensiones y se mide si se acerca a la traza correcta más que a la fallida. Después se genera la respuesta completa con la acción elegida para cada pregunta.

| Acción elegida por | Aciertos de 92 |
|---|---:|
| Ninguna acción | 12 |
| Más cerca de la traza correcta | 25 |
| Más lejos de la traza correcta | 24 |
| Más cerca de la traza de otra pregunta | 27 |
| Al azar | 26 |
| Mejor margen en la bifurcación (Modo 1) | 22 |

- Los 12 sin acción son diferencias entre motores: esas preguntas fallaban en vLLM.
- Frente a no actuar, la distancia da 17 rescates y 4 daños, y el azar 16 y 2. Cualquier perturbación rescata cantidades parecidas. **Toda colonia debe compararse con una perturbación al azar de igual fuerza, no solo con el huésped.**
- El margen del Modo 1 tampoco elige mejor en esta prueba.
- Límites: una sola lectura de 8 tokens, normalmente temprana, y acciones fijas elegidas por pregunta. No se probó la distancia a lo largo de toda la trayectoria ni una colonia que generalice.
- Dos defectos que corregir en E1: 25 de las 92 preguntas pudieron servir para ajustar una de las direcciones de escritura, y se generó con 512 tokens cuando 34 referencias son más largas. Sin las 25 preguntas quedan 13 y 14 de 67.

### 3.2 Zonas de la LoRA de Gen 1

La LoRA `ep1_a100` se divide en 56 zonas (28 capas × atención o MLP). Las zonas se eligen con 31 rescates y 31 aciertos, y se miden con otros 32 y 72. La ganancia es la subida de log-probabilidad por token en los rescates, en milésimas.

| LoRA | Ganancia en rescates | Caída del acuerdo en aciertos (puntos) | Respuestas intactas de 72 |
|---|---:|---:|---:|
| Huésped, sin LoRA | 0 | 0 | 33 |
| Entera ×0,75 (la de Gen 1) | 9,1 | 0,16 % | 22 |
| 14 zonas elegidas ×1 | 8,7 | 0,10 % | 28 |
| 28 zonas elegidas ×0,75 | 8,7 | 0,13 % | 26 |
| 28 zonas al azar B ×1 | 7,7 | 0,09 % | 28 |
| 28 zonas al azar A ×1,5 | 9,6 | 0,22 % | 22 |

- Las zonas elegidas se concentran en las capas 11 a 27.
- La mejora frente al azar es pequeña y la muestra también. No demuestra la idea ni la descarta.
- **No mide preguntas nuevas:** 24 de los 32 rescates y 8 de los 72 aciertos comparten enunciado con el entrenamiento de Gen 1. Solo la elección de zonas está separada.
- Esta LoRA se entrenó en todas las zonas y se recortó después. La propuesta es **entrenarla ya solo donde indican las colonias**, algo que no se ha probado.
- Que cambie un token no implica perder el acierto. El daño real se mide generando.

### 3.3 Apagar zonas como señal

Zona = parche de 32 neuronas, la unidad de la colonia móvil (28 capas × 280). Se mide en trazas correctas cuánto altera la respuesta cada zona y se apagan las que menos influyen. Después el huésped genera libremente 46 preguntas **no vistas** que resuelve entero (45 de 46).

| Neuronas apagadas | Aprendido, parches actuales | Al azar | Aprendido, zonas reagrupadas | Aprendido, neuronas sueltas |
|---|---:|---:|---:|---:|
| 2 % | 43 | 38 y 37 | — | — |
| 5 % | 39 | 28 y 30 | — | — |
| 10 % | 21 | 16 y 12 | 39 | 42 |
| 20 % | 15 | 3 | — | 34 |
| 30 % | 5 | — | 24 | 28 |

- **Lo aprendido gana al azar en todas las dosis comparadas.** Elegir por nivel de actividad es peor que el azar: 8 aciertos con el 10 % y 0 con el 20 %.
- **El parche actual es demasiado basto.** Junta 32 neuronas vecinas sin relación entre sí. Agrupando neuronas de importancia parecida, el 10 % apagado pasa de 21 a 39 aciertos. Parte del salto puede venir de haber usado 48 trazas en vez de 24.
- **Apagar puede alargar la respuesta.** De 276 tokens de media a 299–321 en la agrupación fina. El esfuerzo debe contar tokens.
- Un mapa fijo del 30 % pierde casi la mitad de los aciertos. Para llegar lejos, lo que se apaga tendrá que depender de la pregunta.
- Límites: 46 preguntas de matemáticas, una sola selección de zonas y dos semillas al azar como mucho. Las zonas se eligieron con gradiente, no con ES: demuestra que la señal existe, no que la ES la encuentre.

### 3.4 El motor de la colonia móvil

Revisado `explorer_rem.py` y los campeones guardados de V6.

| Pieza | ¿Encaja? | Detalle |
|---|---|---|
| Espacio de semillas común | Sí | Cualquier individuo de cualquier mundo se puede cruzar o emigrar |
| Migración por capa y zona | Sí | Es justo el mapa que necesita la LoRA |
| Sensor y puerta de cada individuo | Sí | Permiten decidir cuándo actuar sin enrutador |
| Herencia epigenética, cruces entre mundos y marcha atrás en validación | Sí | Se conservan |
| Datos para simular el apagado | Sí | El banco ya guarda la activación de cada zona y su proyección a conceptos |
| **Diversidad** | **No** | La dirección de escritura de 1.024 individuos de 16 mundos tiene coseno 0,99 con la base común, y 0,94 con códigos extremos |
| **Selección** | **No** | La mejor ganancia (0,12615) es de un mundo que no aceptó ninguna época. Evolucionar no mejoró la distancia |
| **Alcance** | **No** | 64 individuos con una zona cada uno cubren el 0,8 % del huésped. Con 4.096 suben al 41 % |
| **Aciertos en el banco** | **No** | Solo sueña con fallos, así que nada le enseña a no dañar |
| **Capas 26 y 27** | **No** | Reciben premio aunque actúan después de leer el concepto. Los mundos guardados tienen ahí entre 2 y 10 de sus 64 individuos |

**Coste de tener más individuos.** Un individuo es una semilla: 24 números de código, su especie y tres coordenadas, **112 bytes**. Sus matrices se generan al vuelo. Lo que llenaba la memoria en V6 no eran los individuos, sino copiar a la vez las activaciones que leen todos ellos y guardar el historial para derivar. Leyéndolas por tandas de preguntas, el premio es el mismo y el gradiente coincide hasta 8 partes en 10 millones:

| Individuos por mundo | Tiempo por paso | Memoria sobre el banco | Zonas cubiertas |
|---:|---:|---:|---:|
| 64 | 0,11 s | 0,1 GB | 1 % |
| 512 | 0,22 s | 0,5 GB | 6 % |
| 1.024 | 0,41 s | 1,0 GB | 12 % |
| 4.096 | 1,65 s | 1,1 GB | 41 % |
| 8.192 | 3,5 s | 1,5 GB | 65 % |
| 16.384 | 8,8 s | 1,6 GB | 88 % |

El banco de activaciones (1,4 GB con 72 preguntas y 24 bloques) es común a todos los individuos y mundos. Datos sintéticos con el tamaño de los de V6.

- **El motor de V6 no usa los kernels de Triton del proyecto.** El que genera cada individuo al vuelo desde su semilla y su código está en `parasite_world/fused.py` (`_network`). El motor nuevo de §3.6 ya lleva un kernel propio para generar. El aprendizaje sigue en PyTorch.
- **El aprendizaje en vida ya se escribe en el código.** V6 deriva solo respecto al código semilla y transmite la mitad de lo aprendido a la descendencia.

### 3.5 ¿De dónde sale la coordenada de apagado?

El sustituto de V7 sueña 48 preguntas. **Ninguna respuesta es correcta** y el texto no tiene sentido, aunque mantiene el tema y el formato. Se recorren esos sueños con el grafo del huésped, se mide qué neuronas influyen menos y se apagan. Después el huésped genera 46 preguntas no vistas. Entero resuelve 45.

| Mapa aprendido con | 10 % apagado | 20 % apagado |
|---|---:|---:|
| 48 trazas reales correctas | 40 | 36 |
| **48 sueños sin ningún acierto** | **41** | **32** |
| 48 sueños + 6 trazas reales | 42 | 33 |
| Solo 6 trazas reales | 37 | 33 |
| 48 trazas reales de otro tema | 35 | 5 |
| Proyección lineal de V6, sin recorrer el grafo | 42 | 10 |
| Al azar | 19 | 0 |

Esta primera tanda no comparaba con usar solo el enunciado. Se repitió con 138 preguntas no vistas, el 20 % apagado y ese control:

| Mapa aprendido con | Aciertos de 138 |
|---|---:|
| 48 trazas reales | 99 |
| 6 trazas reales | 96 |
| 48 sueños + 6 trazas reales | 92 |
| 48 enunciados + 6 trazas reales | 99 |
| 48 sueños | 79 |
| **48 enunciados, sin sueño** | **78** |
| Sueños de otra pregunta | 85 |
| Sueños con las palabras barajadas | 48 |
| Proyección lineal de V6 sobre los sueños | 62 |

- **La coordenada de apagado sale del grafo del huésped y del tema.** El texto soñado no aporta nada sobre el enunciado (79 y 78).
- **Seis trazas reales valen más que 48 sueños** (96 y 79, p = 0,016). Añadirles sueños no mejora (92 y 96).
- **El mismo grafo importa:** 79 frente a 62 de la proyección lineal (p = 0,036).
- El control de «otro tema» de la primera tabla eran 47 preguntas de programación y 1 de cultura general.
- Límites: zonas elegidas con gradiente, una sola realización de cada mapa. Se ha probado **dónde apagar**. El sueño tiene que demostrar su valor en **dónde escribir para rescatar**, que no se ha medido (E1c).

### 3.6 Primera iteración · Colonia evolucionada en GSM8K

**Motor nuevo**, en archivos aparte y sin tocar V6: 4.096 individuos por mundo, 112 bytes cada uno, libres entre las capas 0 y 25. La mitad nacen como puentes que leen en una capa y escriben en otra posterior. Cada uno puede escribir y apagar. Un kernel de Triton rehace cada individuo desde su semilla y su código: genera a 994 palabras-pieza por segundo, frente a 1.299 del huésped solo y 491 de la versión en PyTorch. Con 4.096 individuos el aprendizaje añade 3,7 GB; 8.192 no caben.

**Evolución.** Cuatro mundos, cuatro épocas y un cruce final, con 212 parejas de traza correcta y fallida. El premio es la distancia conceptual en toda la trayectoria tras la bifurcación, restando la de otra pregunta y la deriva en aciertos.

| En 36 preguntas no usadas | Evolucionada | Al azar |
|---|---:|---:|
| Premio | +0,024 | −0,007 |
| Preguntas donde mejora la distancia | 97 % | 53 % |
| Cambio en la preferencia por la continuación correcta, en la bifurcación | +0,02 ± 0,09 | +0,02 ± 0,07 |

El huésped parte de −0,77 en esa preferencia, así que harían falta unos +0,77 para girarla.

**Generación libre** en 105 fallos históricos, ocho intentos por pregunta y brazo. Los cambios relativos registrados a la entrada de `down_proj` fueron 0,109 y 0,105. La fuerza final quedó sin confirmar.

| | Huésped, media de 4 tandas | Evolucionada | Al azar |
|---|---:|---:|---:|
| Aciertos de 840 | 235 (entre 212 y 256) | 232 | 233 |
| Preguntas nuevas frente a otros 24 intentos del huésped | 2,3 | 3,3 | 5,5 |
| De las 34 que el huésped falla 32 de 32 veces | n. d. | 2 | 5 |
| Aciertos greedy sobre 96 controles históricos | 94 | 89 | 90 |
| Conservados de los 94 aciertos actuales de H | 94 | 87 | 89 |

- **La distancia mejora en trazas impuestas.** La preferencia entre los dos tokens de referencia gira a favor del correcto en 9 casos con la evolucionada y 7 al azar. Falta saber qué token gana sobre todo el vocabulario. En generación libre ambas cubren 57/105 preguntas.
- **Las conexiones nuevas alcanzan algún problema que el huésped falló 32 veces,** pero las aleatorias tanto o más. Son números pequeños y ninguna diferencia supera el ruido.
- **Atenuación media del 1,4 %** en la medición de fuerza. Queda por medir qué zonas se apagan por completo y qué cómputo se evita.
- **Variación entre tandas de H.** La desviación observada fue de 18 aciertos en cuatro combinaciones de dos tamaños de lote y dos semillas. Repetir con semillas independientes y el mismo lote.

**Alcance del piloto.** Se usaron capas reales sobre continuaciones impuestas, una semilla de evolución y un dominio. Se ajustó la fuerza con 24 preguntas del test y faltó medir de nuevo tras el último ajuste. En las otras 81 ambas colonias cubren 46. Este piloto sirve de control histórico. El siguiente piloto de §3.7 abordó la autonomía y una primera prueba de ES real. Véase la [segunda revisión](REVISION-2-SPEC-ESPIRAL-SUENO-EN-GRAFO.md).

### 3.7 Piloto con realimentación conceptual · control histórico

El [piloto anterior](RESULTADOS-ESPIRAL-F1-F2.md) recorrió W desde el enunciado y realimentó un concepto de 128 dimensiones mediante una regresión a la entrada. Con seis preguntas, cuatro colonias de 512 individuos y PyTorch, la generación fue 7,83 veces más rápida que H con colonia. El tiempo excluye ajuste, evaluación y calibración. El coseno medio del primer concepto fue 0,825. Las correlaciones del cambio causado por la colonia fueron 0,013, 0,012 y 0,026 en los bloques 1, 4 y 16. **E0 falló.** En el primer bloque aún no había error recurrente acumulado. Conviene aislar la intervención inmediata, la predicción temporal y la lectura de la recompensa. La ruta Triton de ese piloto no reprodujo el recorrido y requiere otra comprobación antes de usarla.

La prueba independiente de F2-A sobre cuatro preguntas de entrenamiento obtuvo 5/8 con H y 6/8 con la mejor fundadora y un hijo. Verifica la mecánica. No evaluó transferencia desde F1. El [generador anterior](lib/python/colony_world/v3/graph_dream.py) y su decodificador conceptual quedan como controles históricos identificados por separado.

## 4. Diseño

### 4.0 Predictor temporal del estado interno

#### 4.0.1 El tráfico de inferencia proporciona los ejemplos

**Piloto reproducible.** Simular producción con el huésped congelado `H_g` resolviendo desde el enunciado preguntas de entrenamiento de benchmarks. Empezar por GSM8K. Separar preguntas, duplicados y variantes **antes** de generar. Reservar por separado ajuste temporal, desarrollo, validación de dinámica, F1, calibración, F2, selección y prueba. Excluir las preguntas protegidas de generaciones anteriores. La vía de tráfico no recibe claves, soluciones oficiales ni textos del maestro. Cargar una respuesta conocida como continuación sería otro experimento.

1. Generar respuestas propias con greedy y con varias semillas de muestreo. Registrar temperatura, top-p, política de parada y límite. Como punto de partida usar cuatro muestras por pregunta además de greedy, temperatura 0,75 y top-p 0,95. Conservar también fallos, repeticiones y trazas incompletas con su causa de fin. Registrar toda restricción adicional del muestreador.
2. Capturar durante la pasada ordinaria estados en fronteras causales conocidas. Para cada inicio elegido formar pares `(S_t, K, S_{t+K})` con K en 1, 2, 4, 8 y 16 cuando existan ambos extremos. Para la transición de §4.0.3 capturar también el estado posterior al primer paso de W, de modo que el ejemplo supervisado sea `(U_t, K−1) → S_{t+K}`. Agrupar todas las ventanas de una conversación en la misma partición y ponderar por petición para que una respuesta larga no domine. Distinguir EOS de corte por presupuesto y enmascarar pasos inexistentes.
3. Separar tres orígenes. Tráfico normal con la colonia apagada para aprender la dinámica natural. Tráfico autorizado con colonia activa para observar políticas reales. Sondas emparejadas de calibración con y sin intervención para estimar el efecto causal. Una ejecución observada no contiene su contrafactual. En el piloto todas las intervenciones se realizan fuera de producción.
4. Si hay una colonia, registrar genoma, memoria inicial, operaciones realizadas, índices de W, intensidad, máscara y tiempos de actuación. Las acciones posteriores a la frontera inicial sirven para auditar el ejemplo. Alimentarlas al predictor durante el recorrido autónomo introduciría información futura.
5. Conservar por separado el banco de recompensa, construido solo con trazas verificadas y sus fallos hermanos en las particiones permitidas. Las etiquetas de corrección nunca deciden qué transiciones naturales enseñan dinámica. Los datos del maestro quedan fuera del ajuste de la dinámica del huésped.

**Producción real, cuando se habilite.** Usar únicamente tráfico autorizado para este fin. Capturar una muestra de fronteras en un búfer circular acotado y versionado. Transferir en lotes fuera del camino crítico. Si hay saturación, omitir la captura y contabilizarla. Separar captura, ajuste asíncrono y publicación del predictor. Evitar guardar texto o claves cuando baste la transición. Tratar las activaciones, memorias y huellas como datos potencialmente sensibles, con acceso limitado, caducidad y eliminación por origen. No explorar acciones experimentales sobre peticiones reales.

**Contabilidad.** El ahorro esperado consiste en reutilizar las pasadas que ya realiza H. Comparar servicio sin captura, con captura y con captura más entrenamiento concurrente a igual carga. Medir latencia del primer token y entre tokens, p50 y p95, tokens/s, bytes por transición, VRAM, descartes, energía si está disponible y GPU del ajuste. Presupuestar también la generación de tráfico simulado y las ramas contrafactuales. Publicar por separado coste marginal de producción y coste completo del piloto.

#### 4.0.2 Estado que debe sobrevivir al salto

Definir una frontera reproducible entre pasos. Para el piloto, tras procesar el prefijo y antes de muestrear el siguiente token, conservar el estado de salida disponible, las memorias ya actualizadas y la posición. El primer estado procede del enunciado. El estado futuro se mide en la misma frontera tras K tokens propios. Fijar si la primera intervención ocurre al procesar el último token del enunciado o en el siguiente paso. Usar la misma convención en ambos motores y bifurcar antes de la primera escritura.

| Parte de `S_t` | Primera representación a comparar | Qué debe permitir |
|---|---|---|
| Residuales y sensores | Residual completo de 1.536 valores en Qwen de 1,5B y entradas de capas seleccionadas | Distinguir estados con respuestas diferentes a una misma acción |
| Atención y posición | KV exacta como control, después ventana reciente y resumen causal por capa | Recordar el enunciado y la historia propia, respetando posiciones reales |
| Estado de la colonia | Filtros temporales, mensajes, puertas persistentes y rutas activas | Continuar la política sin reinicializarla ni repetir mensajes |
| Control de generación | Posición, presupuesto restante, parámetros de muestreo y estado de parada | Manejar horizontes variables, EOS y futuros alternativos |

La lista es una hipótesis de suficiencia que se contrasta en §5.P. Un residual de 1.536 valores por sí solo no garantiza conservar la memoria de atención. Mantener el prefijo inmutable compartido cuando sea idéntico. Cada mundo y cada muestra poseen su continuación, KV, memoria de colonia y corriente de azar. Al saltar K posiciones actualizar la memoria correspondiente o su resumen entrenado. Avanzar solo el contador de posición deja el salto incompleto.

#### 4.0.3 Una intervención, un solo efecto

**Contrato del grafo.** Fijar la huella de W, su precisión y la numeración de capas, módulos y neuronas. Una acción conserva origen, destino, puerta, intensidad y conexiones propias. Persistir la permutación inversa si se reagrupan neuronas. Rechazar índices sin equivalente. El genoma se puede trasladar sin compartir gradientes. H y el motor rápido usan la misma máscara y ejecutan la operación local con los pesos originales en el estado que tengan disponible.

**Primer diseño comprobable.** En cada frontera de decisión, ejecutar un paso de W con la colonia y aprender el avance de los K−1 pasos restantes. El primer paso se calcula sobre la entrada causal que corresponda a esa frontera. Para K = 1 se devuelve exactamente el resultado de ese paso. En las pruebas de K mayor que uno, fijar por adelantado el calendario de acciones y conservarlo tanto en el sueño como en H.

En la convención posterior al prefijo, el paso exacto muestrea desde la salida disponible y procesa ese token en W. Los sensores de cada capa pueden actuar al llegar a ella. Para intervenir ya en la elección del primer token, bifurcar antes de procesar el último token del enunciado y ejecutar ese paso por mundo como inicialización. No contarlo entre los K tokens de respuesta. El predictor debe devolver una salida desde la que se pueda ejecutar el próximo paso exacto, además de KV y memoria de colonia. Si ocurre EOS dentro del salto, devolver el número de pasos efectivos y terminar.

```text
a_t                  = política del mundo(S_t, memoria propia, azar disponible)
U_t                  = paso de W con a_t, incluida la actualización de la colonia
S_estimado(t+K)      = F_θ(U_t, K−1, control vigente, ruido futuro propio)
siguiente decisión   = política del mundo(S_estimado(t+K), ...)
evaluador de F1      = P(copia de la trayectoria) → similitud ordenada → recompensa
```

El predictor recibe el estado **posterior** a la intervención. No se vuelve a sumar el cambio de la misma escritura. En una MLP, si la salida original es `W_down u`, la contribución inmediata de silenciar con máscara m es `W_down ((m−1) ⊙ u)`. Se mide sobre la activación del mundo actual. El transporte futuro de esa diferencia es lo que hay que validar.

**Acciones entre fronteras.** Para aislar la dinámica, probar primero impulsos que terminan tras el paso exacto y, aparte, controles persistentes fijados al comienzo del bloque. En estos últimos el predictor debe modelar la persistencia durante los pasos omitidos. Para una política que vuelve a decidir dentro del bloque, cortar el salto en la próxima decisión o simular sus sensores y decisiones intermedias de forma causal. Medir por separado la transferencia con política plenamente reactiva. Si exige decidir en cada token y el único modo fiel es K = 1, registrar que ese régimen sigue sin aceleración. Nunca usar el registro futuro de una colonia real como plan del sueño.

**Papel exclusivo de los conceptos.** P es un lector congelado del evaluador de F1. Leer en la misma frontera y capa una representación comparable de H y del sueño. Como primera opción, usar el residual de entrada de la capa 26 al final de cada bloque, con una proyección fija ajustada solo en entrenamiento. Si se usa la media de ocho posiciones en H, se necesita una lectura equivalente en el sueño y una validación de esa equivalencia. Evitar comparar una media con un extremo de bloque. La proyección, el puente del maestro y las similitudes quedan fuera de la transición, los sensores, la parada y la generación de tokens. Se permite una salida de tokens desde el estado interno cuando su coste sea aceptable.

#### 4.0.4 Aprendizaje y versiones

1. **Dinámica natural.** Ajustar el predictor con transiciones reales sin colonia. Normalizar los componentes del estado con estadísticas de entrenamiento. Predecir el cambio de residuales, memoria y fin de secuencia. Comparar entrenamiento de un salto con entrenamiento que encadena estados estimados durante varios saltos. En estos recorridos los estados reales posteriores solo sirven para calcular la pérdida.
2. **Sensibilidad a intervenciones.** Desde el mismo estado inicial producir ramas con colonia apagada y con acciones aleatorias controladas, emparejando azar por pregunta y posición. Medir `Δ_real = S_intervenido − S_base` y `Δ_sueño` en la misma representación interna. Combinar error de estado, error de los cambios y deriva acumulada. Publicar los términos por separado. Fijar sus pesos en desarrollo. Incluir escrituras, silenciamientos, reactivaciones, puentes, unidades nuevas y combinaciones. Reservar genomas y combinaciones completos para validación.
3. **Futuros múltiples.** Comparar predicción determinista y distribución condicionada al estado y al régimen de muestreo. Para el piloto probabilístico, probar una distribución sobre incrementos de estado y una probabilidad de terminación. Muestrear ruido independiente entre intentos y emparejado entre brazos. Evaluar dispersión y fidelidad con varias continuaciones reales desde el mismo prefijo. Medir la distribución de los cambios cuando no haya correspondencia uno a uno entre futuros. Una media precisa que colapse las alternativas es insuficiente.
4. **Adaptación continua.** Cada lote identifica `H_g`, configuración y origen. El ajuste se realiza fuera de ES. Congelar una versión de predictor, normalización, lector y política de captura por tramo. Un candidato nuevo pasa primero por validación separada. Si se publica entre tramos, conservar la copia anterior y volver a puntuar todos los mundos. Registrar las muestras de calibración usadas para ajustar y excluirlas de las pruebas.
5. **Cambio de generación.** Una fusión aceptada crea otra versión de W. Abrir un búfer propio, comparar el predictor heredado congelado, su adaptación con tráfico nuevo y un ajuste desde cero con el mismo presupuesto. Repetir las pruebas de dinámica, acciones y selección antes de heredar resultados. El modelo anterior queda disponible para reversión.

### 4.1 F1 · ES con referencia sobre estados internos autónomos

**Banco previo.** Preparar soluciones propias verificadas, fallos hermanos y aciertos que se desea preservar. Añadir referencias del maestro en la rama de §4.1.1. Solo el evaluador de F1 accede a estas referencias, claves y longitudes. Descargar al maestro antes de la ES.

**Recorrido.** Conservar mundos, migraciones y cruces. Inicializar el estado con el enunciado, repetir §4.0.3 y generar varios futuros por mundo con semillas emparejadas. Fijar intentos, horizonte y parada causal antes de comparar mundos. Recoger una copia para el evaluador. Comprobar la autonomía retirando lector y referencias según §1.1. Un ensayo sobre una continuación impuesta se etiqueta como diagnóstico y nunca sustituye esta prueba.

**Premio de F1.** Sea `sim` la similitud ordenada de §4.1.1. Para la misma pregunta y semilla, comparar las lecturas conceptuales de la trayectoria del mundo `Z_w` y de la trayectoria sin colonia `Z_0`. Usar la mejor de las referencias correctas disponibles en cada comparación.

```text
avance(T)        = sim(Z_w,T) − sim(Z_0,T)
rescate propio   = avance(correcta propia) − avance(correcta ajena)
guía del maestro = avance(correcta del maestro) − avance(ajena del maestro)
daño estimado    = max(0, −avance(acierto real almacenado))
```

Promediar intentos por pregunta y preguntas por estrato. Combinar rangos de rescate, preservación (menos daño estimado es mejor) y guía cuando se ensaye el maestro según §4.1.1. Registrar por separado avance propio, ajeno y cambio frente al fallo hermano. Probar como variante exigir avance propio positivo para conceder premio positivo por contraste. A igual calidad estimada usar esfuerzo como desempate (§4.2). Una pregunta sin referencia válida queda para F2.

**La penalización de F1 estima riesgo.** Si el sustituto ya se apartaba del acierto, solo se penaliza el deterioro adicional. Únicamente la generación libre en el huésped con verificador real determina si se perdió un acierto. Los despertares intermedios de §4.3 miden esa diferencia.

**Acciones.** Las cinco se heredan y mutan juntas. En «crear», los pesos de la unidad nueva también evolucionan. Si no, serían iguales que su control al azar.

**Cambios en el motor móvil.** Se conserva la arquitectura y se modifica lo que §3.4 mostró que falla:

1. **Gen de apagado.** El código semilla genera una ganancia entre 0 y 1 para la zona. Estimar su contribución a partir del estado actual de cada mundo, incorporando los cambios previos de otras capas. Una activación almacenada de la continuación real no está disponible en el recorrido autónomo.
2. **Más individuos y más alcance.** Se pasa de 64 individuos por mundo a miles, libres de moverse por todas las capas. Se prueban 512, 2.048 y 8.192, con lectura por tandas y el kernel procedural, y se elige por lo que mejore en preguntas no vistas. Cada semilla puede llevar un grupo de zonas. El apagado sube por escalones del 2, 5, 10 y 20 %, y se detiene si los aciertos no aguantan.
3. **Más diversidad.** El código debe pesar más frente a la base común, y cada especie tendrá su propia dirección de escritura.
4. **Grupos que surgen solos.** Las neuronas de cada capa se reagrupan antes de formar parches. A partir de ahí nadie fija capas ni bandas: varios individuos pueden concentrarse en una zona o repartirse entre capas, y un grupo es el conjunto de zonas que varios mundos eligen juntas. El orden se guarda con la colonia para poder deshacerlo.
5. **Aciertos en el banco,** junto a los fallos.
6. Las capas 26 y 27 quedan disponibles. Si el concepto se lee a la entrada de la 26, medir sus efectos posteriores mediante una lectura de salida o en el huésped real y excluirlas del crédito basado solo en esa lectura conceptual.

El motor de §3.6 ya atenúa la entrada de `down_proj`. Falta comprobar el apagado efectivo, la reactivación y el ahorro de operaciones.

#### 4.1.1 Maestro conceptual para los fallos sin solución propia

**Cuándo entra.** Antes de F1 clasificar con el huésped de esta generación. En el piloto, 0/8 significa fallo greedy y ocho fallos adicionales, cuatro de muestreo y cuatro con las colonias de partida de la vuelta anterior o fundadoras en la primera. Fijar primero semillas, límites y verificador. Este estrato describe el alcance observado bajo ese presupuesto. Congelar su composición antes de probar nuevos mundos. Al cambiar de huésped se vuelve a medir.

Como referencia de tamaño, al volver a verificar en CPU los registros de V6 en `evo_train` hay **214 candidatas** de matemáticas con ese patrón, 197 de MATH500 y 17 de GSM8K. Son candidatas históricas del huésped de V6. La elegibilidad para una nueva vuelta se decide con su propio `H_g`. Las preguntas que carecen de acierto tanto del huésped como del maestro quedan en el banco de exploración, sin asignarles un objetivo inventado.

**Preparación fuera de ES.** Probar primero Qwen2.5-7B-Instruct-AWQ frente al huésped de 1,5B, aprovechando el trabajo de V3. Fijar la versión del maestro durante el ensayo. Generar hasta cuatro soluciones independientes por pregunta de entrenamiento, solo desde el enunciado. Verificarlas con el mismo criterio de la tarea, eliminar duplicados y conservar hasta dos soluciones válidas de estrategias distintas. El texto y las claves quedan en el evaluador. Guardar los fallos del maestro como negativos cuando existan. Publicar la cobertura sobre **todo** el conjunto 0/8 y el coste de producirlo, incluyendo intentos fallidos.

**Cómo comparar cerebros de tamaños distintos.**

1. Ajustar el puente con un banco separado de textos que leen ambos modelos, incluidos aciertos y errores. Emparejar el mismo enunciado y exactamente la misma continuación por su huella. Separar preguntas completas entre ajuste, validación del puente y ES. Una segunda muestra de la misma pregunta no es la misma trayectoria.
2. Empezar con las activaciones a la entrada de la capa 26 de Qwen de 28 capas y a profundidad relativa equivalente en el maestro. Registrar el índice real y el punto de lectura. Ajustar por correlación canónica regularizada (CCA) dos proyecciones a 128 dimensiones, una por modelo. Aplicar el puente del lado del huésped a una copia del estado en la misma frontera que en §4.0.3. Congelar medias, escalas y matrices antes de evaluar acciones. Comparar con una proyección lineal del maestro al espacio del huésped.
3. Para el mismo texto, emparejar segmentos por posiciones de caracteres si cambian los tokenizadores. Para soluciones diferentes, comparar sus bloques por orden de progreso, con alineamiento monótono y desplazamiento máximo del 20 % del recorrido. Calcular el parecido medio en ambos sentidos para penalizar también los pasos omitidos. Excluir el enunciado y el tramo que declara la respuesta final del objetivo principal. En el piloto matemático excluir desde el primer marcador de caja y descartar referencias sin razonamiento previo. Para el sueño usar un horizonte fijado de antemano y su propio criterio de parada. La duración del maestro solo interviene al puntuar.
4. Proyectar y guardar una vez los vectores del maestro. Durante F1 el evaluador proyecta una copia de los estados internos generados y consulta las referencias guardadas. Si cambia `H_g`, recalibrar el lado del huésped y repetir la prueba del puente. Reutilizar las activaciones originales del maestro cuando sean idénticos el modelo, la capa, el texto y su segmentación.

**Premio durante la evolución.** Sea `Z_w` la trayectoria conceptual de un mundo y `Z_0` la del mismo simulador con la colonia apagada, mismo prefijo causal y ruido. Sea `sim(Z,T)` la mejor similitud ordenada con el conjunto de referencias válidas T. Calcular por pregunta

```text
avance propio = sim(Z_w, T_propia) − sim(Z_0, T_propia)
avance ajeno  = sim(Z_w, T_ajena)  − sim(Z_0, T_ajena)
premio maestro = avance propio − avance ajeno
```

La referencia ajena se fija antes de evolucionar y se empareja por semejanza del enunciado sin etiquetas de tarea, longitud, formato y número de soluciones. La resta ya aplica el control de referencia ajena de §4.1. En un ensayo aparte se compara además el acercamiento a una solución correcta del maestro con el acercamiento a un error suyo en esa misma pregunta.

Aplicar el premio al seleccionar padres y descendientes en **cada generación de F1**. Para el piloto combinar los rangos medios por mundo en tres estratos de igual peso, rescates propios, aciertos que preservar y fallos 0/8 con maestro. En la línea base sin rama de maestro, promediar solo los dos estratos propios. En la comparación del maestro usar los tres con la misma ponderación entre brazos. En el control sin maestro el tercer estrato aporta un empate para todos. La señal se aplica al mundo completo. Para dar crédito a un individuo se vuelve a puntuar la misma intervención sin su contribución en una muestra fija de bloques. Registrar por separado qué zonas ganan mérito solo gracias al maestro.

**Separación de información.** El sensor, las acciones, el azar y la parada solo ven estados disponibles al huésped. El maestro aporta un objetivo al evaluador después del recorrido. Con un genoma y semilla fijos, permutar o borrar sus referencias debe dejar idénticos los conceptos y acciones producidos y poder alterar únicamente la puntuación y la selección posterior. Está prohibido usar el final correcto para inicializar el sueño o inyectar los vectores objetivo directamente en la trayectoria que se evalúa.

#### 4.1.2 F2 · ES sin referencia de trayectoria

**Entrada.** Heredar la población seleccionada en F1, con sus coordenadas, códigos, puertas, conexiones y máscara. Guardar una copia inmutable antes de cualquier aprendizaje en F2. La colonia actúa desde el enunciado con estado reiniciado. Puede explorar estrategias distintas a las conocidas. Ni la colonia ni el evaluador de F2 consultan trayectorias correctas, distancias a esas trayectorias o vectores del maestro. El verificador sí puede disponer de la clave o de las pruebas de la tarea.

**Premio de F2.** En cada generación, producir varios intentos independientes por pregunta y mundo. Una solución aceptada por el verificador de la tarea vale 1 y un fallo, cierre inválido o truncamiento vale 0. En matemáticas usar el verificador estricto. En código ejecutar las pruebas. Promediar intentos por pregunta y luego preguntas con igual peso, manteniendo fija la proporción de fallos y aciertos de control. Usar ese resultado para elegir padres, mutar, cruzar y volver a evaluar. Rechazar mundos que vulneren la salvaguarda de entrenamiento. Desempatar por esfuerzo entre soluciones correctas de la misma pregunta. Si todos fallan, mantener exploración sin inventar aciertos. La ES sigue activa durante F2.

| Modalidad | Dónde actúa la colonia | Qué decide la evolución |
|---|---|---|
| **A · Línea base real obligatoria** | Directamente en todas las capas disponibles de `H_g`, con generación libre de tokens | Veredicto real de cada intento. Se ejecuta aunque la transferencia del sustituto sea incierta |
| **B · Rápida** | Predictor sobre W con salida de tokens desde el estado interno, independiente del lector de recompensa | Verificador real sobre esa salida. El resultado mide al motor rápido hasta repetirlo en `H_g` |
| **C · Híbrida** | El sustituto criba mundos y `H_g` regenera desde cero con los seleccionados y una muestra aleatoria | La criba propone candidatos por resultado estimado. Los veredictos de `H_g` eligen padres y campeonas |

En B y C se puede ensayar aparte un estimador del veredicto si ahorra tiempo. Solo el evaluador puede usar una lectura conceptual para estimar la recompensa. Las claves, lecturas y veredictos no vuelven al generador ni a la colonia durante la trayectoria. Calibrar en datos separados y medir falsos positivos, falsos negativos y orden de mundos frente al verificador real. Las estimaciones no cuentan como rescates verificados.

**Fallos persistentes.** Incluir preguntas 0/8 y medir aparte las que siguen sin solución tras intentos adicionales. Antes de pedir ayuda al maestro para F1 se puede hacer una tanda propia con colonias ya disponibles, reservando intentos para colonias aleatorias de igual fuerza. Publicar el tamaño inicial y el remanente, con idéntico filtro previo entre brazos. Mantener el panel de transferencia fuera de estas consultas. Los rescates de F2 generados en `H_g` y verificados en entrenamiento se guardan con su fallo hermano, colonia y zonas para consolidación y para la siguiente vuelta. No cambiar el panel ni el premio a mitad de la comparación.

### 4.2 La señal de esfuerzo

**Esfuerzo estimado** = tokens equivalentes generados × fracción de cómputo activa del huésped, más el coste de las conexiones propias en las mismas unidades. En F1 fijar la conversión de bloques a tokens antes del piloto. En F2 medir también tiempo real. Atenuar una activación después de calcularla no ahorra esa operación. Publicar por separado atenuación, operaciones evitadas y tiempo de extremo a extremo.

Reglas para resultados verificados en F2 y en los despertares. En F1 solo se aplica el desempate estimado entre recorridos de calidad conceptual equivalente.

1. **Primero acertar.** Una traza fallida no puntúa por barata.
2. **Entre dos correctas de la misma pregunta, gana la de menor esfuerzo.** Nunca se comparan preguntas distintas, porque las fáciles admiten más apagado.
3. **Acertar una vez puede ser suerte.** Una zona cuenta como prescindible cuando se apaga en muchas trazas correctas y su apagado no aparece ligado a fallos. Eso da una confianza por zona, no un sí o un no.

**Asignación de mérito.** En F1 se puede estimar el efecto individual retirando la acción y repitiendo el recorrido con la misma semilla. En F2 el veredicto ordena mundos completos. Para atribuir mérito a una zona se compara con y sin su acción en una muestra de entrenamiento con el mismo presupuesto.

**Para qué sirve el mapa:**

| Ayuda en los fallos | La necesitan los aciertos | Qué hacer |
|---|---|---|
| Sí | No | Primer sitio para la LoRA |
| Sí | Sí | Solo con el sensor de la colonia, según la pregunta |
| Estorba | No | Candidata a apagarse |
| No | No | Candidata a apagarse para aligerar el huésped |

Que entrenar la LoRA en zonas que los aciertos no necesitan reduzca el daño es una hipótesis. Se prueba en E3-1.

### 4.3 Calibración intermedia y transferencia al huésped real

**Durante F1.** Reservar un panel de calibración independiente de la evaluación. Como piloto, hacer un despertar cada cuatro épocas con las tres mejores colonias y tres elegidas al azar, sobre los mismos fallos y aciertos. Fijar antes de empezar los límites de llamadas, tokens y minutos de GPU. Incluir el coste de todas las sondas. Comparar con una rama de F1 sin despertares que conserve el mismo número de actualizaciones en el sustituto.

1. Guardar población y simulador antes del despertar. Predecir en el panel el avance y el daño por mundo. Generar en `H_g` desde el enunciado, sin maestro, con esas colonias y con la colonia apagada. Conservar máscara, coordenadas, presupuesto y semillas por intento.
2. Comparar orden previsto y real de los mundos, rescates, pérdidas de aciertos y daños que el simulador no anticipó. Medir aparte si las mismas acciones producen efectos equivalentes sobre un estado común. La coincidencia local no sustituye la generación libre.
3. Si la fidelidad cae bajo el umbral registrado, reajustar la transición con estados internos emparejados de calibración o corregir las escalas de acción. Separar ambos ajustes en brazos distintos y mantener fijo el lector para que el premio siga siendo comparable. Guardar cambios del simulador y de la colonia por separado. Repetir la medición sobre otra fracción reservada. Si mejora de forma estable, espaciar las sondas según un calendario prefijado. Si se agota el presupuesto con fidelidad insuficiente, declarar F1 inconclusa y mantener F2-A como comparación directa.
4. Volver a puntuar la población completa bajo el mismo simulador actualizado antes de continuar. El veredicto del despertar calibra el modelo y protege aciertos. El premio ordinario de F1 sigue siendo conceptual. Las trazas nuevas de calibración permanecen en ese panel.

**Transición a F2.** Sellar las poblaciones de F1 con y sin despertares. Medirlas en el huésped real antes de cualquier actualización de F2. Si se aplica un ajuste final de intensidad, guardar y comparar las versiones anterior y posterior. Registrar siempre la fuerza efectivamente medida después del último ajuste. El test no interviene en ese ajuste.

**Después de F2.** Congelar los finalistas y verificar en `H_g` sin pistas ni estados del maestro. Separar cosecha y confirmación de zonas en entrenamiento de la evaluación independiente. Confirmar el mapa antes de entrenar LoRA. Tras aceptar un nuevo huésped, renovar el banco y recalibrar las colonias para la siguiente vuelta.

### 4.4 El sueño profundo · De un dominio a varios

**Tras F2 se avanza por etapas de consolidación.** Son independientes de las dos fases de ES del sueño. El coste estimado es de 24 minutos por LoRA con todos los dominios.

| Etapa LoRA | Qué se entrena | Qué se decide | Coste estimado de entrenamiento |
|---|---|---|---:|
| **1 · Un dominio** | Un solo LoRA sobre GSM8K | Si entrenar donde dicen las colonias daña menos | 7 min por LoRA. Cuatro brazos y dos semillas, 1 hora |
| **2 · Mezclas de LoRA** | Nada nuevo al principio: los cuatro expertos de `mole_gen1_scaled` | Si la ES encuentra una mezcla fija mejor que la búsqueda al azar | 0 |
| **3 · Varios dominios** | Las variantes A, B, C y D, con grupos que surgen solos | Cómo repartir el aprendizaje | 24 min por LoRA completo |

Una etapa de consolidación empieza cuando la anterior ha dado resultado. **GSM8K va primero** porque tiene 424 pares propios, es barato, dispone de 1.619 preguntas de control (819 normales y 800 simbólicas) y Gen 1 no consiguió ahí una mejora clara: +11 (+40/−29) en las normales y +6 (+40/−34) en las simbólicas. Los minutos se estiman por el número de tokens y se confirman en el primer entrenamiento.

**Etapa LoRA 1, cuatro brazos** con los mismos datos, parámetros y orden:

| Brazo | Dónde aprende el LoRA |
|---|---|
| Completo | En todas las zonas, como Gen 1 |
| **Colonias** | Solo en los grupos de zonas que eligieron las colonias |
| Azar | En grupos al azar, con el mismo reparto por capas y la misma capacidad |
| Gradiente | En las zonas que indica el gradiente, sin ES. Dice si las colonias aportan algo sobre un método barato |

Las anclas de aciertos siguen siendo de todos los dominios, porque entrenar con uno solo ya provocó olvidos en V3. El brazo ganador se comprueba además en los demás dominios antes de aceptarlo.

El resto de §4.4 describe las etapas 2 y 3. Las reglas de datos, pérdida, mapa y fusión valen también para la etapa LoRA 1.

Cada vuelta parte de una copia inmutable del huésped aceptado `H_g`. Todos los adaptadores de esa vuelta se entrenan sobre esa misma versión. Solo se hereda un huésped fusionado que haya pasado los controles. Los adaptadores y sus mapas se archivan para poder reproducir o revertir la vuelta.

Los rescates descubiertos con guía conceptual entran en A–D únicamente mediante la respuesta que generó el propio huésped con la colonia sin maestro y que aceptó el verificador real en entrenamiento. Conservar su procedencia y el fallo hermano para `lcp`. Fijar exactamente el mismo banco de rescates en las cuatro variantes. Evaluar por separado cuánto de esa capacidad queda en el huésped fusionado con colonia apagada. La ES de mezclas de LoRA sigue usando los criterios de §4.4.2.

**Dos preguntas independientes.** ¿Ayuda separar lo común de lo especializado con el mismo presupuesto de parámetros? Una vez entrenados los adaptadores, ¿ES encuentra una mezcla mejor que la fuerza fija, un ajuste global o la búsqueda aleatoria? E3a responde a la primera y E3b a la segunda. D es la hipótesis preferida y puede perder.

| Variante | Qué se entrena | Qué se evalúa conjuntamente en cada pregunta |
|---|---|---|
| **A · Generalista** | Un LoRA multidominio en todas las capas, como Gen 1 | La actualización completa |
| **B · Generalista con mapa** | Un LoRA multidominio que concentra su capacidad MLP en los grupos de zonas elegidos por las colonias | Una actualización localizada |
| **C · Especialistas** | Un LoRA independiente por grupo de rescates, sin mapa de colonias | La suma de los especialistas |
| **D · Compartido y especialistas con mapa** | Un LoRA común y un especialista por grupo, que concentra sus cambios MLP donde las colonias rescataron ese grupo | La suma del común y los especialistas |

**Grupos sin etiquetas.** Nadie asigna dominios a los especialistas. Cada rescate lleva la huella de las zonas con las que las colonias lo consiguieron. Los rescates con huellas parecidas empiezan en el mismo especialista. Durante el entrenamiento los especialistas compiten: cada rescate pasa al que mejor lo explica, con un tope de tamaño para que uno no se quede con todo. Un especialista que se queda casi vacío desaparece, así que el número de grupos también sale de los datos, con un máximo de cuatro. Gen 1 ya mostró que ocurre: sus cuatro expertos se separaron solos en dos de matemáticas, uno de cálculo y código, y uno de conocimiento.

El nombre de cada tarea se usa solo para publicar resultados y vigilar daños. Nunca entra en el entrenamiento, en el premio de la ES ni en la respuesta. En la selección final solo actúa como freno, para descartar una receta que dañe una tarea. En inferencia todas las preguntas atraviesan exactamente la misma mezcla. La salvaguarda C se denomina `C_seg` en E3 para distinguirla de la variante C.

**Datos y entrenamiento.** Usar las mismas trazas verificadas, fallos hermanos, anclas de aciertos, orden de ejemplos y límite de tokens en los cuatro brazos. Conservar la receta del primer punto de control de Gen 1, una época, pérdida sobre la traza correcta con pesos 0,5 antes de `lcp` y 1,5 desde la bifurcación, más KL de peso 1 sobre aciertos del huésped. El fallo localiza la bifurcación y nunca es el texto objetivo. Mantener `alpha/r = 2` en cada factor LoRA. Las fuerzas de mezcla se aplican después de ese escalado.

En A y B cada ejemplo actualiza el generalista. En C actualiza únicamente a su especialista. En D activa juntos el común y el especialista correspondiente y actualiza ambos con una sola pérdida. El común ve todos los ejemplos una vez. Los especialistas ven solo los de su grupo. La KL sobre anclas se calcula con la composición completa que se servirá, inicialmente a fuerza 0,75, y permite corregir interferencias en todos los componentes activos de esa composición. Registrar por separado qué ramas reciben gradiente de la tarea y de la KL. No duplicar las pasadas de los ejemplos para entrenar el común.

#### 4.4.1 Cómo se reparten las zonas y el presupuesto

**Mapa de entrenamiento.** Sale de las colonias, no de una medición aparte capa por capa. Se estima solo con datos de entrenamiento:

1. En F1, cada individuo recibe su mérito por zona: cuánto acerca los fallos a la traza correcta y cuánto altera los aciertos.
2. Se conservan las zonas en las que coinciden varios mundos con semillas distintas más de lo esperable por azar.
3. Las campeonas de F2 confirman esas zonas en el huésped real en el banco de entrenamiento, con y sin la intervención en las mismas preguntas.
4. El mapa se congela antes de entrenar.

**La unidad es el grupo de zonas que forman las colonias,** en cualquier capa y de cualquier tamaño. No se redondea a capas enteras. Medir la ayuda capa por capa con aciertos reales sería además muy ruidoso: en una simulación con 50 preguntas por capa se acierta el 64 % de las capas, cuando el azar acierta el 50 %. Una zona que ninguna colonia visitó queda sin clasificar. Saber qué se puede apagar no dice por sí solo dónde conviene escribir.

La primera comparación conserva atención en las 28 capas. Los parches MLP no identifican por sí mismos qué cabezas de atención modificar. Las capas 26 y 27 solo pueden entrar en un mapa por evidencia directa del huésped. En las MLP se restringen las filas de `gate_proj` y `up_proj` y las columnas de `down_proj` a las neuronas de los grupos elegidos. Verificar que la actualización fuera del soporte es cero. El mapa de entrenamiento limita qué pesos pueden cambiar. La única máscara funcional del §4.5 sigue gobernando qué se apaga durante una intervención.

**Presupuesto propuesto para Qwen2.5-1.5B.** Los siete módulos de Gen 1 son las proyecciones q, k, v y o de atención y las tres de la MLP. Cada matriz de rango r entrena `r × (entrada + salida)` escalares. La tabla es un ejemplo con tres grupos y con un mapa que ocupa la mitad de las neuronas MLP. Los rangos se recalculan según los grupos que surjan y el tamaño real del mapa, siempre con el mismo total.

| Variante | Atención en las 28 capas | MLP | Total entrenable |
|---|---|---|---:|
| A | r16 | r16 en 28 capas | 18.464.768 |
| B | r16 | cerca de r32 en los grupos elegidos | 18.464.768 |
| C | r6 + r5 + r5 | r6 + r5 + r5 en 28 capas | 18.464.768 |
| D | común r8 y especialistas r3 + r3 + r2 | común r8 en 28 capas y especialistas cerca de r6 + r6 + r4 en los grupos de cada uno | 18.464.768 |

Los mapas de D pueden solaparse. Cada actualización se cuenta y se suma una vez. El total de B y D se ajusta al más próximo posible y se publica la diferencia. Estos rangos igualan el número de parámetros, aunque cada ejemplo pueda activar cantidades distintas de trabajo. Verificar el recuento en el modelo construido, excluir parámetros congelados y publicar tokens, pasos, tiempo de GPU y memoria por brazo. Imponer el mismo techo de cómputo y medir además una comparación a tiempo igualado si los consumos difieren más de un 10 %. Si un brazo no completa la época dentro del techo, declararlo y no enfrentar su punto parcial al resto como si hubieran visto los mismos datos.

#### 4.4.2 ES decide la mezcla antes de fusionar

Esta búsqueda empieza cuando los LoRA están entrenados y congelados. Es distinta de las dos fases de ES que descubren acciones y zonas. Aquí cada mundo codifica **una receta de fusión estática**. Evaluar una receta no requiere volver a entrenar los factores ni guardar otra copia permanente del modelo.

Para cada matriz m de una zona z y adaptador i, guardar el cambio ya escalado `ΔW[i,m] = (alpha_i / r_i) × B[i,m] × A[i,m]`. Fuera del mapa entrenado vale cero. La matriz candidata se calcula siempre desde la misma base.

```text
W_candidata[m] = W_g[m] + Σ_i fuerza[i,z] × ΔW[i,m]
```

Cada fuerza toma uno de seis valores de 0 a 1,25 en pasos de 0,25. Cero excluye una contribución. Las fuerzas son independientes, sin restricción sobre su suma. ES puede conservar solo el componente común, silenciar un especialista en una zona conflictiva o combinar varios. Las decisiones son idénticas para todas las preguntas. Una puerta que consulte activaciones en vivo ya no se podría fusionar y queda fuera de este experimento.

**Resolución.** Cada adaptador tiene una fuerza por grupo de zonas de los que formaron las colonias, y una para la atención. No hay bandas de capas fijadas a mano. Se eliminan los genes sin zona. Si los genes son muchos, los genera un código semilla como el de las colonias móviles.

Por ejemplo, un mundo podría usar en un grupo de zonas 0,75 para el común, 1,00 para el primer especialista y 0 para los demás, y en otro grupo solo el común. La selección depende del rendimiento conjunto de esa receta, no de conocer el dominio de la próxima pregunta.

**Búsqueda por variante y semilla.**

1. Evaluar primero el huésped sin cambios, cada componente por separado y la suma fija a 0,75. Medir una escala global común en la rejilla anterior. En C y D probar también una fuerza por adaptador igual en todas sus zonas. Esto permite distinguir el valor de mezclar especialistas del de localizar la mezcla.
2. Empezar con una población que incluya la suma fija, el mejor ajuste global y, en D, el común solo. Completar con recetas aleatorias. Los hijos salen de mutar una o varias fuerzas y de cruzar dos recetas por grupos de zonas. **Se prueban las recetas que hagan falta.** La búsqueda sigue mientras mejore en un panel de validación que no se usa para puntuar, y para tras varias generaciones seguidas sin mejora. Con decenas de fuerzas se esperan varios cientos de recetas. No se repite ninguna ya evaluada.
3. La búsqueda al azar recibe el mismo número de recetas, preguntas, llamadas al huésped y tiempo, y arranca con la misma población. En C y D se repite el contraste con una sola fuerza por adaptador, para saber si sirve distinguir por zonas.
4. Cribar en un panel de búsqueda con trazas fijas. Calcular la ganancia media de logprobabilidad por token de las respuestas correctas rescatadas respecto a `H_g`, menos la KL media por token frente a `H_g` en los aciertos. Promediar por pregunta y no usar el nombre de la tarea. Este premio barato solo ordena candidatos. Reservar un cupo común de dos finalistas y una receta aleatoria por método para generación libre en un panel distinto.
5. En generación libre aplicar el verificador de cada tarea. Descartar recetas que pierdan algún acierto de `C_seg` o que retrocedan más de un punto porcentual neto en cualquier tarea. Entre las admisibles maximizar `(rescates − daños) / preguntas`. Desempatar por menor daño total, menor norma del cambio fusionado y huella de la receta. El huésped sin cambios siempre es elegible. Si ninguna propuesta mejora su puntuación, conservarlo.

Los tamaños, rangos, fuerzas, márgenes y topes de esta ampliación son propuestas de piloto. Deben quedar registrados antes de ver los resultados. El presupuesto de cribado forma parte del coste de la espiral.

### 4.5 Una sola máscara

Lo que la colonia apaga queda apagado igual en el sustituto y en el huésped real. No hay un recorte previo por velocidad ni una reparación privada del sustituto. Una posible aceleración se comprueba midiendo operaciones omitidas y tiempo real.

### 4.6 Fusión, herencia y marcha atrás

La comparación de consolidación se hace con colonia apagada y sin etiquetas de dominio en inferencia. Medir el sistema con colonia activa como resultado separado. Tras elegir una receta se acumulan sus cambios en FP32 sobre una copia de `H_g` y se convierte una sola vez a la precisión de servicio. No mezclar factores A y B entre especialistas, porque aparecerían productos cruzados. No encadenar fusiones parciales en BF16.

Comprobar las matrices contra la suma de referencia, el soporte, la ausencia de valores no finitos y la identidad de las dimensiones. Recargar el candidato sin módulos LoRA ni enrutador. Comparar logits, tokens y veredictos con la mezcla sin fusionar en un lote fijo. Registrar las diferencias de redondeo y repetir el filtro de aceptación sobre el artefacto exacto que se serviría. Un fallo del filtro conserva `H_g`. Si pasa E4, ese único modelo se convierte en `H_g+1`. No volver a aplicar los adaptadores ya absorbidos. Aplicar el protocolo de cambio de generación de §4.0.4 y recalibrar las colonias antes del siguiente sueño.

## 5. Pruebas y dependencias

La línea base F2-A desde cero y los controles del huésped pueden medirse desde el principio. Para atribuir una mejora a F1 se exige comprobar primero la generación autónoma y la transferencia. El protocolo de §5.T compara transferencia inicial, calibración y aprendizaje posterior. E1b y la preparación de E3 pueden comenzar por separado. El resultado completo de la espiral exige probar la transferencia de las colonias y la consolidación.

| Paso | Pregunta | Pasa si |
|---|---|---|
| **E0** | ¿Son reproducibles las acciones y se conserva la dinámica? | Separar contrato de autonomía y exactitud de la acción local, fidelidad vectorial y utilidad para selección según §5.P. Publicar las tres decisiones |
| **E1** | ¿La recompensa de F1 identifica mundos que funcionan en H? | La terna elegida entre 24 supera a la aleatoria y a la de referencia permutada en saldo real, con límite inferior del IC del 95 % positivo frente a ambas y sin exceder el límite de daños |
| **E1b** | ¿El motor móvil corregido aprende en el sustituto a apagar, y se transfiere? | En preguntas no vistas del huésped real y a igual porcentaje apagado, conserva más aciertos que zonas al azar y se acerca al mapa por gradiente. No se atribuye al sueño lo que ya se consigue solo con enunciados |
| **E1d** | ¿La colonia desbloquea fallos que el huésped no alcanza? | En preguntas 0/8, resuelve más que otra tanda igual del huésped y que una colonia aleatoria de igual fuerza. §3.6 es un antecedente sin reclasificación 0/8 |
| **M0** | ¿El puente distingue una solución correcta de un error sobre la misma pregunta? | Supera el azar con el cierre retirado en preguntas retenidas. Reconocer el enunciado no basta |
| **M1** | ¿La referencia del maestro mejora la elección de mundos? | Los mundos elegidos rescatan más fallos 0/8 en el huésped sin maestro que los elegidos sin guía y con guía permutada |
| **M2** | ¿La guía durante ES enseña una política transferible? | El beneficio persiste antes de calibrar en preguntas 0/8 nuevas y supera el control que solo usa el texto del maestro leído por el huésped |
| **E1c** | ¿El sueño enseña dónde escribir para rescatar? | En fallos no vistos, las zonas elegidas con sueños rescatan más, con igual fuerza de escritura, que las elegidas solo con enunciados y que zonas al azar. Se publica también el resultado con trazas reales |
| **E2** | ¿Evolucionar en F1 aporta? | La ES gana a una búsqueda al azar con el mismo presupuesto, en preguntas no vistas y en el huésped real |
| **E3-1** | Con un solo dominio, ¿entrenar donde dicen las colonias daña menos? | Etapa LoRA 1. el brazo de colonias pierde menos aciertos que el completo y que el azar, sin rescatar claramente menos |
| **E3a** | Con varios dominios, ¿cómo conviene distribuir la capacidad de los LoRA? | Etapa LoRA 3. comparar A, B, C y D con fusión fija. Solo atribuir una ventaja al mapa si supera también a mapas aleatorios de igual capacidad |
| **E3b** | ¿ES mejora la composición antes de fusionar? | La receta supera a la mezcla fija, al ajuste global y a la búsqueda aleatoria con los mismos adaptadores congelados. Para atribuir la mejora a las zonas debe superar también a la mezcla por adaptador |
| **E3c** | ¿El candidato fusionado conserva la mejora? | Tras guardar y recargar pasa la comprobación de §4.6 y el filtro de Gen 1, con salvaguardas por tarea |
| **E4** | ¿La espiral vuelve a subir? | Suelo por encima del huésped de partida y Pass@4 al alza sobre preguntas independientes, sin perder aciertos de `C_seg` |

- **Primer aviso sobre E1 (§3.6).** Una colonia ajustada sobre continuaciones impuestas mejora la distancia y no rescata más que una al azar. No es E1 completa, porque no se eligió entre 24 mundos y las trazas estaban fijadas. Antes de ampliar la ES hay que revisar el premio.
- **E1 es la prueba clave.** La versión de una sola bifurcación ya falló. Si toda la trayectoria tampoco elige, hay que revisar cómo se definen los conceptos o la referencia antes de ampliar la ES de F1.
- **E1b no depende de E1.** Es la prueba más barata del motor, porque ya se sabe que la señal existe y hay referencias que alcanzar con el 20 % apagado: 78 de 138 solo con enunciados y 96 con seis trazas reales.
- **E1c decide el papel del sueño** y va antes de entrenar. Puede empezar con zonas elegidas por gradiente, sin esperar a la ES.
- **M0 puede prepararse en paralelo con E0.** M1 exige M0 y las condiciones de entrada al ensayo de selección de §5.P. M2 exige M1 y una búsqueda por ES que ya haya pasado los controles de E2. Si el maestro falla, la espiral con referencias propias continúa. Si E1 falla, M1 puede medir si una referencia externa corrige ese fallo antes de reformular E1 y repetir E2.
- **Orden de E3:** E3-1 con un dominio, E3b con los cuatro expertos ya entrenados, y por último E3a con varios dominios. Los expertos de `mole_gen1_scaled` se entrenaron con enrutador y sobre el huésped de Gen 1, así que esa primera E3b usa ese huésped de partida y solo prueba la búsqueda, no la arquitectura.
- **E3-1 puede ensayar su mecánica y su coste antes de E2** con datos de Gen 1. Para atribuir la mejora a las colonias hacen falta mapas que midan ayuda y daño en datos separados. Un mapa retrospectivo de V6 solo sirve de piloto.
- E1 usa solo preguntas de evolución. E3c usa el filtro histórico de 3.650 preguntas. Las 4.391 ya usadas en varias generaciones son un control de regresión. E4 requiere preguntas nuevas.
- Siempre se publican rescates y pérdidas por separado, con dos semillas de entrenamiento como mínimo.

### 5.P Experimentos del predictor y selección de mundos

**Pregunta central.** ¿Qué estado y qué horizonte permiten elegir colonias que mejoren el huésped real con menos trabajo total? Se prueban por separado captura, fidelidad local, predicción temporal, selección y transferencia. Las cifras de tamaño son propuestas de piloto. Registrar antes de ejecutar las tolerancias por precisión, criterio de parada, número de mundos, máxima pérdida aceptable en aciertos y techos de GPU y memoria.

**Diseño por etapas.** Empezar con 32 enunciados de ajuste, 12 de desarrollo y 12 de diagnóstico, sin compartir preguntas. El primer lote solo prueba la mecánica y estima costes. Usar una semilla para esa comprobación. Seleccionar en desarrollo una configuración antes de abrir un panel independiente de tamaño fijado según las discrepancias observadas. Evitar el producto cartesiano de todas las variantes. Mantener F2-A disponible desde el inicio.

| Prueba | Comparación | Medida y decisión |
|---|---|---|
| P0 · Captura | Mismas peticiones y azar con captura apagada, activa y activa con ajuste asíncrono | Exigir los mismos resultados dentro de la tolerancia de reproducibilidad registrada. Comprobar alineación de estados, máscara de fin y ausencia de cruces entre peticiones. Si se excede el presupuesto de servicio, bajar la frecuencia de captura o mantenerla fuera de producción |
| E0-A · Acción instantánea | Clonar exactamente estado, memoria y azar. Aplicar en ambos motores cada operador individual, acción nula y combinaciones a la misma entrada, sin salto aprendido | Comprobar destinos, magnitud, signo, máscara y ausencia de escritura exterior. K = 1 debe coincidir con H dentro del error numérico de dos réplicas de H. Si falla, detener la prueba de transferencia y corregir el motor |
| E0-B · Tiempo | K = 1, 2, 4, 8 y 16 tokens, primero con estado real común y después desde el enunciado durante 1, 4 y 16 saltos autónomos | Medir error por componente, sensibilidad, deriva, EOS, diversidad y tiempo. Comparar además a los mismos 16, 64 y 128 tokens equivalentes para aislar el efecto de K. Contar finales tempranos y publicar cuántas parejas siguen vivas |
| E0-C · Estado suficiente | Control histórico con conceptos realimentados, frente a estados internos de 128, 384, 768 y 1.536 valores, y después residuales de varias capas con KV exacta, resumida y sin memoria | Mantener P fijo en todas las variantes nuevas. Igualar los datos y registrar capacidad, coste y velocidad. Una compresión interna de 128 valores se entrena para dinámica y tiene interfaz separada del concepto de premio |
| E0-D · Acciones inéditas | Entrenar con acciones simples. Retener destinos, escalas, combinaciones y genomas completos, incluidas colonias evolucionadas. Separar impulso, actuación persistente y política reactiva | Comparar el efecto estimado con el observado en cada familia, en aciertos y fallos. Si solo funciona en acciones vistas, restringir el alcance declarado y ampliar las sondas antes de escalar |
| P1 · Valor del tráfico | Igual presupuesto de predicción con tráfico natural completo, solo aciertos, tráfico más sondas emparejadas y tráfico más sondas de colonias evolucionadas | Comparar con persistencia del estado y con el piloto de §3.7. Igualar transiciones y publicar además la comparación a igual tiempo de GPU. Identificar qué mejora proviene del tráfico y cuál exige llamadas reales adicionales |
| P2 · Distribución | Predictor determinista y estocástico, con el mismo conjunto de prefijos y varias muestras de H por prefijo | Medir error de la media, dispersión, cobertura de intervalos y distancia entre distribuciones de estados. Comparar diversidad útil y aciertos reales de las colonias elegidas. Detectar colapso al promedio y ruido sin efecto útil |
| P3 · Actualización | En una segunda ventana temporal o generación, comparar predictor congelado, adaptado y nuevo | Medir cuánto tráfico y tiempo se necesitan para recuperar fidelidad y selección. Si empeora el panel reservado o suben los daños, conservar la versión anterior compatible con el mismo H |

**Cómo medir el efecto.** En cada pregunta y mundo, calcular el cambio respecto a la rama apagada en cada motor. Comparar cambios del mismo componente y horizonte en coordenadas comunes. Informar por separado norma, error relativo, dirección, correlación centrada entre mundos dentro de cada pregunta y proporción de intervenciones sin señal por encima del ruido de réplica. Una correlación indefinida por varianza nula se declara sin señal. No mezclar resultados de prefijo impuesto con generación libre. Comparar también contra la proyección directa de V6 con las mismas acciones. Repetir el diagnóstico histórico sobre las lecturas de recompensa únicamente en el evaluador.

**Dos decisiones separadas.** Conservar el umbral histórico de 0,7 y la superioridad sobre proyección directa para declarar fidelidad vectorial en los horizontes evaluados. El piloto de §3.7 sigue suspendido. Para esta revisión se propone además permitir un ensayo E1 acotado cuando E0-A y la autonomía pasen y la correlación de rangos entre premio y saldo real sea positiva en dos lotes independientes de mundos de desarrollo, sin exceder el límite de daños, aunque la fidelidad vectorial sea parcial. Declararlo antes de observar los nuevos resultados. Si solo se supera E1, la conclusión se limita a utilidad para seleccionar mundos. Se prohíbe llamar a eso reproducción fiel del estado.

#### E1 · ¿Se eligen las colonias que realmente convienen?

1. Fijar 24 mundos inéditos con acciones diversas y el mismo presupuesto por mundo. Congelar el predictor y las referencias de entrenamiento. Ordenar los mismos mundos por premio de F1, referencia permutada, solo enunciado y azar. Para medir el aporte del predictor, repetir con el control histórico y las variantes de tráfico seleccionadas en desarrollo. Sellar tres mundos globales por criterio.
2. En un panel separado de preguntas de evolución, ejecutar **los 24 mundos** en H desde cero, sin maestro, con los mismos índices e intensidades, verificación real y semillas nuevas emparejadas. Incluir H sin colonia. Registrar por mundo rescates, daños, tasa de acierto y coste. Si el presupuesto solo alcanza para las ternas, publicar su comparación y dejar sin estimar la correlación global y la mejor terna posible.
3. Medir correlación de rangos de Spearman con empates, coincidencia entre las tres mejores, distancia al rendimiento de la mejor terna real y ganancia neta frente a controles. El máximo observado en ese panel es descriptivo y no elige la población posterior. La prueba principal es la ventaja de la terna sellada en preguntas nuevas, por encima de azar y referencia permutada, sin exceder el límite de daños. Comparar también con el control de enunciado para atribuir aportación al sueño.
4. Si hay selección útil, pasar a E2 y después a T1–T3. Si la distancia interna mejora y la selección falla, revisar la recompensa y la información disponible para las acciones antes de ampliar ES. Si las colonias solo funcionan tras recalibración, atribuir el resultado al proceso combinado.

**Estadística y coste.** Para la confirmación, usar las reglas emparejadas de §5.T. Remuestrear preguntas completas con todos sus mundos, intentos y brazos. Repetir con semillas independientes de mundos y entrenamiento. Publicar los resultados por semilla y no inferir estabilidad de la evolución de un solo lote. Contabilizar por separado el coste de evaluar todos los mundos para investigación y el coste operativo de seleccionar y despertar solo finalistas.

### 5.T Transferencia de F1 a F2 frente a evolución directa sobre el huésped

**Hipótesis.** Preentrenar la colonia en el sueño podría aumentar los rescates iniciales o reducir la cantidad de evaluaciones reales necesarias para aprender. Medir ambas posibilidades por separado. F2-A es la referencia para comparar los motores B y C, y la ES desde cero en A es la referencia para atribuir beneficios a F1.

**Antes de gastar GPU.** Congelar por identificador y huella del enunciado, agrupando variantes, los bancos de tráfico y ajuste del predictor temporal, ajuste del puente, F1, calibración, búsqueda F2, selección y prueba independiente. El panel de prueba incluye fallos 0/8 y aciertos de control ajenos a todo ajuste, al maestro y a la selección. Los ocho intentos de clasificación quedan excluidos del resultado. Registrar otra cohorte para medir sobre preguntas ya practicadas. Mantener el panel final cerrado hasta sellar todos los candidatos y puntos de medida.

| Brazo | Estado inicial | Qué se hace en F2 |
|---|---|---|
| H | Huésped sin colonia | Repetir muestreo normal con semillas nuevas |
| R | Colonias aleatorias de fuerza comparable | Generar en H sin aprendizaje. Comparar además con búsqueda aleatoria de igual presupuesto |
| A0 | Fundadoras originales, sin F1 | Evolucionar directamente sobre H con el verificador real desde el primer intento |
| A1 | Colonias de F1 sin despertares | Medir congeladas y continuar la misma ES de A0 sobre H |
| A1-natural | F1 sin despertares con predictor ajustado exclusivamente con tráfico natural | Comparar con A1 usando las mismas fundadoras y ES. En este contraste A1 añade las sondas emparejadas y A2 usa el mismo predictor inicial que A1 |
| A2 | Colonias de F1 con despertares | Medir congeladas y continuar la misma ES de A0 sobre H |
| B y C | Copias exactas de la misma población que A1 o A2, elegida antes del contraste | Repetir con los motores de §4.1.2 y evaluar siempre en H |

1. **T0 · Mecánica y coste.** Con pocas preguntas de desarrollo y sin entrenar, verificar que una misma intervención tiene los mismos destinos, que el apagado es reversible y que la colonia apagada reproduce H. Medir el coste por intento completo de A antes de fijar la población, los presupuestos y el tamaño de confirmación. Si B o C no son viables, seguir con A.
2. **T1 · Transferencia inmediata.** En el punto cero de F2 ejecutar en H las poblaciones congeladas de A1, A1-natural y A2, las fundadoras, R y H. Usar idéntico número de mundos y de intentos totales por pregunta para las colonias, con el mismo total de intentos para H. Para atribuir transferencia inmediata a F1 exigir que A1 supere a fundadoras y R en cobertura, con límite inferior del IC emparejado del 95 % positivo frente a ambos y dentro del límite de daño. Comparar además con H. Contrastar A1 con A1-natural para aislar el aporte de las sondas. A2 frente a A1 aísla el aporte adicional de calibrar. Si solo mejora A2, atribuir el efecto al proceso combinado.
3. **T2 · Aprendizaje en el huésped real.** Comparar A1 y A2 con A0 a igual presupuesto de intentos reales de F2. Usar los mismos fundadores de origen, tamaño de población, operadores de ES, preguntas, límites y semillas emparejadas por pregunta e intento. Guardar colonias al 0, 25, 50 y 100 % del presupuesto. Fijar en desarrollo una meta de cobertura y un límite de daños. Medir cuántas evaluaciones reales necesita cada brazo para alcanzar la meta en selección y confirmar el punto sellado en prueba. Informar «meta no alcanzada» cuando corresponda. Comparar también a igual tiempo total de GPU, cargando a F1 el banco, maestro, captura, ajuste temporal, sondas, simulación y todos los despertares. Publicar el coste inicial y el amortizado por separado.
4. **T3 · ¿Compensa aproximar F2?** Con la misma inicialización comparar B y C frente a A primero a igual tiempo total y después a igual número de llamadas reales cuando corresponda. Incluir cribado, decodificación, verificación y reevaluación. Medir la concordancia entre el orden de mundos previsto y el real, los rescates por minuto y los daños. Una ventaja observada solo en el sustituto deja la transferencia pendiente. Mantener A si las aproximaciones no ofrecen una ventaja demostrable.

**Medida primaria y decisión.** Para el piloto usar ocho intentos nuevos por pregunta y brazo al evaluar cada punto congelado. Medir la proporción de preguntas 0/8 con al menos una solución verificada en H y publicar también tasa por intento, ganancias y pérdidas emparejadas, daño greedy sobre aciertos actuales y coste. Fijar de antemano el límite de daño permitido y proteger `C_seg`. Empezar con una semilla solo para mecánica y coste. Para confirmar usar al menos dos semillas de evolución y 10.000 remuestreos emparejados de preguntas, manteniendo juntos intentos y brazos. Publicar también cada semilla.

La comparación principal de T2 es A1 frente a A0 al presupuesto final prefijado. Exigir límite inferior del IC del 95 % positivo en cobertura, sin exceder el límite de daños, para declarar ventaja a igual presupuesto. Para declarar ahorro exigir alcanzar la misma meta confirmada con menos llamadas y cuantificar por separado si baja el tiempo total. Para declarar que se desbloquean preguntas exigir además E1d frente a H y R. Si falta precisión, declarar el resultado inconcluso. Una mejora inicial, una reducción de llamadas y una aceleración total son conclusiones independientes.

### 5.0 Rama del maestro · ¿Se aprende algo que el huésped no conseguía por sí solo?

**M0 · Filtro barato.** Reutilizar primero pares de activaciones compatibles. Reservar al menos 24 preguntas con una solución y un error propios para medir el puente, fuera de su ajuste y de la búsqueda. En cada pregunta el maestro lee una tercera solución verificada distinta de ambas continuaciones. Comparar si la referencia proyectada coloca la solución propia por delante del error del huésped, igualando formato y longitud y ocultando el cierre en los tres textos. Contar empates como medio punto. Pasar si el límite inferior del intervalo emparejado del 95 % por pregunta supera 0,50. Si solo se dispone del mismo texto leído dos veces, medir recuperación de parejas como diagnóstico y dejar M0 pendiente.

**M1 · Selección sin entrenar una colonia nueva.** Empezar con 24 preguntas 0/8 de entrenamiento, estratificadas por tarea según disponibilidad, hasta 96 generaciones del maestro y 24 mundos congelados comunes a todos los brazos. Medir cobertura y coste antes de ampliar. Si menos de 12 preguntas tienen una referencia utilizable, detener el piloto e informar del rendimiento del maestro. Comparar estos cuatro criterios sobre los mismos mundos.

| Brazo | Señal que recibe el evaluador en los fallos 0/8 | Qué aísla |
|---|---|---|
| M− | Empate en ese estrato, manteniendo las otras señales de REM | Aprendizaje ya disponible sin guía externa |
| M↔ | Referencia de otra pregunta emparejada, restando una segunda referencia ajena distinta | Efecto genérico del tema, estilo y longitud |
| Mtexto | Hacer que el huésped lea la solución del maestro y extraer los conceptos del propio huésped con la misma regla de contraste | Valor del texto correcto sin las activaciones internas del maestro |
| Mvector | Referencia del propio maestro proyectada con el puente y contraste de §4.1.1 | Valor añadido de la representación interna del modelo mayor |

Elegir tres mundos globales por brazo usando solo entrenamiento. Guardar la elección antes de abrir un panel separado de al menos 12 preguntas 0/8, sin consultar al maestro sobre ellas. Generar en H con los tres mundos, con tres mundos aleatorios de igual fuerza y con la colonia apagada. Reutilizar ejecuciones idénticas. La medida primaria es la media de aciertos de los tres mundos por pregunta. Publicar también cobertura de la terna, daños en aciertos de control y coste total. La primera tanda sirve para descartar una señal invertida o plana. Si queda indicio positivo, fijar el tamaño de un panel independiente según los desacuerdos observados y el presupuesto antes de abrirlo. Exigir ventaja con intervalo emparejado del 95 % por encima de cero frente a M− y M↔ para pasar M1. Si no alcanza el presupuesto, informar «inconcluso».

**M2 · Transferencia de aprendizaje.** Repetir los cuatro brazos durante toda la ES de F1 con idénticos fundadores, preguntas, número de mundos, mutaciones propuestas por el mismo mecanismo, semillas y llamadas reales. Los padres pueden diferir por el premio. Añadir búsqueda aleatoria con el premio Mvector. Usar primero F1 sin despertares para medir transferencia pura. En una comparación separada medir el efecto de los despertares con igual presupuesto entre brazos. Sellar las campeonas y evaluarlas en otro panel 0/8 nunca usado por el puente, el maestro, el simulador ni la selección. Los ocho intentos que definen el estrato se excluyen del resultado y se usan semillas nuevas para la evaluación de todos los brazos. Mantener el mismo presupuesto por pregunta e incluir una repetición del muestreo normal de H.

Comparar Mvector en orden con M−, M↔, Mtexto y búsqueda aleatoria. Exigir ganancia neta con límite inferior del 95 % positivo en cada contraste emparejado por pregunta, sin perder aciertos de la salvaguarda. Informar el coste del maestro, del puente, de la búsqueda y de la verificación por separado y comparar además con muestreo de H a igual tiempo de GPU. Si Mtexto empata o gana, investigar la vía más barata sin atribuir la mejora a los vectores del maestro. Si la mejora solo llega después de calibrar, registrar una ventaja de inicialización. Si desaparece al quitar la colonia tras la fusión, la política se transfirió a la colonia pero la consolidación sigue pendiente.

### 5.1 E3-1 y E3a · Un dominio y después cuatro variantes

**E3-1, primer dominio.** Cuatro brazos sobre GSM8K (§4.4), con dos semillas. Se cuentan rescates y pérdidas generando en las 1.619 preguntas de control, y el ganador se comprueba en los demás dominios. Esas preguntas ya se usaron en generaciones anteriores: sirven para comparar brazos, y la confirmación necesita preguntas inéditas. Con los cambios de veredicto de Gen 1 en estas preguntas (+80/−63), una diferencia neta fiable ronda las 34 preguntas, unos 2 puntos. Una diferencia menor se declara inconclusa.

La rama del maestro (§5.0) tiene casi todas sus candidatas en MATH500 y solo 17 en GSM8K. MATH500 sería el segundo dominio.

**Todo lo que sigue corresponde a E3a, con varios dominios.**

**Separación de datos.** Antes de entrenar, congelar seis conjuntos por identificador y huella del enunciado normalizado, manteniendo juntas variantes de una misma pregunta. Se usan para entrenamiento y mapas, cribado de recetas, selección por generación libre, comparación independiente de E3a/E3b, filtro histórico E3c y confirmación E4. Comprobar solapamientos con los datos de todas las generaciones. Si el filtro histórico contiene preguntas ya usadas, informar del solapamiento y tratarlo solo como prueba de regresión. Ninguna clave de evaluación entra en el generador. El panel de comparación se abre una sola vez con todos los candidatos congelados.

**Primer piloto.** Empezar con 36 rescates y 36 aciertos de entrenamiento y una semilla para comprobar dimensiones, aplicación de máscaras, coste y fusión. Usar material distinto para probar el cribado. Este ensayo no elige arquitectura. Medir el coste por receta, por entrenamiento y por respuesta completa. Antes de pasar a dos semillas (101 y 202), fijar el máximo de minutos de GPU por brazo, los tamaños definitivos de los paneles y la diferencia mínima que se quiere detectar. Si el coste proyectado supera el techo, detenerse antes de entrenar todas las variantes.

**Comparación principal.** En cada semilla entrenar A, B, C y D desde el mismo `H_g`. Medir la mezcla fija a 0,75 en todos los componentes, sin aplicar todavía la mezcla elegida por ES. Añadir B con grupos de zonas al azar y D con los mapas intercambiados entre especialistas, manteniendo el tamaño, el reparto por capas, el rango y el número de parámetros. Usar las mismas preguntas, orden de lote, límites de generación y verificadores en todos los brazos.

| Contraste | Qué permite concluir |
|---|---|
| B frente a A y B aleatoria | Si concentrar capacidad en las zonas elegidas reduce daño sin perder rescates |
| C frente a A | Si separar grupos de rescates ayuda al fusionarlos, a igual presupuesto total |
| D frente a A, B y C | Si el conjunto de aprendizaje común y especialización localizada mejora las otras arquitecturas |
| D frente a D permutada | Qué aporta la ubicación elegida por las colonias manteniendo la misma arquitectura |

**Interferencia.** En C y D evaluar cada especialista solo, la suma completa y la suma retirando un especialista cada vez. En D medir también el común solo. En cada tarea publicar los aciertos ganados y perdidos al añadir cada componente. Si matemáticas gana en solitario y pierde al añadir código, la tabla debe mostrar esa interacción. Sin el control permutado no se atribuye al mapa una ventaja de D sobre C, porque también cambia la parte compartida.

### 5.2 E3b · Qué aporta la búsqueda evolutiva

Aplicar §4.4.2 a los mismos pesos guardados en E3a. No reentrenar por receta. Registrar por variante la suma fija, mejor fuerza global, mezcla por adaptador cuando proceda, búsqueda aleatoria por grupos de zonas y ES por grupos de zonas. Incluir A y B en ese ajuste para que la flexibilidad de ES esté disponible también para el generalista. Reservar la misma cantidad de generación real para ES y azar. Publicar evaluaciones únicas, recetas reutilizadas y tiempo total. Ejecutar E3b antes de abrir el panel independiente de E3a. De este modo una suma fija perjudicial no elimina prematuramente a unos especialistas que podrían cooperar con otras fuerzas.

Antes de abrir la comparación independiente, cada método deja una receta elegida en selección. Se sella también un único candidato a promoción entre las cuatro arquitecturas y sus métodos de mezcla, con las reglas del §4.4.2. Elegir para promoción la semilla con mejor puntuación de selección y publicar las dos. Si el candidato falla al comparar, no probar sucesivamente los demás sobre el mismo panel.

**Medida primaria.** Diferencia emparejada de acierto neto frente a `H_g` sobre todas las preguntas, con el mismo peso para cada una. Por pregunta un rescate vale +1, un daño −1 y un empate 0. Publicar también ganancias y pérdidas por tarea, longitud, coste y por separado el rendimiento de código. Calcular intervalos mediante 10.000 remuestreos de preguntas dentro de cada tarea, manteniendo juntos los brazos y promediando antes las semillas de entrenamiento. Informar los resultados por semilla para detectar inestabilidad.

**Regla de decisión propuesta.** Para el candidato preseleccionado exigir ventaja neta sobre `H_g` con límite inferior del intervalo del 95 % mayor que cero, cero pérdidas de `C_seg` y caída neta máxima de un punto porcentual por tarea. Para afirmar que el mapa reduce daño, exigir menos pérdidas y una caída de la tasa de rescate de como máximo un punto frente a los dos controles de mapa. Para declarar que ES aporta, comparar en orden con azar, fuerza global y suma fija dentro de la misma variante. Exigir el límite inferior positivo en cada paso y detener la afirmación de superioridad en el primer contraste inconcluso. El valor de distinguir por zonas se comprueba después frente a la mezcla por adaptador en C y D. Publicar el resto de comparaciones como exploratorias. Si gana una receta sencilla, puede avanzar por sus propios méritos sin atribuir la mejora a ES.

### 5.3 E3c y E4 · Qué se incorpora a la generación siguiente

1. **E3c.** Comparar la receta elegida y el huésped de partida con el [filtro de Gen 1](runs/v4-spiral-gen1/crucible_refine_report.txt). Sobre los siete dominios exigir saldo positivo, prueba de McNemar bilateral con p < 0,01 y al menos 1,35 rescates por pérdida. Si no hay pérdidas, exigir rescates positivos. Mantener todas las respuestas correctas de las 250 preguntas de `C_seg` y el límite de caída por tarea. Verificar de nuevo el candidato ya fusionado y recargado. Si falla, descartar la copia.
2. **E4.** Comparar el único candidato superviviente con `H_g` sobre preguntas inéditas. Medir greedy y Pass@4 con las mismas preguntas, cuatro semillas de muestreo emparejadas, temperatura 0,75, top-p 0,95 y límites idénticos por tarea. Incluir programación y ejecutar sus pruebas. Exigir mejora emparejada con límite inferior del 95 % positivo en ambas métricas, primero greedy y después Pass@4, además de las salvaguardas. Si solo sube greedy, registrar «mejor suelo, techo sin confirmar» y mantener el padre como referencia de la espiral.
3. **Vuelta siguiente.** Repetir sobre el nuevo huésped aceptado y comparar tanto con el padre inmediato como con el huésped inicial. Publicar pérdidas acumuladas por dominio para detectar olvido aunque la media global siga subiendo. Los nuevos LoRA se entrenan sobre la versión aceptada. Nunca sumar otra vez un cambio ya incorporado.

## 6. Riesgos

| Riesgo | Cómo se detecta |
|---|---|
| El concepto de premio vuelve a ser la entrada del generador | Desconectar P y permutar sus salidas y las referencias. Exigir identidad del recorrido para genoma y azar fijos |
| El tráfico revela la respuesta futura o contamina la evaluación | Particionar antes de generar, verificar fronteras y excluir peticiones emparentadas de los paneles reservados |
| Se aplica dos veces una acción o se omite la memoria KV | Comparar K = 1 con el paso real, comprobar posiciones y evaluar memoria exacta frente a resumida |
| Se aprende el tema pero no el efecto de actuar | Contrastar cambios emparejados, orden de mundos y transferencia real por familia de acciones |
| La captura ralentiza producción o mezcla generaciones | P0 y P3, límites de carga, muestreo y búfer por versión |
| La distancia premia parecerse, no razonar | Referencia ajena en E1 y veredicto real |
| La colonia mejora el medidor de conceptos sin ventaja de acierto demostrada (§3.6) | Medir en los despertares la preferencia relativa, el token ganador y los veredictos de generación libre |
| El puente reconoce vocabulario, formato o respuesta final | M0 dentro de la misma pregunta, sin cierre, y controles M↔ y Mtexto |
| El 0/8 se resuelve simplemente con más intentos | Repetir muestreo del huésped con semillas nuevas e igual presupuesto. Publicar también coste por rescate |
| La colonia depende del maestro o memoriza las preguntas guiadas | Evaluar antes de calibrar en un panel que el maestro nunca procesó y repetir tras fusionar sin colonia |
| El rescate es solo volver a tirar los dados | Perturbación al azar de igual fuerza en todas las pruebas |
| La colonia apaga mucho en preguntas fáciles y parece buena | Comparar solo dentro de la misma pregunta |
| Menos zonas pero respuestas más largas | El esfuerzo cuenta los tokens |
| Las zonas útiles y las dañinas son las mismas | E3-1. En §3.2, 48 de 56 zonas ayudaban a los rescates y solo 9 dañaban los aciertos en primera aproximación |
| El sueño no aporta nada sobre el enunciado, como en el apagado | E1c, con el control de solo enunciado |
| Entrenar un solo dominio provoca olvido en los demás | Anclas de todos los dominios y comprobación del ganador en todos |
| El especialista mejora solo y perjudica al fusionar | Matriz de interferencia de E3a y retirada individual de cada LoRA |
| ES gana por probar más recetas o memorizar el filtro | Igual presupuesto frente al azar, panel independiente y receta sellada antes de E3c |
| La mejora procede de más parámetros o más cómputo | Conteo de factores efectivos, tokens procesados y control a tiempo igualado |
| La fusión pierde la mejora o aplica dos veces un cambio | Comparación con la mezcla en memoria, huella del padre y recarga del modelo final sin adaptadores |
| Una solución distinta de la conocida se castiga | Usar todas las trazas correctas de la pregunta y quedarse con la más cercana |

## 7. Archivos

- Distancia: `runs/v7-generative-dream/distance_same_graph.json`, con `diagnostics/dist.py` y `diagnostics/distgen.py`.
- Zonas de la LoRA: `runs/v7-generative-dream/lora_zones.json`, con `diagnostics/lorazones.py`.
- Apagado: `runs/v7-generative-dream/effort_zones.json` y `effort_zones_2.json`, con `diagnostics/effort.py` y `diagnostics/effort2.py`.
- Motor móvil: `diagnostics/engine.py`.
- Origen de la coordenada de apagado: `runs/v7-generative-dream/zone_transfer.json` y `zone_transfer_controls.json`, con `diagnostics/transfer.py` y `diagnostics/controls.py`.
- Coste de más individuos: `diagnostics/crowd2.py`. La medida anterior, `crowd.py`, usaba el motor de V6 sin optimizar.
- Primera iteración (§3.6): motor en `lib/python/colony_world/v3/procedural_colony.py` y `procedural_kernels.py`, comprobaciones en `lib/python/tests/test_procedural_colony.py`, ensayo en `lib/python/colony_world/tools/spiral_i1_reach.py`. Datos, colonias y resultados en `runs/spiral-graph/iter1/`.
- [Revisión externa](REVISION-SPEC-ESPIRAL-SUENO-EN-GRAFO.md) incorporada en §§3, 4.1, 4.3 y 5.
- Antecedentes del maestro en [distancia de V3](lib/python/colony_world/tools/v3_teacher_distance.py), [puente conceptual](lib/python/colony_world/v3/concept_bridge_retina.py) y [alineación entre modelos de V4](lib/python/colony_world/tools/v4_gen2_qwen3_teacher.py). El brazo de pistas textuales de V4 es un antecedente separado.
- Artefactos propuestos en `runs/spiral-graph/gen_<g>/teacher/`. Guardar huellas de ambos modelos y textos, paneles, ocho intentos de clasificación, cobertura, veredictos del maestro, capas, proyecciones, referencias por bloque, permutaciones de control, premios por mundo, finalistas sellados y resultados antes y después de retirar las ayudas.
- Referencia de consolidación y fusión de Gen 1 en [v4_spiral_gen1.py](lib/python/colony_world/tools/v4_spiral_gen1.py) y [registro de entrenamiento](runs/v4-spiral-gen1/shadow_train_log.json).
- Salidas propuestas de E3 y E4 en `runs/spiral-graph/gen_<g>/consolidation/`. Guardar manifiesto de datos y semillas, huella de `H_g`, mapas por grupo, rangos, factores congelados, población y parentesco de recetas, coeficientes ganadores, matriz de interferencia, veredictos por pregunta, costes, comprobación de fusión y decisión de promoción o reversión.
- Sueño en `runs/spiral-graph/gen_<g>/f1/`, `calibration/`, `f2/` y `transfer/`. Guardar manifiestos de W, correspondencia de índices, bancos, límites, semillas, objetivos y versiones. Conservar poblaciones antes y después de cada despertar, conceptos por bloque, acciones, premios desglosados, fuerzas medidas, tiempos y llamadas. En generación guardar texto o tokens por intento, causa de parada, veredicto y procedencia. Al reanudar validar las huellas antes de reutilizar resultados.
- Predictor en `runs/spiral-graph/gen_<g>/predictor/`. Guardar versión de H y W, configuración de captura, asignación de paneles, procedencia autorizada, política de borrado, esquema del estado, fronteras, memoria, normalización, horizontes, política de intervención, versiones del predictor, lector independiente y costes. Los datos sensibles siguen la política del búfer y no se copian al informe.
- Pruebas en `runs/spiral-graph/gen_<g>/validation/`. Guardar controles de invariancia, cambios emparejados, medidas por horizonte, orden previsto sellado antes del ensayo en H, resultados por mundo y por pregunta, intervalos y decisiones separadas de fidelidad, selección, transferencia y ahorro.

### 7.1 Lista de comprobación obligatoria para futuras implementaciones

Antes de entrenar o presentar un run como evidencia de este diseño, adjuntar al manifiesto una tabla con cada punto, archivo y función que lo implementan, prueba reproducible, resultado y desviación pendiente.

- [ ] Identificar qué estado vuelve al generador, sus dimensiones y cómo se actualizan KV, posición y memoria de colonia.
- [ ] Mostrar que retirar el lector conceptual, las referencias, claves y acciones futuras deja idéntico el recorrido. Comprobar también que interrumpir el retorno del estado sí altera los pasos posteriores.
- [ ] Demostrar que cada acción se aplica una sola vez sobre los índices correctos de W y que el mundo puede guardarse, restaurarse y ejecutarse en H.
- [ ] Documentar tráfico real o simulado, ejemplos de aciertos y errores, separación entre ajuste y evaluación y coste efectivo de captura y aprendizaje.
- [ ] Distinguir diagnóstico local, sueño autónomo, F1 sin despertares, F1 calibrada y F2 sobre H. Publicar la línea base A0 desde cero aunque el predictor falle.
- [ ] Separar los resultados históricos de los nuevos. Indicar explícitamente qué se ejecutó en CPU, en H real y en el motor rápido, y qué sigue pendiente.
- [ ] Si la infraestructura obliga a cambiar el estado, realimentar conceptos, reproducir continuaciones o sustituir un control, comunicar la diferencia antes de escalar y clasificar la ejecución como experimento alternativo. Para cambiar el contrato de §1 se requiere una revisión explícita de esta SPEC.
