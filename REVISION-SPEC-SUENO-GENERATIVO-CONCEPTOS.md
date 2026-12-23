# Revisión de la propuesta de sueño generativo por conceptos

**Dictamen del 22/12/2026** · La hipótesis merece una prueba. Recomiendo cerrar los contratos de generación, aprendizaje y evaluación antes de fijar umbrales o lanzar las 24 poblaciones. Esta revisión se refiere a la [propuesta de 256 líneas](SPEC-SUENO-GENERATIVO-CONCEPTOS.md) y deja intacta su redacción.

## Cambios que condicionan la aprobación

### 1. Definir qué información existe al generar el primer bloque y al terminar

[Secciones 3.1–3.3](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L61) · El sueño genera 128 valores. El [cabezal actual](lib/python/colony_world/v3/concept_mtp_decoder.py#L104) recibe 1.536 por concepto. La prueba que obtuvo 10 aciertos frente a 9 [conservaba la media y la norma por bloque de la respuesta real](runs/v6-unified-spiral/gen0/mtp_controls/ctrl.py). Concluir que 128 dimensiones bastan para generar desde el enunciado sería prematuro.

**Propuesta de contrato mínimo**

- Inicializar el estado con el enunciado o con ceros. Entrenar la transición al primer bloque explícitamente. Fijar qué representa el concepto anterior en ese paso.
- Usar una proyección entrenable de 128 dimensiones a la entrada interna del cabezal, o reconstruir los 1.536 valores con centro y escala derivados exclusivamente de EVO y del enunciado. Entrenar y evaluar el cabezal con la misma interfaz. Separar en P1 la reconstrucción con datos reales de la que usa la interfaz desplegable.
- La colonia decide el empuje y la intensidad del ruido antes de ver el bloque que predice. Precisar cómo calcula las señales que hoy proceden de [los estados de las capas](lib/python/colony_world/v3/explorer_rem.py#L857) y de [la norma de activación](lib/python/colony_world/v3/explorer_rem.py#L904). Medir si el ajuste lineal mejora frente a predecir la media de cada señal.
- Para un primer ensayo, mantener el estado conceptual independiente de los tokens, como exige la fase A sin cabezal. Corregir la flecha de retorno del diagrama o especificar una regla de actualización común a A y B. En A, usar un horizonte prefijado independiente de la referencia y definir cómo se penalizan bloques sobrantes. En B, terminar por EOS o declarar truncamiento al agotar el presupuesto.
- **Prueba de autonomía antes de P1**. Congelar parámetros, enunciado y semilla. Generar en un proceso que solo reciba esos datos y el presupuesto. Eliminar o permutar respuestas, referencias, longitudes, máscaras, medias y normas por pregunta debe dejar idénticos los conceptos y los tokens. Contabilizar una lectura del enunciado y cero llamadas posteriores al huésped hasta la verificación. La traza buena de A solo entra en el cálculo de la recompensa.

### 2. Cerrar la regla de aprendizaje de la fase B

[Sección 4.2](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L141) · Se prohíbe usar la distancia incluso para desempatar, pero se descarta la época si empeora lo aprendido en A. Falta precisar qué se compara. Además, [la reproducción de V6](lib/python/colony_world/v3/explorer_rem.py#L1010) ordena individuos por un crédito que [se calcula mediante el gradiente de ColBERT](lib/python/colony_world/v3/explorer_rem.py#L980). Un acierto binario por mundo no entrega ese vector.

**Cambio mínimo**. En B seleccionar mundos completos en EVO mediante una recompensa por pregunta predefinida, con el mismo presupuesto y las mismas semillas. Heredar y mutar los mundos seleccionados. Si se desea mantener selección individual, especificar una asignación de crédito basada solo en verificaciones y medir su coste. Usar el campeón de A como control congelado. Decidir la reversión por la misma métrica de B en una partición de selección. Registrar ColBERT únicamente como diagnóstico. Fijar qué hacer con empates y generaciones enteras sin premio. Si no hay señal, registrarlo y conservar el control.

Separar los fallos sin solución conocida de las preguntas ya resueltas. Publicar ambas tasas y definir el peso de cada una antes de entrenar. Indicar si el cuarto reservado excluye solo a la colonia de A o también al sustituto y al cabezal. Si solo se oculta la referencia en B, la pregunta puede haber sido vista al entrenar otros componentes. Para aislar el efecto del preentrenamiento, comparar Solo B y A+B con el mismo presupuesto de búsqueda y declarar el coste de entrenamiento adicional de A.

### 3. Separar respuesta aceptada, acierto casual y razonamiento válido

[Sección 3.4](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L99) · Una caja correcta y un EOS acreditan una respuesta formalmente aceptable. El caso `gsm8k_std:23` ya demuestra que puede haber razonamiento incoherente con ese formato. La probabilidad asignada por el huésped es un filtro de fluidez, sin garantía de validez aritmética.

- P0 debe cubrir cajas vacías, varias respuestas contradictorias, última caja incompleta, números internos, límites de longitud, equivalencias válidas y el protocolo propio de cada dominio. Añadir ejemplos negativos independientes de los cinco usados para diseñar las reglas. Separar la puntuación de respuesta del filtro de trazas para consolidar.
- Para cada presupuesto K, contar una vez por pregunta si alguna de sus primeras K salidas pasa. Estimar el control de azar aplicando **esa misma operación al conjunto de K intentos** contra cada respuesta de las demás preguntas del mismo dominio o contra múltiples permutaciones compartidas por todos los brazos. Mantener el mismo objetivo alternativo durante los K intentos de cada comparación. Informar por separado tasa bruta, control y diferencia. El control mide coincidencias bajo intercambio de etiquetas y no certifica el razonamiento.
- Medir la contribución del concepto conservando fijo el enunciado del cabezal. Cambiar solo el origen de la secuencia conceptual, incluyendo un control con concepto constante y otro con conceptos de una pregunta distinta. Cambiar además el enunciado del cabezal confunde ambas fuentes de información.

### 4. Sustituir P3 como criterio de parada

[Puerta P3](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L185) · Para conceptos normalizados, un coseno medio de 0,90 implica una raíz de la media de distancias al cuadrado de 0,447. No hay calibración que vincule ese tamaño con resolver problemas. El ruido puede cruzar la puerta y una intervención útil y pequeña puede quedar fuera.

La [réplica local](runs/v6-unified-spiral/gen0/REVISION_MUNDOS_MTP.md) dio cosenos medios entre 0,99850 y 0,99932 en GATE. Al menos dos campeones emitieron secuencias diferentes en las 38 preguntas. Sin embargo, sobre los casos comprobados sin ejecución de código, los cuatro dieron los mismos tres falsos positivos que la colonia apagada.

**Alternativa**. Con idéntico ruido base, comparar colonia apagada, aleatoria y activa a varias intensidades. Medir por separado diferencias conceptuales, diversidad de respuestas finales válidas, truncamientos, aciertos ganados y perdidos. P3 debe detectar una colonia desconectada o destructiva. Reservar la exigencia de mejora de aciertos para P6. Usar el coseno como diagnóstico. En P5 aplicar directamente una comparación con restricción de posición, porque MaxSim bidireccional sin posición es invariante a permutar los bloques.

### 5. Fijar la decisión de P6 antes de observar los resultados

[Sección 7](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L194) · GATE ya intervino en selección y análisis de V6. Dividirlo ahora sirve para una evaluación exploratoria interna. Para confirmar una mejora, reservar preguntas nuevas antes de ajustar V7. Mantener BLIND fuera de este ciclo.

- Elegir una métrica y un presupuesto primarios, por ejemplo, diferencia emparejada de acierto ajustado a 64 caminos. Mantener los demás puntos como curva descriptiva. Usar prefijos de los mismos caminos. Estratificar por dominio y disponibilidad histórica de solución.
- Promediar las tres semillas dentro de cada pregunta. Calcular las diferencias entre brazos sobre las mismas preguntas. Para la métrica ajustada, usar una prueba emparejada por pregunta y publicar intervalos, con el cálculo del control incluido. No tratar semillas ni intentos como preguntas independientes. Establecer una regla para comparaciones múltiples y congelar un conjunto de selección separado del de informe.
- No ampliar la muestra solo si el primer resultado es positivo sin significación. Fijar el tamaño de antemano o hacer una réplica independiente con criterio propio. Un empate estadístico con 54 preguntas no demuestra equivalencia.
- Frente al huésped, registrar tanto rescates exclusivos como pérdidas exclusivas, solapamiento, diferencia neta y coste. Encontrar una pregunta que el huésped no resolvió demuestra complementariedad en esa muestra. Para atribuir una ventaja útil, repetir la comparación a igual tiempo contra dos muestreos independientes del huésped o una división equivalente de su presupuesto.

## Comprobaciones sobre datos y coste

Recuento local a partir de [fase 0](runs/v6-unified-spiral/gen0/phase0_train_baseline.pt) y [fase 2](runs/v6-unified-spiral/gen0/phase2_dual_harvest.pt). Para las dos tareas matemáticas pedí que el resultado anterior fuera positivo, que `boxed(text)` devolviera contenido y que el último identificador fuera 151645. El [motor](lib/python/colony_world/vllm_colony_engine.py#L519) normaliza el fin de generación al guardar los identificadores. Estas son comprobaciones mínimas de formato y terminación. El futuro verificador estricto puede modificar los recuentos.

| Preguntas de matemáticas | V6 | Con el filtro mínimo |
|---|---:|---:|
| Aciertos greedy de EVO | 730 | 724 |
| Rescates entre los 390 fallos originales de EVO | 167 | 158 |
| Fallos originales de EVO sin rescate | 223 | 232 |
| Aciertos greedy de GATE | 172 | 170 |
| Rescates entre los 108 fallos originales de GATE | 40 | 39 |
| Fallos originales de GATE sin rescate | 68 | 69 |

Al reclasificar también el greedy, GATE tendría 110 fallos y EVO 396. Los dos y seis casos reclasificados respectivamente no tenían cosecha de fase 2. Conviene distinguir «sin rescate después de ocho intentos» de «sin intentos registrados». El rescate de GATE que pierde el filtro es `math500:357`. Las dos respuestas greedy de GATE que caen son `math500:58` y `math500:656`.

Los totales históricos de 901 aciertos y 212 rescates de EVO incluyendo MBPP son correctos con el verificador anterior. De los 6.536 candidatos, 4.419 tienen al menos 17 tokens y 4.413 tienen al menos tres bloques de conceptos guardados. La [regla de fragmentación](lib/python/colony_world/v3/dream_surrogate.py#L51) fusiona una cola de un token. En math500 GATE, 5/73 y 56/73 respuestas aceptadas caben en 256 y 512 tokens. Antes de P1 hay que recalcular la referencia para el mismo conjunto, longitud, dominios y verificador. Los 9/127 proceden de una mezcla de dominios.

[Presupuesto de B y P4](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L159) · 32 × 8 × 400 son 102.400 tokens por mundo y generación. Siete segundos exigen 14.629 tokens/s efectivos en un lote de 256 caminos. Con las velocidades citadas para otros lotes, 9.500 y 19.300 tokens/s, serían 10,8 y 5,3 segundos respectivamente, antes de añadir los demás componentes. No encontré un registro de tiempos que corrobore 7 segundos para ese lote. Los 55 minutos son compatibles con 480 evaluaciones de 7 segundos bajo el calendario original de seis y tres épocas con cuatro generaciones, sin los controles. Especificar si el calendario cambia en V7.

Medir P4 primero en un lote pequeño de extremo a extremo con lectura, sustituto, predicción de activaciones, colonia, decodificación, terminación y verificación. Informar tiempos por separado para entrenamiento y búsqueda. La velocidad de 3× puede ser un requisito de producto. Si la pregunta es científica, reportar también aciertos por minuto y evitar que el umbral de velocidad impida investigar una señal útil.

## Dos precisiones de interpretación

1. «Si existe una solución verificable, buscando se llega» es una hipótesis que exige que el generador pueda alcanzar la solución con probabilidad suficiente para el presupuesto. La verificación por sí sola no asegura ese requisito.
2. En la [sección 5](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L163), quitar el ruido de un bloque y perder el acierto demuestra sensibilidad en esa ejecución. Conservarlo no demuestra que sobre el bloque. Mantener fijas las demás innovaciones de ruido, repetir perturbaciones y comprobar la versión compactada después de eliminar o sustituir el bloque.

**Orden propuesto** · Congelar el protocolo y los conjuntos, validar P0 y la autonomía, probar P1 con la interfaz de 128 dimensiones, ejecutar P2 con controles y una medición preliminar de coste. Pasar después a la colonia y las dos fases. Si P2 falla, se habrá medido la limitación del generador sin colonia. Queda abierta la posibilidad de que una colonia entrenada en A rescate ese resultado, por lo que conviene etiquetar el corte como decisión de presupuesto.
