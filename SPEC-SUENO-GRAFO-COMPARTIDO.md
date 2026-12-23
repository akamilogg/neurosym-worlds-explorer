# SPEC · Sueño con grafo compartido y calibración en el huésped real

**Estado** — Propuesta experimental. Los tamaños, umbrales y límites de coste son decisiones de diseño pendientes de validación. Esta SPEC define un piloto independiente de [V7](SPEC-SUENO-GENERATIVO-CONCEPTOS.md). Mantiene intactos el Modo 1, los pesos de Qwen y el protocolo de confirmación anterior.

**Pregunta principal** — Si dos colonias compiten en el sueño, ¿la que gana mejora al huésped completo en preguntas que la colonia nunca ha visto?

**Decisión que se busca** — Antes de lanzar una campaña de estrategias evolutivas (ES), demostrar en orden que las acciones son portables, que el sueño distingue intervenciones mejores y peores, que evolucionar aporta algo frente a buscar al azar y que el ahorro sobrevive al coste de calibrar. Un resultado favorable en un paso permite pagar únicamente el siguiente.

### Guía de decisión

| Prueba | Señal que habilita el siguiente gasto | GPU acumulada máxima |
|---|---|---:|
| P0 · Integridad | Índices, exportación, aislamiento y verificador correctos | 0 min |
| P1 · Acción local | El compacto y la aproximación ordenan efectos sobre prefijos reales | 5 min |
| P2 · Selección | Las dos colonias elegidas en sueño ganan a la selección uniforme en H | 20 min |
| P3 · Aprendizaje | Dos búsquedas independientes producen descendientes mejores en sueño | 25 min |
| P4 · Transferencia | ES mejora en H frente a colonia apagada, mejor fundador y búsqueda aleatoria | 45 min |

Los criterios completos de §5 y §7 prevalecen sobre este resumen. P4 favorable justifica diseñar una confirmación con datos nuevos. No autoriza por sí sola el escalado.

## 1. Qué se sabe y qué queda abierto

| Evidencia local | Consecuencia para el diseño |
|---|---|
| [Modo 1](HALLAZGOS-COLONIAS.md). A 192 tokens con prompt conciso, el huésped terminó correctamente 477 de 1.319 respuestas y A100d ×3 terminó 786. A 64 tokens los recuentos fueron 300 y 109. | Fijar prompt y límite por brazo. Publicar longitud, aciertos y tiempo. Una mejora bajo un límite puede consumir más tokens por acierto. |
| [Daño por bloque](runs/v7-generative-dream/block_damage.json) y [código](runs/v7-generative-dream/diagnostics/blocks.py). De 79 respuestas, se conservan 50 con conceptos reales, 1 al sustituir el bloque donde comienza la caja y 36 al sustituir los anteriores. Cada predicción usó el prefijo real y se conocía la longitud. | El 36/79 conserva el cierre real. Hace falta generación autónoma para acreditar un rescate. El momento de despertar nunca puede salir de la caja de referencia. |
| [Control de formato](runs/v7-generative-dream/reward_shape.json). Al igualar formato y longitud, el lector del sueño lineal logra 0,506 frente a 0,5 al azar. | Se descarta ese lector como premio principal del piloto. |
| [Interacciones](runs/v7-generative-dream/zones_signal.json). Apagar 2 % y escribir con intensidad 0,02 daban por separado +0,327 y +0,229 en la señal `rescue`. Juntos dieron +0,003. La predicción conjunta fue +6,370. | Medir combinaciones y barridos de intensidad. Estas cifras son una señal intermedia, no aciertos verificados. |
| [Recorte del 50 %](runs/v7-generative-dream/light_50_4min.json) y [del 70 %](runs/v7-generative-dream/light_70.json). Tras el ajuste aparecen 19/46 y 6/46 aciertos. Con el 70 %, el acuerdo por token subió de 0,813 a 0,900 mientras `per_push_learned` bajó de 0,898 a 0,753. | Reconstrucción, sensibilidad a intervenciones y utilidad para ES se miden por separado. Los agregados carecen del detalle por mundo necesario para acreditar transferencia. |

La propuesta anterior de [huésped compacto](PROPUESTA-SUENO-HUESPED-COMPACTO.md) aporta una prueba de sensibilidad con un vector. El piloto de esta SPEC obliga a comparar mundos distintos y a evaluar descendientes nuevos.

## 2. Qué comparte el sueño con la realidad

### 2.1 Tres niveles y una única intervención

| Nivel | Qué ejecuta | Qué decide |
|---|---|---|
| **S · Sueño profundo** | Aproximación local de la respuesta de los canales de Qwen a las acciones. Reutiliza activaciones y proyecciones de trayectorias autónomas de L. Se evalúan mutaciones en lote sin decodificar cada candidata. | Propone y ordena mundos. Ningún punto de S se contabiliza como acierto. |
| **L · Sueño ligero** | Copia compacta de Qwen con las 28 capas de atención, submatrices originales de las MLP, reparación exclusiva de la copia y acciones de la colonia. Genera tokens desde el enunciado. | Comprueba qué propuestas sobreviven al cálculo no lineal. Sus textos se puntúan con el verificador real. |
| **H · Despertar** | Qwen2.5-1.5B-Instruct completo y congelado, con la misma colonia y sus decisiones funcionales. Se restauran las zonas retiradas solo por velocidad y se retira la reparación de L. | Calibra en las preguntas de calibración y decide la transferencia en preguntas independientes. |

El grafo compartido existe físicamente en L y H. S conserva los identificadores, las acciones y la proyección de sus efectos. El [generador lineal de V7](lib/python/colony_world/v3/generative_dream.py) por sí solo carece de esa correspondencia. ES transmite parámetros, topología y política. No necesita compartir un gradiente con H. El ajuste de la reparación y del predictor puede usar regresión, manteniendo congelados los pesos originales.

```text
H original ── pesos e índices ──► L compacto ── episodios propios ──► S
     ▲                              ▲                               │
     │                              └──── finalistas y controles ───┘
     └──── mundos emparejados ──────┘
             │
             └── efecto real menos efecto previsto ──► próxima calibración
```

### 2.2 Separación de máscaras

- **Máscara de cómputo C.** El compilador de L retira canales completos para ahorrar tiempo. En H todos están disponibles. Los cambios de C no forman parte del mérito heredable de la colonia.
- **Máscara funcional F.** La colonia decide qué silenciar o reactivar. Se aplica en L y H. H con colonia puede tener zonas funcionalmente apagadas aunque disponga del grafo entero.
- **Reparación R.** Compensa el error causado por C. Es privada de L y se congela durante cada comparación. Al restaurar canales originales se retira su reparación.
- **Conexiones K de la colonia.** Parámetros, puertas y topología exportables. Viajan con F y se evalúan también sobre H sin R.

Primera implementación de L con el 75 % de los 8.960 canales por MLP, 6.720 activos. Calcular importancia en A por activación cuadrática media multiplicada por norma cuadrática de la columna de salida. Conservar los canales manipulables del piloto y completar por importancia. Empaquetar las filas de `gate_proj` y `up_proj` y columnas de `down_proj`. Ajustar por capa R desde los 128 canales conservados de mayor importancia a la contribución residual omitida, por ridge con entradas normalizadas y penalización 0,05 × número de observaciones. Mantener R identificable incluso si se fusiona en la copia. El 50 % y el 70 % quedan para ablaciones posteriores.

Por capa se reservan cuatro grupos funcionales de 32 canales originales, disjuntos, elegidos por hash antes de ver premios y presentes en la máscara de cómputo. Una acción sobre un canal ausente debe recompilar la familia o invalidarse explícitamente. Nunca se convierte en una operación vacía. En el piloto la atención y su caché KV permanecen completas. Dos ramas solo comparten caché hasta el último prefijo con estados e intervenciones idénticos.

En las fórmulas C designa la máscara de cómputo. En el reparto de datos se escribe «panel C» o se usa la letra dentro de la secuencia de paneles A–E.

### 2.3 Contrato de la colonia

Cada genoma serializa versión y huella del huésped, capa, identificadores originales y locales, grupo, acción, intensidad, origen y destino, pesos propios, presupuesto, semilla y ascendencia. El mundo completo es la unidad de selección. La política recibe únicamente el enunciado, estado causal disponible, presupuesto restante y azar. Para el piloto decide al inicio de cada bloque de ocho tokens y mantiene esa decisión dentro del bloque. El primer bloque usa el estado del último token del enunciado. Las direcciones estáticas son una política válida. Para esta primera prueba usar horarios fijos por bloque y rutas que sí dependen de la activación del canal. El control dinámico del presupuesto por la colonia se investiga después.

| Acción | Semántica idéntica en L y H | Control |
|---|---|---|
| Activar | Devolver a ganancia 1 un grupo antes silenciado por F. | Apagar y restaurar antes de ejecutar debe reproducir la salida inicial. |
| Silenciar | Llevar la ganancia de un grupo a 0 o atenuarla de forma explícita. | Grupo aleatorio con igual tamaño, capa y ganancia. |
| Reconectar | Añadir una ruta de rango bajo entre canales conservados y el residual, con origen, destino y ganancia heredables. | Permutar destinos conservando norma y coste. |
| Crear | Añadir unidades SwiGLU propias con matrices de entrada, puerta y salida heredables. | Unidades de igual coste con pesos sin entrenar y brazo de reparación sola. |

Comenzar con una sola capa modificada por mundo, elegida entre 8, 14 y 22 con índices desde cero. Como máximo dos grupos funcionales, una ruta de rango 4 y 16 unidades propias por capa intervenida. Usar un banco inicial de ocho módulos por tipo generado con semilla fija. ES modifica índices, puertas y coeficientes de combinación. Registrar el coste de las unidades añadidas. Para el ensayo de activación, la política silencia un grupo al inicio y lo restaura en un bloque posterior elegido sin consultar la respuesta.

La escritura fija de Modo 1 sirve de control positivo de conexión. Para la proyección original D y una dirección fija v se puede precalcular Dv. En L estimar la norma completa con una escala por capa ajustada en A. Verificar por separado la equivalencia algebraica con norma exacta y el error introducido por estimarla. Un vector fijo proyectado no constituye una neurona nueva.

## 3. Qué aprende el sustituto

Para modelo M, pregunta q, mundo w y semilla s, definir el acierto Y por fin espontáneo, caja inequívoca y equivalencia matemática según [strict_verify](lib/python/colony_world/v3/strict_verify.py). Truncamiento, caja inválida o ausencia de respuesta valen cero.

```text
ΔM(q,w,s) = Y(M con w) − Y(M sin colonia)
rescate = +1        empate = 0        daño = −1
```

Guardar los cuatro resultados L apagado, L con w, H apagado y H con w. Dentro de cada modelo se conserva exactamente la misma máscara de cómputo y reparación entre los dos brazos. El objetivo principal de S es anticipar ΔH. También se mide si ΔL aporta información adicional. Una colonia que arregla solo la poda de L no pasa.

### 3.1 Versión mínima ejecutable de S

1. Ejecutar una vez L sin colonia por pregunta de búsqueda. Guardar un resumen causal por bloque, la norma de las MLP, activaciones del banco de canales, entropía y margen entre los dos logits mayores. La traza la produce L desde el enunciado. Se permite que sea incorrecta.
2. En esos estados evaluar localmente las cuatro acciones. Usar la contribución retirada `−D_grupo h_grupo`, su inversa al restaurar y la salida de las conexiones propias. Combinar antes de medir. Proyectar el cambio residual sobre las direcciones de sensibilidad a los dos logits líderes de L, precalculadas en un máximo de ocho posiciones por pregunta, una por cada tramo consecutivo de 64 tokens que exista. Tomar la primera posición generada del tramo. Se permite derivar en L para construir esas direcciones. La evolución sigue siendo por ES.
3. Resumir por mundo y pregunta la media y el máximo absoluto del cambio de margen, tamaño relativo de la escritura, fracción de canales afectados, dosis, dosis al cuadrado y producto entre silenciamiento y escritura. Registrar el cambio por tramo. Un episodio corto no se rellena con resultados de la referencia. Usar indicadores de tramos presentes.
4. Ajustar en A un modelo lineal regularizado para ΔL con los rasgos de margen y actividad por tramo. Ajustar un corrector para ΔH − ΔL con clase de acción, capa, dosis, dosis al cuadrado, fracción silenciada e interacción entre silenciamiento y escritura. Mantener separados los dos conjuntos de rasgos, pues ajustar dos regresiones idénticas y sumarlas equivaldría a una sola sobre ΔH. Normalizar solo con A. Fijar ridge con penalización 1 sobre la suma de errores cuadrados y sin penalizar el intercepto. Limitar la suma de predicciones a [−1,1]. Comparar con el modelo sin corrector y con una regresión directa a ΔH que vea solo el tipo de acción y su intensidad. Si todos los ΔH observados en A son iguales, declarar ausencia de señal y detener P2. Un componente constante se estima por su media.
5. Congelar el predictor durante todo el ensayo de evolución corta. El mérito de un mundo es la media de sus ΔH estimados, dando el mismo peso al estrato de fallos que al de aciertos previos. Los empates se deshacen por hash fijado al inicio. No seleccionar por una puntuación idéntica para toda la población.

Este atajo evalúa mutaciones sobre un recorrido local. Una vez que una acción cambia los tokens, el estado reutilizado puede dejar de ser válido. L y H regeneran desde el enunciado y miden ese error. El piloto prueba esta aproximación concreta. Un fallo obliga a revisar S antes de atribuir el fallo a la evolución.

### 3.2 Cuándo despertar

En el piloto se usa un calendario fijo para poder atribuir el aprendizaje al sueño. Ajustar con pares reales de A, medir transferencia en B y C y congelar S, L, C y R antes de evolucionar en D. En ningún caso incorporar los resultados de B, C o E al entrenamiento de ese piloto.

Para una campaña posterior, enviar a L una mezcla de ganadores, mundos escogidos al azar y mundos con desacuerdo entre predictores. Enviar una muestra de los tres grupos a H, incluyendo acciones conjuntas. Registrar la probabilidad de inclusión. Medir el error en el muestreo aleatorio por separado para evitar calibrar únicamente sobre ganadores. Si cae la concordancia al azar, se invierte el signo de las mejoras o aparece una acción fuera del rango calibrado, suspender la selección, obtener nuevos pares de entrenamiento y validar de nuevo en un panel fresco. La frecuencia adaptativa y la escala 256 → 32 → 8 quedan fuera del primer piloto.

## 4. Datos y reglas que se congelan antes de ejecutar

**Dominio inicial** — GSM8K estándar con el prompt almacenado de V6. Usar solo `evo_train` de [splits.json](runs/v7-generative-dream/splits.json). Se comprobaron 328 secuencias de prompt distintas. Al cortar las respuestas históricas a 512 tokens, exigir EOS y volver a verificar, quedan 267 aciertos, 44 fallos con alguna solución histórica marcada y 17 fallos sin ella. Es una estratificación previa, independiente del resultado del nuevo H. Recalcular y guardar el reparto antes de ejecutar. Si cambia, publicar la desviación antes de medir.

| Panel | Acierto previo | Fallo con solución histórica | Fallo sin solución histórica | Uso exclusivo |
|---|---:|---:|---:|---|
| A | 32 | 9 | 3 | Compactación, reparación y calibración |
| B | 6 | 5 | 1 | Fidelidad local sobre prefijos, sin generación larga en H |
| C | 6 | 4 | 2 | Selección de mundos congelados con generación libre |
| D | 12 | 8 | 4 | Evolución corta en sueño |
| E | 24 | 18 | 6 | Transferencia de las colonias aprendidas |
| **Total** | **80** | **44** | **16** | **140 preguntas** |

Ordenar cada estrato por SHA-256 de `grafo-v1|7|qid` y asignar por filas. Para la parte cara de A tomar los primeros 6, 4 y 2 de cada columna, respectivamente. Duplicados textuales normalizados o variantes del mismo problema se mantienen juntos y solo una entra en el piloto. Si faltan casos tras deduplicar, revisar el manifiesto sin consultar los resultados. Publicar huellas de preguntas y familias de mundos. Bloquear E hasta congelar los finalistas.

Las preguntas son nuevas para esta ejecución de ES. Algunos artefactos históricos pudieron verlas. Rehacer máscara, reparación y predictor con A. Las colonias históricas solo sirven de diagnóstico de conexión. Los fundadores del contraste principal se inicializan desde cero. El piloto es exploratorio. Se mantienen cerrados `evo_reserved`, GATE, confirmación y BLIND. Una confirmación posterior deberá usar problemas inéditos y un cálculo de tamaño muestral independiente.

**Generación** — Greedy, un intento por brazo, máximo 512 tokens de salida, mismo modelo base, tokenizer, precisión, plantilla, orden de lote y verificador por comparación. Fijar también semilla de ejecución y kernel. Las intervenciones comienzan tras leer el prompt y se aplican al primer token generado y a los posteriores. El primer token se obtiene del prefill común dentro de cada modelo. La variación de ES se prueba con semillas 101 y 202. La temperatura y el número de intentos se dejan fijos para aislar transferencia. Conservar EOS, texto y tokens completos. Para cada error de infraestructura repetir el lote emparejado completo con idéntica configuración y contabilizar su coste.

**Aislamiento** — El generador se ejecuta sin clave, traza buena, longitud de referencia, identificador como rasgo ni veredicto. Los programas de evaluación reciben la clave después de generar. Intercambiar claves debe cambiar únicamente el veredicto. Las trayectorias de calibración con prefijo fijado se etiquetan como tales y nunca cuentan como soluciones libres.

**Mundos de prueba** — Crear paneles independientes con semillas 11 para A, 23 para B y 37 para C. Cada panel de ocho contiene un silenciamiento, una reactivación temporal, una reconexión, una creación, dos combinaciones de silenciamiento y escritura, una escritura dirigida y una permutada de igual norma. Fijar una combinación para cada una de dos intensidades, 0,01 y 0,02 de norma relativa de escritura. Variar la capa y los grupos por semilla. Comprobar que no hay genomas idénticos entre paneles. Añadir la colonia apagada como noveno brazo. El manifiesto de C no se usa para escoger dosis ni hiperparámetros.

Para medir la interacción, fijar un cuarteto emparejado dentro de cada panel. El brazo apagado, el silenciamiento solo, la escritura dirigida sola a 0,02 y su combinación usan la misma capa, grupo y dirección cuando corresponda. Calcular `I = Y(ambas) − Y(silencio) − Y(escritura) + Y(apagada)`. Aplicar la misma fórmula al margen de P1. La combinación a 0,01 solo informa sobre intensidad.

## 5. Experimentos escalonados

### P0 · Integridad antes de reservar GPU

- Repetir las pruebas manuales de P0 de V7 y los falsos positivos históricos. Exigir cero errores en los casos manuales y al menos el 95 % de las respuestas correctas auditadas conservadas.
- Con todas las zonas presentes, R = 0 y colonia apagada, L y H deben producir idénticos tokens greedy con el mismo backend. En CPU FP32 comparar también el cálculo empaquetado con el cálculo denso enmascarado en entradas sintéticas y reales cortas. Error relativo L2 máximo de 0,0001 por capa, con denominador mínimo de 0,000001.
- Verificar las cuatro acciones por separado, la secuencia apagar y reactivar, máscara y conexión simultáneas, lectura causal, exportación e importación, reinicio de estado y eliminación de R al despertar. Comparar contribuciones locales sobre la misma entrada. Una acción activa debe cambiar su destino y ninguna acción puede escribir fuera de su ámbito.
- Reproducir la escritura A100d por los dos caminos algebraicos y comprobar que el brazo apagado recupera el original. Usar dosis cero y direcciones aleatorias como controles. Guardar la huella de los pesos de H antes y después.
- Comprobar el aislamiento de claves y del panel E, los límites de coste y que el recorte reduce las dimensiones ejecutadas. Inyectar deliberadamente un índice equivocado y un corrector que memorice identificadores en las pruebas del arnés. Ambos deben ser rechazados.

**Paso** — Todas las comprobaciones anteriores pasan. Cualquier fallo es de implementación. Corregir antes de inferir nada sobre transferencia.

### P1 · ¿Se conserva el efecto local de una acción?

Construir una sola copia L con A, sin usar B para elegir el recorte. Para P1 emplear únicamente la proyección local de S, sin el corrector que se ajustará en P2. Usar B y ocho mundos inéditos. Obtener un prefijo común de la salida histórica del huésped por pregunta. Probar posiciones de respuesta 1, 33, 65 y 97 (logits del token siguiente tras procesar cada posición) si existen, sin mirar dónde se da la respuesta. Un único forward causal por secuencia permite leer las cuatro posiciones. No ejecutar el decodificador MTP.

La primera posición de cada tramo siempre se refiere al token ya procesado. En cada posición fijar los dos tokens líderes de H apagado. Para cada intervención medir el cambio de la diferencia de sus logits en H y en L, siempre sobre los mismos tokens y prefijo. Medir aparte si cambia el ganador. Para S usar la proyección local sobre ese mismo par solo en este diagnóstico. La ejecución autónoma de S usa sus propias señales de L.

Promediar los cambios por pregunta y mundo. Calcular concordancia de pares L frente a H y S frente a H según §6. Desglosar por acción, por intensidad y por combinaciones. Comparar también la suma de efectos simples con la ejecución conjunta sobre la misma entrada. Cronometrar prefill, 32 pasos consecutivos con caché y evaluación en lote de S, después de calentamiento.

**Paso de cribado propuesto** — Al menos 8 de 12 preguntas informativas, concordancia L–H ≥ 0,65 y S–H ≥ 0,60. Si L falla, revisar la máscara y la reparación. Si L pasa y S falla, revisar la aproximación local. Si el coste medido proyecta superar el límite de P2, parar. Una buena concordancia de logits por sí sola no acredita aciertos.

### P2 · ¿El sueño sabe elegir mundos sin evolucionar todavía?

1. En las 12 preguntas caras de A ejecutar L y H, apagados y con los ocho mundos de A. Puntuar con el verificador real y ajustar S y su corrector. Conservar un registro de la predicción sin calibrar y de la corregida. Agrupar por pregunta y mundo al validar dentro de A.
2. En C guardar primero el ranking de S para ocho mundos nuevos. S solo necesita el recorrido apagado de L. Sellar predicciones y huellas antes de generar los demás brazos.
3. Ejecutar los nueve brazos de L y H en C, reutilizando la pasada apagada. La prueba principal compara directamente S con H. Registrar además L con H y el orden obtenido sin corrector. Evaluar las dos primeras colonias del ranking global previsto frente a la media de todas las parejas posibles de dos mundos.
4. Informar de rescates y daños, aciertos por estrato, truncamientos, tasa de caja válida e interacciones. Comparar el orden con el control que solo conoce tipo e intensidad. Si este iguala o supera al modelo completo, queda sin demostrar el valor añadido del grafo y se detiene el paso a ES. Si el calibrador mejora sobre A y empeora sobre C, registrarlo. No volver a elegir el modelo con C.

**Paso de cribado propuesto** — Al menos 6 de 12 preguntas con mundos que discrepan en H, al menos 12 pares globales de mundos con mérito real distinto, concordancia global S–H ≥ 0,65 y ventaja media de las dos elegidas sobre selección uniforme ≥ 1/24 en H. Exigir además que su saldo conjunto frente a H apagado sea positivo. El umbral 1/24 equivale a un acierto neto esperado adicional entre 24 ejecuciones. Publicar el intervalo y el rango entre las 28 parejas. Este filtro solo autoriza el ensayo pequeño de aprendizaje. Si la señal binaria es demasiado escasa, concluir que el ensayo es inconcluso y detenerse.

### P3 · ¿Lo aprendido durante el sueño se transfiere?

**Prohibición experimental** — Durante P3 H no genera, no puntúa y no ordena descendientes. Tampoco se verifican respuestas nuevas para actualizar S. Se conserva una sola trayectoria apagada de L por pregunta de D. El criterio evolutivo es el predictor calibrado en A y congelado. La prueba separa aprendizaje en sueño de la selección directa mediante H.

Para cada semilla de ES, generar ocho fundadores independientes de los mundos de A, B y C. Aplicar los mismos límites de acción y coste. Evaluar los ocho en D y guardar el mejor fundador F0. A partir de esa población comparar dos búsquedas de 32 candidatos cada una.

| Brazo | Procedimiento |
|---|---|
| ES | Cuatro generaciones de ocho hijos. Seleccionar los dos mejores padres entre los supervivientes y los hijos de la generación anterior. Crear cuatro mutantes de un padre y cuatro cruces de ambos con una mutación. Mantener el mejor visto incluido F0. |
| AZAR | Generar 32 candidatos sin selección intermedia. Usar la misma distribución de operadores, profundidad de linaje, presupuesto e inicialización. Elegir padres uniformemente y conservar el mejor visto incluido F0 únicamente para el resultado final. |

La mutación elige uniformemente uno de los campos válidos entre capa, grupo, módulo, momento de activación o ganancia. Elegir otro valor permitido uniformemente. Ganancias de escritura de 0,005, 0,01 o 0,02 en unidades de norma residual, con signo heredable. El cambio temporal ocurre en los bloques 2, 4 u 8. Para los ocho fundadores usar las mismas clases de acción del panel de prueba con las semillas de ES y el banco de módulos congelado. El cruce hereda una acción completa de cada padre. Rechazar excedentes de presupuesto y genomas repetidos antes de puntuar. Limitar a 100 intentos por plaza y registrar si se agota. No contar copias como exploración.

Guardar los tres finalistas de cada semilla, su mérito previsto y su genealogía. Verificar que ES ha producido al menos un descendiente con mérito estrictamente superior a F0 por semilla. Si los ganadores de ES siguen siendo fundadores o hay empates sin mejora, no gastar el presupuesto de E. Si solo mejora una semilla, declarar inestabilidad y detenerse antes de E.

### P4 · Prueba de transferencia de los descendientes

Abrir E una sola vez. Ejecutar L y H desde cero con los seis finalistas congelados y el brazo apagado. Mantener la misma F y las mismas K al exportar. No adaptar R, ganancia, semilla, selección ni política después de abrir E. Colapsar ejecuciones físicamente idénticas conservando las comparaciones previstas.

| Contraste emparejado en H, por orden | Pregunta |
|---|---|
| ES − apagado | ¿El huésped obtiene un beneficio neto? |
| ES − F0 | ¿Lo heredado y modificado mejora al punto de partida? |
| ES − AZAR | ¿Aporta la selección evolutiva a igualdad de presupuesto? |

Informar además de los mismos contrastes en L. Si ES mejora en L y empeora en H, hay evidencia de dependencia del recorte. Si mejora en H sin mejorar en L, informar de transferencia desde S y cuestionar la utilidad de L como selector. Una ablación posterior puede separar F sola, K sola y F + K en H, con datos nuevos y presupuesto aparte.

**Señal suficiente para plantear confirmación** — Los tres contrastes medios en H son positivos y el límite inferior del intervalo emparejado del 95 % supera cero en cada contraste, en el orden indicado. ES gana al huésped apagado en ambas semillas por separado, sin más de 5 puntos adicionales de daño bruto en el estrato de aciertos previos respecto al brazo apagado. Exigir también el criterio de coste de §7. Una mejora positiva con intervalos que incluyan cero se informa como inconclusa. No ampliar E tras ver el resultado. Dos semillas miden estabilidad inicial y no estiman la variación poblacional de ES.

## 6. Métricas que evitan confundir imitación y transferencia

- **Mérito por mundo.** Media de Δ por pregunta, primero dentro de cada estrato de aciertos o fallos previos, después con peso 1/2 para cada estrato. Publicar aparte los fallos sin solución histórica. Las cifras equilibradas no estiman la prevalencia natural del benchmark.
- **Concordancia de pares.** Para cada par de mundos con distinto efecto observado en H, contar 1 si el orden previsto coincide, 0 si se invierte y 1/2 si el predictor empata. Dividir por los pares informativos. En P1 calcular por pregunta y promediar. En P2 comparar méritos globales, publicar también la media por pregunta. Una pregunta es informativa si al menos dos mundos difieren en H. En P1 tratar diferencias absolutas de margen inferiores a 0,001 como empate.
- **Valor de seleccionar.** Diferencia en mérito real entre las dos elegidas por S y la media de las 28 parejas. Registrar cuántas de las dos mejores reales se retienen. Resolver empates por el hash del genoma con semilla fijada antes de ejecutar.
- **Rescates netos.** Mostrar los recuentos de 0→1 y 1→0, además de su diferencia. Para el daño en P4 contar la fracción de las 24 preguntas históricamente correctas en las que H apagado acierta y H con ES falla, promediada entre semillas.
- **Incertidumbre.** Remuestrear preguntas dentro de los dos estratos, 10.000 veces con semilla 707. Mantener juntos todos sus mundos, brazos y semillas. Promediar las dos semillas de aprendizaje dentro de cada pregunta. Usar percentiles 2,5 y 97,5. En C mantener fijas las elegidas y recomputar los méritos. Publicar cuántas réplicas carecen de pares informativos. No usar tokens, pares de mundos ni semillas como preguntas independientes.
- **Criterio de interpretación.** P1 y P2 son filtros de descarte baratos. P4 decide si merece preparar confirmación independiente. No atribuir una mejora a ES si únicamente supera al huésped pero empata con AZAR o F0.

## 7. Presupuesto máximo y reglas de parada

| Etapa | Ejecuciones previstas | Máximo de tokens nuevos | Tope propuesto de GPU |
|---|---|---:|---:|
| P0 | Pruebas de CPU y datos guardados, hasta 32 pasos en CPU para comprobar identidad | 0 en GPU | 0 min |
| P1 | 12 × 9 × 2 = 216 prefijos forzados. Microprueba de 32 pasos en 2 modelos, lote 8 | 512 | 5 min |
| P2 | 2 paneles × 12 × 9 × 2 = 432 respuestas | 221.184 | 15 min |
| P3 | 24 recorridos L y 2 × (8 + 32 + 32) × 24 = 3.456 evaluaciones locales de S | 12.288 | 5 min |
| P4 | 48 × 7 × 2 = 672 respuestas | 344.064 | 20 min |
| **Total si todo pasa** | **1.128 respuestas libres más la microprueba** | **578.048** | **45 min** |

El límite temporal incluye montaje y calibración en GPU, lecturas de prefijos, preparación de sensibilidades, cambios de máscara, inferencia y reintentos. Registrar también tiempo de pared, tiempo CPU, VRAM máxima y tokens de entrada. Los límites son techos de gasto y no estimaciones de duración. Si aparece otra carga en la GPU, pausar la medición. Antes de cada etapa estimar su coste con el rendimiento observado. Si no cabe, guardar el estado y declarar límite de presupuesto. No acortar respuestas, perder controles ni puntuar un panel parcial para forzar el paso.

**Economía de la búsqueda.** Medir el tiempo de H por evaluación completa de un mundo sobre preguntas emparejadas en P2. Comparar el coste de evaluar directamente las 3.456 parejas mundo-pregunta en H con el coste de preparar S y L, calibrar en A, generar los 24 recorridos de D y evaluar la población en S. Sumar a ambas estrategias la misma verificación final de ganadores en H. Publicar la extrapolación y el tiempo total realmente consumido por el piloto por separado. Exigir una aceleración proyectada ≥ 2× con el mismo lote y longitud media comparable antes de escalar. La confirmación posterior debe comparar búsquedas bajo igual tiempo de GPU y publicar rescates netos por hora.

## 8. Entregables y decisión

Directorio propuesto `runs/shared-graph-dream/<run_id>/`. Crear un identificador nuevo por protocolo. Los artefactos existentes permanecen intactos.

| Archivo | Contenido mínimo |
|---|---|
| `manifest.json` | Versión del código y pesos, verificador, hardware, paneles y huellas, genomas y semillas, precisión, lotes, límites y umbrales sellados. |
| `graph.json` | Índices originales y compactos, máscaras C y F, reparación R, conexiones K, unidades ejecutadas y huella de exportación. |
| `predictions.jsonl` | Predicciones antes de abrir resultados, identificador de calibración, rasgos, incertidumbre y orden por mundo. |
| `episodes.jsonl` | Panel, pregunta, mundo, padre, nivel, semilla, acciones por bloque, texto y tokens o ruta, EOS, veredicto, costes y pareja apagada. |
| `transfer.json` | Efectos simples y conjuntos, concordancias, empates, intervalos, ganadas y perdidas, coste por etapa y decisión. |
| `report.md` | Última puerta evaluada, motivo de parada, desviaciones y siguiente experimento permitido por los resultados. |

**Primera ejecución recomendada** — P0 y P1. Si pasan, P2 es el primer contraste con verificación real y mundos inéditos. Solo un P2 favorable habilita la evolución corta. La campaña grande, la herencia entre noches y la modificación permanente de pesos quedan fuera de esta SPEC.
