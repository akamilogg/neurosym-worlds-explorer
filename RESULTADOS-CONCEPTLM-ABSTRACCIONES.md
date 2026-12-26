# ConceptLM · Aprender los patrones de Qwen a partir de sus explicaciones

**Resultado.** El tokenizador encuentra familias de expresiones y estructuras recurrentes que ayudan a predecir la siguiente pieza original. La mejora se reproduce en OpenBookQA, que quedó fuera del ajuste. La equivalencia de significado requiere una prueba adicional. Conservo la variante, las cifras y las unidades exactas.

## Un ejemplo que se puede inspeccionar

Estas frases de demostración se codifican en cinco posiciones superiores cada una, a partir de 21 y 20 tokens de Qwen respectivamente.

| Texto | Patrón | Variantes | Valores |
|---|---:|---|---|
| To determine how many hours | 152078 | 0, 0 | |
| To determine how many days | 152078 | 0, 2 | |
| 15 + 7 = 22 | 11655 | 1 | 15, 7, 22 |
| 15 - 7 = 8 | 11655 | 0 | 15, 7, 8 |

Ambas frases se completan con «we need, we calculate» entre los fragmentos y un punto al final. El identificador superior por sí solo perdería la distinción entre sumar y restar. Los índices son locales a este diccionario y la variante forma parte del código. El resultado numérico es observado, no calculado por el tokenizador.

## Procedimiento

1. Aprendí 1.000 fusiones frecuentes de piezas del huésped. Una secuencia numérica ocupa un hueco. Los IDs originales de cada cifra y sus separadores quedan disponibles para reconstrucción.
2. Para cada pieza con al menos 20 usos calculé distribuciones de lo que aparece una y dos posiciones antes y después en entrenamiento. Apliqué raíz cuadrada y normalización, y agrupé por semejanza de los perfiles, separando las piezas por cantidad de huecos numéricos. El diccionario mixto incluye 2.945 piezas en 174 familias con más de un miembro. El material sin familia conserva su identidad literal.
3. Entrené una segunda tabla de 1.000 fusiones sobre secuencias de familias. Guardé la variante de cada componente y sus valores. La estructura puede reutilizarse en expresiones que nunca aparecieron juntas. Verifiqué que codificar y decodificar devuelve exactamente los 935.685 tokens en 3.716 respuestas o prefijos de la ejecución mixta.
4. Para establecer utilidad predictiva mantuve fija la respuesta esperada en cada paso. Es la pieza literal de primer nivel, conservando el texto específico y los huecos numéricos. Las cifras se transportan aparte y no se bonifican en la pérdida. El modelo base interpola distribuciones de hasta tres piezas previas con descuento absoluto. La variante ampliada añade historias de familias y combinaciones de familia y pieza literal. Los pesos se ajustan solo en validación. El control reagrupa al azar conservando bandas de frecuencia, número de huecos y tipo de pieza, con tres semillas.
5. Se evaluaron por separado la predicción de piezas, la reducción de posiciones de nivel superior, la sustitución dentro de Qwen y la anticipación de operaciones. La segmentación usa una respuesta ya disponible. No se ha medido una ejecución autónoma que genere códigos y valores desde la pregunta.

## Dos corpus y una prueba de transferencia

En roles01 se usaron las 7.986 respuestas completas del entrenamiento de ConceptLM sobre GSM8K. Con los parámetros congelados, se ahorraron 0,193 bits por pieza en las respuestas matemáticas de prueba. En dos paneles nuevos de 160 preguntas cada uno se perdieron 0,022 bits en ciencias y 0,026 en sentido común. La falta de transferencia motivó roles02.

En roles02 reduje la repetición matemática a una respuesta greedy terminada por pregunta e incorporé explicaciones de ciencias y sentido común de Qwen. El ajuste comprende 2.000 respuestas de GSM8K y 320 de cada dominio adicional. La validación comprende 254 ejemplos. Los paneles nuevos usan vLLM con invariancia por lote, temperatura cero y límite de 256 tokens. Los prefijos truncados aportan contexto observado y se omite la etiqueta de final al puntuarlos. El tráfico matemático heredado no garantiza invariancia por lote. No se consultaron soluciones de referencia.

La instrucción para los paneles de transferencia cambió de pedir una explicación antes de la respuesta a pedir una elección justificada. ARC y CommonsenseQA usan nuevas preguntas. OpenBookQA no intervino en el ajuste ni en la validación. Comparte con ARC el formato de elección múltiple y la temática científica. El panel matemático se reutilizó tras la primera exploración. El cambio entre versiones también altera el tamaño y la mezcla de muestreo. Las comparaciones controladas son las realizadas dentro de cada ejecución.

| Evaluación mixta | Preguntas | Base, bits | Con familias | Ahorro e IC 95 % | Preguntas con mejora |
|---|---:|---:|---:|---:|---:|
| GSM8K | 374 | 9,203 | 9,009 | 0,195 [0,178, 0,211] | 341 |
| ARC Challenge | 128 | 10,108 | 10,024 | 0,084 [0,070, 0,098] | 108 |
| CommonsenseQA | 128 | 10,726 | 10,685 | 0,042 [0,029, 0,054] | 84 |
| OpenBookQA | 192 | 10,331 | 10,278 | 0,053 [0,042, 0,065] | 140 |

Ahorro frente a familias barajadas de 0,185, 0,080, 0,041 y 0,052 bits por pieza respectivamente. Intervalos descriptivos mediante 3.000 remuestreos pareados por pregunta. Es una mejora modesta que no incluye el coste de comunicar los diccionarios. Puede empeorar una subtarea concreta. En OpenBookQA anticipar el final perdió 0,077 bits por final.

## ¿Cuánto se agrupan las expresiones?

Tokens originales por posición tras las 1.000 fusiones de segundo nivel. El control literal usa las mismas piezas de primer nivel y el mismo presupuesto de fusiones. La variante barajada usa una permutación.

| Conjunto | Literal | Barajada | Aprendida | Realizaciones nuevas de estructuras compuestas |
|---|---:|---:|---:|---:|
| GSM8K | 2,50 | 2,90 | 3,30 | 3.700 de 12.026 |
| ARC | 1,28 | 1,50 | 1,62 | 1.307 de 3.748 |
| CommonsenseQA | 1,27 | 1,47 | 1,56 | 793 de 2.341 |
| OpenBookQA | 1,26 | 1,48 | 1,59 | 1.542 de 4.448 |

Se cuentan apariciones con una combinación de variantes ausente del entrenamiento. Cambiar solo las cifras no cuenta. Las variantes, los valores y los diccionarios también ocupan memoria. La reducción de posiciones no establece por sí sola una reducción de bits ni de latencia.

## ¿Conservan el comportamiento de Qwen?

En 128 preguntas por conjunto sustituí una pieza que contenía letras por otra de su familia y por un control de otra familia con igual longitud en piezas primitivas, mismos huecos y frecuencia cercana a la del sustituto. Se conservan las cifras. Qwen congelado continuó ocho pasos greedy sin inyectar la continuación original. La prueba usa el modelo local mediante Transformers. La siguiente tabla mide la longitud media del prefijo idéntico al de la pieza original, hasta ocho pasos.

| Panel | Misma familia | Control | IC 95 % de la diferencia |
|---|---:|---:|---:|
| GSM8K | 3,04 | 0,82 | [1,55, 2,90] |
| ARC | 1,25 | 0,91 | [−0,13, 0,82] |
| CommonsenseQA | 0,92 | 0,70 | [−0,23, 0,67] |
| OpenBookQA | 0,61 | 0,61 | [−0,38, 0,40] |

La señal de intercambiabilidad solo es clara en matemáticas. Incluso allí, las ocho decisiones coincidieron en el 31,25 % de las sustituciones dentro de una familia. Es arriesgado declarar sinónimas dos piezas por su proximidad distribucional. Por ejemplo, el patrón 152255 incluye expresiones tan distintas como «is incorrect because» y «material through». Se conserva la redacción exacta.


## ¿Qué anticipan sobre el razonamiento?

Separé el aprendizaje de las representaciones del diagnóstico. El diagnóstico sí usa etiquetas, extraídas de expresiones explícitas en las respuestas del huésped. Recorté cada prefijo a 8 y 16 tokens antes del operador y volví a segmentarlo desde cero. Entrené una lectura lineal con regularización elegida en validación para distinguir suma, resta y multiplicación. La métrica es la media de acierto por clase en 839 eventos de 327 preguntas de GSM8K. Se conoce retrospectivamente que habrá un evento a esa distancia. Esta prueba no mide cuándo ocurre, si la operación es correcta ni el resultado.

| Historial | 8 tokens | 16 tokens |
|---|---:|---:|
| Piezas literales | 76,0 % | 70,1 % |
| Solo familias | 62,4 % | 58,4 % |
| Literales y familias aleatorias | 78,4 % | 68,9 % |
| Literales y familias aprendidas | 77,7 % | 70,6 % |
| Literales, familias y patrones | 75,3 % | 65,0 % |

Las características cuentan las últimas 24 unidades en tres franjas de distancia. Al añadir las familias, los intervalos del cambio respecto al literal incluyen cero en ambos horizontes. Descartar las variantes perjudica el diagnóstico.

### Representación contextual aprendida del futuro

Entrené por separado dos GRU de 128 unidades con 140.898 prefijos, sin etiquetas aritméticas. Reciben hasta 24 piezas literales de los últimos 120 tokens, con las cifras sustituidas por huecos. Una anticipa el próximo token de Qwen y la otra los de las distancias 1, 4, 8, 16, 24 y 32. Se distinguen los 1.024 tokens más frecuentes y una clase residual. Comparten inicialización, lotes y presupuesto de 2.400 actualizaciones. La validación seleccionó los pasos 1.600 y 2.000 respectivamente. Cada vector se centra con la media de entrenamiento y se normaliza. La red inicial sirve de control. Estos vectores son una prueba separada y todavía no definen las fronteras del diccionario.

| Representación congelada | 8 tokens | 16 tokens |
|---|---:|---:|
| GRU inicial | 48,3 % | 43,5 % |
| GRU a un paso | 54,3 % | 42,0 % |
| GRU a seis horizontes | 59,8 % | 52,1 % |
| Literal y GRU inicial | 77,1 % | 71,0 % |
| Literal y GRU a un paso | 77,3 % | 69,2 % |
| Literal y GRU a seis horizontes | 76,9 % | 69,8 % |

La predicción a seis horizontes aporta 5,5 puntos [1,3, 9,7] y 10,1 puntos [5,6, 14,7] frente al vector a un paso. Al añadirla a las piezas literales el cambio es de 0,9 puntos [−2,1, 3,7] y −0,3 [−2,5, 2,0]. Intervalos por remuestreo de preguntas, con una sola inicialización y un panel reutilizado. El contexto literal es una referencia informativa con más dimensiones. No se compararon modelos con idéntico coste de memoria.

## Conclusión y criterio para promover una familia a concepto

El vocabulario es útil como representación reversible de la escritura de Qwen. La prueba actual agrupa por frecuencia y distribución del contexto. La predicción y la intervención evalúan el resultado global después de agrupar. Aún falta usarlas para decidir cada fusión. Una hipótesis comprobable es separar dos variantes cuando, en contextos comparables, conservar su identidad mejora sistemáticamente la predicción del futuro de Qwen. Conviene distinguir las consecuencias de cambiar un valor de las de cambiar la transformación. La decisión debe validarse en preguntas y formulaciones reservadas, con controles de longitud y frecuencia. Hasta entonces mantendría accesible la variante exacta. Este trabajo usa textos generados y no da evidencia de haber recuperado los estados internos del huésped ni de acelerar su inferencia.

## Inspección y reproducción

Desde la raíz del proyecto en PowerShell, con el modelo local y los artefactos de roles02 disponibles, se puede inspeccionar una frase.

```powershell
$env:PYTHONPATH="lib/python"
.venv/Scripts/python.exe -B -m colony_world.tools.conceptlm_inspect --name roles02 "To determine how many hours we need, we calculate 15 + 7 = 22."
```

Los artefactos están en [roles02](runs/spiral-graph/state_traffic_01/predictor/roles02/). Véanse [predicción](runs/spiral-graph/state_traffic_01/predictor/roles02/held.json), [patrones](runs/spiral-graph/state_traffic_01/predictor/roles02/pattern_metrics.json), [intervenciones](runs/spiral-graph/state_traffic_01/predictor/roles02/swap_roles.json), [operaciones](runs/spiral-graph/state_traffic_01/predictor/roles02/reasoning.json) y [vectores](runs/spiral-graph/state_traffic_01/predictor/roles02/trace_probe.json).

Los módulos se ejecutan como `python -B -m colony_world.tools.conceptlm_NOMBRE --name roles02`. Para repetir sin sobrescribir, utilizar un nombre nuevo. Se requiere el tráfico original en `runs/spiral-graph/concept_lm_01/traffic.json`, los conjuntos locales y el modelo configurado en `vector_vllm_audit`. El módulo `domains` generó el panel inicial de roles01. El módulo `mixed` usa los identificadores de ese panel para excluirlos y requiere vLLM en Linux. Para repetir solo el análisis se puede copiar el archivo domains.json de roles02 al nuevo directorio. Ejecutar en orden `roles`, `score`, `held`, `patterns`, `reasoning`, `trace` y `trace_eval`. Las GRU requieren CUDA. La intervención independiente se ejecutó con `role_swap` en Linux con Transformers. Las pruebas locales se encuentran en `lib/python/tests/test_conceptlm_roles.py` y `lib/python/tests/test_conceptlm.py`.
