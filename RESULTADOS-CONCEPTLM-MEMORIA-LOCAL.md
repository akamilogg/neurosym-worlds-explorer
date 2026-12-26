# ConceptLM · Diccionario local de piezas raras

## Pregunta y diseño

[T](RESULTADOS-CONCEPTLM-SIN-FAMILIAS.md) comprime y reconstruye sin pérdida las trazas observadas. Sin embargo, cuando una pieza literal está fuera del vocabulario, el archivo conserva su ID de Qwen en 18 bits adicionales y el Transformer recibe el símbolo genérico de escape. En generación ese símbolo está deshabilitado. La copia de dos a doce tokens permite recuperar algunos literales dentro de frases. Faltaba una referencia de un solo token.

Se reservaron 32 clases literales de las 6.144 que nunca aparecieron como objetivos de entrenamiento en T. Se eligieron los últimos 32 índices elegibles, sin consultar validación ni prueba. Los identificadores locales se asignan por orden de primera aparición a tokens del enunciado fuera del vocabulario literal restante. Se excluyen las instrucciones añadidas por la plantilla. El diccionario se reconstruye solo con el enunciado. Ninguna pregunta de esta colección necesitó más de 22 entradas. Un exceso queda sujeto al mecanismo de escape original.

* **T** conserva el codificador de referencia.
* **U** reutiliza esos códigos para escribir y leer una pieza rara del enunciado en una posición. Al generar, las direcciones locales inexistentes quedan enmascaradas. El coste predictivo se calcula con el mismo softmax completo de entrenamiento, sin descontar las direcciones inválidas.
* **V** añade a U el mismo embedding del identificador local dentro de las claves y los resúmenes de copia. También se aplica a reapariciones de esa pieza en el historial. Esto sustituye el ID global de memoria cuando existía. No se asignan vectores adicionales.

* **W** parte de V y añade los dos tokens anteriores de la fuente a la clave de atención con pesos 0,25 y 0,125. Mantiene los dos tokens de comienzo con pesos 1 y 0,5. Solo se consulta texto ya visible.

Las cuatro variantes mantienen los 2.583.499 parámetros del Transformer causal, sus embeddings independientes, la segmentación y las 85.233 posiciones de respuesta de prueba. U, V y W tienen las mismas etiquetas. Las referencias nuevas dependen de la pregunta y no fijan familias semánticas. Los 32 índices reservados se cargan como 416 bits de metadatos. Los datos se mantienen en el mismo panel exploratorio de 2.688 preguntas para entrenamiento, 256 para validación y 832 para prueba. Se entrenaron cuatro épocas por semilla y se seleccionó por validación.

## Qué se recupera

Hay 1.089 usos de los códigos locales al entrenar, 272 en validación y 683 en prueba. De 5.827 escapes en prueba, 682 pasan a ser referencias. Entre las tres apariciones de clases reutilizadas, una encuentra referencia y dos necesitan escape. Quedan 5.147 escapes. Las 685 posiciones que cambian de código se contabilizan aparte. Entre los ejemplos aparecen «Alice», «Palmer», «quilt» y «commission». Ninguna de las 683 referencias contiene cifras. Un token de Qwen puede representar un fragmento, una palabra o un signo. El experimento no descubre automáticamente entidades completas.


## Coste predictivo y acceso a la memoria

| Variante | Semilla 103 | 211 | 307 | Media en bits/token | Copias con ID desconocido | Copias con clave ambigua |
|---|---:|---:|---:|---:|---:|---:|
| T | 4,3333 | 4,3192 | 4,3179 | 4,3235 | 3.629 | 5.025 |
| U | 4,2815 | 4,2686 | 4,2732 | 4,2744 | 3.629 | 5.025 |
| V | 4,2784 | 4,2659 | 4,2748 | 4,2730 | 666 | 4.527 |
| W | 4,2829 | 4,2706 | 4,2742 | 4,2759 | 666 | 1.263 |

De los 170.385 tokens de Qwen, se ahorran en promedio 0,05044 bits por token con V frente a T. El intervalo descriptivo por 3.000 remuestreos pareados de preguntas tras promediar semillas es [0,04523, 0,05580]. La diferencia entre U y V es pequeña y cambia de signo en una semilla. En las 685 posiciones modificadas el coste pasa de 15.200 a 7.395 bits. Esas posiciones explican el 90,8 % del ahorro neto de V. El ahorro directo al evitar 680 escapes netos es 12.240 bits antes de sumar el coste de predecir los nuevos códigos. La mejora global procede en buena medida del formato de codificación.

Se identificaron 15.135 instrucciones de copia de 2 a 12 tokens en las trazas de prueba. Se cuenta una ambigüedad cuando hay otra dirección legal con la misma secuencia de identificadores usada para formar la clave y contenido diferente a la longitud objetivo. El conteo no incluye coincidencias accidentales entre vectores diferentes. El resumen que se realimenta al copiar sigue siendo una media que pierde el orden interno.

| Modelo | Dirección de referencia | Texto con longitud real | Texto y longitud predichos |
|---|---:|---:|---:|
| T | 8,33 % | 11,76 % | 3,60 % |
| U | 8,44 % | 11,97 % | 3,72 % |
| V | 8,45 % | 11,97 % | 3,69 % |
| W | 10,74 % | 13,53 % | 4,11 % |

Se suministra el prefijo real y se sabe que toca copiar. Se toma la dirección de máxima puntuación. Las dos últimas columnas aceptan cualquier dirección que produzca la secuencia exacta. La última exige además que el máximo de la distribución de longitud sea correcto, antes de renormalizar por espacio disponible. W mejora el primer acierto en las tres semillas frente a V. El resultado sigue siendo bajo y empeora el coste global en 0,00284 bits/token. Actualmente la longitud se predice desde el estado del Transformer sin condicionar explícitamente en la dirección elegida.

En generación desde 16 preguntas a temperatura 0,85 y semilla 103, T recupera 160 de 259 bigramas de Qwen que la respuesta del huésped repite del enunciado. U recupera 150, V 157 y W 128. Para números presentes en ambos textos, las cifras son 11, 12, 11 y 9 sobre 13. Para palabras con inicial mayúscula son 11, 10, 11 y 10 sobre 16. Esta última heurística incluye palabras comunes. La coincidencia lexical no garantiza que el número o la palabra se use correctamente. El panel es pequeño y se ha consultado anteriormente.

**Decisión.** Conservar V como control de coste y W como control de recuperación. Probar a continuación la selección de fragmentos completos con atención, puntuando juntas dirección y longitud y acumulando la probabilidad de ocurrencias equivalentes. Comparar tanto copia condicionada como generación autónoma.

## Recuperación de referencias

La etiqueta local correcta no resultó la primera opción en ninguna de las 683 posiciones con U, V ni W, en ninguna de las tres semillas. La comparación es entre clases de salida, incluida la clase de copia agregada. Se excluyen el escape y las direcciones locales inexistentes, como en la generación. No equivale a comparar todas las cadenas posibles de texto.

Al avisar al modelo de que debe elegir una dirección local y limitar la elección a ellas, quedan 681 casos con dos o más alternativas. U elige la correcta en el 21,6 % de media y V en el 20,7 %. Elegir uniformemente entre las disponibles daría un 17,8 % en expectativa y elegir siempre la primera acierta un 14,5 %. Este diagnóstico utiliza prefijos reales y conoce el tipo de la siguiente unidad.

En el primer problema de GSM8K, «Dakota» se reparte en varias piezas. El diccionario registra «ak» y «ota» por separado, además de palabras como « cocoa». T, U y V introducen «Lionel» en la primera frase a temperatura 0,85. La capacidad de reconstruir una pieza aislada es insuficiente para mantener la identidad del referente.

## Comprobaciones y reproducción

Las trazas completas conservan la segmentación anterior. Se comprueba que las referencias locales se construyen solo a partir de la pregunta y que los límites de las copias impiden usar la continuación real durante la generación. Se ensayan los casos de desbordamiento, dos fragmentos idénticos en contextos distintos y el cambio del futuro bajo una máscara causal. Pasaron 38 pruebas de ConceptLM.

Partir de general01 con T listo. Ejecutar módulos con PYTHONPATH=lib/python mediante `python -B -m colony_world.tools.conceptlm_NOMBRE --name general01`. Configurar las variables solo en su invocación.

1. k_slots produce U, V y W.
2. general_train con CLM_ARMS=UVW y CLM_SEEDS=103,211,307.
3. general_dream con CLM_ARMS=UVW por defecto y después con CLM_JOINT=1.
4. k_slots_eval compara con T. general_inspect permite observar una pregunta y una traza nuevas con --variant U, V o W.

[Diccionario](lib/python/colony_world/tools/conceptlm_k_slots.py) · [Auditoría](lib/python/colony_world/tools/conceptlm_k_slots_eval.py) · [Métricas](runs/spiral-graph/state_traffic_01/predictor/general01/slots_eval.json) · [Generaciones de V](runs/spiral-graph/state_traffic_01/predictor/general01/V_free.json)
