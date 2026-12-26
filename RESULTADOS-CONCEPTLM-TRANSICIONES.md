# ConceptLM · Transiciones del huésped y exclusión de operadores

## Qué queda demostrado

En tres operaciones elegidas de antemano, una lectura entrenada sobre estados de expresiones simbólicas de Qwen reconoce operaciones formuladas sin símbolos. El punto de lectura importa mucho. Identificar la operación es más fácil que predecir el estado entero y que resolver el ejercicio. La segmentación y los tres códigos de la prueba controlada son decisiones experimentales. Falta descubrir automáticamente el número de transformaciones y sus fronteras en respuestas libres.

## A. Exclusiones en el diccionario de tráfico

Se reutilizó roles02. Antes de optimizar el coste predictivo, cada familia se subdivide por la secuencia ordenada de operadores detectados en el texto de cada pieza del primer nivel. Se normalizan variantes como × y `\times`. El grupo sin símbolos queda separado. Solo se permite reasignar piezas con idéntica firma y número de huecos. Se conservan las variantes. Esta regla cubre los símbolos enumerados en [el código](lib/python/colony_world/tools/conceptlm_exclusions.py) y puede incluir usos no matemáticos como viñetas o asteriscos. No interpreta expresiones distribuidas entre varias piezas, ni demuestra equivalencia semántica entre piezas de firma idéntica.

De las 174 familias iniciales se pasó a 293. Tanto antes como después de optimizar se encontraron cero familias mezcladas. El control baraja las firmas dentro de cada familia conservando tamaños y generó 79 mezclas. Se verificó reconstrucción exacta de las 3.716 secuencias con los tres diccionarios. Los diccionarios nuevos son independientes de los patrones superiores anteriores.

Acierto equilibrado de la [prueba de anticipación](RESULTADOS-CONCEPTLM-CONSECUENCIAS.md) en GSM8K. Las primeras dos columnas condicionan retrospectivamente a que habrá un operador a distancia conocida. La última incluye 5.240 ventanas sin operación y 839 con operación.

| Familias | 8 tokens | 16 tokens | Ventanas de 16 |
|---|---:|---:|---:|
| Originales | 62,36 % | 58,35 % | 48,01 % |
| División aleatoria | 64,55 % | 60,75 % | 53,74 % |
| Exclusiones | 68,15 % | 60,74 % | 53,67 % |
| Exclusiones y optimización predictiva | 66,97 % | 60,03 % | 53,43 % |
| Identidad literal | 76,04 % | 70,10 % | 62,74 % |

Frente a la división aleatoria, el cambio por exclusiones a ocho tokens es de +3,60 puntos [0,74, 6,36]. A 16 tokens y en ventanas regulares los intervalos incluyen cero. Intervalos descriptivos del 95 % por pregunta, con una sola división aleatoria. [Resultados](runs/spiral-graph/state_traffic_01/predictor/roles02/exclusive_probe.json).

## B. Transiciones medidas sobre Qwen

Se generaron 8.544 entradas con vLLM local, invariancia por lote, temperatura cero y ocho tokens de respuesta. Cada entrada tiene tres fragmentos codificados por separado para fijar las fronteras. Se comprobó que la decodificación coincide con el texto y que los estados del prefijo son idénticos dentro de cada grupo. Se capturó el residual normalizado de 1.536 dimensiones tras los bloques de índices 1, 13 y 26, contando desde cero, en el prefijo, al final de la acción y en el espacio tras el delimitador de respuesta. La respuesta generada se reservó para un diagnóstico independiente.

* Entrenamiento con 320 pares de dos cifras × 3 operaciones × 4 redacciones. Solo una redacción contiene símbolos. Las pistas fijan tres códigos distintos para +, − y multiplicación en las 960 expresiones simbólicas.
* Primer panel con 128 pares nuevos × 3 × 7. El resumen principal incluye las cuatro formulaciones inéditas sin símbolos, 1.536 casos. El prefijo presenta ambos números antes de formular la tarea.
* Segundo panel con 96 pares adicionales × 3 × 7. Ninguna de sus 2.016 entradas contiene operadores explícitos. Cambian las siete plantillas, el idioma en una de ellas, el prefijo, la colocación de los operandos y el cierre. Los números aparecen en la pregunta. El prefijo ya no los contiene. En cada panel la mitad de los pares tiene tres cifras. Se usan enteros positivos con el mayor primero.

Se agruparon en tres códigos los estados de acción, los cambios de estado descontando una evolución lineal común o las diferencias de estado centradas dentro de cada terna con los mismos operandos y plantilla. El emparejamiento es información experimental adicional. Solo se utiliza al aprender los códigos. En el ajuste sin pistas se elige el menor error entre cinco inicializaciones y se alinean los nombres de los códigos con las clases de entrenamiento únicamente para medir. Con pistas, los símbolos inicializan los centros y quedan fijados. La lectura ridge predice el código de una entrada aislada. El control de solo símbolos ajusta directamente esa lectura a las 960 expresiones simbólicas sin utilizar las otras 2.880.

| Fuente de los códigos | Primer panel, fin de pregunta | Segundo panel, fin de pregunta | Segundo panel, cierre | Segundo panel, bloque 13 al cierre |
|---|---:|---:|---:|---:|
| Acción | 50,2 % | 33,5 % | 64,5 % | 53,2 % |
| Acción con pistas | 83,3 % | 38,1 % | 99,9 % | 83,5 % |
| Transición | 66,5 % | 47,8 % | 88,1 % | 57,9 % |
| Transición con pistas | 75,0 % | 47,7 % | 97,1 % | 68,8 % |
| Transición emparejada | 84,3 % | 49,3 % | 91,5 % | 79,7 % |
| Emparejada con pistas | 97,7 % | 39,2 % | 98,5 % | 70,6 % |
| Solo símbolos | 100 % | 47,6 % | 99,8 % | 90,0 % |
| Todas las etiquetas | 83,3 % | 38,1 % | 99,9 % | 83,5 % |

Las tres primeras columnas usan los bloques 13 y 26 restando el prefijo. En la tercera se ajusta otra lectura del mismo código con el cierre del entrenamiento. La última usa solo el estado del bloque 13 centrado sin restar prefijo. Ninguna lectura observa tokens de la respuesta. Leer al cierre ya observa el estado que definió la transición y es un diagnóstico de reconocimiento. El panel difícil se usó para exploración, con varias comparaciones y pocas plantillas distintas. Las 2.016 filas no son 2.016 formulaciones independientes.

## C. Predecir el vector posterior

Dentro del primer formato, la transición emparejada con pistas leída al final de la pregunta reduce el error cuadrático del estado de cierre en un 9,72 % frente a una evolución lineal común desde el prefijo. Al cambiar de formato lo aumenta un 5,06 %. Se pierde además el acceso a los operandos en el prefijo de referencia.

En el segundo panel se probó predecir el bloque 26 desde el bloque 13 en la misma posición de cierre. Frente al vector medio global de entrenamiento, elegir una media por código reduce el error un 2,66 % con solo símbolos y un 1,31 % con emparejamiento sin pistas. El emparejamiento con pistas aumenta el error un 0,46 %. Tres particiones aleatorias quedaron a menos de 0,05 puntos de la media global. Una regresión directa con regularización 30 reduce el error aproximadamente un 3,96 % frente a la misma media. Esta regularización se exploró en el propio panel y requiere confirmación. Ajustar una matriz por código superaba a una regresión con regularización 0,1, pero incluso la media global superaba esas matrices. No hay evidencia sólida de aceleración ni de superioridad del código para predecir el vector completo.

Qwen inició su respuesta con el número correcto en 1.139/1.536 y 1.440/2.016 casos respectivamente. Se comparó el entero inicial con la aritmética exacta, admitiendo separadores de miles. El reconocimiento de la operación no evalúa los operandos ni la ejecución correcta.

## Reproducción

Módulos en lib/python/colony_world/tools. Ejecutar mediante `python -B -m colony_world.tools.NOMBRE --name EJECUCION` con PYTHONPATH=lib/python. Las capturas requieren el entorno local de vLLM en WSL. Los archivos paired.pt existentes están protegidos frente a sobrescritura y permiten repetir solo el análisis. El primer registro de captura conserva el hash anterior a la incorporación del segundo panel.

| Módulo | Ejecución | Salida |
|---|---|---|
| conceptlm_exclusions | roles02 | exclusive_probe.json y diccionarios exclusive_* |
| conceptlm_effect_capture | effects01 y effects02 | paired.pt, paired.json |
| conceptlm_effect | effects01 | [effects.json](runs/spiral-graph/state_traffic_01/predictor/effects01/effects.json), codes.pt |
| conceptlm_effect_transfer | effects02 | [transfer.json](runs/spiral-graph/state_traffic_01/predictor/effects02/transfer.json) |
| conceptlm_effect_depth | effects02 | [depth.json](runs/spiral-graph/state_traffic_01/predictor/effects02/depth.json) |
