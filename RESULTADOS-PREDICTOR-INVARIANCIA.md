# Predictor independiente · C2.5 a C2.7

Quería distinguir tres capacidades. Reconocer una transformación fuera del formato de ajuste, seleccionar datos cambiando solo la consulta y anticipar la siguiente operación durante el tráfico real. Los ensayos se limitan a suma, resta y multiplicación. El azar uniforme para identificar una clase es 33,3 %. Reconocer la clase no implica calcular el resultado.

## C2.5 · Contraste entre operaciones

Capturé 8.832 expresiones sintéticas (124.800 posiciones) en prefill causal de Qwen con vLLM determinista, sin incluir respuestas. Usé la proyección anterior de las capas 2 y 27. Las primeras ocho expresiones dieron las mismas representaciones proyectadas en lotes de 8 y 64.

Cada pareja de operandos aparece con las tres operaciones. En el entrenamiento contrastivo cada positivo cambia simultáneamente el formato y los dos números como pareja, aunque puede coincidir un número suelto. Los dos negativos conservan la pareja y el formato y cambian la operación. Entrené un codificador con atención aprendida en las últimas 32 posiciones y salida unitaria de 32 dimensiones. Lo comparé con la misma red entrenada por entropía cruzada, con idénticos lotes, 450 actualizaciones y tres semillas (103, 211 y 317). Para evaluar ambos usé el prototipo medio normalizado de cada clase de entrenamiento.

Separé 256 pares para ajuste en seis formatos, 64 para validación y 192 para evaluación. De estos últimos, 96 son de dos cifras y 96 de tres. Los números son positivos, distintos y el primero es mayor. Esto deja fuera la resta con resultado negativo y las expresiones compuestas. Cada fila de evaluación utiliza 576 expresiones, pero son los mismos pares en los siete formatos. El test en símbolos reutiliza la plantilla, con números nuevos. Los otros seis formatos se mantuvieron fuera del ajuste.

| Reconocimiento de la operación | Contraste | Clasificación |
|---|---:|---:|
| Símbolos conocidos con nuevas parejas | 100 % | 100 % |
| Paréntesis y nuevo formato | 45,6 % | 56,2 % |
| Pregunta reformulada | 73,4 % | 71,5 % |
| Número distractor | 88,8 % | 100 % |
| Historia indirecta | 35,2 % | 53,0 % |
| Español | 73,0 % | 78,5 % |
| Operación que debe ignorarse | 88,6 % | 94,7 % |
| Media de los seis formatos nuevos | 67,4 % | 75,7 % |

Promediar los estados originales obtuvo 71,6 % y usar solo el último dio 47,0 % en esos seis formatos. Las semillas importan. En español el contraste varió de 54,9 a 97,6 %. En los nuevos formatos dio 69,0 % en dos cifras y 65,9 % en tres.

La prueba geométrica exige que el concepto quede más cerca de una expresión simbólica de la misma clase con otros números que de ambas alternativas con sus propios números y redacción. Pasaron el 54,7 % con contraste, 71,6 % con clasificación y 0 % con el promedio simple. Los prototipos pueden discriminar clases aunque un vecino individual esté dominado por la similitud superficial.

En las trazas GSM8K de 640 a 895, al leer el igual, los codificadores sintéticos reconocieron la operación con un 63,6 % y un 68,6 % de exactitud equilibrada respectivamente. Aquí se usaron 260 expresiones tras filtrar las combinaciones vistas en las primeras 512 trazas reales. La extracción para este estudio acepta igual al final de la ventana y puede diferir en unos pocos casos del filtro anterior. No hay control de coincidencias de números con el corpus sintético en esta comparación.

## C2.6 · Una memoria y tres consultas

Construí 192 memorias de tres entradas. Cada clave es el concepto de una expresión simbólica con una pareja distinta y el valor son los dos números exactos de esa expresión. Los tres valores difieren de la pareja de la consulta. Se permutan los huecos una vez y se mantienen idénticos al cambiar la operación de la consulta. Se elige por similitud coseno sin entrenar un selector adicional. El objetivo es recuperar la pareja asociada a la operación solicitada, no los números escritos en la consulta.

| Seis formatos nuevos | Pareja correcta | Las tres consultas correctas | Consulta nula | Consulta rotada |
|---|---:|---:|---:|---:|
| Promedio de estados | 42,9 % | 3,1 % | 33,3 % | 28,6 % |
| Contraste | 67,2 % | 34,2 % | 33,3 % | 12,3 % |
| Clasificación | 75,4 % | 51,0 % | 33,3 % | 11,0 % |

Con símbolos ambos modelos acertaron las tres consultas en todas las memorias. Con historias indirectas, el contraste solo lo hizo en el 0,2 % y la clasificación en el 16,5 %. La rotación entrega deliberadamente una de las otras dos consultas. La caída muestra que la decisión depende del vector de consulta. La memoria está construida con un único candidato de cada tipo. Sigue sin probarse la desambiguación entre varias parejas de la misma clase en una memoria extraída de texto libre.

## C2.7 · Cuándo conservar un estado

Se etiquetaron mediante expresiones regulares las posiciones de las respuestas de GSM8K que preceden en 1 a 16 tokens a un operador de una ecuación infija. Se predice la operación que Qwen escribió. El signo, el resultado y la distancia al signo no se entregan al lector. Se permite ver el prefijo, incluidas las explicaciones previas de Qwen. La ventana se acorta si otra operación la invade. Las etiquetas se usan para entrenar y para delimitar la evaluación. En ejecución el detector procesa todas las posiciones sin reglas aritméticas. La métrica queda condicionada a que una operación esté próxima. No se midió detectar si habrá alguna ni la exactitud de la respuesta.

El lector recibe el estado actual de las capas 2 y 27, opcionalmente concatenado con un vector de 32 dimensiones calculado a partir de hasta 32 posiciones reales. El codificador se mantiene congelado. Se ajusta el lector en las primeras 384 preguntas, se calibra su temperatura y se ajusta el detector en las siguientes 128. En los índices 512–639 se selecciona cuánto favorecer los cortes al aumentar el tiempo transcurrido, con un objetivo del 25 % de estados. Se conserva siempre el primero y se limita a ocho la distancia entre cortes.

Primero se probó la divergencia KL entre predicciones consecutivas. Con contraste 103 y estado real dio 0,870 bits frente a 0,766 para cortes fijos en los índices 640–895. Una divergencia grande puede indicar un cambio hacia la operación equivocada. Por eso se entrenó otro detector para predecir la mejora del logaritmo de la probabilidad de la clase observada frente a 1, 2 y 4 pasos antes. El objetivo se acota a ±2 bits y vale cero fuera de las ventanas etiquetadas y al inicio. Solo recibe los vectores disponibles y estadísticas causales de entropía. Se lo denomina ganancia con signo en las tablas.

### Exploración inicial en 256 preguntas

Con estado y codificador contrastivo, en 6.538 posiciones el corte fijo dio 74,6 % de exactitud equilibrada y 0,771 bits. La ganancia con signo dio 82,1 % y 0,583 bits. Con estado más clasificador se obtuvo 82,9 % y 0,587 bits. Estos datos se usaron para orientar los nuevos ensayos.

### Réplica congelada en 128 preguntas

Los índices 896–1023 se capturaron después de congelar modelos y política. Las 16.384 posiciones de control de las capas 26 y 28 coincidieron bit a bit con los archivos deterministas. Aparecieron 195 operaciones evaluables en 97 preguntas, con 3.116 posiciones previas. Son preguntas apartadas para esta serie, procedentes del tráfico anterior de la GRU. Se añadió el control por confianza (entropía baja) con calibración en 512–639. Resultados medios sobre tres semillas del codificador. El lector y el detector usan semillas fijas.

| Política, estado más contraste | Estados guardados | Acierto equilibrado | Bits por posición ↓ |
|---|---:|---:|---:|
| Fijo cada cuatro | 25,0 % | 76,4 % | 0,741 |
| Ganancia de tokens de C2.1 con antigüedad | 25,1 % | 74,5 % | 0,766 |
| Usar siempre el estado más reciente | 100 % | 77,4 % | 0,686 |
| Confianza y antigüedad | 25,3 % | 79,3 % | 0,727 |
| Ganancia con signo y antigüedad | 25,0 % | 81,1 % | 0,643 |

El ahorro medio del contraste con ganancia con signo fue 0,098 bits frente a fijo (intervalo descriptivo del 95 % entre 0,027 y 0,167) y 0,084 frente a confianza (entre 0,017 y 0,157). Se promediaron diferencias por posición entre semillas y se remuestrearon 5.000 veces preguntas completas. Los controles sin codificador y con uno aleatorio dieron 78,1 % y 79,6 % con ganancia con signo. Parte de la ventaja procede de la selección temporal y del acceso a historial, incluso sin aprender la representación contrastiva.

| Acierto según distancia al signo | 16 tokens | 8 | 4 | 1 | Global | Bits ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Estado y contraste, fijo | 68,7 % | 75,1 % | 82,9 % | 91,0 % | 76,4 % | 0,741 |
| Estado y contraste, ganancia con signo | 72,5 % | 80,7 % | 88,5 % | 98,9 % | 81,1 % | 0,643 |
| Estado y clasificación, ganancia con signo | 71,3 % | 83,5 % | 88,6 % | 99,3 % | 82,5 % | 0,601 |

El control que actualiza siempre reemplaza la predicción anterior por la última. Un lector que integre de manera óptima todo el historial no fue evaluado. La mejora sugiere que mantener algunas decisiones útiles evita sustituirlas por predicciones peores. El detector todavía consulta Qwen en cada posición. Guardar una cuarta parte de los estados no implica ejecutar una cuarta parte del cómputo.

**Decisión experimental.** Usaría como referencia el clasificador y la política de ganancia con signo. Mantendría el contraste como control. Falta demostrar que la unidad guardada contiene lo necesario para predecir la siguiente sin observar las posiciones reales intermedias. Para comprobarlo, mediría desde el último corte cerrado el tipo de la siguiente operación, la pareja vinculada y la distancia al siguiente corte, incluyendo ejemplos donde no ocurre ninguna operación.

## Reproducción

Con los archivos de concepts01, concepts02 y deterministic_scale01 intactos, usar PYTHONPATH=lib/python y ejecutar `python -B -m colony_world.tools.MODULO --name concepts04` con un nombre de salida nuevo. Los artefactos publicados corresponden a concepts03.

1. [semantic_capture](lib/python/colony_world/tools/semantic_capture.py) en WSL con vLLM determinista.
2. [semantic_invariance](lib/python/colony_world/tools/semantic_invariance.py), [semantic_forecast](lib/python/colony_world/tools/semantic_forecast.py) y [semantic_signed](lib/python/colony_world/tools/semantic_signed.py) con PyTorch CUDA.
3. [semantic_replay](lib/python/colony_world/tools/semantic_replay.py) en WSL, reutilizando la captura con el intervalo de réplica. Después [semantic_replica](lib/python/colony_world/tools/semantic_replica.py) con PyTorch CUDA.
4. [Pruebas](lib/python/tests/test_semantic_predictor.py) de separación de parejas, ventanas causales, extracción del signo y permutación de consultas.

Resultados de [invariancia y memoria](runs/spiral-graph/state_traffic_01/predictor/concepts03/invariance.json), [primer detector](runs/spiral-graph/state_traffic_01/predictor/concepts03/forecast.json), [ganancia con signo](runs/spiral-graph/state_traffic_01/predictor/concepts03/signed.json) y [réplica](runs/spiral-graph/state_traffic_01/predictor/concepts03/replica.json).
