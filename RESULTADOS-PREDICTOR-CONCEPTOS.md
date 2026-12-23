# C0–C2 · ¿Qué conservar de Qwen al agrupar tokens?

Experimento exploratorio en GSM8K. Se mide qué se puede leer de estados del huésped. No se ha entrenado un generador de conceptos ni se ha medido aceleración. Se mantienen fuera las colonias.

## Datos y controles

Reproduje en vLLM determinista 768 prefijos con sus continuaciones greedy archivadas mediante prefill causal. Las capas 26 y 28 coincidieron bit a bit en las 98.288 posiciones disponibles para control. Para las 28 capas conservé el residual normalizado tras cada bloque, proyectado de 1.536 a 192 dimensiones con la misma matriz gaussiana fija. Se capturaron 166.398 posiciones de respuesta. Las mediciones dependen de esa proyección y del tipo de lector.

Usé 512 preguntas para ajustar, 128 para seleccionar y las 128 de diagnóstico anteriores para comparar. Detecté por expresión regular 1.230 ecuaciones infijas sencillas con resultado numérico y token « =». En C0 y C2 descarté división por escasez y combinaciones exactas de operación y ambos operandos vistas en entrenamiento al evaluar. Quedaron 804 ejemplos de ajuste, 122 de validación y 146 de evaluación en 91 preguntas. Los formatos pueden repetirse. Los ejemplos de una pregunta están correlacionados.

Las cuatro tareas son reconocer suma, resta o multiplicación, recuperar el último dígito de cada operando y anticipar la primera cifra que Qwen escribió como resultado. Se evalúa al leer « =», sin acceder al resultado. Las etiquetas describen la traza, incluidos sus posibles errores. Se informa exactitud equilibrada por clase con clasificadores lineales regularizados. Azar uniforme del 33,3 % para operación y 10 % para dígitos. Las variantes añadidas tras observar los resultados son exploratorias.

## C0 · Reutilización

Elegí la capa 2 por la media de las tres lecturas retrospectivas en validación y la 27 por la primera cifra futura. Resultados de evaluación en porcentaje.

| Capa | Operación | Izquierda | Derecha | Resultado |
|---|---:|---:|---:|---:|
| 2 | 99,4 | 23,7 | 79,5 | 9,8 |
| 3 | 99,4 | 42,0 | 67,7 | 8,0 |
| 23 | 97,3 | 36,5 | 48,1 | 10,3 |
| 24 | 97,9 | 42,7 | 38,5 | 35,1 |
| 26 | 96,1 | 40,1 | 41,8 | 52,4 |
| 27 | 96,6 | 38,7 | 42,7 | 57,3 |
| 28 | 96,1 | 35,1 | 44,1 | 55,3 |
| 2 y 27 | 99,4 | 40,3 | 79,3 | 53,4 |

Control de transferencia de formato. Al entrenar en expresiones sin llaves y evaluar con unidades entre llaves (26 casos), la lectura de la operación fue 33,3 % en la capa 2 y 93,5 % en la 27. En sentido inverso (120 casos) fue 66,7 % y 83,0 %. Puede influir la longitud, el vocabulario o la mezcla de problemas. La capa tardía es la candidata más estable entre estos formatos. No se puede fechar la aparición de un concepto por la primera capa donde funciona un clasificador.

## C1 · Fronteras

Usé como referencias débiles el corte anterior al primer número y el posterior al resultado. Son 205 expresiones en evaluación. Hay 1.409 pares de dígitos contiguos. Cada decisión usa el prefijo disponible. La entropía se calcula con el cabezal de Qwen para la distribución siguiente y el cambio mide distancia coseno entre estados centrados consecutivos de la capa 2. Umbrales ajustados en entrenamiento para aproximadamente un corte cada cuatro tokens.

| Política | Inicios detectados | Finales detectados | Pares de dígitos partidos |
|---|---:|---:|---:|
| Fija | 28,3 % | 24,4 % | 24,3 % |
| Aleatoria | 25,4 % | 22,9 % | 26,0 % |
| Frecuencia por token | 99,5 % | 100 % | 100 % |
| Cambio vectorial | 19,0 % | 0,5 % | 2,2 % |
| Entropía | 15,6 % | 14,6 % | 1,1 % |
| Lineal capa 2 | 99,0 % | 98,0 % | 54,2 % |
| Lineal + detector de continuación numérica capa 28 | 98,5 % | 100 % | 0,64 % |

El último método corta 9 de 1.409 pares. Solo el 5,85 % de sus cortes coincide con las dos referencias aritméticas. La mayoría de los demás cortes carecen de etiquetas semánticas. El detector numérico cubre dígitos consecutivos, no garantiza conservar decimales, signos o unidades.

En una prueba aparte sin cuota de cortes entrené clasificadores para inicio, final y resto con umbral elegido por F1 en validación. F1 de inicio y final respectivamente del 57,4 y 61,5 % en capa 2, 68,0 y 78,9 % en capa 27 y 73,6 y 83,4 % combinadas. La combinación alcanzó precisión y cobertura del 65,3 y 84,4 % al inicio y del 76,4 y 91,7 % al final. No hubo descubrimiento semántico general sin supervisión.

## C2 · Cómo representar un segmento

Comparé la última unidad cerrada al llegar a « =» con una variante que obliga a cerrar además en ese token. La primera acaba en promedio 1,60 tokens antes de la consulta. La longitud media cambia de 3,94 a 3,71 tokens. Se concatenan el promedio y el último estado de las capas 2 y 27, centrados y normalizados por separado. Se ajustan los códigos y los lectores por variante en entrenamiento.

| Cierre y representación | Operación | Izquierda | Derecha | Resultado |
|---|---:|---:|---:|---:|
| Aprendido, continua | 95,1 | 21,3 | 88,2 | 11,2 |
| Aprendido, 256 centroides | 41,0 | 8,5 | 40,8 | 6,9 |
| Aprendido, centroide + 64 componentes | 92,7 | 15,8 | 86,8 | 10,7 |
| También en =, continua | 98,2 | 38,1 | 72,5 | 52,3 |
| También en =, 256 centroides | 55,7 | 4,5 | 11,6 | 8,2 |
| También en =, centroide + 64 componentes | 94,3 | 35,9 | 30,4 | 37,2 |
| También en =, 64 componentes principales | 94,5 | 33,8 | 36,3 | 38,4 |

El cierre adicional da acceso al procesamiento real del signo por Qwen. Es una regla explícita. Sigue pendiente aprender cuándo emitir ese estado desde el predictor. Un lector de una sola unidad también puede perder información que una secuencia conservaría.

En un control con diccionario especializado en 1.917 posiciones « =» de entrenamiento, usando solo los dos estados finales, un ID de 256 recuperó 93,2 % de operaciones y 5,5 % de primeras cifras. Con 16 índices de 256 centroides sobre grupos de componentes principales se alcanzó 95,8 % y 40,4 %. Los 16 bytes teóricos por posición excluyen las tablas. La comparación cambia tanto la entrada como el conjunto de ajuste frente al diccionario general.

**Conclusión.** Conservaría el último estado temprano del operando y el tardío de la transición por separado. Antes de entrenar un generador, comprobaría en preguntas nuevas si ese par conserva operandos completos y resultados a través de cambios de formato. En esta fase solo se recuperaron dígitos individuales.

## Reproducción

Con PYTHONPATH=lib/python ejecutar en orden `python -B -m colony_world.tools.MODULO --name concepts01` sustituyendo MODULO por [concept_layers](lib/python/colony_world/tools/concept_layers.py) en WSL con vLLM, después [concept_probes](lib/python/colony_world/tools/concept_probes.py) y [concept_audit](lib/python/colony_world/tools/concept_audit.py) con PyTorch CUDA y tokenizers. Usar otro nombre para una captura nueva. Las asignaciones GPU de k-means pueden variar por redondeo. [Pruebas](lib/python/tests/test_concept_probes.py) de extracción y aislamiento de etiquetas. [Resultados completos](runs/spiral-graph/state_traffic_01/predictor/concepts01/concepts.json) y [transferencia y fronteras](runs/spiral-graph/state_traffic_01/predictor/concepts01/audit.json).
