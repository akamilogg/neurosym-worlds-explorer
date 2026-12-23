# Predictor independiente · C2.1 a C2.4

## Qué se probó

Pregunté si un modelo puede aprender cuándo merece la pena guardar un estado de Qwen sin recibir reglas de segmentación aritmética. Comparé luego qué conserva cada estado, si puede apuntar a operandos completos y si transfiere entre formatos. Se observan prefijos reales en todo el experimento. No hay generación autónoma ni medición de velocidad.

Usé los residuales proyectados de las capas 2 y 27 elegidas en C0. Se conservó la misma proyección de 192 dimensiones por capa. Las preguntas 0–383 de concepts01 entrenaron el lector de futuro, 384–511 el detector de cortes y 512–639 sirvieron de validación. El codificador y los lectores de diagnóstico usaron las primeras 512. Las 256 preguntas de los índices 640–895 quedaron fuera de los ajustes de esta serie y de C0. Proceden del tráfico determinista empleado anteriormente para la GRU. El replay causal de esas 256 preguntas coincidió bit a bit en las capas 26 y 28 con las 32.699 posiciones disponibles para control. Las pruebas son exploratorias, con una semilla de entrenamiento. La variante con tiempo entre cortes se diseñó después de observar el fallo inicial. Los intervalos son descriptivos, por remuestreo pareado de preguntas, sin corregir por comparaciones.

## C2.1 · Ganancia predictiva sin reglas aritméticas

Para horizontes 1, 2, 4 y 8, comparé el logaritmo en base dos de la probabilidad asignada al mismo token futuro desde el estado actual y el anterior. Un lector compartido conoce la distancia al objetivo. Un segundo modelo aprende a anticipar la diferencia media viendo solo los dos estados disponibles. Al usarlo, el primer estado de cada respuesta se conserva y el intervalo máximo es ocho. Los umbrales buscan una tasa del 25 %. Los ejemplos de ecuaciones nunca intervienen en el entrenamiento ni en la selección de esta política.

El lector usa los 512 tokens más frecuentes y una clase común para el resto. Cubren individualmente el 86,1 % de las posiciones de evaluación. Las cifras son pérdidas predictivas de ese lector en bits por posición, no entropía del vocabulario completo ni información mutua exacta. Cada posición se evalúa desde el último estado conservado y su antigüedad. La media da igual peso a cada pregunta.

| Política | Estados guardados | Antigüedad media | Bits por posición ↓ |
|---|---:|---:|---:|
| Todos | 100 % | 0 | 0,809 |
| Fija cada 4 | 25,04 % | 1,50 | 3,019 |
| Aleatoria | 25,11 % | 2,31 | 3,375 |
| Cambio de estado | 25,36 % | 2,48 | 3,442 |
| Ganancia | 24,18 % | 2,45 | 3,119 |
| Ganancia y tiempo | 24,89 % | 1,73 | 2,979 |

La estimación correlacionó 0,373 con la ganancia observada. Los cortes de ganancia pura seleccionaron posiciones con 1,517 bits de ganancia local frente a 0,933 con cortes fijos. Agruparse en esas posiciones dejó otras demasiado lejos del último corte. Añadir 0,5 por paso transcurrido al marcador y cortar al alcanzar 3,026 fue la mejor de seis alternativas en validación. El ahorro frente a cortes fijos fue 0,039 bits, IC descriptivo del 95 % [0,007, 0,072]. Conservar todos los estados sigue dando mucha más información.

En 412 expresiones detectadas a posteriori, ganancia y tiempo capturó el 6,1 % de inicios y el 40,0 % de finales. Partió el 24,7 % de 2.805 pares contiguos de dígitos. Los cortes fijos dieron 22,8 %, 25,2 % y 25,2 % respectivamente. La señal predictiva favorece ciertos finales. Sigue faltando evidencia de segmentación semántica general.

## C2.3 · Aprendizaje de códigos composicionales

Aprendí 128 decisiones binarias con gradiente aproximado, empaquetadas en 16 bytes por estado. El lector anterior permaneció congelado. Los tres modelos usan las mismas entradas y 1.400 actualizaciones. Comparé reconstrucción pura con reconstrucción más 0,25 veces la pérdida predictiva en nats. El control continuo usa 128 coordenadas sin binarizar.

| Representación | MSE de reconstrucción ↓ | Bits, cortes fijos ↓ | Bits, ganancia y tiempo ↓ |
|---|---:|---:|---:|
| Original | 0 | 3,019 | 2,979 |
| Binaria de reconstrucción | 0,309 | 3,897 | 3,991 |
| Binaria predictiva | 0,425 | 3,299 | 3,296 |
| Continua predictiva | 0,317 | 3,061 | 3,034 |

La binaria predictiva mejora la previsión aunque reconstruya peor. Tras binarizar, la diferencia entre las dos políticas de corte es muy pequeña. El coste de los 16 bytes excluye las posiciones, los pesos, el cálculo de Qwen y la memoria auxiliar. No se comprueba que cada combinación de bits denote una operación.

## C2.2 · Referencias a operandos completos

El puntero se ajustó aparte con las 804 etiquetas de expresiones de entrenamiento. Hay reglas para detectar menciones numéricas y etiquetas para ajustar este componente. Ninguna llega al detector de cortes. Guardé hasta ocho cadenas numéricas en orden con los estados de antes y del final de cada mención. El puntero puntúa pares ordenados y copia los dos valores. La métrica exige coincidencia exacta de ambas cadenas, en orden. No distingue dos menciones de idéntico valor.

Al evaluar en el signo igual se excluyeron combinaciones exactas de operación y operandos presentes en ajuste y se omitió división por escasez. Quedaron 257 expresiones de 157 preguntas. El conjunto está sesgado a expresiones infijas simples. En ellas copiar los dos últimos números con el prefijo completo consigue 100 % por construcción.

| Información disponible | Dos operandos exactos |
|---|---:|
| Memoria hasta el último corte fijo | 53,3 % |
| Memoria hasta el último corte por ganancia y tiempo | 49,0 % |
| Memoria hasta el cursor, consulta del último corte por ganancia y tiempo | 89,5 % |
| Igual, consulta reconstruida de 16 bytes | 87,5 % |
| Igual, consulta anulada | 84,4 % |
| Igual, consulta intercambiada | 86,4 % |
| Memoria y consulta actualizadas hasta el cursor | 94,9 % |

La memoria actualizada necesita seguir observando los tokens reales y sus estados aunque no haya un corte. No es gratuita ni está disponible automáticamente en una trayectoria autónoma. Antes de calcular cada mención se trunca el prefijo observado, por lo que un cierre intermedio puede guardar solo parte de una cifra. La memoria aquí son estados de Qwen sin comprimir. En FP32 las dos claves de 384 coordenadas por cada una de las ocho menciones ocupan hasta 24 KiB por secuencia, además de los valores.

## C2.4 · Transferencia y controles

Lectores lineales ajustados en la traza aritmética original. Exactitud equilibrada por clase. El resultado representa solo el primer dígito generado por Qwen en las expresiones archivadas. No se verificó la corrección aritmética de esas generaciones.

| Representación | Operación | Última cifra A | Última cifra B | Primera cifra del resultado |
|---|---:|---:|---:|---:|
| Estado real al leer el igual | 96,8 % | 34,4 % | 77,5 % | 55,1 % |
| Corte fijo | 91,2 % | 11,5 % | 54,7 % | 14,0 % |
| Ganancia y tiempo | 92,6 % | 14,6 % | 56,7 % | 21,8 % |
| Código binario predictivo | 70,0 % | 11,5 % | 30,8 % | 16,2 % |
| Código continuo predictivo | 82,8 % | 21,2 % | 53,5 % | 20,0 % |

Cada uno de 240 pares sintéticos se presentó en siete plantillas mediante prefill causal. Se excluyeron cuatro combinaciones conocidas y quedaron 236 pares por formato. Los tres primeros formatos usan símbolos, operadores escritos en inglés y una descripción con distractor posterior de tres cifras. Los cuatro controles siguientes varían la posición de un número de dos cifras como los operandos e incluyen una condición sin distractor. En el JSON, la etiqueta futura de los sintéticos es el primer dígito de la solución calculada, distinta de la etiqueta de las trazas archivadas. No se mezclan las métricas de resultados. La forma con unidades de las trazas reales también aparece en ajuste. Las plantillas verbales quedan fuera del ajuste.

| Operación reconocida | Símbolos | Palabras | Descripción con distractor |
|---|---:|---:|---:|
| Corte fijo | 97,5 % | 66,7 % | 33,3 % |
| Ganancia y tiempo | 88,9 % | 44,9 % | 26,3 % |
| Binario predictivo | 58,6 % | 42,6 % | 26,4 % |

La operación tiene tres clases, por lo que 33,3 % corresponde al azar uniforme. Este control cambia tanto palabras como posición y formato de la consulta. No demuestra que Qwen ignore la operación. Muestra que el lector aprendido no la recupera de manera estable.

En las cuatro plantillas adicionales, el puntero con memoria al día acertó 96,8 % frente al 50 % de copiar los dos últimos números. Con el distractor entre los dos operandos bajó al 87,3 %. Al anular la consulta promedió 96,7 % y al permutarla 96,5 %. Hay claves contextuales útiles, pero el experimento no demuestra selección de operandos guiada por un concepto. Para aislarla propongo fijar exactamente la misma memoria con dos pares plausibles y alternar al final la instrucción sobre cuál recuperar.

## Reproducción

Con PYTHONPATH=lib/python, el archivo deterministic_scale01 y concepts01 presentes, ejecutar `python -B -m colony_world.tools.MODULO --name concepts03` con un nombre nuevo. Se usó concepts02 para estos resultados.

1. En WSL con vLLM ejecutar [concept_transfer_capture](lib/python/colony_world/tools/concept_transfer_capture.py) y [concept_stress](lib/python/colony_world/tools/concept_stress.py). La captura inicial precedió a la incorporación de la opción de estrés y su plan conserva el hash anterior.
2. En el entorno de PyTorch CUDA ejecutar [concept_gain](lib/python/colony_world/tools/concept_gain.py), [concept_age](lib/python/colony_world/tools/concept_age.py), [concept_codec](lib/python/colony_world/tools/concept_codec.py) y [concept_transfer](lib/python/colony_world/tools/concept_transfer.py).
3. Ejecutar [pruebas locales](lib/python/tests/test_concept_gain.py) para la causalidad de los cortes, los límites entre preguntas, la memoria parcial y la codificación binaria.

Datos completos en [ganancia](runs/spiral-graph/state_traffic_01/predictor/concepts02/gain.json), [tiempo](runs/spiral-graph/state_traffic_01/predictor/concepts02/age.json), [códigos](runs/spiral-graph/state_traffic_01/predictor/concepts02/codec.json) y [transferencia](runs/spiral-graph/state_traffic_01/predictor/concepts02/transfer.json).
