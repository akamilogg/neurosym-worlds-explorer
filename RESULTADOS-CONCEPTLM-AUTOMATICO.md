# ConceptLM · Aprender agrupaciones a partir de sustituciones

## Qué se puso a prueba

El [piloto manual](RESULTADOS-CONCEPTLM-CONTRAFACTUAL.md) utilizaba cuartetos elegidos para incluir dos pares de significado próximo. Aquí el algoritmo desconoce si existe algún emparejamiento útil. Se pregunta si la estabilidad de las predicciones de Qwen al sustituir una pieza permite mejorar el Transformer de [Q](RESULTADOS-CONCEPTLM-K.md).

El minero parte de las piezas y familias ya aprendidas de Q sobre las trazas de entrenamiento. Busca piezas con alguna letra, compatibles en espacio inicial y familia, y ordena por frecuencia en preguntas distintas. Forma cuartetos disjuntos y retiene los 96 de mayor soporte que cumplen los requisitos. Hay 384 piezas y 1.152 contextos de 909 preguntas únicas. Se admiten varias apariciones de una misma pregunta en cuartetos distintos, siempre en la misma partición.

Cada una de las cuatro piezas aporta dos contextos de decisión y uno de comprobación. Se evalúan cuatro versiones por contexto, incluida la original, con vLLM determinista. Se leen las distribuciones del siguiente token tras 0, 2 y 6 tokens comunes de la continuación original y se comprueba que en el último punto el máximo coincida con vLLM. La comparación usa la divergencia Jensen–Shannon media de cada emparejamiento. A los seis tokens el emparejamiento de menor divergencia recibe un voto, con abstención en empates. Esta elección del horizonte se basa en el piloto.

Se acepta un emparejamiento con al menos seis de ocho votos. La comprobación de cuatro casos queda fuera de esta decisión. Es una reserva interna para la votación, las familias de partida ya se aprendieron sobre el corpus de entrenamiento. El sufijo real sirve como supervisión fuera de línea y puede resultar más natural con unas alternativas que con otras.

* **Q** conserva la configuración anterior.
* **R** asigna un vector compartido nuevo a cada pareja aceptada. Conserva el ID literal de cada realización.
* **S** separa exactamente las mismas piezas y usa el mismo número de familias nuevas. Elige aleatoriamente uno de los otros dos emparejamientos de cada cuarteto aceptado con semilla 307.

El control R frente a S aísla la elección del emparejamiento dentro de las piezas seleccionadas. R frente a Q mide el efecto total de dividir las familias. Se conservan las fronteras, los punteros y las 85.233 posiciones de respuesta de prueba. El estudio solo ajusta la parte compartida de la representación. No aprende a fusionar vocabularios entre familias, generar argumentos independientes o reducir pasos adicionales.

## Qué eligió Qwen

Las 4.608 versiones se evaluaron en 602 preguntas para votar y 307 para comprobar la estabilidad. El algoritmo aceptó 22 cuartetos. El mismo emparejamiento ganó en 54 de las 88 comprobaciones correspondientes (61,4 %, 86 preguntas distintas). El alternativo de S ganó en 11. El azar uniforme sería 33,3 %. Esto mide repetición de preferencias, sin una etiqueta de equivalencia semántica. El 82,2 % del piloto manual respondía a otra pregunta.

En un grupo se emparejaron «when» con «if» y «because» con «because it». Los cuatro contextos reservados favorecieron esa división. En otro grupo se juntaron «the equation» con «the context» y «both sides of the equation» con «both sides». Los primeros dos términos pueden ocupar el mismo lugar sintáctico aunque remitan a cosas diferentes. El procedimiento actual necesita dos parejas por cuarteto aceptado. Una pareja buena puede favorecer otra que apenas comparta significado.

## Predicción

Con el mismo Transformer de 2.714.571 parámetros, se compararon cuatro épocas por variante con orden de lotes e inicialización emparejados dentro de cada semilla. Cada ejecución elige su época por validación. La prueba incluye 832 preguntas y 170.385 tokens de Qwen. Las respuestas proceden del huésped, incluidas las erróneas. El panel se ha consultado anteriormente. Las semillas solo cambian el entrenamiento del Transformer, manteniendo fijas las decisiones del tokenizador y el control alternativo.

| Semilla | Q | R | S |
|---|---:|---:|---:|
| 103 | 4,20164 | 4,19059 | 4,19608 |
| 211 | 4,18946 | 4,19615 | 4,19196 |
| 307 | 4,17136 | 4,19778 | 4,20210 |
| Media en bits por token | **4,18748** | 4,19484 | 4,19671 |

Q obtiene la media más baja en los cuatro dominios. R supera a Q solo con la semilla 103. La media del ahorro de R frente a Q es −0,00735 bits/token y frente a S es 0,00187. En 3.000 remuestreos pareados por pregunta tras promediar semillas los intervalos descriptivos del 95 % son [−0,00934, −0,00535] y [0,00062, 0,00311]. Estos intervalos solo reflejan las preguntas. El signo de ambos efectos cambia con la semilla. Las tres ejecuciones son insuficientes para atribuir una mejora estable a la elección del emparejamiento.

Las 88 piezas intervenidas aparecen en 3.209 posiciones de prueba, un 3,77 % de las posiciones de respuesta. En esas posiciones el coste medio por pieza es 6,854 en Q, 6,848 en R y 6,844 en S. R solo supera a S en este subconjunto con la semilla 307. Se verificaron los costes desde los pesos guardados en las nueve ejecuciones. Pasaron 33 pruebas de ConceptLM.

**Decisión.** Mantener Q. La métrica contrafactual detecta preferencias reproducibles, pero imponer una partición fija cambia el entrenamiento y elimina información compartida con el grupo original. El siguiente ensayo debería puntuar pares individuales con posibilidad de abstención, conservar la familia base y medir si la expresión elegida mantiene su referente cuando cambia el enunciado. Evitar inferir causalidad a partir de la estabilidad de una sola agrupación.

## Uso del enunciado y generación libre

Con semilla 103 se intercambiaron los estados de las preguntas dentro del mismo dominio y longitud, conservando el texto de la memoria. Q prefirió la pregunta real en 724/768 casos, R en 733 y S en 728. El coste subió 0,179, 0,181 y 0,183 bits por token respectivamente. Las tres variantes usan el enunciado.

Se compararon las mismas 16 preguntas del ensayo anterior con un máximo de 512 tokens, sin leer la continuación y con semilla 103. La repetición es el promedio por respuesta de la fracción de tetragramas repetidos.

| Modelo | Finales greedy | Finales greedy conjunto | Finales a T=0,85 | Repetición a T=0,85 |
|---|---:|---:|---:|---:|
| Q | 3 | 11 | 16 | 13,8 % |
| R | 7 | 11 | 15 | 13,0 % |
| S | 6 | 12 | 16 | 12,1 % |

La primera pregunta de GSM8K habla de Dakota y Ben. R sigue introduciendo a Lionel en la primera frase a T=0,85. En la primera pregunta de ARC, sobre genética, empieza «The correct answer is B. number of.». Terminar es una medida de control de longitud. Estas muestras siguen mostrando errores de identidad y coherencia. No se midió exactitud de solución ni aceleración a igual calidad.

## Reproducción

Partir del directorio general01 con Q ya entrenado. Ejecutar módulos con `PYTHONPATH=lib/python` y `python -B -m colony_world.tools.conceptlm_NOMBRE --name general01`. Configurar las variables indicadas solo en la invocación correspondiente.

1. k_auto, seguido de k_counter en WSL con vLLM local y CLM_AUTO=1. k_auto_fit exporta R y S.
2. general_train con CLM_ARMS=QRS y CLM_SEEDS=103,211,307. Las ejecuciones con informe existente se omiten.
3. general_dream con CLM_ARMS=QRS, primero con los valores por defecto y después con CLM_JOINT=1. general_condition con CLM_AUTO=1.
4. k_auto_eval con CLM_EVAL_SEED igual a cada semilla y k_auto_seeds para resumir. La evaluación vuelve a calcular las pérdidas y comprueba que las secuencias codificadas coinciden entre variantes. El inspector general admite R y S.

[Decisiones](runs/spiral-graph/state_traffic_01/predictor/general01/auto_decisions.json) · [Semillas](runs/spiral-graph/state_traffic_01/predictor/general01/auto_seeds.json) · [Generaciones](runs/spiral-graph/state_traffic_01/predictor/general01/R_free.json) · [Control del enunciado](runs/spiral-graph/state_traffic_01/predictor/general01/auto_condition.json) · [Selección](lib/python/colony_world/tools/conceptlm_k_auto_fit.py)
