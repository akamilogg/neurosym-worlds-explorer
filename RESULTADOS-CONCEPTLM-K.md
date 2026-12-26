# ConceptLM · Familias de Qwen, fronteras y argumentos variables

**Resultado principal.** Q reduce un 19,1 % las posiciones frente a J con un coste predictivo agregado similar. J conserva la ventaja al cargar el diccionario y en tres de cuatro dominios. L es preferible si se priorizan menos posiciones. Sigue pendiente generar razonamientos coherentes.

## Protocolo

Continuación del [ensayo general](RESULTADOS-CONCEPTLM-GENERAL.md). Mismas 2.688 preguntas de entrenamiento, 256 de validación y 832 de prueba, de las que 192 pertenecen a OpenBookQA, ausente de entrenamiento y validación. Los 170.385 tokens de evaluación provienen de respuestas del huésped, incluidas las incompletas y las equivocadas. El panel se ha consultado varias veces. Las comparaciones son exploratorias.

Se mantuvo el Transformer causal de 2.714.571 parámetros, el enunciado representado por Qwen, la memoria de referencias de 2 a 12 tokens, las cuatro épocas, el orden de lotes y la semilla 103. Cada variante se entrenó desde cero. El coste en bits mide la predicción de la traza observada, incluidos fin, escape, dirección y longitud. El coste con diccionario carga una copia completa de las tablas del decodificador al panel. Excluye pesos de las redes, captura y ajuste del tokenizador. Ninguna de las ratios de posiciones mide aceleración en GPU.

## Qué se cambió

* **I y J** son controles previos con referencias al enunciado y al historial. I incluye frases y familias contextuales. J usa literales.
* **K** conserva las fronteras de I. Se reprodujeron solo las respuestas de entrenamiento en Qwen mediante vLLM determinista. Se proyectó el residual normalizado de los bloques 13 y 26 a 128 dimensiones por bloque. Para cada pieza se promedió el estado anterior y el cambio hasta su final. Se centraron y normalizaron los cuatro componentes y se agruparon 2.134 piezas con al menos 12 ejemplos en 170 grupos por k-means esférico. Las demás conservan su propio vector sin familia. Se comparte un sumando en la representación de entrada y salida. Cada realización sigue teniendo un ID distinto.
* **N** mezcla las etiquetas de K entre piezas de frecuencia próxima en grupos de 32. Conserva el tamaño de las familias. La prueba comprueba si compartir parámetros arbitrariamente da el mismo resultado.
* **L y M** permiten que una referencia empiece o termine dentro de una frase candidata. Una sola programación dinámica minimiza el coste del camino completo. Se estimó el coste medio por código en las trazas de entrenamiento con el Transformer I seleccionado por validación, suavizado con 12 observaciones del coste previo. COPY paga un promedio de 10,30 bits con dirección y longitud. L conserva las familias de I y M usa las de K. Es una iteración con precios globales. Falta condicionar el precio por contexto y separar el efecto de los precios del efecto de abrir fronteras. La búsqueda global conoce el texto al codificarlo. La generación solo recibe el enunciado y las unidades ya emitidas.
* **O** subdivide K en 513 familias con exclusiones por cifras, letras A–E, signos, cuantificadores, negaciones, dirección y polaridad en inglés. La regla también detecta la A inicial de algunas frases. Las restricciones afectan al vector compartido.
* **P** parte de O. Retira 334 de 974 frases con cifras o letras A–E independientes y dedica sus huecos a literales frecuentes. También se pierden formatos útiles como la numeración de pasos. La edición y la mayor cobertura literal cambian juntas.
* **Q** aplica la búsqueda conjunta a P usando sus propios costes aprendidos.

## Qué detectó Qwen

Se reservó cada quinta fila del entrenamiento para comprobar si las agrupaciones se repetían en otros contextos. Entre las piezas con al menos cuatro casos reservados y pares disponibles en las tres variantes, se comparó cada firma con el centro de las otras piezas de su familia. La similitud coseno media sobre 1.702 tipos fue 0,539 para I, 0,676 para K y 0,036 para N. I ya había visto esas filas al aprender sus familias. La reserva solo se aplica a la estimación de las firmas de K. La métrica favorece por construcción la geometría elegida por K.

La [familia 167](runs/spiral-graph/state_traffic_01/predictor/general01/k_families.json) contiene «higher» y «lower», la 75 incluye «correct» e «incorrect» y la 82 junta «also» y «not». Ocupar posiciones parecidas puede justificar compartir parte de una representación incluso si sustituir una pieza por otra invierte el significado. La comparación observacional aún no mide el efecto de intercambiarlas en el mismo contexto.

## Resultados

| Variante | Posiciones | Bits/token | Con diccionario | GSM8K | ARC | CommonsenseQA | OpenBookQA |
|---|---:|---:|---:|---:|---:|---:|---:|
| I | 76.658 | 4,2964 | 5,956 | 2,758 | 6,705 | 7,734 | 7,315 |
| J | 105.322 | 4,2066 | 5,144 | 2,713 | 6,529 | 7,550 | 7,149 |
| K | 76.658 | 4,2881 | 5,948 | 2,747 | 6,703 | 7,701 | 7,329 |
| L | 76.701 | 4,2357 | 5,895 | 2,697 | 6,647 | 7,666 | 7,255 |
| M | 76.701 | 4,2367 | 5,896 | 2,699 | 6,650 | 7,651 | 7,260 |
| N | 76.658 | 4,4828 | 6,142 | 2,932 | 6,886 | 7,980 | 7,530 |
| O | 76.658 | 4,3158 | 5,975 | 2,791 | 6,692 | 7,713 | 7,322 |
| P | 82.498 | 4,2197 | 5,731 | 2,711 | 6,583 | 7,591 | 7,180 |
| Q | 85.233 | 4,2016 | 5,713 | 2,691 | 6,570 | 7,568 | 7,169 |

Se hicieron 3.000 remuestreos pareados por pregunta. El ahorro de Q sobre J es 0,00493 bits por token con intervalo descriptivo del 95 % de −0,00433 a 0,01353. GSM8K aporta 111.332 de los 170.385 tokens. No hay evidencia suficiente de una ventaja general en bits. El ahorro de L sobre I es 0,06065 [0,05442, 0,06680] con apenas 43 posiciones extra. El de M sobre L es −0,00098 [−0,00613, 0,00421]. El de Q sobre P es 0,01806 [0,01198, 0,02410]. El remuestreo no cubre variación entre semillas.

## Generación y decisión

Mismas cuatro preguntas por dominio, límite de 512 tokens, sin leer la continuación. Se desactiva el escape literal. La modalidad greedy original compara la clase de copia completa con cada realización. La alternativa puntúa la mejor pareja válida de dirección y longitud junto con la probabilidad de copiar, según la factorización entrenada. No suma las probabilidades de direcciones equivalentes. El muestreo a temperatura 0,85 sigue usando la política original.

| Finales explícitos de 16 | Greedy original | Greedy conjunto | Temperatura 0,85 |
|---|---:|---:|---:|
| I | 2 | 10 | 16 |
| J | 8 | 11 | 15 |
| K | 0 | 11 | 15 |
| L | 2 | 12 | 16 |
| M | 0 | 13 | 15 |
| N | 0 | 12 | 16 |
| O | 0 | 5 | 15 |
| P | 2 | 8 | 16 |
| Q | 3 | 11 | 16 |

En Q las copias greedy caen de 2.195 a 85 y la repetición media de tetragramas de 78,8 % a 68,1 %. El cambio de política también puede inhibir referencias útiles. Con muestreo la repetición es 13,8 %. La primera pregunta de GSM8K menciona a Dakota y Ben, y Q comienza «To determine how much scored would Lionel». En ARC ante una pregunta de genética produce «The correct answer is B. number of.». Terminar y recuperar un texto previamente codificado no acreditan acierto ni fidelidad de una trayectoria libre.

Conservar L, J y Q como controles. El siguiente ensayo debería comparar sustituciones en el mismo prefijo del huésped, midiendo cómo cambia la distribución de continuaciones al intercambiar una expresión, su paráfrasis y un opuesto. Para aislar la identidad de los argumentos, permutar nombres y cantidades del enunciado y medir si la referencia generada cambia con ellos. El experimento actual todavía utiliza secuencias de frases y referencias. Falta demostrar relaciones parametrizadas reutilizables.

## Reproducción

Partir de I y J exportados según el ensayo general. Con PYTHONPATH=lib/python usar `python -B -m colony_world.tools.conceptlm_NOMBRE --name general01`. Para entrenar desde cero utilizar otro directorio de ejecución preparado del mismo modo. Los entrenadores omiten resultados existentes.

1. Ejecutar k_capture en WSL con vLLM determinista y el modelo local. En Windows ejecutar k_fit, k_joint y k_protect.
2. Ejecutar general_train y general_dream con CLM_ARMS=KLMNOP. Usar k_joint con CLM_PARENT=P y luego general_train y general_dream con CLM_ARMS=Q.
3. Ejecutar general_dream con CLM_ARMS=IJKLMNOPQ y CLM_JOINT=1. Terminar con k_audit. Para inspección usar general_inspect con --variant Q --question y --text, sin --name si se usa general01.

Pasaron 31 pruebas de ConceptLM. La auditoría comprobó las 832 reconstrucciones por variante y las referencias de las 432 generaciones. En el ejemplo de inspección de la ballena del ensayo general, Q codifica los 28 tokens en nueve posiciones y recupera « 1250 miles» mediante una referencia de seis tokens al enunciado.

[Auditoría](runs/spiral-graph/state_traffic_01/predictor/general01/k_audit.json) · [Ediciones](runs/spiral-graph/state_traffic_01/predictor/general01/k_edits.json) · [Generaciones de Q](runs/spiral-graph/state_traffic_01/predictor/general01/Q_free.json) · [Segmentación](lib/python/colony_world/tools/conceptlm_k_joint.py) · [Exclusiones](lib/python/colony_world/tools/conceptlm_k_protect.py)
