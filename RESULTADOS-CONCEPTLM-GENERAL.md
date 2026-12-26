# ConceptLM · Transformer causal sobre trazas completas de cuatro dominios

## Conclusión

El diccionario local proporciona la mayor mejora predictiva. La variante I usa 76.658 posiciones para 170.385 tokens de Qwen y requiere 4,296 bits por token original al codificar la traza observada. La variante J, con la misma política de referencias y sin fusiones globales, necesita 105.322 posiciones y 4,207 bits. I es la mejor de las dos si interesa reducir pasos y J si interesa minimizar el coste predictivo. Ninguna produce aún razonamiento libre fiable.

## Integración

Se reutilizó el método `states` del [Transformer ConceptLM](lib/python/colony_world/tools/conceptlm_model.py), con autoatención causal y atención cruzada al enunciado. El [nuevo módulo](lib/python/colony_world/tools/conceptlm_general_model.py) sustituye las entradas y salidas de códigos binarios por un vocabulario discreto de 6.144 clases. Se usaron dos capas, 128 dimensiones, ocho cabezas y posiciones hasta 513, frente al tamaño predeterminado mayor del prototipo anterior. Hay 2.714.571 parámetros registrados por variante, con tablas y cabezales que solo se activan en las variantes que los utilizan. Mismo orden de lotes, inicialización con semilla 103, 4 épocas de 168 actualizaciones y selección por validación. La longitud y el cómputo efectivo difieren. Solo se ensayó una semilla.

Los estados de Qwen de los bloques de índice 1 y 26 provienen exclusivamente del enunciado, obtenido una vez con vLLM local y configuración de invariancia por lote. El Transformer genera la respuesta sin nuevos estados del huésped. Se eliminó el filtro por caja en esta vía. Se usan todas las respuestas observadas hasta su último token, con fin explícito solo cuando apareció en el archivo. La instantánea incluye 3.776 secuencias, 333 de ellas truncadas, con 2.688 para entrenar, 256 para validar y 832 para evaluar. Los dominios son GSM8K, ARC Challenge, CommonsenseQA y OpenBookQA. Este último queda fuera del entrenamiento y la validación. Los paneles ya se habían inspeccionado en trabajos anteriores, y los controles G a J se diseñaron durante este análisis. Las respuestas son del huésped y no están filtradas por corrección.

## Representación

* A usa una posición por token de Qwen. Las realizaciones raras se codifican con escape y 18 bits para el ID original. Estos bits se contabilizan. El límite de 6.144 clases impide considerarlo un control con el vocabulario completo de Qwen.
* B usa 1.000 fusiones frecuentes de pares. C poda entradas con una aproximación al coste de descripción del diccionario y segmenta por programación dinámica. Conserva 974 entradas compuestas.
* D aprende 170 familias de piezas por semejanza contextual y coste predictivo a distancias 1, 2–4 y 5–12 piezas. El embedding de una realización suma el vector propio y el de su familia. La salida puntúa la realización exacta, con esos mismos pesos. Las familias comparten información y mantienen la segmentación de C. Todavía no se aprendieron tokens independientes para relaciones abstractas.
* E añade una instrucción de copia que recupera de 2 a 12 tokens consecutivos del enunciado o del historial generado, mediante un puntero por atención y una longitud. Las claves usan los primeros dos tokens de cada posición fuente. El siguiente paso recibe un resumen de lo copiado. Al codificar se elige la coincidencia previa más larga que cubre dos o más piezas completas. Al generar, el modelo elige cuándo y dónde copiar. La memoria registra determinísticamente lo ya visible, sin aprender todavía una política de escritura o descarte.
* F añade exclusiones entre firmas matemáticas incompatibles. Conserva 258 familias. G y H aíslan el efecto de la copia sobre A y C. E–H permiten referencias a toda la plantilla del prompt. Es un defecto para generación. En las 16 muestras con temperatura 0,85, E hizo 32 referencias que invadían la plantilla.
* I y J limitan las referencias al contenido del usuario y a la respuesta previa y deciden las copias de entrenamiento por coste aproximado de dirección, longitud e instrucción. I parte de D y J de A. Se verificaron cero referencias a la plantilla en la prueba y las generaciones de ambas. La restricción se aplica a la memoria de copia. Qwen sigue viendo el prompt con formato de chat. Las fronteras de instrucciones son las de los corpus ensayados.

## Resultados con historial de referencia

| Variante | Posiciones | Bits por token | Con diccionario |
|---|---:|---:|---:|
| A · Literal | 170.385 | 5,682 | 6,619 |
| B · Frecuencia | 107.437 | 6,023 | 7,224 |
| C · Coste de descripción | 107.285 | 6,012 | 7,208 |
| D · C y familias predictivas | 107.285 | 5,675 | 7,232 |
| E · D y referencias | 76.620 | 4,315 | 5,975 |
| F · E y exclusiones | 76.620 | 4,331 | 5,991 |
| G · Literal y referencias | 100.626 | 4,275 | 5,212 |
| H · C y referencias | 76.620 | 4,521 | 5,821 |
| I · Familias y referencias restringidas | 76.658 | 4,296 | 5,956 |
| J · Literal y referencias restringidas | 105.322 | 4,207 | 5,144 |

Se suman las pérdidas de la secuencia elegida, incluidos finales, escapes, posiciones y longitudes de referencias, y se divide por el número de tokens originales sin fin. El coste representa una ruta de codificación con historial real. No se marginalizan todas las segmentaciones posibles. La última columna carga al panel una vez el diccionario de decodificación estimado con 8 bits de longitud, 18 por ID, 10 por familia si procede y la tabla adicional de IDs para copiar cuando corresponde. No incluye pesos, reglas del codificador ni cabeceras del archivo. Es una cuenta teórica, sin compresor binario final. Se recuperaron los IDs exactos de las 3.776 secuencias en cada variante. En generación el escape literal se desactiva porque su carga útil no está modelada.

| Dominio | Preguntas | A | I | J | Tokens por posición en I |
|---|---:|---:|---:|---:|---:|
| GSM8K | 384 | 4,139 | 2,758 | 2,713 | 3,03 |
| ARC Challenge | 128 | 8,443 | 6,705 | 6,529 | 1,60 |
| CommonsenseQA | 128 | 8,792 | 7,734 | 7,550 | 1,37 |
| OpenBookQA | 192 | 8,600 | 7,315 | 7,149 | 1,46 |

I recuperó mediante copia 58.785 tokens, de los que 17.231 salieron del enunciado. J copió 84.054, de ellos 19.835 del enunciado. Parte del ahorro procede de evitar escapes caros. A usó 10.028, I usó 6.391 y J usó 5.383. E ahorró 0,206 bits por token frente a H con la misma segmentación, intervalo descriptivo de 0,200 a 0,213 en 3.000 remuestreos pareados por pregunta. J ahorró 0,090 frente a I, intervalo de 0,078 a 0,102. Las diferencias entre dominios desaconsejan extrapolar el 3,03 de matemáticas al conjunto.

## Control de uso de la pregunta

En 768 preguntas con otra del mismo dominio y longitud se intercambiaron los estados del prompt, manteniendo fijas las direcciones y la memoria de copia. El coste aumentó en 0,676 bits por token en A, 0,517 en D, 0,193 en I y 0,118 en J. I puntuó mejor el enunciado real en 724/768 casos. En OpenBookQA fueron 159/181. Esto demuestra sensibilidad a la pregunta más allá del puntero, sin demostrar comprensión.

## Generación desde el enunciado

Se generaron las primeras cuatro preguntas de prueba de cada dominio en dos regímenes por modelo, 320 intentos en total. El límite es de 512 tokens originales. Se muestrea la instrucción y después, si corresponde, su dirección y longitud. Greedy maximiza cada componente por separado. Sin muestreo I terminó en 2/16 casos y J en 8/16. Con temperatura 0,85 y semilla 103 terminaron 16/16 y 15/16 respectivamente. La fracción media de tetragramas repetidos en I pasó de 84,8 % a 12,1 %. Terminar no implica acierto. En estas muestras hay mezcla de entidades, elecciones arbitrarias y razonamientos incoherentes.

Primer ejemplo de I con temperatura 0,85 en cada dominio. Se muestran comienzos literales acortados para inspección, sin selección por calidad.

| Dominio | Pregunta abreviada | Salida abreviada |
|---|---|---|
| GSM8K | Dakota and Ben order eggs for $3… | To determine how much scored, we need to follow these steps… |
| ARC | Genes are unable to determine a person's… | The correct answer is A. are unable to are unable to answer is A… |
| CommonsenseQA | We were having a canned food drive… | The correct answer is E. it down. Reasoning: E. grocery canned food… |
| OpenBookQA | The sun is responsible for… | To determine how long responsible for plants sprouting, up and up… |

La reducción de posiciones no certifica una aceleración real. La implementación de generación vuelve a calcular el prefijo y no optimiza la caché. Los tiempos de los ensayos no son un benchmark de calidad o coste equivalente frente a Qwen.

## Inspección y reproducción

El [inspector](lib/python/colony_world/tools/conceptlm_general_inspect.py) exporta las reglas para I y J. Se reprodujeron exactamente las segmentaciones de las 3.776 trazas de cada una. Se puede inspeccionar una traza nueva sin cargar el huésped en GPU.

```powershell
$env:PYTHONPATH="lib/python"
.venv/Scripts/python.exe -B -m colony_world.tools.conceptlm_general_inspect --variant I --question "A blue whale can swim 1250 miles." --text "To determine how far a blue whale can swim, we need to compare 1250 miles with 1250 miles."
```

El ejemplo de inspección produjo nueve posiciones a partir de 28 tokens. «To determine how» quedó como unidad global 409 y « 1250 miles» como referencia a seis tokens del enunciado. Es un ejemplo suministrado al codificador, separado de las generaciones anteriores.

Desde la raíz, usar PYTHONPATH=lib/python y `python -B -m colony_world.tools.conceptlm_general_NOMBRE --name general01`. Para una réplica completa elegir un nombre nuevo. Se necesitan los archivos de tráfico de concept_lm_01 y roles02, el modelo local y CUDA. Ejecutar capture en WSL con vLLM determinista. En el entorno local ejecutar codec, controls, budget, literal, train, dream, audit, condition y por último inspect con --export. La variable CLM_ARMS permite limitar train y dream a letras seleccionadas. La auditoría y el control requieren las ejecuciones completas. Se ejecutaron las 28 pruebas de ConceptLM.

[Auditoría](runs/spiral-graph/state_traffic_01/predictor/general01/audit.json) · [Control de enunciado](runs/spiral-graph/state_traffic_01/predictor/general01/condition.json) · [Muestras de I](runs/spiral-graph/state_traffic_01/predictor/general01/I_free.json) · [Muestras de J](runs/spiral-graph/state_traffic_01/predictor/general01/J_free.json) · [Código del tokenizador](lib/python/colony_world/tools/conceptlm_general_codec.py) · [Selección de referencias](lib/python/colony_world/tools/conceptlm_general_budget.py)
