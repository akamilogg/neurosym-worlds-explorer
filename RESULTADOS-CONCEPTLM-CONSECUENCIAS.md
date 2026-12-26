# ConceptLM · Aprender agrupaciones a partir de las consecuencias predictivas

## Hipótesis y alcance

Si dos expresiones conducen a futuros distintos, compartir código puede destruir información. Hice que esa pérdida modificase el diccionario y contrasté la utilidad del cambio en la escritura y en la anticipación de operaciones. El experimento reutiliza el [corpus mixto roles02](RESULTADOS-CONCEPTLM-ABSTRACCIONES.md) de Qwen. No usa colonias ni ejecuta de nuevo el huésped. Es observacional y exploratorio. Los paneles de evaluación ya se habían inspeccionado en la investigación anterior.

## Qué se aprende

La entrada son las piezas literales de primer nivel, con huecos para las cifras. Se mantienen sus fronteras y los 174 grupos iniciales con 2.945 miembros. Cada tipo de pieza puede cambiar de familia dentro de su clase de huecos numéricos. La asignación es global por tipo. Las piezas ajenas a esas familias continúan literales. Se conserva la variante para reconstrucción y se oculta en las pruebas que usan solo familias.

1. En las 2.640 respuestas de entrenamiento se cuentan las distribuciones de las siguientes piezas en tres bandas, posición 1, posiciones 2 a 4 y posiciones 5 a 12. Cada ocurrencia aporta masa uno por banda disponible. Dentro de cada banda se ignora el orden y se usa solo la parte observada. Las 512 piezas más frecuentes tienen clase propia y las demás comparten una clase. No se predicen cifras ni fin de respuesta.
2. Se alterna estimar la distribución de cada familia con suavizado y mover cada pieza al grupo que minimiza su pérdida logarítmica. Se mantiene al menos un representante por grupo. El criterio inmediato movió 923 tipos, el conjunto 461 y el distante 971. No hay etiquetas de aritmética en estas decisiones.
3. En una segunda prueba se calcula cuánto se gana al conservar la identidad individual frente a la distribución de su nueva familia. Se estiman las distribuciones con tres cuartos de las preguntas de entrenamiento y se puntúa el cuarto restante, rotando cuatro veces. El vocabulario y las asignaciones iniciales ya vieron todo el entrenamiento. La separación se acepta si la suma de ganancias en bits, promediada entre bandas, supera log₂(2.945) y queda otro representante. Es un umbral heurístico, no el coste completo del código. Se separaron 739 variantes. El control separa la misma cantidad por frecuencia. Ambas representaciones reconstruyeron exactamente las 3.716 secuencias.
4. La evaluación del futuro estima distribuciones con el mismo protocolo para todos los códigos y selecciona el suavizado por banda en validación. Solo se observa la última pieza codificada. Así se mide cuánto conserva un código aislado. Las cifras no son comparables con la pérdida del modelo de historias de tres piezas del informe previo. La segmentación de este ensayo utiliza secuencias completas. El diagnóstico aritmético siguiente vuelve a segmentar exclusivamente el prefijo visible.

## Qué mejora al predecir la escritura

Bits por pieza objetivo, promediados dentro de cada banda. Entre paréntesis se indica el ahorro del criterio conjunto frente a las familias anteriores. Una pérdida menor indica mejor predicción.

| Panel | Siguiente | 2 a 4 | 5 a 12 |
|---|---:|---:|---:|
| GSM8K | 4,245 (+0,061) | 5,115 (+0,015) | 5,239 (+0,009) |
| ARC | 3,710 (+0,037) | 4,254 (+0,016) | 4,303 (+0,010) |
| CommonsenseQA | 3,826 (+0,042) | 4,385 (+0,016) | 4,478 (+0,009) |
| OpenBookQA | 3,707 (+0,038) | 4,237 (+0,018) | 4,304 (+0,011) |

Los doce intervalos descriptivos del ahorro excluyen cero en 2.000 remuestreos por pregunta. El criterio inmediato es mejor para la siguiente pieza y el distante para las otras dos bandas. En GSM8K, la identidad literal obtiene 3,997, 4,982 y 5,154 bits. Conservarla sigue siendo útil.

## ¿Se anticipan mejor las operaciones?

La lectura lineal congelada usa las últimas 24 piezas en tres franjas de recencia y elige su regularización en validación. Las etiquetas se extraen de ecuaciones explícitas de Qwen para entrenar y evaluar esta lectura. No se verifica la corrección. La métrica es la media de la sensibilidad de cada clase. Las dos primeras columnas se miden retrospectivamente antes de 839 operadores de 327 preguntas. La tercera recorre prefijos cada 16 tokens, desde el token 16, con una ventana completa de futuro. Identifica la primera suma, resta o multiplicación de los 16 tokens siguientes o su ausencia. Hay 265, 200, 374 y 5.240 casos respectivamente en 374 preguntas.

| Código visible | 8 tokens antes | 16 tokens antes | Ventanas con y sin operación |
|---|---:|---:|---:|
| Literal | 76,04 % | 70,10 % | 62,74 % |
| Familias anteriores | 62,36 % | 58,35 % | 48,01 % |
| Inmediato | 66,61 % | 60,86 % | 52,29 % |
| Distante | 64,82 % | 59,99 % | 49,43 % |
| Conjunto | 60,99 % | 56,75 % | 48,97 % |
| Conjunto y separación predictiva | 73,47 % | 66,34 % | 59,25 % |
| Conjunto y separación por frecuencia | 75,33 % | 66,52 % | 59,56 % |
| Literal e inmediato | 79,82 % | 69,24 % | 62,27 % |
| Literal y separación predictiva | 78,63 % | 70,68 % | 62,99 % |

La separación predictiva gana 11,24 puntos frente a las familias anteriores en las ventanas regulares. Frente a la frecuencia la diferencia es de −0,31 puntos con intervalo del 95 % [−2,90, 2,24]. Al añadir los códigos separados a las piezas literales se ganan 0,25 puntos [−1,05, 1,57]. El mejor resultado a ocho tokens, literal e inmediato, gana 3,78 puntos [1,19, 6,40] frente a literal. La ventaja desaparece a 16 tokens y en las ventanas regulares. Son 3.000 remuestreos por pregunta, sin ajuste por comparaciones múltiples.

Frente al control de frecuencia, separar por consecuencias ahorra 0,068 bits en la siguiente pieza de GSM8K y 0,028 en OpenBookQA. En la banda 5 a 12 pierde 0,016 bits en GSM8K. El resultado depende del horizonte. La evidencia favorece el aprendizaje de regularidades de escritura y deja abierta la identificación de transformaciones independientes de su expresión.

## Inspección de códigos

Al codificar « 15 + 7 = 22» y « 15 - 7 = 8» con el espacio inicial, el diccionario anterior produce 153111 con variantes 1 y 0. La reasignación conjunta las deja juntas. Tras la separación, la suma conserva 153111 y la resta pasa a 152133. La regla encontró 13,29 bits de ganancia para la resta frente al umbral de 11,52. El control de frecuencia también las distingue. Son identificadores de familia, distintos de los identificadores de patrones de segundo nivel del informe anterior.

La regla predictiva da identidad propia a «and then sum these», «both sides by <N>» e «is incorrect», que el control de frecuencia mantiene agrupadas. También separa fragmentos de formato. La familia 153111 aún mezcla suma con fracciones y con multiplicaciones y restas seguidas de marcas de LaTeX. La decisión depende de la redacción.

La limitación fundamental de esta prueba es que lo escrito **después** de una ecuación puede ser la misma unidad o el mismo cierre de párrafo para operaciones diferentes. Además, ocultar los valores elimina una de sus consecuencias más informativas. Un criterio más exigente mediría qué cambia al variar operandos en contextos emparejados, conservando el acceso a las cifras como parámetros y observando cómo cambia el resultado del huésped. Esta hipótesis aún no se ha probado.

## Reproducción

Desde la raíz, con el entorno local de Python, NumPy, SciPy, PyTorch, el tokenizador de Qwen y el corpus roles02 existente. Los módulos generan archivos predict_* en roles02, sin sustituir el diccionario ni los patrones anteriores. Los diccionarios nuevos se leen con Roles. No deben combinarse con los patrones de segundo nivel entrenados para el diccionario previo.

```powershell
$env:PYTHONPATH="lib/python"
$env:OPENBLAS_NUM_THREADS="1"
.venv/Scripts/python.exe -B -m colony_world.tools.conceptlm_predict --name roles02
.venv/Scripts/python.exe -B -m colony_world.tools.conceptlm_predict_probe --name roles02
.venv/Scripts/python.exe -B -m colony_world.tools.conceptlm_predict_split --name roles02
```

[Costes por banda](runs/spiral-graph/state_traffic_01/predictor/roles02/predict_scores.json) · [Operaciones](runs/spiral-graph/state_traffic_01/predictor/roles02/predict_probe.json) · [Decisiones por pieza](runs/spiral-graph/state_traffic_01/predictor/roles02/predict_detach.json) · [Operaciones tras separar](runs/spiral-graph/state_traffic_01/predictor/roles02/predict_split_probe.json) · [Costes tras separar](runs/spiral-graph/state_traffic_01/predictor/roles02/predict_split_scores.json)
