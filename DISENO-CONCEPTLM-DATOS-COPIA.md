# ConceptLM · Diseño: datos, herencia de Qwen y copia por contenido

Diseño sin ejecutar. Parte de T, V y W de [general01](runs/spiral-graph/state_traffic_01/predictor/general01/) y no modifica sus artefactos. Las ejecuciones nuevas irían en un directorio nuevo.

## Lo que ya se sabe del presupuesto

- Entrenamiento: 2.688 respuestas, **731.674 tokens de Qwen** (leído de corpus.json), unas 365.000 posiciones con ~2 tokens por posición.
- Modelo: 2,58 M parámetros (T).
- Coste real: **unos 5 s por época** (T_score.json). Cuatro épocas son 672 actualizaciones.
- La validación de T bajaba en cada época: 4,79, 4,50, 4,26, 4,12. Con ocho épocas el test pasó de 4,32 a 4,10.

Hay 0,28 tokens por parámetro. La referencia habitual para modelos de lenguaje es del orden de 20 (Chinchilla), así que los datos son escasos. Pero el modelo también ha recibido muy pocos pasos. Las dos carencias se miden por separado antes de generar tráfico.

## Fase 0 · ¿Faltan pasos o faltan datos?

1. **Curva de épocas.** Entrenar T y V con semilla 103 durante 64 épocas, a tasa constante tras el calentamiento, midiendo validación y entrenamiento en cada época.
2. **Curva de datos.** Entrenar V con el 25, 50 y 100 % de las preguntas de entrenamiento, cada una hasta su mejor época, y la misma validación.

Coste: 64 × 5 s ≈ 5,5 min por brazo en la curva de épocas, y unos 8 min la curva de datos. Total ≈ 20 min de GPU.

Decisión:
- Si la validación sigue bajando a las 32 épocas, el límite son los pasos: se fija el número de épocas y no hace falta tráfico todavía.
- Si el mínimo llega antes de 16 épocas y el entrenamiento sigue bajando, el límite son los datos. La pendiente de la curva de datos (bits frente a log del tamaño) dice cuánto se gana con 2× o 4× más respuestas y fija el tamaño del tráfico nuevo con una cuenta, no a ojo.

## Fase 1 · La W' heredada de Qwen

El tokenizador nuevo no es obstáculo: cada pieza es una secuencia exacta de tokens de Qwen, así que Qwen ya sabe procesarla. Lo que no existe es una proyección directa del cuerpo. Qwen usa 28 capas de 1.536 dimensiones por token y el predictor 2 capas de 128 por cada ~2 tokens, unas 500 veces menos parámetros. La herencia práctica tiene dos partes.

**1a · Embeddings heredados (CPU, minutos).** El directorio `teacher/` ya guarda los estados de los bloques 13 y 26 de Qwen, proyectados a 128 dimensiones cada uno, sobre las respuestas de entrenamiento (los usó K). Para cada pieza se toma la media del estado al terminarla, se reduce de 256 a 128 con PCA y se usa como fila inicial de la tabla, que es la misma para entrada y salida. Las piezas sin apariciones toman la media de los embeddings de entrada de Qwen de sus tokens, con la misma reducción. Es la transferencia de vocabulario habitual cuando se cambia el tokenizador de un modelo.

**1b · Destilación de estados.** Se añade una pérdida auxiliar: desde el estado del predictor en cada posición, predecir el estado de Qwen (256 dimensiones de `teacher/`) al final de la pieza siguiente. Cada posición aporta 256 números, no solo una etiqueta. Por eso multiplica la supervisión sin tráfico nuevo. El peso se elige en validación entre 0,1 y 1.

Comparación a igual cómputo: inicio aleatorio, 1a, y 1a + 1b, con las épocas fijadas por la Fase 0. Se mide la validación por época (cuántas épocas para llegar al nivel de T) y el test final. Coste ≈ 3 brazos × 2 semillas × la duración de la Fase 0 por brazo, unos 15 min.

## Fase 2 · Copia por contenido

En el código actual (`General.loss` y `general_budget.choose`), cada copia se entrena con una sola dirección, la última coincidencia anterior, aunque varias den el mismo texto. Las claves solo ven el token de la posición y la mitad del siguiente. La longitud se predice sin conocer la dirección.

Cambios:
- **Pérdida marginal:** −log Σ p(k) sobre todas las direcciones legales k cuyo texto coincide con el copiado. Al generar, se suma la probabilidad de las direcciones equivalentes antes de elegir. Es lo que funcionó con los números en T5.
- **Claves contextuales:** en el enunciado, el estado de Qwen que ya recibe la atención cruzada, proyectado. En el historial, el estado del propio Transformer en esa posición, que es causal y ya existe.
- **Longitud condicionada a la dirección:** se puntúa la pareja (dirección, longitud).

Medidas: los bits por token, la dirección correcta contando equivalentes (hoy 11,8–13,5 %) y la métrica de generación libre. Coste: unas horas de programación con pruebas en CPU, y GPU en minutos.

## Métrica automática de generación libre

Panel nuevo de 128 preguntas que no estén en ningún panel anterior: 64 de GSM8K y 64 repartidas entre ARC, CommonsenseQA y OpenBookQA. Hace falta capturar solo los estados de sus enunciados, una captura corta con vLLM.

Por cada generación, a temperatura 0,85 y con 4 muestras por pregunta:
1. **Fidelidad de referentes:** fracción de nombres propios y cifras del texto generado que aparecen en el enunciado o en el propio texto antes de usarse. Las respuestas de Qwen a las mismas preguntas dan el nivel de referencia.
2. **Entidades ajenas:** nombres propios que no están ni en el enunciado ni en las respuestas de Qwen, por generación (el «Lionel»).
3. **Repetición** de tetragramas y **fin** explícito.
4. **Juicio del huésped:** coste por token que Qwen asigna al texto generado dado el enunciado. Control: las mismas generaciones puntuadas con otro enunciado del mismo dominio y longitud.

## Fase 3 · Tráfico nuevo, solo si la Fase 0 lo pide

- **Gratis:** concept_lm_01 tiene 4 respuestas por pregunta de GSM8K y general01 usa una. Las otras tres no necesitan nuevos estados del enunciado, porque el enunciado es el mismo. Son unas 6.000 respuestas más de matemáticas.
- **Con vLLM:** preguntas nuevas de los dominios de ciencias y sentido común, en la cantidad que fije la pendiente de la curva de datos.

## Orden y permisos

Fase 0 y Fase 1a primero: reutilizan datos existentes y suman unos 25 min de GPU. Después la Fase 2 con la métrica. La Fase 3 solo si la Fase 0 la justifica. Nada se lanza sin el sí del usuario.
