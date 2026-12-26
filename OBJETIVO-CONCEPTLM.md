# ConceptLM · Objetivo general y criterio de avance

## Qué queremos construir

Un Transformer causal pequeño que, a partir del enunciado, genere una trayectoria de tokens de conceptos y relaciones hasta decidir que ha terminado. El vocabulario se aprende comprimiendo trazas completas del huésped en tareas diversas. Debe capturar regularidades de su escritura y de su forma de razonar. El propósito final es simular muchas trayectorias baratas y útiles para la búsqueda evolutiva, con calibración posterior en el huésped real.

La pregunta central de investigación es **qué unidades conviene aprender para que el Transformer pueda avanzar más razonamiento por paso y conservar las distinciones relevantes**.

## Cómo encajan las piezas

**Arquitectura de referencia.** Cada pieza tiene un embedding entrenable propio. La autoatención causal y la atención al enunciado aprenden las relaciones en contexto. La segmentación busca ahorrar posiciones y coste predictivo sin fijar una clase semántica por pieza. Las familias estáticas de los ensayos históricos se conservan como controles experimentales. El huésped puede supervisar el aprendizaje del vocabulario sin intervenir en cada paso de generación.

1. **Datos.** Usar respuestas del huésped, incluidas las fallidas, y sus estados internos cuando aporten información. El tráfico puede simularse. Cubrir varios dominios y formatos, con trazas sin ecuaciones ni marcas especiales de respuesta.
2. **Tokenizador.** Descubrir segmentos de longitud variable y estructuras reutilizables mediante compresión. Las frases repetidas, los n-gramas y las fusiones de diccionario proponen unidades. El ahorro de descripción y la capacidad de anticipar la continuación en datos reservados permiten contrastar las segmentaciones. Una expresión frecuente puede ahorrar espacio sin constituir una abstracción semántica. Examinar también qué consecuencia tiene sustituir una realización por otra en contexto.
3. **Conceptos y relaciones.** Aprender sus identidades y composición del corpus. La coincidencia de forma puede admitir parámetros distintos. Preservar el tipo y el orden de las relaciones cuando alteran las consecuencias. Las exclusiones entre símbolos son pistas locales opcionales. La aritmética es una prueba diagnóstica entre otras.
4. **Memoria causal.** Explorar un diccionario local de secuencias variables que el modelo pueda escribir, consultar por atención y reutilizar por referencia. Por ejemplo, un número completo, un nombre, una cita o una expresión repetida. Conservar la identidad de cada mención y su contexto. El modelo decide cuándo reutilizar la secuencia o componer una nueva. Comparar con atención estándar sin esa memoria antes de adoptarla.
5. **Predicción.** Entrenar el Transformer sobre el enunciado y los tokens conceptuales anteriores para predecir la distribución del siguiente token, sus referencias y el fin. En generación solo están disponibles el enunciado, el historial generado y su memoria causal. Medir por separado la predicción con prefijos reales y la generación libre desde el enunciado.

## Qué cuenta como avance

Comparar tokenizaciones con el mismo Transformer, corpus y presupuesto. Medir el coste por unidad original de texto, las posiciones por traza, la recuperación de detalles, la transferencia a formulaciones y dominios reservados, la calidad de las trayectorias libres y el tiempo total por trayectoria útil. Incluir en la contabilidad variantes, referencias, escritura y lectura de memoria, diccionario amortizado y cualquier consulta al huésped. Si hay pérdida, comparar a igual fidelidad o utilidad. Una reducción de posiciones por sí sola no acredita compresión en bits ni aceleración.

Una prueba especializada debe responder a una decisión del sistema general. Su resultado se informa con la información que se le entregó, especialmente si conoce las fronteras, el primer concepto, los operadores posibles o la longitud de la continuación. Al terminar la prueba, la decisión vuelve al tokenizador o al Transformer general.

## Punto de partida y estado experimental

Ya existe un [Transformer causal](lib/python/colony_world/tools/conceptlm_model.py) condicionado por el enunciado. Su preparación de códigos selecciona respuestas con caja. El [tokenizador inicial](lib/python/colony_world/tools/conceptlm_tokenizer.py) ensaya cortes fijos y por entropía. El [diccionario de patrones](lib/python/colony_world/tools/conceptlm_patterns.py) y las [familias predictivas](lib/python/colony_world/tools/conceptlm_predict.py) se evaluaron por separado. Los experimentos de [operaciones](RESULTADOS-CONCEPTLM-TX.md) y [atención](RESULTADOS-CONCEPTLM-ATENCION.md) aportan controles sobre referencias y pérdida de información.

El [primer ensayo general](RESULTADOS-CONCEPTLM-GENERAL.md) conecta estas variantes con el Transformer y genera desde el enunciado en cuatro dominios. La memoria local reduce el coste predictivo. Queda por demostrar que se aprenden conceptos y relaciones generalizables y que el modelo conserva la coherencia al realimentar su propia secuencia. Mantener como controles la variante I con familias y la J con tokenización literal, ambas con referencias restringidas.

El [segundo ensayo general](RESULTADOS-CONCEPTLM-K.md) incorpora familias de Qwen, edición del vocabulario y segmentación conjunta. Mantener J como control literal, L para reducir posiciones y Q para comparar el coste predictivo con J. Sigue pendiente demostrar que la generación mantiene los argumentos y las relaciones al cambiar el enunciado.

El [ensayo contrafactual](RESULTADOS-CONCEPTLM-CONTRAFACTUAL.md) encuentra una señal de supervisión en las consecuencias predictivas de una sustitución dentro del mismo contexto. Queda por probar su utilidad al aprender el vocabulario general.

La [evaluación automática en tres semillas](RESULTADOS-CONCEPTLM-AUTOMATICO.md) conserva Q como referencia. Las preferencias de Qwen se repiten parcialmente pero dividir familias enteras en parejas fijas no mejora el predictor de forma estable. Evaluar pares por separado y comprobar la conservación de referentes.

El [ensayo sin familias](RESULTADOS-CONCEPTLM-SIN-FAMILIAS.md) establece T como referencia arquitectónica y Q como control de coste predictivo. Q se puede exportar a una tabla independiente sin cambiar las pérdidas medidas. Sigue pendiente preservar la identidad de los argumentos en generación libre.

El [estudio de memoria local](RESULTADOS-CONCEPTLM-MEMORIA-LOCAL.md) conserva V como control de coste y W como control de recuperación. El acceso a fragmentos completos sigue siendo un problema abierto. La puntuación de dirección y longitud debe contrastarse con el acierto de contenido y la generación autónoma.

## Relación con la espiral

La [revisión 3 de la espiral](SPEC-ESPIRAL-SUENO-EN-GRAFO.md) reserva los conceptos para recompensa. En esta línea de investigación los tokens conceptuales también son la secuencia que modela el predictor. El estado interno del Transformer y las referencias conservan contexto adicional. Antes de integrar ambos diseños habrá que precisar cómo se mantiene el vínculo con los índices de W y validar la transferencia de intervenciones y el ahorro a igual calidad. La investigación actual sigue centrada en el predictor.
