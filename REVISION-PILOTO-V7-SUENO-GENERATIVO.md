# Auditoría del piloto V7 de sueño generativo

**22/12/2026 · Dictamen**. La ruta de P2 parte del enunciado y genera conceptos de forma autónoma. La medición confirma que esta configuración falla P2. El experimento aún no prueba la metapolítica de la colonia ni establece una precisión mínima necesaria para que funcione.

Revisé la [SPEC](SPEC-SUENO-GENERATIVO-CONCEPTOS.md), el código y los archivos del piloto. Recalculé en CPU las métricas de los cinco brazos causales, los cuatro valores de τ, la puntuación de P1 y los cosenos del predictor. No repetí el entrenamiento ni la generación completa en GPU. La revisión no modifica la implementación, la SPEC, los checkpoints o los resultados originales.

## 1. Un falso positivo comprobado afecta a P2

En [strict_verify.py](lib/python/colony_world/v3/strict_verify.py#L44), para GSM8K se elimina la parte izquierda del último signo igual y basta con encontrar una única secuencia numérica en el resto. [El comparador](lib/python/colony_world/v3/strict_verify.py#L71) vuelve a interpretar el contenido original mediante el verificador anterior. La combinación acepta `65=9`, `2+2=9`, `x=5=9` y `9+` dentro de una caja cuando el valor esperado es 9.

Esto ocurre en los resultados reales. El camino de índice 29 de `gsm8k_std:567` contiene `\boxed{65 … = \$9} = \$780` y continúa con otra igualdad. Es el único camino aceptado de esa pregunta. El resultado correcto, 9, procede de 60 × (2 − 1,85). La caja no expresa un valor único inequívoco.

Reproduje los 34 casos de P0 y las 894 aceptaciones históricas. Esa cobertura no detectaba el problema. Los 885 controles negativos cruzan respuestas correctas de otras preguntas y por eso apenas exploran el texto malformado que produce el sueño.

### Sensibilidad del resultado

A modo de comprobación, descarté exclusivamente las predicciones GSM8K con alguna cifra antes del último signo igual dentro de la caja. Volví a calcular **tanto aciertos como azar**, con las respuestas repetidas y la partición de V7. La regla puede descartar igualdades legítimas y deja pasar otros errores. Es una prueba de sensibilidad posterior, sin valor de umbral oficial.

| Brazo, 89 preguntas y 64 caminos | Bruto original | Ajustado original | Bruto con filtro | Ajustado con filtro |
|---|---:|---:|---:|---:|
| Completo | 5/89 | 1,304 % | 4/89 | 0,332 % |
| Intercambiado | 3/89 | −1,019 % | 3/89 | −0,962 % |
| Constante | 0/89 | 0 % | 0/89 | 0 % |
| Sin memoria | 0/89 | −0,167 % | 0/89 | −0,109 % |
| Sin memoria reajustado | 0/89 | −0,162 % | 0/89 | −0,162 % |

El valor p bilateral del completo frente al intercambiado pasa de 0,392 a 0,584. τ = 0,75 sigue ganando en EVO. Con independencia del descuento, el 5,62 % bruto original queda lejos del 20 % requerido. [Informe original](runs/v7-generative-dream/p2_report.json).

**Corrección recomendada.** En GSM8K analizar la caja completa con una gramática explícita de valor, signo, fracción, separadores y unidades. Admitir un prefijo de asignación bien definido. Rechazar operadores colgantes, varias asignaciones y ecuaciones numéricas ambiguas. Comparar el valor ya analizado sin volver a extraer números del texto original. Añadir a P0 estos contraejemplos y muestras negativas generadas por el sistema. Volver a puntuar todos los controles, el barrido de τ y las cohortes que dependen de P0.

## 2. Qué funcionó y qué parte de la idea sigue abierta

- **Autonomía.** La [transformación conceptual](lib/python/colony_world/v3/generative_dream.py#L38) se centra con EVO de entrenamiento. La [transición](lib/python/colony_world/v3/generative_dream.py#L170) arranca a cero, mantiene cuatro medias y usa ruido con la covarianza de residuos. El [generador](lib/python/colony_world/v3/generative_dream.py#L252) recibe la pregunta, sus estados y el presupuesto. No encontré la dependencia directa de la respuesta fallida que tenía V6. Las funciones de evaluación sí consultan la respuesta para seleccionar y puntuar la muestra, tal como se había acordado.
- **P1.** Confirmé 51/79 en causal, 42/79 en paralelo y 61/79 con 1.536 dimensiones en causal. El cabezal lee conceptos de los propios tokens objetivo, incluido EOS, y recibe el número de bloques disponibles. Es reconstrucción asistida por la traza real. En causal de 128 dimensiones, 0/79 textos son idénticos al original. De los 51 aceptados, siete tienen igualdades que el comprobador puede analizar y en los siete detecta algún error. En 44 no detecta ninguna igualdad evaluable. La puntuación mide conservación de respuesta final. [Datos de P1](runs/v7-generative-dream/p1_decoder_128_ctx1.json).
- **P2.** El conjunto contiene 89 problemas ya resueltos por el huésped. Se generan 5.696 caminos, 4.045 emiten EOS y solo 437 producen una predicción que admite el analizador, correcta o no. Encontrar seis coincidencias en cinco preguntas no equivale a rescatar fallos del huésped. El modo paralelo publicado no acertó ninguna pregunta en P2.
- **Colonia.** La [pausa acordada](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L212) se respeta en lo sustancial. La exploración del piloto consiste en perturbar conceptos y decodificar de forma determinista. No se entrenó una política que aprenda la dirección del empuje y la intensidad del azar, ni se hizo selección A/B. La hipótesis H2 sigue abierta. El generador admite un callback de intervención en la transición, todavía sin integrar en la ruta completa.
- **Separación.** Las 4.184 trazas de entrenamiento y las de validación y selección coinciden con sus roles. No encontré enunciados idénticos entre roles al comparar los tokens. Las 300 preguntas de confirmación son distintas y no coinciden con los enunciados de fase 0. No puedo descartar coincidencias semánticas ni usos en ejecuciones antiguas que no guardaron los textos.

## 3. Desviaciones de implementación y controles que pueden sesgar la comparación

**Opción múltiple.** La [SPEC](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L131) la excluye del sueño. La [extracción](lib/python/colony_world/tools/v7_generative_dream.py#L279) selecciona por partición y longitud, sin restringir dominio en EVO. El ajuste del espacio, del sustituto y del decodificador usa 146 trazas MMLU-Pro y 39 ARC, 185 de 4.184 y 2.525 de 190.466 bloques. No se usaron en P2. Si se permite su uso auxiliar, debe documentarse. Si se quiere aplicar literalmente la exclusión, hay que filtrarlas antes del ajuste y repetirlo en un directorio diferente. No hay evidencia de que expliquen el fallo.

**Control constante.** La norma del concepto medio guardado es 0,0164. La raíz de la energía media del ruido a τ = 0,75 es 0,521, unas 32 veces mayor. Al normalizar la suma predomina el ruido. Solo 70 de 5.696 caminos terminan y tres dejan una predicción aceptable para el analizador. No es una prueba limpia de cuánto puede hacer el cabezal con el enunciado. Añadir un control constante normalizado sin ruido, otro de magnitud equiparada y, si se quiere medir el efecto de la recurrencia aislada, calibrar el ruido relativo por brazo en EVO. Conservar también los controles originales.

**Semillas.** El [brazo intercambiado](lib/python/colony_world/tools/v7_generative_dream.py#L510) usa conceptos y ruido de la pregunta donante. El número de semilla coincide, pero [el generador de ruido](lib/python/colony_world/v3/generative_dream.py#L215) incorpora el enunciado a la semilla. No coincide la innovación aleatoria por par. Es un intercambio válido de secuencias completas. Para contrastar estrictamente con ruido común, generar con el resumen donante y las innovaciones de la receptora. El decodificador debe seguir viendo el enunciado receptor.

**Orden y una lectura.** El informe P1 de 128 dimensiones se guardó a las 17:25 y P0.1 a las 17:32, en orden inverso al especificado. El [programa](lib/python/colony_world/tools/v7_generative_dream.py#L636) permite ejecutar cualquier fase sin validar las anteriores. P0.1 prueba 12 enunciados, todos de MATH. La [lectura real de P2](lib/python/colony_world/tools/v7_generative_dream.py#L560) usa la primera pregunta para calentar y vuelve a leerla. Son 90 lecturas para 89 preguntas, sin usar la primera salida en los sueños. Usar un ejemplo ajeno para calentar y comprobar ambos dominios.

**Coste.** Los 42.397 tokens/s de [P4](lib/python/colony_world/tools/v7_generative_dream.py#L622) cuentan solo generación. Con 1.966.221 tokens y 2,06 + 46,38 + 0,48 segundos resultan aproximadamente 40.190 tokens/s en las tres etapas cronometradas. El vocabulario reducido a 23.929 tokens está declarado y cubre el 98,81 % de los tokens objetivo de P1. Esta medición no establece una aceleración frente al huésped a igualdad de presupuesto.

## 4. El diagnóstico de predicción no demuestra un techo de 0,9

Recalculé el coseno a un paso de las 79 trazas de P1 con los parámetros guardados. Obtuve 0,71187 promediando primero por traza, 0,70514 ponderando por bloque y 0,68517 en los últimos tres bloques. Coincide con [diagnosis.json](runs/v7-generative-dream/diagnosis.json) para las definiciones que publica.

El [diagnóstico](runs/v7-generative-dream/diagnostics/diag.py) estima **cada** bloque a partir de sus antecedentes reales. A continuación decodifica una secuencia en la que **todos** los bloques han sido sustituidos por estimaciones. El decodificador arrastra los errores de sus propios tokens. Los 2/79 demuestran una limitación aun sin retroalimentar estados conceptuales predichos. No prueban que un único paso equivocado destruya una solución ni descartan la deriva durante la generación libre. La referencia real en ese diagnóstico da 50/79, frente a 51/79 en P1. Cambian orden y tamaño de lote. El motivo exacto de la discrepancia no quedó aislado.

La prueba que degrada conceptos hacia direcciones aleatorias a coseno fijo es una prueba de sensibilidad. Los errores reales no tienen por qué seguir esa distribución. Además, dos soluciones correctas pueden tomar caminos diferentes. Un coseno cercano a 0,9 con una solución concreta no es un requisito demostrado de la colonia. La conclusión que sí permiten los controles es que el generador actual no mostró una ventaja estadísticamente distinguible con el presupuesto elegido.

**Prueba que falta.** Sobre los mismos identificadores de P1, sustituir un único bloque, devolver después los conceptos reales y comparar con la traza íntegra usando el mismo lote. Repetir por posición, separando el bloque de la caja, el de EOS y los bloques anteriores. Para medir deriva, comparar por horizonte las predicciones a 1, 2, 4 y 8 pasos desde el mismo prefijo real. En generación libre, puntuar también soluciones alternativas que no coincidan con la traza guardada.

### Dos precauciones antes de evolucionar

- El [predictor de final](lib/python/colony_world/v3/generative_dream.py#L147) se ajusta sobre el estado posterior a cada bloque real. Ese estado incorpora el bloque que contiene el propio EOS. Su AUC de 1,0 describe detección sobre trazas reales. No valida un criterio de parada autónomo para A y la función de generación todavía no utiliza `end_w`. Con las características de enunciado almacenadas, el sustituto en CPU y un umbral ilustrativo de 0,5, solo 1.505/5.696 trayectorias completas cruzaron el umbral. El cabezal de P2 emitió EOS en 4.045. Es una comparación de tasas, no un cotejo exacto entre ejecuciones. Calibrar la parada sobre trayectorias soñadas de EVO antes de usarla en A.
- La [herramienta de predictores auxiliares](lib/python/colony_world/tools/v7_predictor_ceiling.py#L108) mide predicción con historial real. El brazo de texto recibe tokens reales anteriores, no los que produciría en vuelo libre. Una red concreta no da una cota superior matemática de lo que puede conseguir la colonia. Además, `train_cos` usa la pérdida del último lote de la última época, no la media del entrenamiento con el mejor checkpoint. En ensayos con `--frac`, el sustituto lineal, el espacio y el cabezal se mantienen ajustados sobre el EVO original. La fracción solo limita el ajuste del predictor residual. Los cosenos de GATE incluyen 97 trazas y los aciertos usan el subconjunto de 79.

En el [ensayo auxiliar con la mitad de las preguntas](runs/v7-generative-dream/predictor_ceiling_half.json), disponible durante la revisión, el predictor con historial pasa de 0,704 a 0,736 de coseno en GATE y conserva los mismos 2/79 aciertos que el lineal. Con la memoria del enunciado alcanza 0,778 en los últimos tres bloques frente a 0,684 del lineal, también con 2/79. Es evidencia de que mejorar la similitud media no garantiza más respuestas verificables. El ensayo usa 2.091 trazas para entrenar los modelos auxiliares y no representa un resultado definitivo con el conjunto entero.

## 5. Reproducibilidad

- Corrí las 15 pruebas de [test_v7_generative_dream.py](lib/python/tests/test_v7_generative_dream.py) con PyTorch 2.1.0+cu121 en Windows. Doce pasaron, incluida la prueba de entrenamiento pequeña en GPU. Tres de decodificación fallaron en CPU por incompatibilidad de BFloat16 y Float en la atención. Las tres pasaron en un proceso aislado desactivando el autocast de CPU. Recomiendo hacer explícita la ruta FP32 de CPU en [decode](lib/python/colony_world/v3/concept_decoder_128.py#L123) y en la prueba de comparación.
- [Script de auditoría local](runs/v7-generative-dream/diagnostics/audit_pilot.py). Desde la raíz se ejecuta con `.venv/Scripts/python.exe -X utf8 runs/v7-generative-dream/diagnostics/audit_pilot.py`. No carga el huésped ni escribe resultados. Los archivos de P2 guardan las predicciones, los textos y el número agregado de finales por pregunta, pero no la marca de EOS de cada camino. Se puede recalcular la puntuación y cotejar las predicciones no vacías. No se puede verificar independientemente el motivo de parada de cada muestra con esos archivos. Guardar esa marca, la longitud, el motivo de finalización y la huella de los pesos en la próxima corrida.
- El límite de [64 caminos por semilla](lib/python/colony_world/v3/generative_dream.py#L215) cubre el piloto. Para la curva de 256 de P6 hace falta ampliar la generación conservando exactamente los prefijos de azar y probar esa propiedad.

**Orden recomendado**. Corregir el verificador y reproducir los recuentos con la regla publicada. Resolver la política de datos de opción múltiple. Medir por separado daño local, deriva y sensibilidad al ruido. Con esos resultados, decidir si procede un ensayo pequeño de A. La evolución completa y la consolidación no están justificadas por las trazas actuales.
