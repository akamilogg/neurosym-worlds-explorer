# Revisión de los ensayos de colonias · 12 de diciembre de 2026

> **Actualización sobre `63ac5ea`.** Esta revisión refleja el estado de la mañana en `78554f8`. Después se publicaron 31 campeones y cuatro vectores, los barridos de dosis y el análisis de prompts. El [informe de seguimiento](INFORME-AMPLIFICACION-VECTOR-2026-12-12.md) incorpora esos resultados, la corrección del crédito de prefijo y los ensayos en GPU.

**Recomiendo repetir una noche con controles antes de escalar a un maestro o huésped mayor.** Ya hay una intervención compacta que mejora mucho la exactitud bajo el protocolo conciso. Aún falta demostrar que mejora el razonamiento a igualdad de presupuesto, que la evolución sea necesaria o que compense seguir apilando noches.

Revisión de `origin/main` en `78554f8`. Foco en los ensayos del 9 al 12 de diciembre, [rescates y maestro](INFORME-RESCATES-VS-MAESTRO.md), [vector y ablaciones](INFORME-VECTOR-DIRECCION-COLONIAS.md), [escalado](SPEC-FORMALIZACION-ESCALADO-COLONIAS.md) y [serving](SPEC-SERVING-COLONIAS-VLLM.md). Recalculé los resultados con los artefactos publicados y ejecuté pruebas en CPU. No repetí el entrenamiento ni la generación en GPU. Faltan los checkpoints de estos ensayos, las trazas originales completas y las respuestas por pregunta para volver a juzgarlas.

## 1. Qué se midió realmente

La unidad de evaluación es la pregunta. La unidad que permite generalizar sobre un método de aprendizaje es una nueva ejecución con otra semilla y, preferiblemente, otra muestra de entrenamiento. Cuatro pasadas del mismo checkpoint permiten examinar la estabilidad del motor. El test de 1.319 preguntas permite comparar dos artefactos concretos con bastante precisión. Ninguna de esas repeticiones sustituye entrenamientos independientes.

Usé como medida primaria la diferencia de fracciones de acierto por pregunta, promediando las cuatro pasadas de cada brazo. Para cada diferencia en puntos porcentuales (pp) doy un IC aproximado del 95 % con la desviación típica de esas diferencias entre preguntas, multiplicada por 1,96 y dividida por √n. Son intervalos puntuales, condicionales a las ejecuciones, suponiendo preguntas independientes. No cubren la selección de configuraciones, la reutilización del test ni efectos comunes de lote. El análisis es exploratorio.

### A/B en vLLM, protocolo conciso

A usa muestras propias. B usa 7B AWQ con proyección, posibilidad de conservar la traza original y filtro relajado. El sufijo d elimina los aciertos greedy de GSM8K. En los dos brazos se mantienen 160 ejemplos de salvaguarda C. R8 es la pila de 12 noches con ocho miembros aceptados. R13 sin sufijo es la continuación con 3B.

| Diferencia en GSM8K | Δ medio en pp | IC 95 % | Δ sin las primeras 150 preguntas |
|---|---:|---:|---:|
| A100d − huésped | +14,33 | [11,77, 16,89] | +14,86 |
| A101d − huésped | +7,26 | [5,18, 9,34] | +8,04 |
| A100d − B100d | +13,93 | [11,40, 16,47] | +14,33 |
| A101d − B101d | +5,34 | [3,33, 7,36] | +5,82 |
| A100 − B100 | +0,11 | [−1,58, 1,81] | −0,73 |
| A101 − B101 | −0,08 | [−1,57, 1,42] | +0,06 |
| A100d − R13 | −0,02 | [−2,31, 2,27] | −0,11 |
| R13 − R8 | +1,06 | [−0,85, 2,97] | +1,75 |
| R13 7B hybrid − R8 | +0,32 | [−1,67, 2,32] | +0,83 |
| R13 7B project − R8 | −0,28 | [−1,68, 1,11] | +0,28 |
| R13 − 3B | −1,06 | [−4,00, 1,87] | −0,94 |
| 7B − 3B | +12,19 | [9,13, 15,24] | +12,32 |

**La señal más útil es la interacción.** Al quitar los aciertos iniciales, la ventaja de A sobre B aumenta 13,82 pp [10,79, 16,85] y 5,42 pp [2,90, 7,94]. Sobrevive al excluir las 150 preguntas usadas en el Judge, aunque el resto del test ya se ha consultado y tampoco es una confirmación ciega. La diferencia entre semillas impide prometer una ganancia típica de 14 puntos. Con solo dos pares, incluso dos victorias de dos dan p bilateral 0,50 en una prueba de signos entre semillas.

**Resultados próximos admiten diferencias relevantes.** A100d y R13 difieren en 283 veredictos de 1.319 con el criterio de tres aciertos. La semejanza de sus medias es interesante para comprimir y para investigar complementariedad. El intervalo no demuestra equivalencia dentro de ±1 pp. Para R13 frente a R8 faltan además seis noches comparables sin profesor. El efecto incremental de entrenar y el de elegir un maestro son preguntas distintas.

### Dos formas de puntuar mezcladas

[El generador de tablas](lib/python/colony_world/tools/gsm8k_ab_report.py#L39) publica la media, pero el McNemar y los rescates/daños usan ≥3/4. El informe lo explicita. El problema surge al usar ese p para interpretar la media. El huésped tiene solo dos vectores de veredictos distintos, con 70 empates 2/4, todos contados como error. B100d tiene cuatro vectores y 28 empates. Con el umbral pasa de 438 a 465 aciertos (+44/−17, p=0,00073). **La diferencia de medias es solo +0,40 pp [−0,43, 1,22]**. Ambos cálculos son correctos para objetivos diferentes. El [informe de prefijos](lib/python/colony_world/tools/gsm8k_prefix_eval.py#L182) usa además una sola pasada, normalmente `off1`. De ahí que los p puedan variar entre documentos.

Propongo publicar como columnas separadas la media con intervalo pareado, la estabilidad y el porcentaje ≥3/4 con su propio McNemar. Guardar identificador de contenido por pregunta y por checkpoint. Los JSON compactos permiten comprobar tamaños y coincidencia de las referencias comunes, pero el emparejamiento entre ejecuciones distintas depende del orden de filas.

## 2. Qué explica el efecto y qué queda abierto

**La longitud predice el acierto, incluso sin cambiar de modelo.** Reproduje r=0,9844 sobre 25 configuraciones del huésped. Como control, comparé solo `on1` y `off1` del huésped limpio. Cuando la primera respuesta supera a la segunda en más de diez tokens, gana 18 y pierde 4 en 72 preguntas. Cuando la segunda es la larga, gana 18 y pierde 7 en 84. En total, +36/−11 para la larga, sin colonia. En el conjunto completo las dos pasadas solo difieren en dos aciertos netos. Agrupar por longitud realizada, que se conoce después de generar, selecciona trayectorias distintas. Tanto un cálculo útil como una respuesta prematura pueden producir esa asociación. Tampoco se sabe si los tokens extra son operaciones correctas.

**Sí se puede contrastar la dependencia del protocolo.** Con los JSON de HF comparé, en cada pregunta, la ganancia con protocolo conciso menos la ganancia con estándar. Así se prueba directamente la interacción en vez de comparar dos p.

| Artefacto frente a su huésped HF | Conciso, 192 | Estándar, 768 | Diferencia de ganancias, pp |
|---|---:|---:|---:|
| Pila R8 | +11,37 | +0,83 | +10,54 [7,31, 13,76] |
| Vector medio aprendido | +13,12 | 0,00 | +13,12 [9,82, 16,41] |
| LoRA | +3,11 | +0,91 | +2,20 [−0,86, 5,25] |
| Vector por gradiente | +3,79 | −0,91 | +4,70 [1,55, 7,85] |

El protocolo cambia a la vez la instrucción, la forma de respuesta, el límite y el extractor. El vector medio consigue 666/1.319 en conciso frente a 493 del huésped, con 72,3 frente a 50,3 tokens de media. Bajo el estándar ambos logran 975, con 90 rescates y 90 daños. Entre las 344 preguntas que el huésped falla en estándar, el vector en conciso rescata 54 y pierde 19 **frente al huésped conciso**. Hay 35 de los 173 aciertos netos fuera de lo que aquella única pasada estándar resolvió. Merece estudiarse esa complementariedad. No se puede inferir que sean estrategias nuevas ni que se haya agotado todo lo recuperable. La colonia A100d aún carece de evaluación estándar publicada.

**La compresión es el resultado de ingeniería más sólido.** Un vector de 13.938 valores sobre neuronas seleccionadas, multiplicado por la norma de la activación, conserva en estos ensayos la mejora de la pila. El control aleatorio de igual norma da 477/1.319. El efecto se extiende a `linear_cot` (+13,2 pp) y en menor grado a CSQA (+2,54). En ARC-Easy +1,18 y en ARC-Challenge −1,45 frente al huésped. En esta última tarea pierde 2,73 pp frente a LoRA (+12/−44, p≈0,000021). No asumir transferencia uniforme. Los contrastes pequeños deben leerse en el contexto de muchas comparaciones.

Desactivar la recurrencia en la pila cambia 108 veredictos de GSM8K, con saldo +6 e IC [−1,09, 2,00] pp. Cortar el bus y usar el vector fijo dan 666 aciertos cada uno, con 180 desacuerdos. Esto respalda prescindir del estado para conservar la media en esta prueba. No prueba irrelevancia durante el aprendizaje ni identidad de las decisiones.

**El método de búsqueda sigue sin aislarse.** Verifiqué el soporte común de los tres vectores y cosenos absolutos máximos de 0,079 con CAA y 0,103 con el vector SFT. La norma por capa del evolucionado va de 0,93 a 1,94 y la de SFT de 1,80 a 3,10. La ventaja de +10,01 pp sobre LoRA y +9,33 sobre SFT en conciso es real para estos artefactos. [El conjunto de SFT](lib/python/colony_world/tools/lora_day_pool.py#L97) se regeneró sin la pila, mientras las colonias cambian de política, optimizan márgenes y seleccionan candidatos por aciertos. [SFT](lib/python/colony_world/tools/lora_train.py#L188) imita tokens. Cambian datos efectivos, función objetivo, amplitud y selección. En alta dimensión un coseno bajo por sí solo dice poco sobre qué optimizador era necesario.

## 3. Hallazgos de código y diseño por prioridad

### Alta · El crédito atraviesa el primer fallo

En [`ColonyNet.sleep_tick`](lib/python/colony_world/colony_net.py#L639), `cum_fail <= 1` deja pasar todos los pasos hasta justo antes del segundo fallo. La intención escrita es llegar solo hasta el primero, inclusive. En CPU, con márgenes [−10, +0,2, −0,1], `margin_tau=1` y una mejora exclusivamente del segundo token, los agentes ganan **4,501655** tanto con el filtro como sin él. El primer fallo permanece intacto. [El test](lib/python/tests/test_colony_net.py#L394) aplica el cambio al tercer token, que ya acumula dos fallos, y pasa.

Usar el número de fallos **anteriores** al paso, por ejemplo `fail.cumsum(2) - fail == 0` con `fail` entero y máscara de validez. Añadir el caso intermedio y el de fallo único con sufijo positivo. El A/B usa este modo. El sesgo relativo entre brazos es desconocido y requiere repetir. La máscara actúa sobre los pasos retenidos por Trace.

### Alta · B puede llegar a Sleep con una tarea incompleta y una señal mucho más débil

[El A/B](lib/python/colony_world/tools/ab_gsm8k.sh#L13) permite hasta 15 bifurcaciones en B y 10 en A. Ambos retienen como máximo 12 pasos. [Trace](lib/python/colony_world/tools/benchmark_loop.py#L1300) conserva los primeros 12 fallos si hay más y registra el total **anterior** al recorte. Una traza con 15 fallos puede figurar como reparada en el modelo aproximado aunque queden tres sin evaluar. El Judge final genera de verdad. Esto afecta al aprendizaje y a la preselección, sin demostrar que el acierto final esté inflado. Los agregados no permiten contar cuántas trazas superan 12.

| Solo rescates | Bifurcaciones por traza | Norma al tick 3000 | Escala elegida | Registros con neto cero |
|---|---:|---:|---:|---:|
| A100d | 129/41 = 3,15 | 0,85 | 1,0 | 0/6 |
| A101d | 174/43 = 4,05 | 0,84 | 1,0 | 0/6 |
| B100d | 339/40 = 8,48 | 0,40 | 0,5 | 6/6 |
| B101d | 332/39 = 8,51 | 0,37 | 0,8 | 6/6 |

Datos de los [logs](resultados/rescates-vs-maestro/logs). [La norma](lib/python/colony_world/colony_net.py#L828) promedia mundos, capas y pasos del lote. No mide directamente lo que escribe el campeón durante la generación. Un saldo cero puede ocultar rescates compensados por daños. Aun así, el patrón conjunto apunta a probar si B recibe tan pocos éxitos completos que aprende una intervención débil. Con los aciertos iniciales dentro, las normas de B vuelven a 0,78 y 0,79.

Las preguntas tampoco coinciden. En la [repetición de Day](resultados/rescates-vs-maestro/day_trace_lengths.json) solo hay 25 comunes entre 40 y 38, y 24 entre 40 y 39. En las comunes, A mide 64,8 frente a 56,6 tokens y 66,3 frente a 59,0. La aparente igualdad de longitud de la semilla 101 depende de la mezcla de problemas. Incluso dentro de A, al comparar todas frente a solo rescates en s101, el greedy inicial cambia de 51 a 49 aciertos. Para medir qué hacen las anclas hay que bifurcar el mismo Day ya guardado.

### Alta · El juez puede premiar una respuesta equivocada

Reproduje estos casos en [`benchmarks.py`](lib/python/colony_world/benchmarks.py#L61).

| Salida | Extractor | Lo que puntúa |
|---|---|---|
| `5 items. The result is 42.` | number | 5 |
| `Answer: 2+3=5` | number | 2 |
| `\boxed{\frac{6}{3}}` | boxed | 3 |
| `Answer: Because A` | mcq | B |

El último número seguido por un punto puede quedar excluido. Un prefijo numérico o la inicial de una palabra pueden contar como respuesta. Además Day exige fin de secuencia para aceptar muestras propias, mientras [HF](lib/python/colony_world/tools/benchmark_loop.py#L168) y [vLLM](lib/python/colony_world/vllm_colony_engine.py#L194) puntúan también texto truncado. Cambiar la longitud o el formato cambia la exposición a estos errores. Se desconoce la frecuencia real. Conservar respuesta, motivo de parada, extracción y gold. Recalcular en paralelo con una regla estricta, revisar a ciegas desacuerdos y separar cálculo, formato y truncamiento.

También difieren las definiciones de respuesta «pelada». [La inspección](lib/python/colony_world/tools/projection_inspect.py#L49) cuenta ≤10 tokens, [Day](lib/python/colony_world/tools/benchmark_loop.py#L1034) comprueba si hay texto antes de `Answer:`. El descenso comunicado de 101/156 a 13/155 es evidencia sobre respuestas cortas. Para afirmar que contienen operaciones correctas hay que verificarlas.

### Media · Particiones, cachés y selección

- **Frescura entre ejecuciones.** [El cargador](lib/python/colony_world/benchmarks.py#L270) coloca el holdout de GSM8K inmediatamente después de life. Con las dimensiones de las primeras seis noches (6×480 y 6×80), el holdout ocupa [2880,3360). Al reanudar, life empieza en 2880. Después, el holdout [4920,5400) vuelve a convertirse en life desde 4920. Es reciclaje de selección en entrenamiento posterior. El test oficial permanece aparte. En OpenBookQA los logs de ambos híbridos muestran 340 preguntas procesadas en [0,340) y otras 340 en [303,643), 37 repetidas. C reutiliza su holdout. Dos prompts exactos del conjunto SFT también aparecen en `linear_cot` reservado (3695 y 3740), insuficientes para explicar +132 aciertos. Congelar particiones globales por contenido y registrar solapamientos, también en reanudaciones.
- **Objetivo de selección.** [Consolidate](lib/python/colony_world/tools/benchmark_loop.py#L2320) optimiza la media de cuatro tareas en las continuaciones. Puede aceptar GSM8K plano, como en la primera noche de 7B hybrid. Elegir entre varios candidatos sobre 80 preguntas por tarea introduce optimismo aun con particiones rotatorias. Una pregunta vale 1,25 pp. Para ilustrar la escala, con un 15 % de discordancias y saldo cercano a cero el semiancho normal de un IC 95 % es aproximadamente 8,5 pp para n=80. No se puede atribuir toda discrepancia a tamaño muestral sin aislar el objetivo y la selección.
- **Reproducibilidad.** [El comando del informe](INFORME-VECTOR-DIRECCION-COLONIAS.md#L283) necesita añadir `--max-new 768` para reproducir los JSON. [El script](lib/python/colony_world/tools/gsm8k_standard_eval.py#L51) usa 512 por defecto. El log 3B termina en Day 6, antes de Consolidate. Hay 14 aceptaciones documentadas en los tres logs y resultados R13 en los JSON. Falta el registro de la última selección 3B para auditar las 15.
- **Riesgo en futuras repeticiones.** [La caché de pools](lib/python/colony_world/tools/benchmark_loop.py#L2050) omite, entre otros, β, `pca_k`, el desplazamiento de life y el motor de generación. β entra en el gradiente guardado. El A/B no activa esa caché. [La evaluación](lib/python/colony_world/tools/gsm8k_prefix_eval.py#L70) reutiliza resultados por prefijo y pasada aunque cambie el checkpoint en la misma carpeta. El lanzador omite ejecuciones sin campeón y puede encontrar archivos antiguos. Usar directorios inmutables, hashes de datos/modelo/configuración y, en el balance por semilla, incluir el retorno al huésped cuando no hay aceptación.
- **Maestro.** El fallo de índice de los bloques está corregido y sus dos tests pasan. Las continuaciones previas y posteriores al arreglo también difieren en exposición. Los híbridos recorrieron 720 preguntas GSM8K cada uno, con 6/609 y 13/609 trazas del profesor. Project recorrió 1.080, con 176 proyecciones y 67 originales de 660 trazas. Cambian a la vez el modo, el calendario y la cantidad de datos.

## 4. Qué corregiría en el razonamiento de la Spec

1. **[Teorema 1](SPEC-FORMALIZACION-ESCALADO-COLONIAS.md#L70).** La cota de Taylor es condicional. Debe cubrir las escrituras de todas las posiciones causales del prefijo, usar la cota efectiva de la pila y tratar los cambios de competidor del máximo, por ejemplo acotando cada diferencia de logits. β² pequeño no acota por sí solo el producto con curvatura y normas. La penalización por daño no implica ortogonalidad. El selector admite perder 2,5 pp en C y en 500 preguntas hay un daño adicional (499→498). El resultado empírico es daño observado bajo, sin garantía general.
2. **[Teorema 2](SPEC-FORMALIZACION-ESCALADO-COLONIAS.md#L84).** Anular la lectura del bus recupera la subclase estática de esas compuertas. Para incluir toda función estática arbitraria hace falta demostrar que las compuertas la representan. Dos activaciones próximas pueden separarse con una función de gran pendiente. Hacen falta entradas idénticas o una cota de continuidad uniforme. Además, el propio huésped ya codifica contexto. Es plausible que el bus amplíe la clase bajo restricciones precisas. Atribuirle la transferencia observada exige una intervención.
3. **[Proposición 3](SPEC-FORMALIZACION-ESCALADO-COLONIAS.md#L99).** Rescates menos daños es una identidad. El crecimiento del daño, la suma lineal del sesgo del máximo y la necesidad de saturación requieren supuestos adicionales. Si la suma queda bajo el límite, el factor de reescalado es 1. [Trace](lib/python/colony_world/tools/benchmark_loop.py#L1169) fija las escrituras previas con `detach_writes=True` y reproduce el estado. [Acumula](lib/python/colony_world/tools/benchmark_loop.py#L1345) gradientes del prefijo en una dirección por capa. La coincidencia del pase hacia delante no garantiza el gradiente total de la pila dinámica. Medir por diferencias finitas con el estado recalculado y congelado. La prueba que rotó holdout y duplicó la penalización simultáneamente tampoco identifica cuál de los dos cambios causó el resultado.
4. **[Proposición 4](SPEC-FORMALIZACION-ESCALADO-COLONIAS.md#L128).** La cota del router multiplica la probabilidad de desvío por una pérdida media incondicional. Contraejemplo con 100 preguntas y especialista perfecto. Otra ruta falla solo una. Si el router se desvía justo en esa, el daño es 1 %, pero la fórmula da 1 % × 1 % = 0,01 %. Usar pérdida condicional a cada ruta y desvío, o la tasa de desvío como cota para acierto binario. En [M0](resultados/m0-vllm034/report.md) un 99 % de rutas correctas convive con 39,33 % en GSM8K frente a 41,33 % del huésped vLLM. Medir utilidad y coste por petición tras el arreglo de caché del 11/12.

## 5. Experimentos por orden de valor informativo

1. **Control económico de protocolo.** Huésped, ambas A-d, ambas B-d, R8 y vector medio. Cruzar instrucción concisa o paso a paso con 192 o 768 tokens, mismo formato final, verificador, motor y política de caché. Añadir un prompt del huésped sin colonia que pida dos ecuaciones. Elegir en validación presupuestos que igualen el consumo medio. Reportar exactitud, operaciones válidas, truncamientos, latencia y tokens. Si el huésped alcanza la misma frontera coste/acierto, la utilidad incremental de la colonia para GSM8K se reduce.
2. **Separar dirección y amplitud sin reentrenar.** Medir la escritura real de los campeones en un conjunto de calibración. Intercambiar normas por capa entre A y B manteniendo la dirección, dentro del mismo límite. Comparar además con un vector estimado por contraste paso a paso frente a conciso para las mismas preguntas, sin usar etiquetas. Si B se recupera al escalar, investigar la debilidad de la señal antes de cambiar de maestro.
3. **A/B causal con Day congelado.** Corregir la máscara y retener todos los fallos admitidos. Guardar un único greedy y dividir el conjunto de rescates comunes por origen y presencia de anclas. Igualar preguntas, filtro, presupuesto, selección y número de actualizaciones. Separar crudas de proyectadas. Medir aparte cobertura adicional sobre preguntas exclusivas del 7B. Repetir con semillas emparejadas y bloques de life independientes. Fijar primero una diferencia mínima útil y usar la dispersión del piloto para dimensionar el ensayo.
4. **Aislar la búsqueda.** Una noche con el mismo soporte, trazas, función de margen y presupuesto de consultas al verificador. Comparar evolución, optimización directa de la dirección por gradiente y búsqueda aleatoria con la misma selección. Añadir LoRA iterado como comparación práctica. Reservar un dominio o conjunto nuevo y ciego para confirmar. Registrar fallos y coste completos.
5. **Explotar los desacuerdos.** Aprender en validación cuándo conviene el vector, el huésped o una segunda respuesta. Comparar contra una segunda pasada del propio huésped al mismo coste y contra abstención simple. Medir daño condicional en ARC-Challenge y C, con un margen de no inferioridad fijado de antemano. Solo después escalar el huésped a 3B y comparar entrenamiento con y sin recurrencia desde cero.

## Reproducción

Desde la raíz, el primer comando usa solo la biblioteca estándar de Python 3.10 o posterior. El segundo añade las comprobaciones en CPU con PyTorch y las dependencias del proyecto.

```bash
python lib/python/colony_world/tools/audit_gsm8k_dec12.py
python lib/python/colony_world/tools/audit_gsm8k_dec12.py --cpu-checks
cd lib/python
python -m unittest discover -s tests -p test_day_adaptive.py
python -m unittest discover -s tests -p test_colony_net.py
python -m unittest discover -s tests -p test_colony_serving.py
```

Resultado local de las tres suites en el commit revisado, 54 pruebas superadas y 4 omitidas por dependencias de CUDA, Triton o vLLM. Las sondas adicionales muestran el comportamiento actual del código y permiten comparar una corrección futura. No se modificaron el entrenamiento, los verificadores ni los resultados históricos.
