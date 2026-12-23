# Propuesta de recompensa conceptual para ES y validación en el huésped

**Estado** — Experimento exploratorio en CPU y propuesta para V7. La especificación vigente y el entrenamiento permanecen intactos.

**Decisión propuesta** — Durante la búsqueda, dar más descendencia a los mundos con mejores indicios de solución. Para declarar un rescate, exigir que la colonia, al actuar sobre el huésped generando desde el enunciado, consiga una respuesta verificada. La pregunta decisiva es si el orden de las colonias en el sueño anticipa su utilidad real.

## Qué cambiaría del plan

La [sección 4.2](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#42-fase-b-explorar-sin-referencia) exige decodificar, promediar el acierto ajustado para K = 1, 2, 4 y 8, saltar la selección cuando nadie acierta y parar tras dos generaciones así. En [§3.3](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#33-colonia-exploradora) la intervención diurna queda fuera. El piloto [genera y verifica texto](lib/python/colony_world/tools/v7_generative_dream.py#L496) y aún no prueba la evolución y transferencia aquí propuestas.

Mantendría la fase A como arranque y como control congelado. Dividiría B en búsqueda conceptual y evaluación real. En la primera se puede seleccionar aunque no haya ninguna caja decodificada. En la segunda se decide si se promueve una campeona. El requisito de acierto y el descuento por azar siguen siendo útiles para esa decisión.

## Prueba de la hipótesis

Usé 429 trazas distintas del huésped, incluidas muestras e intervenciones de V6, con fin de texto y respuesta extraíble. Elegí las 63 preguntas con al menos un acierto y un error según el verificador local, 37 de GSM8K y 26 de MATH500. Son 59 de EVO entrenamiento y 4 de EVO validación. Cada pregunta pesa igual. La primera columna de resultados mide si el camino mejor puntuado acierta. La segunda mide con qué frecuencia una traza correcta supera a una incorrecta de su misma pregunta, con medio punto por empate.

| Puntuación | Primera elección correcta | Pares bien ordenados |
|---|---:|---:|
| Elección uniforme dentro de la pregunta | 46,0 % esperado | 50,0 % |
| Coseno del último bloque con el objetivo del huésped | 31/63 | 53,3 % |
| Mejor margen frente a cinco alternativas en los últimos tres bloques | 41/63 | 66,3 % |
| Lector lineal de un bloque | 39/63 | 59,8 % |
| Lector de tres bloques | 45/63 | 79,5 % |
| Lector de tres bloques con contraste | 47/63 | 81,5 % |
| Mismo lector puntuando solo las cinco alternativas incorrectas | 28/63 | 54,1 % |

**Objetivo del huésped.** Procesé el enunciado con Qwen y un cierre canónico que contiene la respuesta en una caja, sin solución desarrollada. Promedié los últimos ocho tokens incluido EOS tras 26 capas y proyecté a las mismas 128 dimensiones de V7. Repetí con cinco respuestas de EVO entrenamiento del mismo dominio, procurando igualar longitud y tipo numérico. En las trazas se usa el bloque nativo de V7. En 372 de 429 casos el último tiene menos de ocho tokens. Esto prueba la propuesta sobre los bloques disponibles y deja pendiente comparar ventanas deslizantes exactamente alineadas.

**Lector.** Ajusté una regresión lineal regularizada que predice los caracteres por posición y la longitud de la respuesta normalizada que efectivamente se escribió, incluidas las equivocadas. Se trunca a 15 caracteres. Cinco particiones por pregunta excluyen del ajuste del lector todas las trazas de las preguntas evaluadas en cada pliegue. El espacio conceptual y el sustituto ya se habían ajustado en EVO. Hay selección de casos y varias variantes ensayadas. Los datos permiten explorar señales, sin estimar la tasa de rescates ni elegir con confianza entre 45 y 47. El lector simple eligió 31/37 en GSM8K y 14/26 en MATH500.

**Pérdida al predecir.** Al sustituir cada uno de los tres bloques por una predicción de un paso desde su prefijo real, el lector simple cae de 45 a 35 aciertos de 63. El intervalo bootstrap del 95 % para la ventaja sobre elección uniforme va de −1,1 a +20,5 puntos. Este ensayo aún conoce la longitud real y resulta más fácil que un sueño autónomo.

## Qué pasa cuando solo hay sueños

Reutilicé las salidas ya decodificadas del barrido de ruido de EVO validación, con 62 preguntas que el huésped ya acertaba, 64 caminos y cuatro valores de τ. Reconstruí los conceptos en CPU con semilla 7 y el resumen guardado. Elegí el final por el máximo del predictor de cierre a partir del tercer bloque, sin leer la respuesta. El cálculo puede diferir del original en GPU. Para repetirlo con precisión conviene guardar los conceptos de cada camino junto a su salida.

- **Control de especificidad.** Hubo ocho coincidencias con objetivo y caja estrictamente numéricos en siete preguntas. Al conservar ocho caminos de cada 64, el coseno simple recuperó cuatro. Al usar la media de cinco vectores incorrectos de la misma pregunta se recuperaron exactamente los mismos cuatro. En `math500:324` el camino correcto quedó primero en ambos casos. El parecido puede reflejar un cierre típico. El margen de tres bloques recuperó 0/8 y el lector real con contraste 2/8. Los ocho casos comparten algunas preguntas y semillas. Son insuficientes para escoger ganador.
- **Aprender también del error.** Hay 1.030 salidas con caja numérica simple. Para dos sueños de la misma pregunta con respuestas diferentes, comprobé si el lector asigna mayor puntuación conjunta a sus propias respuestas que a las intercambiadas. Ajustado sobre otros sueños y excluyendo la pregunta completa, asigna bien el 66,4 % en 60 preguntas. Al exigir el mismo τ y la misma longitud de respuesta, queda en 63,1 % sobre 1.496 pares de 53 preguntas, con intervalo bootstrap por pregunta de 56,1 a 69,8 %. El azar da 50 %. Esto mide información sobre lo que expresaría el decodificador, incluso cuando se equivoca. Todavía falta probar que esa información distingue colonias útiles.
- **Etiquetas imperfectas.** El verificador local todavía admite algunas cajas ambiguas, como la cadena de ecuaciones de `gsm8k_std:393`. El control numérico excluye también respuestas con unidades y expresiones. El criterio definitivo debe auditar esos casos antes de contar rescates. La prueba no cubre código ni preguntas sin clave conocida.

## Cómo calcular un premio barato

Si existe una respuesta corta conocida, se puede prescindir de una traza de referencia. El evaluador es el único componente que recibe la clave. En ausencia de clave hace falta otra fuente de supervisión, como evaluaciones reales emparejadas. Para código seguiría usando los tests en la evaluación real.

1. Congelar el lector durante una ronda. Sea `e(a)` la codificación de la respuesta y `W` la matriz aprendida. Preparar una sola vez por pregunta `w = W · (e(correcta) − media e(alternativas))`. Incluir errores frecuentes, signos y números cercanos en futuros controles. Excluir equivalentes.
2. Generar solo conceptos desde enunciado, mundo, semilla y presupuesto. El cierre se estima antes de puntuar y sin consultar la clave. Si el cierre es incierto, probar un promedio de ventanas ponderado por la probabilidad de fin y registrar el agotamiento del presupuesto. Evitar buscar el bloque con mayor parecido al objetivo en toda la trayectoria.
3. Concatenar tres bloques de 128 dimensiones y calcular `s = x · w`. Las constantes del ajuste se cancelan al comparar caminos de la misma pregunta. En CPU, el producto en lote para 32 preguntas × 8 caminos tardó unos 38 μs de mediana con tensores sintéticos preparados. Es solo la operación final. Falta cronometrar el ciclo completo, incluida la calibración y las visitas al huésped.
4. Comparar cada mundo con colonia apagada usando los mismos enunciados y ruido. Como primera variante, promediar por pregunta las diferencias de rango entre mundos para cada semilla y después promediar por estrato. Mantener el reparto de problemas difíciles y reservados del plan. Para conservar exploración, ensayar por separado el promedio de los dos mejores caminos de ocho, con el mismo presupuesto para todos. Evitar un umbral de éxito y el máximo de toda la población.
5. Separar evaluación y generación en procesos o interfaces. Cambiar la clave debe cambiar el premio y dejar idénticos los conceptos, las acciones y el cierre. Congelar la política antes de probar preguntas nuevas. Ninguna puntuación conceptual alimenta el banco de trazas correctas.

## El experimento decisivo es transferir colonias

**Primero probar la intervención.** V6 ya [exporta el código heredable y los parches](lib/python/colony_world/v3/explorer_rem.py#L1091) y [compara con y sin colonia con las mismas semillas](lib/python/colony_world/tools/v6_unified_spiral.py#L770). Verificar que la política evaluada en sueño coincide con la exportada, incluido el uso de `code_birth`. Proyectar en el sueño el efecto de acciones disponibles en el huésped. Una dirección libre en 128 dimensiones podría ser imposible de ejecutar. Fijar τ en el primer ensayo para aislar el efecto de la intervención y ensayar después una política de exploración con una acción equivalente comprobada en ambos entornos. El ruido conceptual y la temperatura de tokens son controles distintos.

**Piloto antes de evolucionar.** Tomar mundos distintos, puntuarlos en conceptos y ejecutar en el huésped una muestra de todos los niveles del ranking. Incluir la campeona A, mundos aleatorios de la misma distribución y el huésped sin intervención. Generar de nuevo desde el enunciado, con las mismas semillas, temperatura, número de intentos y límite de tokens entre brazos. Registrar aciertos ganados y perdidos frente al huésped, acierto ajustado, diversidad, coste total y rescates por hora. La evaluación principal debe incluir fallos reales del huésped. Reservar preguntas y mundos completos para medir transferencia.

**Criterio para escalar.** Antes de gastar una campaña de ES, exigir que seleccionar por el premio supere seleccionar mundos al azar y mejore al huésped sin colonia en preguntas nuevas, a igual presupuesto. Publicar diferencias emparejadas e intervalos por pregunta. Repetir con claves permutadas y con una puntuación de cierre solamente. Si el orden real no mejora, suspender la selección por ese premio y revisar el sustituto de la intervención.

**La señal que más interesa aprender.** Con cada visita al huésped guardar `Δ = acierto(con colonia) − acierto(sin colonia)` para cada pregunta y semilla. Vale +1 en rescates, −1 en daños y 0 en empates. Entre rondas se puede entrenar un segundo modelo que prediga ese efecto usando solo rasgos disponibles en el sueño. Mantener visitas aleatorias para detectar sesgo de selección. Su objetivo es anticipar qué colonia mejora al huésped. El lector de respuestas sirve como señal auxiliar aunque la caja soñada sea defectuosa.

En campaña, mantener el bucle interior libre de tokens. Al cerrar una ronda, evaluar campeonas y controles en el huésped con verificación real. Escoger en selección y reportar una sola vez en evaluación independiente. Solo las trazas reales verificadas y con filtros de coherencia pueden pasar a consolidación.

## Reproducción local

Sondas y salidas en [runs/v7-generative-dream/proxy_probe](runs/v7-generative-dream/proxy_probe/), directorio ignorado por Git. Requieren los artefactos locales de V6, V7 y Qwen. Ejecutar en ese orden con el Python del entorno del repositorio.

| Sonda | Resultado |
|---|---|
| [prepare.py](runs/v7-generative-dream/proxy_probe/prepare.py) | Vectores del huésped para los objetivos y alternativas |
| [measure.py](runs/v7-generative-dream/proxy_probe/measure.py) | [Resultados por pregunta](runs/v7-generative-dream/proxy_probe/results.json) |
| [stress.py](runs/v7-generative-dream/proxy_probe/stress.py) | [Predicciones y ventanas](runs/v7-generative-dream/proxy_probe/stress.json) |
| [bridge.py](runs/v7-generative-dream/proxy_probe/bridge.py) | [Asignación](runs/v7-generative-dream/proxy_probe/bridge.json) y [controles](runs/v7-generative-dream/proxy_probe/controls.json) |
| [checks.py](runs/v7-generative-dream/proxy_probe/checks.py) | [Contraste del lector y tiempo aislado](runs/v7-generative-dream/proxy_probe/checks.json) |
