# Segunda revisión de la SPEC de sueño generativo por conceptos

**Dictamen** · Recomiendo avanzar con el piloto P0–P2 y la medición P4. Antes de entrenar, fijaría por escrito la representación de los conceptos y cómo se puntúan P1 y P2. La evolución completa sigue pendiente de los resultados del piloto.

Revisé la [propuesta de 335 líneas](SPEC-SUENO-GENERATIVO-CONCEPTOS.md) del 22/12/2026, con SHA-256 `0F96C2C0AF4B64014A6CAFED9D5CDA4E54905F5E415DAA5CD987016F94F705C0`. La [primera revisión](REVISION-SPEC-SUENO-GENERATIVO-CONCEPTOS.md) corresponde a la versión de 256 líneas. Los cálculos de esta segunda revisión proceden de artefactos V6. No se entrenó V7.

## Qué quedó resuelto

- La [interfaz de 128 dimensiones](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L87), el arranque desde cero, la separación entre conceptos y tokens y P0.1 permiten comprobar la autonomía.
- La [fase B](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L158) selecciona mundos completos y decide la reversión mediante su propio premio. Ya no necesita crédito individual por gradiente de ColBERT.
- [P3](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L217) mide cambios de respuesta, calidad y truncamiento. El coseno queda como diagnóstico.
- El [control de coincidencias](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L121) conserva el conjunto de K intentos. Usar todas las demás respuestas del dominio elimina la variabilidad del sorteo.
- [P6](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L248) fija el presupuesto primario, la pregunta como unidad, el orden de contrastes y una confirmación con preguntas nuevas.

## Tres precisiones para el piloto

### 1. P2 debe distinguir información del enunciado y dinámica conceptual

[Secciones 3.1 y 6](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L67). Si se fija W = 0, el generador aún produce `normaliza(P·p + τ·ruido[t])`. El cabezal recibe información de la pregunta por dos vías. Este sistema podría superar a un concepto constante y a los conceptos de otra pregunta aunque nunca relacionara dos bloques consecutivos. Sería evidencia favorable para H1 en su sentido amplio. Quedaría sin identificar la contribución de la memoria.

**Texto propuesto para P2**

> Se añade un control sin memoria que anula W·s[t] manteniendo P·p, el enunciado del cabezal, las innovaciones de ruido, τ, el modo de decodificación y el presupuesto. Se publican las diferencias emparejadas de acierto ajustado y truncamiento frente al generador completo. Si ambos pasan los controles originales y no se distingue una ventaja de W, se informa que el sistema genera respuestas desde el enunciado y que la contribución de la memoria sigue abierta.

Para atribuir una mejora a la arquitectura recurrente y no solo a la dependencia de los pesos ya entrenados, añadir como comprobación posterior un predictor sin memoria reajustado sobre el mismo EVO. El control de conceptos cambiados debe intercambiar secuencias **generadas** entre preguntas del mismo dominio y partición, sin pasar respuestas reales. Mantener el enunciado del cabezal y su resumen inicial correctos.

### 2. P0.1 debe incluir la construcción de los conceptos

[Primer bloque y representación](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L75). Cambiar la entrada a 128 dimensiones deja abierta la definición de la diana de entrenamiento. [V6 centra las trazas con las respuestas](lib/python/colony_world/v3/explorer_rem.py#L289). Una dependencia parecida podría sobrevivir en los objetivos del sustituto o en P1 aunque el generador de P0.1 operase sin consultar archivos de respuestas.

**Texto propuesto para 3.1**

> Se fija una única transformación de cada bloque real al espacio de 128 dimensiones, ajustada solo en EVO de entrenamiento después de excluir el cuarto reservado. Por ejemplo, z[t] = normaliza((c[t] − μ_EVO)·U). También se admite un centro predicho desde el enunciado. Ninguna transformación depende de bloques futuros o de la otra respuesta de la pregunta. El resumen p tiene 128 componentes o una proyección explícita a ese espacio. Con el mismo prefijo completo de bloques, sustituir el sufijo o la referencia auxiliar no altera los conceptos de ese prefijo.

P1 puede leer los bloques reales que está transcribiendo. P2 solo puede leer el enunciado. Registrar si se usa ruido en el primer bloque y fijar τ sin colonia antes de evaluar P2. Si se ensayan varias intensidades o ambos modos, elegir la configuración en EVO y distinguir el resultado principal de los diagnósticos.

### 3. P1 necesita un denominador común y P2 necesita un protocolo fijo

[Puertas P0–P2](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L206). La sección 3.2 permite empezar con 256 tokens y parar al pasar P1. La puerta compara con 512. La memoria de 64 tokens figura como mejora condicional en 3.2 y como decisión del piloto en 9.

**Texto propuesto para P1**

> El denominador contiene preguntas matemáticas con al menos tres bloques, respuesta original aceptada por P0 y terminación natural en un máximo de 512 tokens, incluido EOS. El numerador cuenta esas mismas preguntas cuya reconstrucción también acepta P0, usando únicamente tokens previos emitidos por el cabezal. Ambos tamaños conceptuales se comparan sobre los mismos identificadores. Se informan por separado los modos causal y paralelo y ambos dominios. La prueba a 256 tokens es diagnóstica. La memoria de 64 tokens es condicional si la versión básica a 512 no pasa.

En todo GATE, antes de dividirlo y usando el filtro mínimo V6 de acierto, caja no vacía y EOS, los recuentos son los siguientes.

| Dominio | Aceptadas | ≥3 bloques y ≤256 tokens | ≥3 bloques y ≤512 tokens |
|---|---:|---:|---:|
| math500 | 71 | 5 | 56 |
| gsm8k_std | 99 | 46 | 98 |
| Total | 170 | 51 | 154 |

La diferencia entre 51 y 154 muestra por qué no conviene cambiar el denominador durante el ensayo. Los recuentos finales de P1 se recalculan con P0 en GATE-selección. En P0, definir el 95 % sobre respuestas positivas revisadas y compatibles con el formato y la terminación. Un acierto histórico por extracción accidental no debe considerarse una pérdida.

Para P2, fijar por adelantado la lista de preguntas, el modo principal, las semillas y la prueba emparejada. Calcular el descuento dentro del mismo dominio y partición, conservando las respuestas repetidas con su frecuencia por pregunta y excluyendo únicamente la pregunta evaluada. No usar respuestas de GATE-informe ni de confirmación para calcular premios de entrenamiento. Reportar intervalos y tratar el umbral como decisión de presupuesto. GATE-selección se consulta durante el desarrollo.

## Observaciones para después del piloto

1. **Fase B y ausencia de señal.** El premio ajustado puede ser negativo aun con cero aciertos reales. Por tanto, la regla de [todos a cero](SPEC-SUENO-GENERATIVO-CONCEPTOS.md#L170) permite seleccionar mundos que producen salidas inválidas si otros generan respuestas plausibles pero equivocadas. Si ningún mundo tiene aciertos brutos, omitir la selección y registrar la generación sin señal. Definir si esta parada prevalece sobre las seis épocas mínimas. Usar un conjunto fijo de respuestas de EVO para el descuento, con al menos dos preguntas por dominio.
2. **Cohortes de GATE.** Las 108 preguntas son fallos del verificador anterior. De ellas, 69 siguen sin rescate bajo el filtro mínimo. Si se reclasifica también el greedy, hay 110 fallos, dos sin los ocho intentos históricos. Etiquetar esos dos por separado. Fijar la cohorte antes de consultar V7.
3. **P6 y tamaño de muestra.** Para 300 preguntas, una aproximación bilateral con nivel 5 % y potencia 80 % da una diferencia detectable de aproximadamente `2,80 × desviación de las diferencias emparejadas / √300`. Detectar 6–7 puntos supone una desviación de 0,37–0,43. Publicar ese supuesto y estimar la dispersión en exploración antes de interpretar el resultado. No hay garantía de detectar esa diferencia para cualquier dispersión.
4. **MBPP.** La regla de caja corresponde a matemáticas. Si MBPP entra en A, documentar por separado el criterio de terminación y la validación por pruebas de sus referencias. Si la reserva se toma también de MBPP, excluir esos casos del muestreo inicial de B mientras B sea solo matemática.
5. **Reserva y coste.** Registrar antes del ajuste los identificadores y huellas de las 300 preguntas nuevas, junto con el criterio de fallo del huésped. Las 480 evaluaciones de coste corresponden al calendario 16 × 6 × 4 + 8 × 3 × 4. Si cada ronda exige seis épocas, serían 576 con cuatro generaciones por época. Fijar el calendario cuando se apruebe B.
