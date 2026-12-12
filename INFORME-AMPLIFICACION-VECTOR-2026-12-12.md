# GSM8K conciso con vectores amplificados, mezcla de colonias y control de instrucción

**12 de diciembre de 2026 · Qwen2.5-1.5B-Instruct · RTX 3080 Ti · HF local**

**Decisión práctica tras revisar `63ac5ea`.** Si se puede cambiar el prompt, empezaría por añadir «Show your calculations.» y mantener el resto de la instrucción concisa. Con 192 tokens de máximo dio 63,61 % sin vector. Si hay que conservar el prompt, la mezcla de A100d y A101d a igual fuerza residual dio 62,17 % en una sola generación, frente a 56,71 % de A100d ×3. La diferencia entre la petición de cálculos y la mezcla es incierta. La [sección 8](#8-los-cuatro-vectores-publicados-a-la-misma-fuerza-por-capa) compara coste y formato.

Duplicar la escritura del vector publicado, sin volver a entrenarlo, llevó la exactitud de 50,27 % a **56,10 %** en el test completo. La comparación principal se hizo aparte, con las 1.127 preguntas que no intervinieron en elegir la escala. Ganó **5,68 puntos** [3,02, 8,34], con McNemar bilateral exacto p=0,000040. La mejora exige más generación. Con un plazo corto cambia la escala preferible.

![Barrido de intensidad, acierto y longitud](resultados/amplificacion-vector-12n/barrido.png)

## 1. Diseño y comprobación principal

Usé el [vector constante](resultados/vector-direccion-12n/constant_vectors_stack12n.pt) procedente de R8. Contiene 13.938 valores. Para cada capa se suma `0,04 × escala × ‖h‖ × v` a la entrada de `down_proj` en las posiciones permitidas por el hook original. A escala cero no se instala el hook. ×−1 invierte la dirección. El multiplicador actúa sobre la escritura y las capas posteriores responden a la trayectoria modificada. No se multiplican los pesos del modelo.

Reordené las 1.319 preguntas con semilla 12122026. Hice un piloto con las primeras 192 y fijé ×2 frente a ×1 antes de ejecutar el resto. La evaluación local usa una pasada greedy, bf16, SDPA, lotes de 96 por longitud, mismo orden dentro de cada comparación, penalización de repetición 1, límite de 192 y prompt conciso salvo indicación expresa. PyTorch 2.14.0+cu130 y Transformers 5.22.2 en Ubuntu-VLLM bajo WSL. Los identificadores y hashes quedan en los [datos compactos](resultados/amplificacion-vector-12n/ensayos.json).

| Escala | Piloto /192 | Comprobación /1.127 | Total /1.319 | Tokens medios | Truncadas | Aciertos estrictos |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 74 | 405 | 479 (36,32 %) | 49,8 | 5 | 455 |
| ×1 | 98 | 565 | 663 (50,27 %) | 72,6 | 13 | 640 |
| ×2 | 111 | 629 | 740 (56,10 %) | 91,2 | 30 | 708 |

- En el piloto la diferencia ×2 − ×1 era +28/−15, p=0,066. Fuera del piloto, **+151/−87**. La ganancia resiste exigir fin de secuencia y una línea o expresión final explícita `Answer: N` sin texto posterior salvo puntuación permitida, +148/−89, +5,24 pp [2,57, 7,90]. Esta métrica estricta penaliza formatos alternativos válidos.
- En el total, ×2 frente a ×1 rescata 179 y pierde 102. Frente al huésped rescata 350 y pierde 89 (+19,79 pp). Los totales incluyen las preguntas de selección. El bloque de comprobación es nuevo para esta elección de intensidad, aunque GSM8K ya se había consultado en el proyecto. El huésped de esta corrida sirve de referencia local. No sería correcto atribuir a los modelos diferencias de décimas frente a los ensayos previos con otro motor, equipo o lotes.
- Los intervalos son aproximados del 95 % sobre la media de diferencias por pregunta (±1,96 errores estándar). Los p comparan pares binarios mediante McNemar exacto. Los demás contrastes son exploratorios y no llevan corrección por multiplicidad. Todos condicionan en los modelos y pasadas concretos.

## 2. La intensidad modifica tanto el formato como el acierto

| Escala | Aciertos /192 | % | Tokens | Truncadas | Empieza por Answer | Operación visible |
|---|---:|---:|---:|---:|---:|---:|
| ×−1 | 43 | 22,40 | 30,2 | 0 | 57 | 52 |
| 0 | 74 | 38,54 | 50,2 | 1 | 25 | 94 |
| ×0,5 | 87 | 45,31 | 63,5 | 1 | 11 | 129 |
| ×1 | 98 | 51,04 | 75,4 | 1 | 5 | 151 |
| ×1,25 | 96 | 50,00 | 81,0 | 5 | 5 | 159 |
| ×1,5 | 104 | 54,17 | 86,6 | 5 | 2 | 162 |
| ×1,75 | 105 | 54,69 | 91,3 | 7 | 1 | 162 |
| **×2** | **111** | **57,81** | 96,3 | 7 | 1 | 170 |
| ×2,5 | 105 | 54,69 | 102,1 | 10 | 0 | 167 |
| ×3 | 100 | 52,08 | 106,4 | 11 | 0 | 164 |

×2 es el máximo observado del piloto. El tamaño de la muestra deja incertidumbre sobre la posición del óptimo. «Operación visible» requiere una expresión con números alrededor de un operador o de un igual. Es un indicador de estilo. En el test completo encontré 1.002, 1.761 y 2.171 igualdades numéricas simples analizables en 0, ×1 y ×2. De ellas 77, 67 y 57 difieren del resultado recalculado en más de 0,01. El subconjunto cambia con cada tratamiento, omite texto y paréntesis y puede incluir redondeos. Tampoco detecta una ecuación bien calculada que resuelve el problema equivocado.

Dos casos del piloto ilustran por qué importa examinar los pasos.

- **GSM8K 864.** De 600 burritos se reparten 500 y se consumen otros 20. A ×1 el modelo resta 20 de 500 y contesta 480. A ×2 calcula 520 consumidos y 80 restantes. A ×3 escribe la operación correcta, pero afirma que 600 − 500 − 20 = 100.
- **GSM8K 755.** El jugador disputa 2 partidos el lunes, 1 el viernes y el doble del lunes el sábado. Tanto el huésped como ×1 obtienen 7. A ×2 y ×3 escribe que el doble de 2 es 2 y contesta 5.

**Coste de amplificar.** El promedio teórico entre capas de ‖Δh‖/‖h‖ crece del 5,81 % al 11,61 % a ×2 y el máximo pasa de 7,78 % a 15,55 %, antes de redondeos. En 16 de 28 capas ×2 excede el tope de la pila R8 (0,04√8 ≈ 11,31 %). Se está probando un vector desplegado fuera del presupuesto original. El límite de 192 tokens tampoco implica el mismo consumo efectivo.

## 3. Cuándo compensa producir más tokens

Aciertos con fin de secuencia observado antes o al alcanzar cada plazo. Se cuentan las generaciones terminadas de la misma corrida de 192. No se rescatan números de prefijos truncados. Este cálculo evita introducir cambios de lote al simular otros plazos.

| Límite | 48 | 64 | 80 | 96 | 112 | 128 | 160 | 192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Huésped | **168** | **299** | 389 | 430 | 450 | 470 | 476 | 479 |
| ×1 | 83 | 260 | **413** | **527** | **583** | 616 | 644 | 661 |
| ×2 | 37 | 156 | 325 | 480 | 570 | **642** | **706** | **737** |

Para estos tres ajustes y esta instrucción, elegiría 0 a 64 tokens, ×1 a 96 y ×2 a 160–192. A presupuesto medio importa también el coste de los fallos. El cociente entre todos los tokens de salida y todos los aciertos sube de 137,0 a 144,4 y 162,5. No incluye prefill, latencia ni energía.

**Reintento selectivo.** Simulé sustituir la respuesta ×1 por ×2 solo si empieza directamente por `Answer:`. El disparador usa exclusivamente texto observable. En las 1.127 preguntas se activó 38 veces y recuperó 16 sin pérdidas. En las 1.319 se activó 43 veces, +17/−0, 680 aciertos y 74,8 tokens medios pagando ambas salidas. Otra regla, volver a generar si ×1 termina en menos de 50 tokens, dio 724 aciertos con 87,9 tokens. Son simulaciones elegidas tras inspeccionar variantes. Falta validarlas en datos nuevos y medir latencia con reintentos reales.

Usar 75 como umbral eleva el resultado a 755/1.319, con 768 reintentos y 115,8 tokens de media. Entre preguntas donde ×1 genera menos de 75 tokens, pasar a ×2 da +132/−40. En las demás da +47/−62. Es una partición por un resultado del tratamiento ×1 y no se conoce de antemano. La diferencia de la regla frente a usar siempre ×2 (+15 preguntas, p=0,18) no justifica aún el coste. Entre los tres modos hay 430 preguntas falladas por todos y 359 acertadas por todos.

Los tiempos acumulados medidos dentro del evaluador fueron 131, 165 y 175 s para 0, ×1 y ×2 en los 1.319 problemas. Incluyen generación por lotes y decodificación, excluyen la carga inicial y suman dos ejecuciones. Los lotes se alargan hasta que termina la última fila. Harían falta repeticiones intercaladas para estimar la latencia de servicio.

![Aciertos con fin de secuencia por plazo](resultados/amplificacion-vector-12n/plazos.png)

## 4. Dirección, norma y presupuesto R8

| Vector en el mismo soporte | Aciertos /192 | Tokens medios |
|---|---:|---:|
| Aleatorio ×1 | 69 | 54,5 |
| Aleatorio ×2 | 61 | 54,9 |
| Entrenado por gradiente SFT, época 2 | 80 | 57,8 |
| SFT ×2 | 77 | 57,2 |
| SFT con normas de la colonia | 80 | 58,4 |
| Colonia con normas de SFT | 99 | 77,1 |
| Colonia ×1 | 98 | 75,4 |
| Colonia ×2 con recorte por capa | 104 | 87,1 |
| Colonia ×2 libre | 111 | 96,3 |

Intercambié la norma L2 de cada capa preservando la dirección y usé el control aleatorio guardado con el vector de 12 noches. La diferencia persiste tras el intercambio. La dirección aporta información que no se recupera simplemente aumentando la intensidad de los dos controles. Se evaluó una sola realización aleatoria. El mejor resultado tampoco identifica qué regla de aprendizaje originó esa dirección.

Recortar cada capa de ×2 a √8 antes de aplicar β da +23/−17 frente a ×1 (p=0,43) y +10/−17 frente a ×2 libre (p=0,25). La ventaja de ×2 confirmada fuera del piloto corresponde al modo libre. Falta confirmar por separado cuánto se gana dentro del presupuesto original.

## 5. Qué cambia con las nuevas publicaciones de main

Revisé [§6 y §7 del informe](INFORME-RESCATES-VS-MAESTRO.md#L150), los JSON por pregunta y las rutas de evaluación en `fe56d64`, `e896b86` y `63ac5ea`. El último incorpora los campeones que faltaban. Esta sección actualiza las propuestas de la [revisión inicial](REVISION-ENSAYOS-COLONIAS-2026-12-12.md). La dependencia del prompt y el efecto de la escala ya han sido medidos en los especialistas A/B. La primera batería local midió el vector medio de la pila R8, calibrado en varias tareas. La etiqueta de archivo `stack12n` alude a las noches, no al número de campeones retenidos.

- **La escala es relativa a cada vector.** ×3 en A100d inyecta 8,61 % de la norma de entrada de la proyección. Equivale por promedio a ×1,48 en R8. ×2 en R8 corresponde a ×4,05 en A100d. El promedio no iguala la distribución por capa, el efecto residual ni la trayectoria.
- **El informe corrige la lectura de B.** B101d llega a 48,3 % en HF a ×12 y a 46,9 % en vivo. B100d no muestra la misma recuperación. Atribuir la diferencia entera a la fuente de las trazas sigue mezclando intensidad, cobertura, filtro y semilla. Dos entrenamientos no miden bien esa variabilidad.
- **El prompt libre cambia varias cosas.** En [`_protocol_tasks`](lib/python/colony_world/tools/gsm8k_prefix_eval.py#L48) se retira la frase completa sobre concisión, número de líneas y LaTeX, y el límite pasa de 192 a 768. Los +3,3 puntos son la ventaja de A100d dentro de esa condición. El contraste con conciso no identifica por sí solo el efecto de las dos palabras «Be concise». El 74 % describe el mejor rango observado con determinados prompts. No fija un techo teórico.
- **Lector.** Con [`read_answer`](lib/python/colony_world/tools/prompt_dose_report.py#L25), que reconoce un punto de fin de frase, mis totales pasan a 480, 664 y 740. En la comprobación ×2 − ×1 resulta +151/−88, +5,59 puntos [2,92, 8,26]. Los porcentajes de operaciones correctas son sensibles a la expresión regular y a la tolerancia. El detector publicado permite error relativo del 0,5 % y el de aquí usa error absoluto de 0,01.
- **Particiones.** [`get_tasks`](lib/python/colony_world/tools/vector_dose.py#L48) usa `reserved` para todas las tareas ajenas a GSM8K incluso bajo `--split train`. Las celdas publicadas `train_arc_challenge`, `train_openbookqa` y `train_svamp` son de test y `train_commonsense_qa` de validación según [`load_benchmark`](lib/python/colony_world/benchmarks.py#L277). Reservaría otras filas para futuras confirmaciones. Los 150 de ARC de mi ensayo se solapan con ese bloque.
- **Caché.** La dosis entra en el identificador de vLLM y en la sal del prefijo. La caché de resultados en disco es otra cuestión. En [`phase_host`](lib/python/colony_world/tools/gsm8k_prefix_eval.py#L80) se comprueban los IDs de prompt y la clave de la pasada omite `MAX_NEW`. Cambiar solo el límite y reutilizar el directorio puede devolver medidas antiguas. Es un riesgo de reproducción. No hallé evidencia de que explique el efecto observado.

La [guía de verificación](resultados/rescates-vs-maestro/VERIFICAR.md) incorporada en `2a0620a` confirma que el SHA-256 de los pesos de mi huésped coincide con el de la ejecución publicada. El entorno de referencia usa RTX 4060, Transformers 4.57.6 y vLLM 0.14.1. El [registro de repetición](resultados/rescates-vs-maestro/logs/pilas-desde-repo.txt) da 48,75 % con R8 y 49,66 / 49,28 / 49,13 % con las tres R13. Estas son medidas remotas de las colonias en vivo. Mi evaluación principal usa vectores fijos en HF. La coincidencia del archivo de pesos descarta una explicación de las diferencias entre corridas.

### Recuento independiente de resultados publicados

Preguntas resueltas y terminadas antes de cada plazo entre las 1.319. En HF usé `stopped`. En vLLM las longitudes inferiores al máximo de 512 permiten identificar las respuestas terminadas. La última columna reproduce el total original del verificador, incluidas posibles truncadas.

| Modalidad de A100d | 64 | 96 | 128 | 160 | 192 | Publicado a 512 |
|---|---:|---:|---:|---:|---:|---:|
| Vector HF ×1 | 293 | 506 | 598 | 617 | 626 | 631 |
| Vector HF ×3 | 142 | 486 | 665 | 730 | 755 | 776 |
| Vivo vLLM ×1 | 300 | **538** | 629 | 654 | 663 | 667 |
| Vivo vLLM ×2 | 185 | 516 | **656** | 710 | 737 | 744 |
| Vivo vLLM ×3 | 109 | 449 | 639 | **743** | **786** | 809 |
| Vivo vLLM ×4 | 60 | 351 | 590 | 715 | 769 | **823** |

La cifra HF a 192 de §7 permite leer un número del prefijo truncado con `right192`. Exigir fin de secuencia resta 4 aciertos a A100d ×3 (759 → 755) y 10 a A101d ×3 (657 → 647). En vivo, la comparación de 823 frente a 809 a 512 tokens (p=0,38) cambia de signo a 192. En la práctica elegiría ×3 sobre ×4 para A100d si el plazo es 192. Una ventaja entre motores también mezcla vector fijo y colonia dinámica.

### Control local de instrucciones

Primeras 96 preguntas del piloto, con lotes idénticos dentro del bloque. En cada celda figuran aciertos, tokens medios y truncadas. Se conserva el formato final `Answer: <number>`, distinto del protocolo estándar con `\boxed{}`.

| Instrucción | Límite | 0 | ×1 R8 | ×2 R8 |
|---|---:|---:|---:|---:|
| Concisa | 192 | 38 · 50 · 1 | 52 · 72 · 0 | 57 · 95 · 3 |
| Concisa | 768 | 38 · 50 · 0 | 52 · 72 · 0 | 59 · 96 · 0 |
| Dos ecuaciones cortas | 192 | 32 · 113 · 19 | 43 · 117 · 17 | 37 · 122 · 18 |
| Dos ecuaciones cortas | 768 | 39 · 137 · 1 | 49 · 134 · 0 | 45 · 141 · 0 |
| Paso a paso | 192 | 34 · 174 · 60 | 31 · 175 · 59 | 36 · 173 · 58 |
| Paso a paso | 768 | 67 · 249 · 1 | 68 · 231 · 1 | 68 · 236 · 1 |

A 768, paso a paso, ×2 cambia 9 fallos a aciertos y 8 aciertos a fallos frente al huésped. Con lector corregido quedan 68, 69 y 68. Pedir dos ecuaciones cortas tampoco garantiza brevedad. En el piloto de 192 preguntas con límite 192 se truncaron 40, 41 y 52 respuestas y se acertaron 70, 80 y 67.

## 6. Transferencia y daño colateral

| Tarea | 0 | ×1 | ×2 | ×3 | Tokens medios en el mismo orden |
|---|---:|---:|---:|---:|---|
| Linear CoT /192 | 164 | **186** | 184 | 172 | 39,5 · 40,9 · 41,0 · 49,7 |
| ARC-Challenge /150 | 112 | **113** | 106 | 99 | 5,7 · 5,7 · 16,1 · 50,2 |
| Salvaguarda C /500 | 499 | 498 | 499 | 499 | 3 · 3 · 3 · 3 |

ARC usa el bloque local de 150 preguntas. Frente a ×1, en ×2 hay 3 rescates y 10 pérdidas (p=0,092), en ×3 hay 5 y 19 (p=0,0066). En Linear CoT, ×3 rescata 2 y pierde 16 frente a ×1 (p=0,0013). C está cerca del techo y tiene escasa sensibilidad al daño en otros dominios. La escala alta penaliza especialmente la economía de respuesta en elección múltiple. Reservaría ×2 para problemas aritméticos concisos y dejaría ARC sin amplificación.

## 7. Una noche sobre un Day congelado

Tomé la ronda 1 de `v2-joint-multidomain-6n-q15` del [archivo de entrenamiento](resultados/vector-direccion-12n/day_pool.pt). De sus 96 trazas verificadas, el huésped local falló en 37. El archivo histórico registra 35 descubrimientos y no guarda la etiqueta greedy por fila. Uso la reclasificación local. De 6.064 tokens se retuvieron 929 pasos, incluidos los 171 márgenes no positivos según Trace. Se fijó un máximo de 15 pasos y se comprobó el recuento. Los [identificadores y métricas](resultados/amplificacion-vector-12n/fit.json) permiten reconstruir los dos grupos.

Comparé tres búsquedas sobre las mismas 13.938 coordenadas del vector publicado. El objetivo es la media por pregunta del logaritmo de la sigmoide de cada margen linealizado `m₀ + Gv`, con norma por capa ≤1. Adam usó 100 actualizaciones. La búsqueda aleatoria y la evolutiva simple (ES, mutar al mejor y conservar el máximo) evaluaron 100 lotes de 64 candidatos nuevos más un incumbente. Los métodos directos no consultan al verificador de test durante el ajuste.

La colonia usa la misma información de Trace, seis mundos, 1.000 ticks, semilla base 100, selección por la puntuación interna de entrenamiento y calibración de la escritura con los primeros 16 prompts de cada conjunto. Incluye la salvaguarda C de 160 ejemplos. El soporte es propio (1.700 y 1.997 coordenadas), las normas medias son 0,73 y 0,85, y la regla de crédito y el coste son distintos. Tampoco se igualó el coste de obtener el soporte de 12 noches para la búsqueda directa. El contraste de búsquedas más limpio es ES frente a aleatorio.


| Método | Objetivo 96 trazas | Aciertos /192 | Objetivo 37 rescates | Aciertos /192 |
|---|---:|---:|---:|---:|
| Inicial | −0,490 | 74 | −0,608 | 74 |
| Aleatorio | −0,484 | 69 | −0,590 | 61 |
| ES | −0,420 | 68 | −0,485 | 75 |
| Adam | **−0,234** | 72 | **−0,204** | 69 |
| Colonia | otro objetivo | 63 | otro objetivo | 79 |

Adam mejora más el sustituto en ambos casos y no supera al huésped en generación. En la colonia, restringir el muestreo a rescates cambia 28 fallos a aciertos y 12 aciertos a fallos frente a todas las trazas (p=0,017 exploratorio). Frente al huésped son +27/−22 (p=0,57). Una semilla y esta noche reducida no bastan para ordenar algoritmos. Las estadísticas de normalización y PCA se estimaron en el conjunto compartido. El brazo de rescates deja fuera las anclas al asignar crédito, pero comparte ese preprocesamiento y cambia el conjunto de calibración.

La corrección de [`prefix_credit`](lib/python/colony_world/colony_net.py#L639) impide que pasos positivos después del primer fallo cobren crédito parcial antes del segundo fallo. Con señal suave, la sonda da 4,5017 sin máscara y 0 con ella. Los vectores históricos no se reentrenaron. Esta prueba demuestra el arreglo local, sin atribuirle una ganancia de acierto.

## 8. Los cuatro vectores publicados a la misma fuerza por capa

Esta es la prueba nueva que permiten los commits del 12/12. En una capa con entrada h, el incremento del residual debido a la escritura, antes del redondeo, es `β · ‖h‖ · W_down v`. En vez de igualar solo la media de las normas de v, fijé en **cada una de las 28 capas** la misma norma de `W_down v` que A100d a ×3. El coeficiente medio de la escritura residual por unidad de ‖h‖ ronda el 9,24 %. El estado h sigue dependiendo de cada trayectoria. No se igualan el ángulo respecto al residual, los efectos posteriores, ni los tokens consumidos. Los [perfiles numéricos](resultados/amplificacion-vector-12n/matched.json) incluyen hashes y multiplicadores.

| Dirección | Multiplicador por capa (rango) | Aciertos /192 | Tokens medios | Truncadas |
|---|---:|---:|---:|---:|
| A100d | 3,00 | 105 | 97,9 | 8 |
| A101d | 1,41–3,99 | 98 | 91,5 | 10 |
| B100d | 6,05–17,47 | 68 | 47,5 | 1 |
| B101d | 3,49–10,52 | 84 | 72,3 | 3 |
| R8 | 1,10–2,26 | 106 | 86,5 | 4 |
| A100d + A101d, suma renormalizada | perfil común | **116** | 111,4 | 17 |

- A100d frente a B100d, +49/−12 (p=0,000002). A101d frente a B101d, +29/−15 (p=0,049 exploratorio). La dirección de estos especialistas sigue importando incluso al controlar la proyección. R8 frente a A100d, +27/−26. Estos dos vectores discrepan en 53/192 aun con casi el mismo total.
- Probé sumar las dos direcciones A de norma ya igualada y devolver la suma al mismo radio residual por capa. Se combinan las coordenadas antes de generar una sola respuesta. La mezcla rescata 30 y pierde 19 frente a A100d (p=0,15) y rescata 32 y pierde 14 frente a A101d. Consume más tokens. La diferencia de soporte también puede influir.

### Comprobación de la mezcla y del control de instrucción

Fijé la mezcla frente a A100d ×3 antes de ejecutar estos dos tratamientos en los 1.127 casos restantes. Añadí un control que conserva la instrucción concisa completa y antepone solo **«Show your calculations.»**. En el piloto de 192, el control sin vector dio 116 aciertos con 98,5 tokens medios. Con R8 ×1 y ×2 dio 116 y 117 con 115,9 y 124,9 tokens y 17 y 30 truncamientos frente a 10. Por ello amplié solo la variante sin vector. Este contraste es exploratorio. Las 1.127 preguntas ya se habían usado con R8 y en el informe remoto.

| Configuración local a 192 tokens | Comprobación /1.127 | Test /1.319 | Tokens medios | Truncadas | Correcta y terminó | Con unidades | Estricta |
|---|---:|---:|---:|---:|---:|---:|---:|
| R8 ×2 | 629 | 740 (56,10 %) | 91,2 | 30 | 737 | 729 | 708 |
| A100d ×3 | 643 | 748 (56,71 %) | 96,7 | 53 | 745 | 740 | 679 |
| [Mezcla normalizada](resultados/amplificacion-vector-12n/fit_match_mix.pt) | 704 | 820 (62,17 %) | 109,5 | 111 | 810 | 803 | **719** |
| Huésped con petición de cálculos | **723** | **839 (63,61 %)** | 99,9 | 76 | **830** | **820** | 691 |

- **Mezcla frente a A100d en las 1.127.** +149/−88, +5,41 puntos [2,75, 8,07], p=0,000090. El efecto sigue siendo positivo al exigir el formato estricto (+3,19 pp, p=0,033). Los 12,7 tokens extra de media y 94 truncamientos frente a 45 importan. Con 128 tokens la mezcla solo consigue 561 respuestas correctas terminadas, frente a 571 de A100d. A 192 son 695 frente a 640.
- **Control de instrucción frente a mezcla en las 1.127.** +133/−114, +1,69 puntos [−1,05, 4,42], p=0,25. El control cuesta menos y es competitivo. Frente a R8 ×2 gana 8,34 puntos [5,47, 11,21] con el verificador habitual. El control demuestra que se puede obtener una ganancia comparable cambiando la instrucción. La mejora observada del vector con la instrucción original sigue siendo real.
- **Sensibilidad al formato.** Entre las 839 respuestas contadas como correctas del control, la regla estricta descarta 148. Hay 9 truncadas, 8 sin la marca numérica y 131 con la marca y texto adicional, a menudo unidades. La columna «Con unidades» exige fin de secuencia y `Answer: N`, pero admite % o un sufijo de palabras. No valida semánticamente la unidad. En las 1.127 preguntas, con esa regla, el control gana 1,33 puntos a la mezcla (p=0,39) y la mezcla gana 4,79 a A100d (p=0,00059).
- **Repetición local de A100d.** El informe publicado da 759 aciertos por lectura del prefijo de 192 y mi generación directa da 748. Reordené por ID de test. Hay 29 ganancias y 40 pérdidas (p=0,23). Cambian el hardware, el lote (48 frente a 96) y la forma de aplicar el plazo. No se puede asignar la diferencia a una causa única.
- **Qué queda por aislar.** La mezcla iguala el radio residual inicial, pero usa más coordenadas y respuestas más largas. La prueba decisiva sería comparar, sobre preguntas nuevas y a coste medio igualado, una curva de A100d, la mezcla y el huésped con la petición de cálculos. Incluiría varias parejas independientes y una mezcla con un compañero aleatorio. El resultado actual no demuestra que mezclar dos semillas cualesquiera mejore el acierto.

## 9. Maestro con cálculos explícitos y rescates comunes

El [piloto emparejado](resultados/amplificacion-vector-12n/paired.json) cambia la instrucción del maestro a `Show every calculation step. Use short equations, no LaTeX. End with 'Answer: <number>'.` El alumno conserva su prompt conciso. Es una nueva variante con una semilla y 160 preguntas del inicio de **train**, distintas de las rebanadas del informe. Los IDs locales de train y test reutilizan números, no identifican una pregunta sin indicar la partición. No encontré coincidencias de texto exacto tras quitar espacios exteriores y pasar a minúsculas entre los primeros 2.100 de train y los 1.319 de test.

- El 7B AWQ terminó y acertó 136/160, con 114,2 tokens medios y 13 truncamientos. El alumno 1,5B resolvió 77. De sus 83 fallos, el 7B resolvió 66. Esta cifra de entrenamiento no se puede comparar directamente con el test de 7B del informe.
- Congelé una única generación greedy del alumno. Probé cuatro muestras propias frente a la solución del maestro más cuatro reescrituras del alumno (una greedy y tres muestreadas). El mismo umbral de accesibilidad en ambas ramas permite hasta 10 márgenes no positivos y un mínimo de −6. Se excluyeron respuestas que empiezan por `Answer:` sin desarrollo. En la rama propia se filtran tras seleccionar la traza y en la rama del maestro antes de seleccionar, por lo que un descarte propio podría tener sustituto. La rama del maestro dispone de un candidato adicional.
- Quedaron **42 propias y 34 del maestro** (31 proyectadas y 3 crudas). Hay **22 comunes, 20 exclusivas propias y 12 exclusivas del maestro**. Entrené solo con las comunes. Ningún par tiene los mismos tokens. Dos trazas de la rama del maestro coinciden exactamente con la solución cruda. Aunque el maestro generó 114 tokens de media, al alumno le llegaron 47,6 por pregunta compartida en esa rama frente a 60,0 en la propia.
- Usé la misma normalización, PCA, salvaguarda C, seis mundos, semilla base 100, 1.000 ticks, cribado y preguntas de calibración. Trace retuvo 432 pasos de 2.368 tokens, incluidos 83 márgenes no positivos propios y 113 del maestro. **La admisión y Trace pueden discrepar.** En train `gsm8k/62` Trace cuenta 11 en la rama del maestro tras pasar el filtro ≤10. En `gsm8k/88` cuenta 0 en la propia pese al fallo greedy. Cambian los lotes y el modo de puntuar los tokens. No aislé la causa numérica. El ensayo comprobó que no se perdió ningún margen no positivo con el tope de 15. Conviene registrar ambos recuentos en el bucle y elegir dinámicamente el máximo de pasos.

| Fuente de las 22 trazas | Escritura media antes de proyección | Aciertos /192 | Con unidades | Estrictos | Tokens | Truncadas |
|---|---:|---:|---:|---:|---:|---:|
| Propias | 3,14 % | 91 | 90 | 85 | 84,0 | 5 |
| Maestro | 1,61 % | 66 | 66 | 65 | 51,4 | 0 |
| Propias, norma residual de A100d ×3 | 8,65 % | 106 | 98 | 79 | 121,3 | 23 |
| Maestro, norma residual de A100d ×3 | 8,76 % | 72 | 70 | 68 | 53,0 | 2 |

La ventaja propia es +39/−14 en su escala original y +47/−13 a igual norma residual (p=0,000012). Con el criterio estricto, a igual norma, queda en +39/−28 (p=0,22). De nuevo, la escala favorece el acierto numérico y cambia el cumplimiento del formato. El contraste está condicionado a estas 22 preguntas, la selección de trazas y una semilla. No demuestra que un maestro grande sea peor en general. Los 12 rescates exclusivos y la reducción de 114 a 48 tokens apuntan a dos pruebas distintas. Añadir solo esos rescates manteniendo fijo el número de actualizaciones y comparar, en otro brazo, la conservación de pasos durante la proyección.

## Reproducción y alcance

- [Evaluador de dosis y prompts](lib/python/colony_world/tools/vector_scale_trials.py), [normalización residual](lib/python/colony_world/tools/vector_match.py), [noche congelada](lib/python/colony_world/tools/vector_refit.py), [maestro y pares](lib/python/colony_world/tools/vector_teacher.py) y [análisis](lib/python/colony_world/tools/vector_dose_report.py).
- [Datos compactos](resultados/amplificacion-vector-12n/ensayos.json) de 77 configuraciones o bloques y 19.730 respuestas evaluadas, con IDs, longitudes, terminación, reglas de lectura, indicadores de estilo y hashes. Las respuestas y cachés de entrenamiento se conservan localmente en `runs/dose-dec12` y `runs/refit-dec12`. Los vectores ajustados y sus manifiestos están en [la carpeta del ensayo](resultados/amplificacion-vector-12n). El modelo 7B descargado localmente es `Qwen/Qwen2.5-7B-Instruct-AWQ`, revisión `b25037543e9394b818fdfca67ab2a00ecc7dd641`.
- El [script de repetición](lib/python/colony_world/tools/vector_dose.sh) exige un directorio de salida nuevo. Sin `TEACHER` omite el piloto del maestro. Repetir la generación puede cambiar algunos aciertos por diferencias numéricas. La selección de épocas, semillas y dosis del trabajo histórico no es independiente del benchmark. No se estimó la varianza entre nuevos entrenamientos, ni se igualó tiempo real de servicio, ni se reentrenó LoRA. Tampoco se desplegó la mezcla en el router.

Desde la raíz, para releer los datos sin GPU y para repetir la batería en el entorno WSL local, respectivamente.

```bash
python lib/python/colony_world/tools/vector_dose_report.py --load resultados/amplificacion-vector-12n/ensayos.json
PY=/root/.venv-colony-vllm/bin/python MODEL=/mnt/e/neurosym-models/qwen15 TEACHER=runs/.models/qwen7b-awq bash lib/python/colony_world/tools/vector_dose.sh
```

Para evaluar solo los dos vectores que entran en la comparación de la mezcla se pueden reutilizar los archivos ya generados.

```bash
PYTHONPATH=lib/python HF_HUB_OFFLINE=1 /root/.venv-colony-vllm/bin/python -m colony_world.tools.vector_scale_trials \
  --model /mnt/e/neurosym-models/qwen15 --fit resultados/amplificacion-vector-12n --out runs/replay-mix \
  gsm8k:192:1127:192:fit_match_A100d:1 gsm8k:192:1127:192:fit_match_mix:1
```

Verificación local en CPU con las suites `test_colony_net`, `test_day_adaptive`, `test_colony_serving` y `test_vector_dose`. Pasaron 59 pruebas y se omitieron 4 por dependencias de aceleración. Se comprobó también la sintaxis Bash y la reproducción del resumen desde el JSON.
