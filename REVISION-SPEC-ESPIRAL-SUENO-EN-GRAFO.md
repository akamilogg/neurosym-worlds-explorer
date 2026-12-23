# Revisión de la SPEC de espiral con sueño en grafo

**Dictamen** — Mantendría una sola máscara funcional y la espiral. Antes de financiar ES y LoRA corregiría la atribución de los resultados históricos, definiría qué información puede leer la colonia y separaría la selección en sueño de la calibración real. La prueba de apagado es prometedora. Queda abierta la transferencia de una política que rescate problemas nuevos.

Revisión de la [propuesta del 22 de diciembre](SPEC-ESPIRAL-SUENO-EN-GRAFO.md). Contrasté scripts, artefactos y cohortes en CPU. No repetí la generación en GPU. Las líneas citadas corresponden a esta versión.

## 1. Qué dicen los datos guardados

### 1.1 El resultado de apagado merece conservarse, con una atribución más precisa

En [transfer.py, líneas 6–35](runs/v7-generative-dream/diagnostics/transfer.py#L6), V7 genera texto para 48 preguntas en las que el huésped había acertado. Después se ejecuta **Qwen completo sobre enunciado y texto soñado**. La importancia de cada neurona se calcula mediante el gradiente de la logprobabilidad de la opción favorita de Qwen respecto a una ganancia por neurona. Los pesos base permanecen congelados. La máscara es global y se calcula antes de generar las 46 preguntas de validación.

De [zone_transfer.json](runs/v7-generative-dream/zone_transfer.json) se recuperan estos contrastes emparejados. Las victorias y derrotas son del primer brazo. Los valores p son de McNemar exacto bilateral, exploratorios y condicionados a una sola realización de cada mapa.

| Apagado | Comparación | Aciertos /46 | Gana / pierde | p |
|---|---|---:|---:|---:|
| 10 % | Sueños frente a máscara aleatoria | 41 frente a 19 | 25 / 3 | 0,0000274 |
| 20 % | Sueños frente a máscara aleatoria | 32 frente a 0 | 32 / 0 | <0,000001 |
| 10 % | Sueños + 6 reales frente a 6 reales | 42 frente a 37 | 5 / 0 | 0,0625 |
| 20 % | Sueños + 6 reales frente a 6 reales | 33 frente a 33 | 4 / 4 | 1 |
| 20 % | Sueños frente a 48 reales | 32 frente a 36 | 5 / 9 | 0,424 |

**Lectura defendible para §3.5** — Sobre estas 46 preguntas, la sensibilidad de Qwen medida sobre textos soñados permitió apagar neuronas con menos pérdidas que una máscara aleatoria. El huésped entero resolvió 45. Falta aislar qué aportan los sueños frente a los enunciados, la sensibilidad propia del huésped y seis trazas reales. No se ha medido todavía una colonia que aprenda por ES dónde intervenir sin consultar esos gradientes.

Tres controles son decisivos antes de atribuir el efecto al sueño.

1. Mantener los mismos 48 enunciados, la misma función de importancia y el mismo presupuesto de posiciones. Comparar sueño propio, sueño ajeno permutado dentro de dominio y longitud, texto con orden barajado y solo enunciado. Reportar aparte el coste del brazo corto. Qwen también procesa el prompt y la máscara está activa durante el prefill.
2. Separar fuente y extractor. El control `linear` actual calcula actividad con **las trazas reales** de S48 y una proyección directa. Cruzar real y soñado con gradiente y proyección, en un diseño 2 × 2. El 32 frente a 10 por sí solo cambia dos factores. El control de otro tema se reconstruye como 47 MBPP y 1 MMLU-Pro. Igualar longitud y formato antes de concluir que basta el tema.
3. Separar el efecto del reagrupamiento del mérito de ES. [effort2.py, líneas 32–37](runs/v7-generative-dream/diagnostics/effort2.py#L32) ya ordena neuronas por importancia de gradiente. Dar exactamente el mismo agrupamiento al control aleatorio y a ES. Comparar con apagar directamente los grupos de menor importancia, sin evolución. Repetir con semillas independientes y grupos de evaluación frescos. En §3.3 el 21 frente a 39 también cambia el número de trazas de ajuste, de 24 a 48, y cómo se agrega la sensibilidad.

### 1.2 En §3.1 se cuentan aciertos totales como rescates

El brazo sin acción acierta 12. Por tanto, elegir por distancia produce **17 rescates y 4 daños** frente a ese brazo, saldo +13. La acción aleatoria produce **16 rescates y 2 daños**, saldo +14. La distancia frente al azar gana 10 y pierde 11. Se sostiene la conclusión de que no hay ventaja observada sobre el azar. La expresión «volver a tirar los dados» es una hipótesis sobre el mecanismo. [Lean](runs/v7-generative-dream/diagnostics/lean.py#L25) decodifica de forma greedy por defecto.

Encontré dos factores que conviene corregir antes de E1.

- [zones.py, líneas 10–16 y 67–71](runs/v7-generative-dream/diagnostics/zones.py#L10) construye el vector a partir de un conjunto de entrenamiento. [dist.py, líneas 53–62](runs/v7-generative-dream/diagnostics/dist.py#L53) usa esa dirección con ambos signos para 12 de 40 acciones. **25 de las 92 preguntas** entran en la lista de 29 candidatas a ajustar esa dirección. El ajuste efectivo puede excluir casos sin margen elegible. No se guardaron aquí los índices efectivos de `Ktr`. Al retirar preventivamente las 25 quedan 13/67 por distancia y 14/67 al azar.
- Los 92 registros históricos tenían límite de 768 tokens y [distgen.py, línea 37](runs/v7-generative-dream/diagnostics/distgen.py#L37) permite 512. Hay 34 referencias correctas de más de 512 tokens. Con referencias de hasta 512 y sin el solapamiento anterior quedan 10/33 frente a 13/33. Es una sensibilidad retrospectiva. No se pueden atribuir los 12 aciertos de partida exclusivamente al motor. Rehacer el brazo base con idéntico motor, precisión, lote, límite y verificador.

El JSON permite verificar la correlación publicada de 0,3199 como valor guardado. No incluye las matrices para recalcularla, ni documenta el extremo 0,34 de la tabla. Tampoco se conservan aquí `dist.pt` ni `zones.pt`. Guardar identificadores, acciones elegidas, fuerzas, longitudes y huellas junto a los resultados. El azar actual sortea entre las 40 acciones. No empareja necesariamente tipo ni norma con la elegida por distancia.

### 1.3 La prueba de LoRA separa la selección de zonas, pero reutiliza enunciados del ajuste

Reconstruí la división de [lorazones.py, líneas 10–18](runs/v7-generative-dream/diagnostics/lorazones.py#L10) y comparé secuencias completas de `prompt_ids` con [el conjunto registrado al entrenar Gen 1](runs/v4-spiral-gen1/shadow_train_log.json).

- De los 32 rescates usados para evaluar zonas, **24 enunciados** aparecen entre los pares de ajuste de la LoRA. Ninguna de sus 24 respuestas elegidas es idéntica.
- De los 72 aciertos de control, **8 enunciados** aparecen en el conjunto de Gen 1. Dos figuran en pares y seis en el banco de anclas. El banco no garantiza uso efectivo de cada ancla. Tres trazas coinciden también en la respuesta.

La evaluación sí separa el ajuste del mapa de zonas. No prueba generalización de la LoRA a enunciados nuevos. Además, [líneas 28–36 y 52](runs/v7-generative-dream/diagnostics/lorazones.py#L28) calculan la caída neta del acuerdo con los tokens de referencia. El 0,16 % debe llamarse «caída del acuerdo en puntos porcentuales». Medir tokens realmente cambiados exige comparar directamente las predicciones base y adaptada en las mismas posiciones. Para E3 contar rescates y pérdidas generando libremente.

## 2. Cambios indispensables antes de implementar

| Prioridad y ubicación en la SPEC | Riesgo | Cambio comprobable |
|---|---|---|
| Alta · §4.1, líneas 141–153 | Tras la bifurcación, volver a inyectar los estados reales de la traza fallida puede ocultar la deriva. El banco V6 promedia el bloque entero y centra con ambas respuestas. | Separar un ensayo sobre prefijos fijados y otro encadenado. Para decidir la acción del bloque t solo se permiten estados anteriores. El segundo ensayo arranca en el prefijo común y deja de leer la continuación real. Cambiar o borrar el sufijo y la clave debe dejar idénticas las acciones, salvo el premio. |
| Alta · §4.1 y E0 | No hay un operador concreto para transportar cambios por atención, normalización, MLP y tiempo. Una correlación agregada alta puede ordenar mal los mundos. | Fijar primero una aproximación reproducible, por ejemplo una linealización por capa en el prefijo común. Comparar el cambio respecto a colonia apagada en el mismo estado, por acción e intervalo de 1, 2, 4 y 8 bloques. Separar activación simple y acciones conjuntas. Publicar error de amplitud, signo, concordancia por pregunta y coste. Validar trayectorias libres aparte. |
| Alta · §4.3 y E1–E2 | Ajustar cada acción y descartar mundos con veredictos reales podría explicar toda la mejora. Ampliar duración mirando preguntas «no vistas» convierte esas preguntas en selección. | Sellar los mundos al terminar ES. Evaluar antes y después de calibrar. Usar paneles disjuntos para entrenar, calibrar, elegir y medir una sola vez. Igualar el número de llamadas reales para todos los métodos y fijar un máximo antes de empezar. |
| Alta · §4.1 y E1b | El máximo inicial del 2 % impide evaluar directamente el 20 %. Una ganancia continua de 0,8 atenúa un canal y sigue requiriendo la multiplicación. | Especificar escalones 2, 5, 10 y 20 %, con parada por daño. Separar fracción exactamente nula de ganancia media. Comparar máscaras de la misma densidad, soporte por capa y coste. |
| Alta · §4.2 y E3 | Se mezclan 7.840 parches MLP, 56 grupos atención/MLP y zonas LoRA. Los datos de V6 no contienen un experimento de silenciamiento ni un mapa causal de daño sobre aciertos. | Especificar índices de canales originales. En SwiGLU restringir filas de las actualizaciones gate/up y columnas de down. Validar delta cero fuera del soporte. Dejar atención fija en la primera comparación. Emparejar parámetros, rango, dosis y datos. Un E3 con V6 es un control preliminar. |
| Media · §4.2 y §4.5 | Tokens por fracción activa omite la atención, salida de vocabulario, tiempo de sensores y divergencia de lotes. La máscara actual multiplica antes de down después de calcular gate/up. | Mantener una sola máscara funcional. Informar por separado coste estimado por capa y token, latencia real y rescates netos por hora. La aceleración requiere omitir trabajo efectivo. Contabilizar también intentos fallidos y truncados. |
| Media · §5 | La regla de pagar solo el siguiente paso contradice la independencia de E1b y E3. Sin tamaños ni topes, la búsqueda puede escalar sin demostrar transferencia. | Dibujar dependencias por rama, fijar un máximo de GPU, una condición de abandono y un resultado inconcluso. Mantener las 4.391 como regresión histórica y reservar datos inéditos para confirmar. |

El [banco de V6](lib/python/colony_world/v3/explorer_rem.py#L274) y [su cálculo de acciones](lib/python/colony_world/v3/explorer_rem.py#L856) sirven para construir una aproximación local. Si se usan los estados de la trayectoria observada en cada paso, el resultado se debe etiquetar como análisis sobre una traza fijada. Ese análisis sigue siendo útil para localizar zonas. No equivale a generar una trayectoria alternativa.

**Ejemplo de inversión del criterio de esfuerzo.** Con las longitudes truncadas a 512 en [effort_zones_2.json](runs/v7-generative-dream/effort_zones_2.json), apagar el 10 % de neuronas individuales da 300,2 tokens medios, frente a 275,8 con todo encendido. Si se imputase un ahorro del 10 % del huésped, se estimarían 270,2 tokens equivalentes. Aplicando el recorte solo al 74,9 % de las multiplicaciones densas que representan las MLP, serían 277,7. Es un ejemplo de coste agregado sobre todos los intentos sin contar atención sobre contexto ni enrutamiento. El desempate entre aciertos debe hacerse por pregunta. El tiempo real requiere otra medición.

## 3. Protocolo mínimo que recomendaría

1. **E0 de integridad.** Misma intervención en sueño y huésped, identidad con acción nula, causalidad por intercambio de sufijo, restauración de grupos y prueba de acciones conjuntas. Añadir una comparación con la proyección directa de V6 en el mismo conjunto. El umbral 0,7 se conserva como diagnóstico de transporte junto al orden de los mundos.
2. **E1b piloto independiente.** Probar las mismas seis trazas de calibración con cuatro inicializaciones, una aleatoria, otra obtenida con enunciados solos, otra con sueños permutados y la última con sueños propios. Incluir el mapa por gradiente sin ES. Conservar también los mapas antes de calibrar. Mantener idéntica dosis y presupuesto de consultas reales. Si el sueño propio no supera el control barato, frenar la rama de apagado aprendido por ES.
3. **E1 de selección.** Puntuar en entrenamiento 24 mundos fijos con todas las referencias permitidas, elegir tres globales y congelarlos. Comparar en otro panel con tres elegidos usando referencias ajenas del mismo dominio y longitud, una terna aleatoria emparejada y el huésped apagado. Añadir fallos sin referencia y aciertos de seguridad. Las referencias nunca se consultan para elegir una intervención en las preguntas de evaluación. Contar rescates y daños por pregunta, promediar semillas dentro de cada pregunta y calcular intervalos emparejados. Si se ejecutan los 24, calcular también la media de todas las ternas como control.
4. **E2 de aprendizaje.** Cruzar ES y búsqueda aleatoria con cero calibración y calibración idéntica. Incluir el mejor fundador. El contraste principal es ES frente a búsqueda aleatoria en H antes de calibrar. Si solo gana después, informar de una ventaja de inicialización para la calibración. Mantener separada la hipótesis de que la política ya se transfiere por sí sola.
5. **E3 y E4.** Definir el margen admisible de pérdida de rescates antes de probar reducción del daño. Incluir LoRA completa, aleatoria de capacidad igualada, seleccionada por colonia y seleccionada por sensibilidad sin ES. Evaluar el suelo con colonia apagada y el sistema completo por separado. Tras cambiar los pesos de generación, reconstruir el banco y volver a verificar E0.

Como límite orientativo de bajo coste, 12 preguntas × 10 brazos × 512 tokens dan hasta 61.440 tokens de salida para una primera tanda de E1. Sirve para depurar y medir coste. No da por sí sola evidencia de superioridad. Fijar tamaño y máximo de la prueba posterior según la frecuencia de desacuerdos de un piloto separado, antes de abrir el panel de transferencia. La ausencia de una diferencia concluyente obliga a detener el escalado.

## 4. Reproducción

[Recuento en CPU](runs/v7-generative-dream/review_spiral/recount.py) y [salida](runs/v7-generative-dream/review_spiral/recount.txt) en el directorio local de ejecuciones, ignorado por Git. Ejecutar el script desde la raíz con el entorno del repositorio. Requiere los artefactos locales de V3, V6 y V7. Las exclusiones por pregunta reconstruyen el orden a partir de los scripts y de los datos actuales porque los JSON de resultados no incluyen identificadores. Las comparaciones globales entre brazos usan sus listas en el orden guardado.
