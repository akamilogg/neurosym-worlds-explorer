# Sueño con un huésped compacto y conexiones de la colonia

**Propuesta experimental independiente de la SPEC V7.** Hice una prueba local de recorte, reparación y respuesta al vector histórico. Queda por probar la selección evolutiva de zonas, la generación libre larga y la transferencia de mundos ganadores.

## Qué repetir del Modo 1

Recalculé los recuentos desde [los resultados individuales de vLLM](resultados/rescates-vs-maestro/dosis_vllm_per_question.json). Mismo prompt conciso y mismas 1.319 preguntas. Solo cuenta un acierto dentro del plazo cuando el registro lo marca correcto y su longitud no supera el límite.

| Configuración | ≤64 | ≤96 | ≤128 | ≤192 | Media hasta 512 | Aciertos por mil tokens hasta 192 |
|---|---:|---:|---:|---:|---:|---:|
| Huésped | 300 | 429 | 466 | 477 | 50,7 | 7,21 |
| A100d ×1 | 300 | 538 | 629 | 663 | 76,4 | 6,71 |
| A100d ×2 | 185 | 516 | 656 | 737 | 92,9 | 6,16 |
| A100d ×3 | 109 | 449 | 639 | 786 | 105,2 | 5,79 |

La última columna divide los aciertos terminados por la suma de las longitudes de todas las salidas, truncadas a 192, y multiplica por mil. Excluye el coste del prompt. Es una reconstrucción a partir de las longitudes guardadas. Se puede ganar mucho a plazo fijo y consumir más tokens por acierto. A 64 la dosis 3 también pierde en acierto. El efecto depende del prompt y de la semilla, como recoge [HALLAZGOS-COLONIAS](HALLAZGOS-COLONIAS.md#2-acierto-según-el-límite-de-tokens).

De la [receta V2](lib/python/colony_world/dual_surrogate.py#L1) recuperaría el cribado barato de muchos candidatos y la recalibración con unas pocas mediciones exactas. La equivalencia de márgenes sobre una cadena conocida permite evaluar si se reproduce esa cadena en greedy. Para encontrar otras soluciones largas hay que dejar que el modelo genere por sí mismo.

## Una forma de conservar la intervención aunque se retire su neurona

Sean h las activaciones internas de la MLP, D su proyección de salida y v la dirección dispersa de la colonia. La [implementación de Modo 1](lib/python/colony_serving/runtime.py#L931) escribe antes de D. Por linealidad, para una dirección fija se cumple en aritmética exacta

```
D (h + β · dosis · ||h|| · v) = D h + β · dosis · ||h|| · (D v)
```

Por tanto se puede guardar una vez la dirección residual D v de 1.536 valores por capa. Sigue disponible aunque la copia compacta haya eliminado todas las neuronas originales que tocaba v. La norma se aproxima con la de los canales conservados por un factor calibrado por capa. Cuando cambian las activaciones, la trayectoria completa también cambia. La igualdad local no garantiza la misma respuesta final.

Para un mundo que combina un banco pequeño de direcciones con coeficientes que dependen del estado, se pueden precalcular las proyecciones de las direcciones y variar únicamente los coeficientes. Eso permite que mundos distintos compartan las multiplicaciones grandes dentro de un lote. Para una escritura arbitraria distinta en cada token se perdería esa ventaja.

## Qué medí con Qwen2.5-1.5B

En CPU ejecuté las 28 capas en FP32 con los pesos locales. Usé 10 preguntas de GSM8K de EVO entrenamiento para calibrar (2.560 posiciones) y otras 6 de EVO validación para medir (925 posiciones de respuesta). Tomé hasta 256 tokens incluyendo el enunciado. Se reutilizan prefijos reales en todos los brazos. Medí la salida de vocabulario cada ocho posiciones durante la respuesta, 113 puntos en total.

En cada capa ordené los 8.960 canales de SwiGLU por su activación cuadrática media multiplicada por la norma cuadrática de su columna de salida. Retiré las filas correspondientes de gate y up y las columnas de down. Como reparación ajusté por regresión regularizada conexiones desde 128 canales conservados hacia las 1.536 coordenadas residuales, para predecir la contribución perdida. Sumé los coeficientes a la matriz compacta antes de ejecutar. La reparación no añade otra multiplicación en inferencia. Las zonas las eligió esta heurística y la reparación se ajustó con datos. La colonia aún no hizo esa búsqueda.

| Copia sin intervención | Mismo siguiente token que Qwen | Pérdida logarítmica media sobre los tokens guardados |
|---|---:|---:|
| Completa | 113/113 | 0,130 |
| Retirar 25 % | 98/113 | 0,433 |
| Retirar 25 % y reparar | 100/113 | 0,361 |
| Retirar 50 % | 89/113 | 0,820 |
| Retirar 50 % y reparar | 93/113 | 0,740 |

La reparación redujo el error local de salida de la MLP en las 28 capas con ambos recortes. El error relativo medio por capa pasó de 25,6 % a 23,1 % y de 41,5 % a 37,0 %. Las diferencias de dos y cuatro tokens en la tabla son pequeñas. El conjunto no permite medir generalización ni acierto matemático.

**Prueba de intervención.** Apliqué [A100d](resultados/rescates-vs-maestro/colonias/vector_A100d.pt) con β = 0,04 y dosis 1 en todas las posiciones, incluido el prompt, sobre GSM8K estándar. Es una prueba de sensibilidad con un vector histórico. El prompt, la precisión y el momento de activación pueden diferir del servicio histórico. En cada modelo resté los logits sin intervención de los logits con A100d. Las comparaciones de efecto usan el coseno medio de esos cambios frente a los cambios del modelo completo en la misma posición.

| Copia reparada | Coseno del estado final sin intervención | Coseno del cambio en logits por A100d | Correlación del cambio de logprobabilidad del token guardado |
|---|---:|---:|---:|
| Retirar 25 % | 0,963 | 0,751 | 0,589 |
| Retirar 50 % | 0,912 | 0,531 | 0,315 |

Un alto parecido del estado puede ocultar la pérdida de sensibilidad a la colonia. La estimación local de la norma sobre las mismas entradas tuvo errores relativos absolutos medios de 1,0 % y 2,6 %. Investigar primero la deriva acumulada y la respuesta a acciones distintas. Un solo vector no determina si se conserva el orden de mundos.

## Velocidad y límites

Las tres matrices MLP suman 1.156 millones de pesos. Suponen el 74,9 % de las multiplicaciones correspondientes a matrices densas por token de decodificación si se incluyen las proyecciones de atención y la salida completa de vocabulario. Retirar el 25 % o el 50 % reduce esa cuenta un 18,7 % o un 37,4 %. Con coste proporcional serían factores 1,23× y 1,60×. Quedan fuera la atención sobre el contexto, caché, muestreo, enrutamiento y lanzamientos. Son cifras de operaciones.

En la RTX 4060 medí únicamente una MLP aislada con pesos de la capa 14, entradas sintéticas BF16 y 11 rondas en orden mezclado. Con lote 32 las razones de medianas fueron 1,31× y 1,97× para 6.720 y 4.480 canales. Había otra carga en la GPU. Interrumpí la prueba grande para no competir por la memoria. Queda sin medir la generación completa en condiciones controladas. Multiplicar por cero la salida de un canal después de ejecutar la matriz densa no evita el trabajo.

## Propuesta para ES

1. **Dos escalas de decisión.** En el bucle exterior la colonia selecciona paquetes de canales por capa y qué conexiones nuevas financia con ese presupuesto. Reordenar y empaquetar físicamente las matrices una vez por familia de mundos. En el bucle interior variar las escrituras y compuertas por pregunta o por bloque. Agrupar por máscara. Comparar coste total incluyendo el empaquetado.
2. **Conservar la función y su sensibilidad.** Calibrar cada copia con el huésped apagando y encendiendo varias intervenciones. Ajustar tanto la salida base como la diferencia entre las salidas con y sin intervención. Reservar vectores completos para evaluación. Buscar qué capas toleran recorte por el daño que causa a esa diferencia por milisegundo ahorrado. Empezar por menos del 25 % en capas sensibles.
3. **Añadir conexiones realmente nuevas.** Reservar, por ejemplo, 64 canales de cada MLP intervenida para unidades SwiGLU propias con nuevos pesos de entrada, puerta y salida. Incluirlos en el presupuesto total de canales activos. Inicializar una parte para reparar y dejar otra para explorar. Probar también el vector fijo y una escritura de bajo rango dependiente del estado. Evolucionar la selección de módulos, la conectividad y la ganancia con un código pequeño. Ajustar pesos continuos con errores de reconstrucción o rescates verificados. Comparar contra reparación sola y conexiones aleatorias de igual coste.
4. **Sueño rápido.** Reutilizar la lógica de V2 para cribar perturbaciones alrededor de varias trayectorias autónomas, con ruido emparejado entre mundos. Regenerar desde la primera divergencia cuando los márgenes dejen de ser fiables. Reutilizar caché únicamente hasta un prefijo con historia e intervenciones idénticas. Si cambia la máscara desde el comienzo, recalcular. Generar trayectorias largas solo con una fracción de candidatos y controles aleatorios. El ahorro importante dependerá de cuántas evaluaciones completas se eviten.
5. **Despertar.** Exportar por separado la máscara, el parche de reparación y la acción exploratoria. En el huésped íntegro probar primero la acción sola, pues reintroducir la reparación encima de los canales restaurados puede duplicar su contribución. Comparar también la combinación exacta de máscara y conexiones para detectar mundos que solo funcionan con sus zonas apagadas. Generar desde el enunciado con verificador real.
6. **Prueba decisiva.** Cruzar mundos y preguntas nuevas con el mismo prompt, límite, semillas y presupuesto. Medir concordancia de pares de mundos, cuántos ganadores reales sobreviven al cribado, aciertos ganados y perdidos frente al huésped y rescates netos por hora de GPU. Incluir la campeona A, colonia apagada, mundos al azar y huésped completo. Si las mejores colonias del sueño no mejoran la selección aleatoria, revisar la fidelidad de las intervenciones antes de escalar ES.

## Archivos locales

Las sondas están en un directorio ignorado por Git y requieren los artefactos del repositorio. Se ejecutan desde la raíz con el entorno Python local.

- [Prueba de las 28 capas en CPU](runs/v7-generative-dream/compact_probe/cpu.py) y [medidas por capa](runs/v7-generative-dream/compact_probe/cpu.json).
- [Microprueba de MLP](runs/v7-generative-dream/compact_probe/mlp.py) y [muestras CUDA](runs/v7-generative-dream/compact_probe/mlp.json).
- [Piloto de generación libre en GPU](runs/v7-generative-dream/compact_probe/probe.py), interrumpido y pendiente de validar. Usa un protocolo más amplio con 512 canales para reparar, otros vectores y 36 preguntas. No aporta resultados a las tablas.
