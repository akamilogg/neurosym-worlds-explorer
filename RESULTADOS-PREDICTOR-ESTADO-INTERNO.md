# Sueño en grafo · Primer piloto del predictor de estado interno

Ejecución `runs/spiral-graph/state_traffic_01`, revisión 3 de [la SPEC](SPEC-ESPIRAL-SUENO-EN-GRAFO.md). Qwen local de 28 capas, GSM8K train, una GPU. **Resultado.** El predictor mejora el error local. Falla la fidelidad del efecto y ninguno de los dos lotes permite abrir E1. El objetivo es decidir si el tráfico ordinario basta para anticipar el efecto de una colonia nueva. El huésped permanece congelado.

## 1. Qué se ejecutó

- [Captura](lib/python/colony_world/v3/state_host.py) y [tráfico simulado](lib/python/colony_world/tools/spiral_state_traffic.py). Una respuesta greedy y cuatro muestreadas por enunciado, temperatura 0,75, top-p 0,95 limitado a 256 candidatos, máximo 320 posiciones. Se obtienen residuales y KV de la propia pasada. El predictor recibe también fallos y solicitudes truncadas, sin consultar claves. Las solicitudes se separan por enunciado antes de generar. Se agrupan plantillas normalizadas y se excluyen coincidencias identificadas de las corridas anteriores. Esto no garantiza separación semántica perfecta.
- [Transición](lib/python/colony_world/v3/temporal_state.py) y [ajuste](lib/python/colony_world/tools/spiral_state_train.py). Cada posición tiene 17.408 valores, dos residuales de 1.536 y 14.336 entradas KV de las 28 capas. La GRU de 384 unidades ve la última posición, residuales del enunciado, reloj y temperatura. La atención de W conserva el historial completo. El predictor solo recibe la última entrada KV. Aprende estado y parada, con máscara de censura. El muestreo ocurre en los pasos de W y en la parada. La transición de estado entre ellos es determinista.
- [Recorrido](lib/python/colony_world/v3/state_rollout.py). Desde el enunciado, un paso real en W con la colonia en los instantes programados, seguido de K−1 posiciones predichas. Se insertan todas sus KV y el residual de salida permite decidir el siguiente token de frontera. K=1 elude el predictor. La colonia inicializa memoria con el enunciado y escribe desde el primer token generado. En ambos motores la memoria de la colonia avanza solo en sus impulsos. Los ensayos son de impulso único o repetido, sin política que actúe dentro del salto.
- [Validación](lib/python/colony_world/tools/spiral_state_validate.py). En K=1 se contrastan operaciones aisladas contra intervenciones explícitas en W. Reactivar restaura la zona en la misma operación. También se comprueban cuatro colonias procedurales nuevas de 512 individuos, escala 0,06, sin escrituras fuera de las coordenadas declaradas. Estas pruebas aisladas no acreditan que las cinco acciones hayan evolucionado juntas. Las ejecuciones repetidas coinciden y cortar la realimentación cambia el siguiente bloque. El generador carece de entradas para referencias o lector conceptual.

## 2. Tráfico y error local

280 solicitudes, 74.128 tokens, 177 cierres y 103 truncamientos. De las 56 preguntas, 32 sirven para entrenar, 12 para seleccionar y 12 para diagnóstico. En tres tandas emparejadas las 60 respuestas coincidieron al activar y desactivar la captura. El registro ocupó 3.106.979.840 bytes de tensores, con 11,77 s de escritura dentro de 180,10 s de ejecución. Falta medir captura asíncrona bajo carga y entrenamiento concurrente para estimar el coste en producción.

Se compararon dos ajustes de 600 actualizaciones, mismo inicio y ventanas. En desarrollo el error medio combinado fue 1,6884 con salto individual y 1,7147 al realimentar a mitad del salto durante el ajuste. Se congeló el primero. Ambos ajustes juntos tardaron 39,5 s.

Error cuadrático por coordenada normalizada en diagnóstico, cuatro ventanas por solicitud desde estados reales. En cada pareja figuran residuales y KV. Los objetivos se recortan a ±10 desviaciones. La media procede solo de entrenamiento.

| K | Predictor | Conservar estado | Media |
|---|---|---|---|
| 2 | 0,703 / 0,576 | 1,450 / 1,119 | 1,028 / 1,022 |
| 4 | 0,855 / 0,737 | 1,739 / 1,580 | 1,009 / 1,010 |
| 8 | 0,933 / 0,879 | 1,808 / 1,728 | 0,992 / 1,019 |
| 16 | 1,011 / 0,922 | 1,909 / 1,762 | 1,062 / 1,020 |

## 3. Efecto entre mundos en generación autónoma

Se resta H sin colonia y se centra entre mundos dentro de cada pregunta. La tabla muestra correlaciones en la entrada a la capa 26 a una, cuatro y dieciséis fronteras desde el impulso. La proyección directa usa los mismos cambios medidos antes de down_proj y las matrices reales de las capas anteriores. Las velocidades se calculan dividiendo los tiempos acumulados de H por los del recorrido rápido en cuatro mundos a horizonte fijo, sin prefill ni evaluación, con relleno en filas terminadas.

| K | t=K | t=4K | t=16K | Directa t=K | Velocidad con un impulso |
|---|---:|---:|---:|---:|---:|
| 1 | 1,000 | 1,000 | 1,000 | 0,598 | 1,03× |
| 2 | 0,096 | 0,012 | −0,006 | 0,036 | 2,01× |
| 4 | 0,046 | 0,003 | −0,008 | 0,008 | 3,87× |
| 8 | 0,038 | 0,009 | −0,002 | 0,007 | 7,41× |
| 16 | 0,020 | 0,000 | −0,005 | −0,002 | 13,73× |

Ningún K acelerado supera el requisito de 0,7 y superioridad sobre proyección directa. Hay 12 preguntas comunes activas hasta t=64, nueve a 128 y solo dos a 256. K=1 es el mismo cálculo y la diferencia temporal es ruido.

Con intervención cada ocho posiciones el recorrido K=8 tarda **3,05 veces menos** que H con idéntico reloj. En el residual de salida las correlaciones a 8, 32 y 128 son 0,049, −0,004 y 0,066. En la capa 26 a t=8 el coseno absoluto es 0,861 y las normas de los efectos predicho y real son 1,69 y 1,63. Sin embargo su correlación centrada es 0,038. A t=128 las normas son 7,03 y 56,21. El parecido del estado global oculta diferencias entre colonias desde el primer salto y luego también se pierde magnitud.

## 4. ¿Sirve el premio para ordenar mundos?

Criba previa a E1. [Banco de F1](lib/python/colony_world/tools/spiral_state_refs.py) de 12 preguntas nuevas, greedy y ocho muestras de H por pregunta. El verificador exige cierre y respuesta explícita en caja. De 108 respuestas acepta 96, incluidas las 12 greedy. Ocho preguntas contienen fallos de muestreo y soluciones verificadas, cuatro tienen todos los intentos correctos. Esta composición permite comparar fallos hermanos y preservación. No hay fallos greedy ni evidencia sobre soluciones fuera del alcance de H. No se ensayó la rama del maestro.

[Criba](lib/python/colony_world/tools/spiral_state_rank.py) con dos lotes de cuatro mundos nuevos. Se usaron dos intentos por pregunta y mundo, temperatura 0,75, máximo 512 posiciones y el mismo azar por intento. Los horizontes por encima de 320 extrapolan el ajuste. Los conceptos son copias del residual de entrada a la capa 26 al final de cada bloque completo, centradas con la media de entrenamiento. Se recorta cada referencia antes de la primera caja. El evaluador usa alineamiento monótono al 20 %, mejor referencia válida, contraste propio menos ajeno frente al mundo apagado y penalización por deterioro de los aciertos. Se promedian los rangos de ambos estratos. El fallo hermano queda como diagnóstico. Sin bloque completo se asigna similitud −1.

Se guardaron las clasificaciones en `validation/rank01/sealed.json` antes de medir H en las 12 preguntas de calibración. Ambos lotes usan el mismo panel y semillas, con mundos distintos. H parte del enunciado y ejecuta W en todas las posiciones con el mismo reloj de intervención. Se exige Spearman positivo y cero pérdidas de intentos correctos en todos los líderes de cada lote. El saldo es rescates menos pérdidas frente a H sin colonia, emparejados por pregunta e intento. Las filas suman 24 intentos cada una.

| Mundo | Mérito F1 | Aciertos H | Rescates | Pérdidas | Saldo |
|---|---:|---:|---:|---:|---:|
| Sin colonia | — | 22 | — | — | 0 |
| 8301 | 0,375 | 21 | 1 | 2 | −1 |
| **8302** | **0,875** | 22 | 1 | 1 | 0 |
| 8303 | 0,375 | 21 | 1 | 2 | −1 |
| 8304 | 0,375 | 23 | 1 | 0 | +1 |
| **8401** | **0,750** | 21 | 1 | 2 | −1 |
| 8402 | 0,500 | 22 | 1 | 1 | 0 |
| 8403 | 0,250 | 23 | 1 | 0 | +1 |
| 8404 | 0,500 | 21 | 0 | 1 | −1 |

**Ningún lote pasa.** Spearman +0,272 en el primero y −0,833 en el segundo. Los dos líderes previstos pierden aciertos. Los dos mejores mundos observados quedan al fondo de sus clasificaciones previstas, con empate en el primer lote. Siete mundos rescatan el mismo intento truncado a 512 posiciones. Ninguno rescata el otro error del huésped. Con solo dos oportunidades de mejora y cuatro mundos por lote, estos resultados sirven para frenar la escala y son insuficientes para atribuir capacidad general a una colonia concreta. No se promovió ninguna.

La [auditoría por CPU](lib/python/colony_world/tools/spiral_state_audit.py) volvió a verificar 324 respuestas desde sus tokens con el mismo verificador estricto, comprobó las huellas del modelo y las clasificaciones, y recalculó los rangos y saldos. Los resultados coinciden. El verificador comprueba la respuesta final, sin certificar todos los pasos intermedios.

## 5. Alcance y reproducción

El siguiente experimento útil es P1. Mantener el predictor natural congelado como control, entrenar una copia con sondas emparejadas desde un mismo prefijo con acción y sin ella, y comparar con otra copia que reciba más tráfico natural. Igualar transiciones y publicar coste GPU. Reservar destinos, escalas, genomas y preguntas nuevos. Medir por separado diferencias a un paso con el mismo token y en generación libre para distinguir error de dinámica y bifurcación del muestreo. Conservar los conceptos exclusivamente para puntuar. Ningún ajuste debe usar el panel de transferencia reservado.

Este piloto no incluye adaptación con sondas, ES completa, políticas reactivas por token, F2-A evolutiva, maestro ni consolidación. La medición real de estos ocho mundos es una prueba de calibración. La línea base de evolución directa sobre H sigue siendo necesaria. Las preguntas de selección, F2 y reserva no participaron en este piloto.

Desde la raíz, en el entorno WSL del proyecto con CUDA, pesos y datos locales. Usar un identificador de ejecución nuevo para conservar los originales.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
python -B lib/python/tests/test_spiral_state.py
run=state_traffic_02
python -B -m colony_world.tools.spiral_state_traffic --run "$run"
python -B -m colony_world.tools.spiral_state_train --run "$run"
python -B -m colony_world.tools.spiral_state_validate --run "$run" --name impulses01
python -B -m colony_world.tools.spiral_state_refs --run "$run"
python -B -m colony_world.tools.spiral_state_rank --run "$run" --name rank01
python -B -m colony_world.tools.spiral_state_audit --run "$run" --name rank01
```

[Pruebas](lib/python/tests/test_spiral_state.py) de captura, restauración, realimentación, parada, aprendizaje y rangos. En la primera ejecución se incorporó el archivo de comprobaciones antes del ajuste y después de lanzar la captura. El script actual lo emite al inicio, por lo que su huella difiere de la registrada en el manifiesto original.

Artefactos locales en [tráfico](runs/spiral-graph/state_traffic_01/traffic.json), [ajuste](runs/spiral-graph/state_traffic_01/predictor/natural/history.json), [efectos](runs/spiral-graph/state_traffic_01/validation/impulses01/repeat8.json), [clasificaciones](runs/spiral-graph/state_traffic_01/validation/rank01/sealed.json), [veredictos](runs/spiral-graph/state_traffic_01/validation/rank01/result.json) y [auditoría](runs/spiral-graph/state_traffic_01/validation/rank01/audit.json).
