# Sueño sobre W · primer piloto de F1 y F2

**Estado.** E0 falló por fidelidad. La transición genera conceptos autónomos y conserva los índices de intervención. Falta que prediga qué cambios inducirá la colonia en el huésped. El piloto A0 independiente sí completó una generación sobre el huésped real. No se promovió un modelo ni se modificaron los pesos W.

## Qué se ha implementado

- [Generador](lib/python/colony_world/v3/graph_dream.py#L130). Recibe enunciados, colonia, horizonte y semillas. Inicializa caché de atención, memoria temporal y mensajes desde el enunciado. Por cada bloque de ocho tokens procesa un vector continuo a través de las 28 capas reales de Qwen2.5-1.5B. Una regresión regularizada predice un concepto de 128 dimensiones desde la última capa. Otra lo convierte en la entrada continua siguiente. Ambas se ajustan fuera de ES. La base conceptual sale de medias de activaciones a la entrada de la capa 26. La aproximación consiste en comprimir el tiempo y realimentar un vector por bloque. No se sustituyeron las matrices de W ni se usaron tokens de una respuesta guardada durante el recorrido.
- [Evolución](lib/python/colony_world/v3/spiral_es.py). Selección de mundos, elitismo, cruce de individuos completos, mutación de códigos y migración causal. Los códigos heredan el comportamiento de escritura, puente y atenuación del motor procedural. La búsqueda funciona sin aplicar Adam a los códigos. En F1 el evaluador compara avance propio y ajeno frente al sustituto sin colonia con igual ruido. En anclas penaliza el deterioro estimado. En F2 se puntúa el veredicto estricto y se desempata el esfuerzo solo en aciertos comunes entre mundos empatados.
- [Calibración](lib/python/colony_world/v3/spiral_transfer.py#L67). La primera sonda se programa tras cuatro épocas con tres campeonas y tres controles. Compara orden previsto y efecto real. La primera corrección ensayable reduce a la mitad la intensidad global de escritura si mejora el saldo en calibración. Se comprueba de nuevo en otro subconjunto y se vuelve a puntuar la población. Si el orden sigue sin alcanzar 0,7 se detiene el piloto. Es una elección de desarrollo. No se ha ajustado una transición mediante despertares reales.
- [Protocolo de desarrollo](lib/python/colony_world/tools/spiral_two_phase.py#L199). Incluye F1 con y sin despertares, clasificación 0/8, comparación inicial con H y colonias aleatorias, F2 desde cero y desde F1, y las rutas B y C. B usa un decodificador lineal por posición limitado al vocabulario del ajuste. C vuelve a generar con H para seleccionar padres. Los controles definitivos de la SPEC no se pueden declarar superados mediante esta prueba pequeña.

## E0 · ¿Se conserva el efecto de intervenir?

[Resultados válidos](runs/spiral-graph/f1_e0_dev03/e0.json) · [Manifiesto](runs/spiral-graph/f1_e0_dev03/manifest.json) · [Tensores](runs/spiral-graph/f1_e0_dev03/e0.pt).

Se ajustó con 96 soluciones propias verificadas. Se usaron seis preguntas distintas de desarrollo, cuatro colonias nuevas de 512 individuos, semilla base 101, intensidad 0,06 y control sin colonia. En E0 se fijó ruido cero y H generó libremente con greedy. Tras generar, se volvieron a leer en H sus propios tokens para medir los conceptos reales. El generador de F1 nunca recibe esa salida.

| Bloque | Coseno medio del concepto | Correlación del cambio por acción | Proyección directa comparable | Prefijos de H iguales al H sin colonia |
|---|---:|---:|---:|---:|
| 1 | 0,825 | 0,013 | 0,243 | 24/24 |
| 4 | 0,586 | 0,012 | −0,007 | 22/24 |
| 16 | 0,230 | 0,026 | 0,034 | 12/24 |

Se centran los cambios respecto a H sin colonia entre mundos, por pregunta y coordenada, y se correlacionan los vectores concatenados. La columna directa agrega el efecto de las escrituras locales proyectadas por las matrices de salida de W, sin propagación posterior. Es un control inspirado en V6 con las acciones actuales. No es una reproducción del run histórico de V6. La correlación exigida de 0,7 no se alcanza en ningún horizonte. Las posiciones posteriores mezclan el efecto local y la divergencia de las trayectorias libres.

**Velocidad.** Las cuatro colonias tardaron en conjunto 6,10 s en generar 16 bloques por pregunta y 47,76 s en generar 128 tokens por pregunta en H, una relación de 7,83×. Se incluyen los enunciados. Se excluyen ajuste, puntuación, calibración y verificación. La medición es de generación, no del ciclo de ES completo.

**Reproducibilidad.** El primer run abortó en la comprobación de autonomía. El [segundo](runs/spiral-graph/f1_e0_dev02/e0.json) separó las comprobaciones y detectó divergencia con Triton. Al repetir la misma entrada se observó la primera diferencia en el bloque 2, capa 7, con 512 individuos. La [sonda](runs/spiral-graph/e0_replay.py) reprodujo exactamente los 16 bloques usando PyTorch. El tercer run usó PyTorch en ambos motores. Las comprobaciones de realimentación, repetición y escritura dentro de las zonas permitidas pasaron. La causa interna de la divergencia de Triton sigue abierta.

## A0 · Línea base real desde cero

[Selección](runs/spiral-graph/f2_a0_dev01/a0.json) · [Manifiesto](runs/spiral-graph/f2_a0_dev01/manifest.json) · [Recuento CPU](runs/spiral-graph/audit_two_phase.txt).

Cuatro preguntas de entrenamiento, dos rescates históricos y dos anclas, dos intentos por pregunta, temperatura 0,75, top-p 0,95 con máximo de 256 candidatos por paso y límite de 512 tokens. Semillas emparejadas por pregunta e intento. F2-A actúa dentro de H, desde el enunciado, con las 28 capas elegibles. La clave solo se consulta después de generar. Se reutilizó el resultado exacto de la élite sin cambios.

| Brazo | Aciertos / 8 | Cobertura / 4 | Tiempo de generación y verificación |
|---|---:|---:|---:|
| H | 5 | 3 | 9,77 s |
| Fundadora 0 | 5 | 3 | 38,50 s |
| Fundadora 1 | 5 | 3 | 58,91 s |
| Fundadora 2 | 6 | 4 | 33,59 s |
| Hijo 0 | 6 | 4 | 31,67 s |
| Hijo 1 | 5 | 3 | 33,79 s |

El hijo 0 conserva exactamente el patrón de aciertos de la fundadora 2 y gana el desempate por longitud en los aciertos comunes. La atenuación no omite operaciones de la MLP. Se observó más tiempo con colonia activa. La [revisión de tokens](runs/spiral-graph/audit_two_phase.py) reprodujo los 48 veredictos y ambos órdenes de selección. La muestra sirve para probar el motor y el verificador. No hay un panel nuevo de transferencia en este run ni evidencia de que F1 ayude a A0.

## Límites frente a la SPEC

- Se detuvo el escalado tras E0. F1 con selección evolutiva, calibración, B y C se probaron en CPU con un Qwen diminuto de pesos aleatorios. No se evaluaron en Qwen real como políticas transferidas. T1–T3, E1 y E2 siguen pendientes de validación.
- El piloto implementa referencias propias. No incluye todavía puente con el maestro, evolución de grupos reordenados, creación de unidades independientes más allá de los operadores procedurales, ni ahorro físico por apagado. El desempate de F2 utiliza longitud para una arquitectura densa fija. No se mide aún un coste granular por acción en F1.
- El protocolo de desarrollo usa material histórico. Quedan pendientes el panel inédito, la equiparación por fuerza medida y por tiempo de GPU, salvaguardas completas, búsqueda aleatoria con el presupuesto de ES y confirmación estadística en varias semillas. La consolidación LoRA queda fuera del piloto.
- El archivo de colonias de A0 precede al cambio de persistencia del motor. Para recargar ese archivo concreto hay que fijar `fast=False` como indica `a0.json`. Los nuevos estados guardan también la geometría y la ruta de ejecución.
- La siguiente prueba útil es ajustar la transición con diferencias entre intervenciones emparejadas sobre prefijos de entrenamiento, separando el efecto local del error acumulado al encadenar bloques. Volver a medir en mundos y preguntas distintos sin introducir continuaciones reales en el generador.

## Reproducción

Desde la raíz, en el entorno WSL de la ejecución, usar un identificador nuevo por run. Los directorios existentes están protegidos contra sobrescritura.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1
python -B lib/python/tests/test_procedural_colony.py
python -B lib/python/tests/test_spiral_two_phase.py
python -B -m colony_world.tools.spiral_two_phase --run replica_e0
python -B -m colony_world.tools.spiral_two_phase --phase a0 --run replica_a0
python -B runs/spiral-graph/audit_two_phase.py
```

La opción `--phase transfer` repite E0 y solo habilita el estudio de desarrollo si se supera. Las dos suites de CPU pasaron, siete pruebas anteriores y cinco nuevas. Los manifiestos guardan las huellas del código en el momento de ejecución. Los cambios posteriores de persistencia, pruebas y coordinación del estudio no reescriben los resultados históricos.
