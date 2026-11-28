# Inferencia de referencia Qwen2 con plasticidad local

Desde este directorio, con Python 3.10+, instalar el paquete con `pip install .`. Usar un checkpoint
local Hugging Face de Qwen2.5-0.5B-Instruct que contenga pesos, configuración y tokenizer.

```sh
python -m symbiont_runtime /ruta/al/checkpoint --prompt "k17 = 42. What is k17?" --heatmap timeline.svg --trace timeline.json
python -m symbiont_runtime /ruta/al/checkpoint --support "k17 = 42." --prompt "What is k17?" --rank 16 --layers 4
python -m unittest discover -s tests
```

La primera configuración instrumenta 7.168 conexiones en la última proyección de atención. La segunda
activa 114.688 en cuatro capas. El soporte se procesa en una trayectoria propia y sólo sus códigos pasan
a la consulta. Los controles son `off`, `messages-off` y `code-frozen`. El genoma se puede suministrar como
blob FP32 mediante `--genome`. Por defecto se inicializa desde la semilla 11.

Esta ruta de referencia ejecuta una trayectoria a la vez con PyTorch eager, KV estática y decodificación greedy.
Con `--capture` captura un forward de un token del huésped y todas las actualizaciones de los autómatas en un
CUDA Graph por trayectoria. El driver selecciona los tokens y comprueba EOS en Python. El tiempo de esta opción
incluye el calentamiento y la captura.
El tiempo publicado incluye la inferencia de la consulta y las lecturas de diagnóstico solicitadas. El SVG muestra
la norma de cada contribución de factor en cada token procesado. Los valores originales están en el JSON.

## Búsqueda evolutiva en GPU

Instalar el extra con `pip install ".[gpu]"` en el entorno CUDA. El subcomando `search` acepta
un manifiesto JSON con dos familias, dos consultas por soporte y sus respuestas enteras.
El directorio de resultados debe ser nuevo.

```sh
python -m symbiont_runtime search /ruta/al/checkpoint examples/smoke-episodes.json resultados --rank 16 --layers 4 --pairs 8 --generations 1 --tokens 8
```

Cada fila del batch representa un candidato con KV y estado propios. Los candidatos comparten la misma consulta.
El kernel Triton fusiona percepción local, generación y aplicación de operadores y aprendizaje del código.
Las reducciones por nodo y la proyección Gram usan operaciones PyTorch en CUDA. Un grafo captura el paso de Qwen,
el enjambre, el argmax y el enmascarado de EOS. El verificador de enteros, el fitness, las perturbaciones
antitéticas, los rangos con empates y Adam permanecen en el dispositivo. Python despacha los recorridos según
las longitudes del manifiesto. Al cerrar cada generación escribe una instantánea con candidatos, respuestas
tokenizadas, acierto/invalidez, nuevo centro, momentos y RNG. El orden de respuestas es episodio, consulta,
recorrido completo seguido de consulta con código importado.

El ejemplo sirve para comprobar la ejecución. El manifiesto de búsqueda se reutiliza en cada generación.
La selección privada, calibración del gate, reanudación y replay detallado de estados del piloto completo
siguen siendo entregas separadas. Windows se ha verificado con Torch 2.5.1+cu124 y Triton Windows 3.2.0.post21.

## Piloto de selección de claves con intercambio causal

Desde la raíz del proyecto, con el entorno GPU de este runtime y `lib/python` en
`PYTHONPATH`, se puede preparar una cohorte nueva o ejecutar una ya preparada.

```powershell
python lib/python/examples/key_retrieval.py prepare runs/.models/qwen05 runs/nca-oracle-guide-a/finalists.pt runs/nca-keys-nuevo --archive
python lib/python/examples/key_retrieval.py run runs/.models/qwen05 runs/nca-oracle-guide-a/finalists.pt runs/nca-keys-nuevo
```

Cada tabla produce dos preguntas cuyas respuestas tienen primeros dígitos distintos.
Con la opción `--archive`, las consultas difíciles añaden una tabla archivada con las mismas claves y valores distintos. La pregunta identifica explícitamente la tabla vigente. La tabla sencilla contiene ambas claves. Las versiones difíciles añaden distractores
sin cambiar los valores ni el orden relativo de las entradas compartidas.
`prepare` fija tablas y semillas antes de medir Qwen, elige el tamaño sólo en calibración
y comprueba que restituir un estado neutro reproduce los textos y márgenes de una ejecución
neutra ininterrumpida. Si ningún tamaño cumple el criterio fijado en el plan, se detiene
antes de evolucionar. El directorio debe ser nuevo para preparar y el mismo para ejecutar.

`run` evoluciona dos reglas desde el mismo fundador con semillas independientes, congela
ambas y abre las mismas 20 tablas reservadas una sola vez. Para cada consulta reconstruye
la caché KV del receptor con el enjambre neutro. Antes del primer token de respuesta
inyecta el estado completo (perturbación, estado recurrente y código) que la regla
desarrolló al leer esa pregunta o la otra pregunta de la misma tabla. Desde ese momento
continúa con la misma regla activa en ambos brazos. El tercer brazo genera con la regla
neutra durante toda la consulta. Este protocolo mide el efecto del estado trasplantado
sobre un historial común. El piloto registra las respuestas completas, las regresiones
y los márgenes por consulta; la unidad experimental es la tabla. El resumen por semilla
aplica los criterios de promoción de `plan.json`.


### Reloj interno del enjambre

En `Rollout`, omitir `internal_steps` conserva la actualización diferida original.
Los valores 1, 2 y 4 aplican al token actual el estado obtenido tras ese número
de pasos. Cada sitio mantiene fijas la entrada y la salida base de su capa,
recalcula la respuesta y los mensajes vecinales con el estado anterior del paso
y proyecta los factores sobre el mismo límite en cada actualización. La capa
entrega una sola salida al huésped; su KV y la posición se actualizan por token.

El piloto comparativo entrena cada reloj con la misma semilla y elige por el
margen del primer dígito vigente frente al archivado. Reserva tablas nuevas
con respuestas cuyos primeros dígitos distinguen ambas opciones. Ejecutar en
el entorno GPU desde la raíz del proyecto:

```powershell
python lib/python/examples/key_clocks.py runs/.models/qwen05 runs/nca-oracle-guide-a/finalists.pt runs/nca-clocks-nuevo
python lib/python/examples/clock_readout.py runs/.models/qwen05 runs/nca-clocks-nuevo
```

El segundo comando conserva el historial del ganador de cuatro pasos y varía
únicamente las iteraciones de las capas intervenidas en el último token del
prompt. Comprueba el margen final contra el de la ejecución original y registra
la norma efectiva por capa como fracción del límite.
