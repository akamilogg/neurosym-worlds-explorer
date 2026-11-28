# Quirófano (`theatre`)

Una aplicación aparte para ver cómo viven los parásitos de `parasite_world` sobre el modelo y, más adelante, para
operar sobre él (SPEC-ECOSISTEMA-PARASITOS).

**Fase 1: el visor de repeticiones.**

Grabar una vida tick a tick. Con `--device cpu` no compite por la GPU. Con `--snapshot`, la población empieza en una
ya evolucionada, por ejemplo el `evolved.pt` de una sonda:

```powershell
$env:PYTHONPATH = "lib/python"
E:\infinity-server\infinity-env\Scripts\python.exe -m theatre.record runs/.models/qwen05 runs/theatre-a --tasks 3 --device cpu --set capacity=8192 --set initial=4096 --set minimum=2048
E:\infinity-server\infinity-env\Scripts\python.exe -m theatre.record runs/.models/qwen05 runs/theatre-b --tasks 3 --snapshot runs/parasite-gen-l05/evolved.pt --world 0
```

Verla en el navegador:

```powershell
E:\infinity-server\infinity-env\Scripts\python.exe lib/python/theatre/serve.py runs/theatre-a --port 8765
```

Después se abre `http://127.0.0.1:8765/`.

**Qué se ve:**
- **El mapa:** cada capa del modelo es un anillo, la primera dentro. Dentro de su anillo, cada neurona se coloca
  según lo que escribe en el flujo residual (las dos componentes principales de su columna de `down_proj`), así
  que las que escriben parecido quedan cerca.
- **Los parásitos:** el color es la especie (o la energía, la acción o la publicación), el tamaño es su acción
  sobre el modelo y el halo es su compuerta de publicación. Entre ticks, un parásito que se mueve se desliza de una
  neurona a otra.
- **El fondo:** la activación normalizada de cada neurona en el token actual, naranja si es positiva y azul si es
  negativa.
- **El panel:** el texto de la tarea, que marca el token que se procesa; la respuesta correcta y la archivada, y lo
  que contestan el huésped solo y el mundo; el peso de cada ranura del estado compartido; y, con un clic, los datos
  de un individuo.

**Controles:**
- espacio para reproducir o pausar, flechas para avanzar o retroceder un tick;
- la rueda para el zoom y arrastrar para desplazarse;
- `t` para las estelas y `f` para la capa de neuronas.

**Fase 2: la sesión en vivo** (`theatre.live`).

Una población evolucionada trabaja con Qwen tarea a tarea, y se ve en el mapa según ocurre:

```powershell
$env:PYTHONPATH = "lib/python"
E:\infinity-server\infinity-env\Scripts\python.exe -m theatre.live runs/.models/qwen05 --experiment runs/parasite-gen-l05 --world 0 --port 8766
```

Después se abre `http://127.0.0.1:8766/`.

- **La población:** con `--experiment`, sale de ese directorio (su `evolved.pt` o, si no, su `checkpoint.pt`), con la
  física, la semilla, las capas y el modo de su manifiesto. Es una copia: el experimento nunca se toca. Sin
  `--experiment`, nace una población nueva (`--set` para su física).
- **El trabajo:**
  - una tarea de una familia, de la partición `traces`, que la población no vio en su vida: el mundo da su
    veredicto, se paga y la población aprende;
  - o un texto libre, con una respuesta esperada opcional: con ella hay veredicto; sin ella, la población actúa y se
    observa, pero no cobra ni aprende.
- **Los controles:**
  - pausar y reanudar el mundo, avanzar un tick y fijar la velocidad en ticks por segundo (0: lo más rápido posible);
  - activar o desactivar el aprendizaje;
  - guardar la población entre dos ticks;
  - en el visor, «en vivo» sigue el último fotograma y la línea temporal permite volver atrás.
- **El registro:** cada sesión tiene su directorio (`runs/theatre-sessions/<fecha>`), con `session.jsonl` (el inicio
  y su procedencia, cada tarea, control, resultado y guardado) y las poblaciones guardadas.
- **Ritmo:** en CPU, ~1 tick por segundo (~2 minutos por tarea); en GPU, mucho más.

**Siguientes fases:** las herramientas del cirujano: estimular o
lesionar una zona, silenciar o dar comida a una región, inspeccionar un individuo y repetir con y sin la
intervención. Cada acto del operador quedará en el registro de la ejecución.
