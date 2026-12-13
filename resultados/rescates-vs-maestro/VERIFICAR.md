# Cómo verificar los resultados en otro equipo

Todo lo necesario está en el repo salvo el modelo huésped (público) y las preguntas de gsm8k, que se descargan solas. No hay que entrenar nada.

**Requisitos:** Linux o WSL2 con GPU NVIDIA de 8 GB o más, Python 3.12, unos 15 GB de disco y conexión a Hugging Face.

## 1. Preparar

```bash
git clone https://github.com/akamilogg/neurosym-worlds-explorer.git
cd neurosym-worlds-explorer
python3.12 -m venv .venv && source .venv/bin/activate
pip install vllm==0.14.1 transformers==4.57.6 numpy==2.2.6 safetensors==0.8.0
pip install --no-deps -e lib/python
hf download Qwen/Qwen2.5-1.5B-Instruct --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --local-dir runs/.models/qwen15
```

- `pip install --no-deps -e lib/python` **no es opcional**: registra el plugin con el que vLLM carga las colonias. El `--no-deps` evita que cambie la
  versión de torch, porque ese paquete declara otra para su uso original.
- Versiones con las que se midió: torch 2.9.1+cu128, triton 3.5.1, vLLM 0.14.1, transformers 4.57.6, RTX 4060 Laptop de 8 GB.
- `model.safetensors` debe dar sha256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`.

## 2. Medir

```bash
PY=python bash lib/python/colony_world/tools/prompt_dose_tests.sh vllm     # resultado principal, ~15 min
PY=python bash lib/python/colony_world/tools/prompt_dose_tests.sh calc     # lo mismo con «Show your calculations.», ~25 min
PY=python bash lib/python/colony_world/tools/prompt_dose_tests.sh stacks   # pilas y A/B con todas las trazas, ~15 min
```

Cada medida imprime una línea como `R1@3|on1: 809/1319 (61.33%)`. `R0` es el huésped solo, `R1` la colonia a dosis 1 y `R1@3` a dosis 3.
Si se interrumpe, al relanzar sigue donde estaba.

## 3. Qué debe salir

gsm8k test completo (1319 preguntas), prompt conciso, greedy. Columna «informe»: la medida publicada.

| fase `vllm` | config | informe |
|---|---|---|
| huésped | `R0` | 36.2 % |
| A100d, dosis 1 / 2 / 3 / 4 | `R1`, `R1@2`, `R1@3`, `R1@4` | 50.6 / 56.4 / **61.3** / 62.4 % |
| A101d, dosis 1 / 3 | `R1`, `R1@3` | 43.4 / **51.8** % |
| B100d (7B), dosis 1 / 12 | `R1`, `R1@12` | 35.9 / 34.7 % |
| B101d (7B), dosis 1 / 12 | `R1`, `R1@12` | 38.3 / 46.9 % |

| fase `calc` | config | informe (media de 2 pasadas) |
|---|---|---|
| huésped | `R0` | 65.8 % |
| A100d, dosis 1 / 2 / 3 | `R1`, `R1@2`, `R1@3` | 69.4 / **71.4** / 71.9 % |
| A101d, dosis 1 / 2 / 3 | `R1`, `R1@2`, `R1@3` | 67.8 / 67.0 / 65.3 % |

| fase `stacks` | config | informe (media de 4 pasadas) | desde el repo (1 pasada) |
|---|---|---|---|
| R8 | `3B`: `R8` | 49.15 % | 48.75 % |
| R13, 3B hybrid | `3B`: `R13` | 50.21 % | 49.66 % |
| R13, 7B hybrid | `7Bh`: `R13` | 49.47 % | 49.28 % |
| R13, 7B project | `7Bp`: `R13` | 48.86 % | 49.13 % |
| A100 / A101 | `R1` | 38.74 / 36.45 % | 38.67 / 37.07 % |
| B100 / B101 | `R1` | 38.63 / 36.52 % | 38.44 / 35.94 % |

**No saldrá idéntico al decimal.** vLLM en bf16 no repite los textos exactos: entre dos pasadas en el mismo equipo cambia hasta un 6 % de los aciertos
individuales y el total se ha movido hasta 1.2 puntos. Otra GPU puede variar algo más. Lo que debe repetirse es el orden y el tamaño de las diferencias: unos
+11 y +8 puntos de dosis 1 a 3 en A100d y A101d.

## 4. Comparar con los datos publicados

```bash
cd lib/python
python -m colony_world.tools.gsm8k_ab_report --passes on1 --pairs A100d@1:A100d@3 host=../../runs/vllm_dose/A100d:R0 \
  A100d@1=../../runs/vllm_dose/A100d:R1 A100d@3=../../runs/vllm_dose/A100d:R1@3
```

La tabla publicada está en `dosis_vllm_summary.md` y los aciertos pregunta a pregunta en `dosis_vllm_per_question.json`.

Si aparece `colony_serving registry not initialised in the vLLM worker`, falta el `pip install --no-deps -e lib/python` del paso 1.

**Alcance:** las colonias guardan solo su mundo campeón. Sirven para verificar los resultados y como pila de partida, pero no para continuar la noche en
que se entrenaron. Entrenarlas de nuevo (`ab_gsm8k.sh`) daría colonias parecidas, no las mismas.
