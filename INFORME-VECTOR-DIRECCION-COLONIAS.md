# INFORME · Qué escribe la pila de colonias: un vector de dirección autoaprendido (y por qué no es CAA)

**Fecha:** 10/12/2026 · **Huésped:** `Qwen2.5-1.5B-Instruct` congelado (`28L × 8960`, bf16) · **Pila evaluada:** la de 12 noches de
SPEC-FORMALIZACION-ESCALADO-COLONIAS §7 (R=8: `v2-joint-multidomain-6n-q15` rondas 1,2,5,6 + `v2-joint-resume-teacher3b-6n-q15` rondas 1,4,5,6),
`β = 0.04`, `layer_cap = 1.0`, `eff_stack_cap = min(√8, 3) = 2.83`.

Entorno: WSL Ubuntu, venv `/home/camilo/.venv-colony-vllm` (torch 2.9.1+cu128, triton 3.5.1), RTX 4060 Laptop 8 GB.
Todas las comparaciones son **pareadas** (mismas preguntas, mismo troceado en lotes de 48 ordenados por longitud: con bf16 el relleno cambia
la salida greedy) y se contrastan con **McNemar exacto**. Los datos por pregunta están en `resultados/vector-direccion-12n/`.

---

## 0. Resumen en cinco líneas

1. La pila escribe en cada capa `‖Δh‖/‖h‖ ≈ 5.7 %` (p99 7.8 %, nunca toca el techo de 11.3 %) y **en una dirección casi constante**:
   coseno de cada token con la dirección media 0.93–0.99, igual en todas las tareas (coseno entre tareas ≥ 0.93).
2. **Sustituir la pila por esa dirección media fija** (un vector por capa sobre la unión de neuronas, ~13.900 valores en total, sin estado,
   sin colonias) da **gsm8k 50.49 %** frente a 48.75 % de la pila y 37.38 % del huésped (+13.1 pts, p = 1·10⁻²¹).
   Una dirección aleatoria con la misma norma no hace nada (36.16 %).
3. Ese vector **no es CAA**: su coseno con la diferencia media «acierto − fallo» del propio huésped es |cos| ≤ 0.08 en las 28 capas.
4. **Ninguna variante de CAA mejora gsm8k**, ni en el mismo sitio (neuronas de la pila, 8 multiplicadores elegidos en holdout) ni en el flujo
   residual (8 capas × 15 fuerzas elegidas en holdout). El vector aprendido les gana por 14.6–18.3 pts (p ≤ 10⁻²⁴).
5. Fuera de lo entrenado el vector aprendido es neutro (C, svamp, gsm8k estándar), **transfiere a arc_easy** (+1.2, p = 0.0002) y cuesta
   ~1 pt en arc_challenge, coste que también pagan todas las variantes CAA (coste genérico de perturbar, no de esta dirección).

---

## 1. Protocolo estándar vs conciso (prueba pendiente de SPEC §8)

`gsm8k` test completo (1319), `tools/gsm8k_standard_eval.py`.

| protocolo | huésped | pila 12n | Δ | McNemar |
|---|---|---|---|---|
| conciso (192 tok, «Be concise… Answer: <n>») | 493 = 37.38 % | 643 = 48.75 % | **+11.37** | +237/−87, p = 3·10⁻¹⁷ |
| estándar (768 tok, «reason step by step… \boxed{}») | 975 = 73.92 % | 986 = 74.75 % | +0.83 | +92/−81, p = 0.45 |

La pila recupera en el protocolo conciso parte de lo que el formato corto le quita al huésped; con el protocolo estándar no añade nada
(ni quita). Longitud media conciso: 50.3 → 69.2 tokens.

## 2. Magnitud efectiva del escrito (`tools/write_magnitude_probe.py`)

200 preguntas gsm8k, ganchos antes/después del de la pila en `down_proj`, todas las capas.

| protocolo | prefill media / p99 | generación media / p99 | máx | tokens en el techo |
|---|---|---|---|---|
| estándar | 5.76 % / 8.21 % | 5.71 % / 7.81 % | 8.9 % | 0 % |
| conciso | 5.78 % / 8.26 % | 5.72 % / 7.83 % | 8.9 % | 0 % |

`β = 0.04` no es «el delta máximo»: la cota es `β · eff_stack_cap = 11.3 %` de `‖h‖` sobre la entrada de `down_proj`, y en la práctica la
pila usa la mitad. No se modifican pesos: es una modulación de la activación.

## 3. Dirección del escrito (`tools/write_direction_probe.py`)

96 preguntas por tarea (reserved), 9 tareas, capas 0,3,…,27, sumidero de solo lectura en `MultiColonySinglePassHook` (`sink`).

- Consistencia (coseno token ↔ dirección media de su tarea): 0.98–0.99 en capa 0; 0.93–0.97 en las capas medias.
- Coseno entre las direcciones medias de tareas distintas: mínimo 0.93 (capa 15), media 0.97–0.99. **Una sola dirección para todas las
  tareas**, entrenadas o no, también en C.
- Por colonia: el reparto entre los 8 miembros es estable entre tareas (m0 ≈ 22 %, m1 ≈ 15 %); sólo m0 (24–28 %) y m3 (19–54 %) llegan a
  menudo a su `layer_cap`. La hipótesis previa «todos saturados» era falsa.

## 4. Prueba causal: dirección constante vs pila (`tools/constant_direction_ablation.py`)

Vector por capa `v_l = media(d) · (media‖d‖ / ‖media d‖)` calibrado en *life* (48 qs × 4 tareas entrenadas) y aplicado como
`Δh = β‖h‖·v_l` sobre la unión, sin estado ni bus. gsm8k test (1319), protocolo conciso.

| variante | aciertos | vs huésped | vs pila 12n |
|---|---|---|---|
| huésped | 493 = 37.38 % | — | — |
| pila 12n | 643 = 48.75 % | +237/−87, p = 3·10⁻¹⁷ | — |
| **dirección constante aprendida** | **666 = 50.49 %** | +256/−83, p = 1.2·10⁻²¹ | **+67/−44, p = 0.036** |
| dirección aleatoria (misma norma) | 477 = 36.16 % | +98/−114, p = 0.30 | +73/−239, p = 10⁻²¹ |

La parte dependiente del estado (bus, colonias, top-down) no aporta en gsm8k: la media fija iguala o supera a la pila.

## 5. Transferencia del vector aprendido y comparación con CAA (test completo)

`tools/constant_direction_transfer.py`. Variantes:
- **CAA pila** (`tools/caa_vectors.py`): diferencia media acierto − fallo de `h[unión]` en las respuestas greedy del huésped (*life*, 200/tarea,
  4 tareas), reescalada a la norma del vector aprendido.
- **CAA pila ajustada** (`tools/caa_sweep.py`): multiplicador elegido en holdout (150/tarea tras 200 de *life*) entre
  {−2,−1,−0.5,−0.25,0.25,0.5,1,2}: mejor media ×0.25; mejor gsm8k ×−0.5.
- **CAA residual** (`tools/caa_residual.py`): `s · media‖r_l‖ · unit(diff_l)` sumado al flujo residual de una capa. Etapa 1: capas
  {3,…,24} × s ∈ {±0.05, ±0.1} (60/tarea); etapa 2: las 2 mejores capas (24, 15) × 8 fuerzas (150/tarea); ampliación: capa 24 con
  s ∈ {0.2, 0.3, 0.4, 0.6}. Elegida **L24, s = +0.2** (media holdout 68.66 vs huésped 66.83; 0.3 → 67.84, 0.4 → 65.50, 0.6 → 57.00).

| tarea (n) | huésped | pila 12n | **aprendido** | CAA pila ×1 | CAA pila ×0.25 | CAA pila ×−0.5 | CAA residual |
|---|---|---|---|---|---|---|---|
| gsm8k conciso (1319) | 37.38 | 48.75 | **50.49** | 32.22 | 35.86 | 35.33 | 35.78 |
| gsm8k estándar (1319) | 73.92 | 74.75 | 73.92 | 74.45 | 74.91 | — | 73.16 |
| C (500) | 99.8 | 99.6 | 99.6 | 99.6 | 99.8 | — | 99.8 |
| svamp 0-shot (300) | 65.33 | 68.33 | 66.33 | 62.67 | 64.33 | — | 68.33 |
| arc_easy 0-shot (2376) | 89.02 | 89.81 | **90.19** | 88.76 | 89.06 | — | 88.76 |
| arc_challenge 0-shot (1172) | 75.85 | 75.00 | 74.40 | 74.74 | 75.43 | — | 74.57 |

McNemar relevantes (formato: +solo primero / −solo segundo):

| comparación | gsm8k | arc_easy | arc_challenge | svamp | gsm8k est. |
|---|---|---|---|---|---|
| aprendido vs huésped | +256/−83, 10⁻²¹ | +42/−14, 0.0002 | +12/−29, **0.012** | +26/−23, 0.78 | +90/−90, 1.0 |
| CAA ×1 vs aprendido | +68/−309, 8·10⁻³⁸ | +23/−57, 0.0002 | +28/−24, 0.68 | +28/−39, 0.22 | +98/−91, 0.66 |
| CAA ×0.25 vs aprendido | +77/−270, 3·10⁻²⁶ | +16/−43, 0.0006 | +26/−14, 0.08 | +23/−29, 0.49 | +88/−75, 0.35 |
| CAA ×−0.5 vs aprendido | +73/−273, 3·10⁻²⁸ | — | — | — | — |
| CAA residual vs aprendido | +90/−284, 2·10⁻²⁴ | +25/−59, 0.0003 | +39/−37, 0.91 | +31/−25, 0.50 | +102/−112, 0.54 |
| CAA ×1 vs huésped | +62/−130, 10⁻⁶ | +20/−26, 0.46 | +11/−24, 0.041 | +19/−27, 0.30 | +89/−82, 0.65 |
| CAA residual vs huésped | +106/−127, 0.19 | +28/−34, 0.53 | +24/−39, 0.077 | +25/−16, 0.21 | +98/−108, 0.53 |

Notas:
- La pequeña ganancia de CAA residual en holdout (gsm8k 46.0 vs 40.0, n=150) **no se sostiene en test** (35.78 vs 37.38).
- arc_challenge: el vector aprendido pierde 1.45 pts (p = 0.012) pero CAA ×1 pierde 0.9 (p = 0.041) y CAA residual 1.3 (p = 0.077): coste
  genérico de una perturbación de este tamaño en MCQ difícil. Corrige SPEC §7: «arc_challenge[ZS] +1» no se sostiene en test completo.
- Coseno vector aprendido ↔ CAA pila por capa: |cos| ≤ 0.08 en las 28 capas (también por tarea). Son direcciones distintas.

## 6. Interpretación

- Con los pesos congelados, la evolución con verificador (self-play Day/Night) encontró **una dirección por capa** que, aplicada fija,
  explica todo el efecto de la pila en gsm8k y no degrada lo no entrenado salvo el coste genérico de arc_challenge.
- Esa dirección **no se obtiene** de las propias activaciones del modelo por contraste acierto/fallo (CAA), en ningún sitio ni escala probados.
- Entrenada de forma **conjunta**, la pila aprende un vector general (igual en todas las tareas), no uno por tarea. El Hito M0
  (SPEC-SERVING-COLONIAS-VLLM §5) ya mostró que colonias entrenadas **por tarea** sí son distintas y que el router las recupera con 99 % de
  acierto en < 1 ms. La conexión natural: guardar fuera del modelo, por dominio, `clave semántica (firma .colony) → vector de dirección`, y
  recuperarlo por similitud con el prompt.

## 7. Siguientes pasos (en el otro equipo, con los bundles de M0)

1. Router M0 con especialistas por tarea frente a la pila 12n y al vector conjunto, en test completo con McNemar pareado.
2. Variante «vector como memoria»: sustituir cada especialista por su dirección constante y recuperarla con la firma del `.colony`.
3. Comparación con LoRA entrenado con los mismos datos.

## 8. Reproducción

```bash
cd /mnt/d/AntigravityWorkspace/neurosym-worlds-explorer && export PYTHONPATH=lib/python
PY=/home/camilo/.venv-colony-vllm/bin/python
STACK=runs/v2-joint-multidomain-6n-q15,runs/v2-joint-resume-teacher3b-6n-q15
$PY lib/python/colony_world/tools/gsm8k_standard_eval.py runs/gsm8k-standard --stack $STACK --tag stack12n
$PY lib/python/colony_world/tools/write_magnitude_probe.py runs/write-magnitude --stack $STACK
$PY lib/python/colony_world/tools/write_direction_probe.py runs/write-direction --stack $STACK
$PY lib/python/colony_world/tools/constant_direction_ablation.py runs/constant-direction --stack $STACK
$PY lib/python/colony_world/tools/constant_direction_transfer.py runs/constant-transfer --stack $STACK \
    --tasks C:500,svamp:300,arc_challenge:1172,arc_easy:2376,gsm8k_std:1319
$PY lib/python/colony_world/tools/caa_vectors.py runs/caa
$PY lib/python/colony_world/tools/caa_sweep.py runs/caa-sweep
$PY lib/python/colony_world/tools/caa_residual.py runs/caa-residual
# ampliación de fuerzas en la capa 24 (reutiliza caa_residual_diff_stack12n.pt copiado al directorio)
$PY lib/python/colony_world/tools/caa_residual.py runs/caa-residual-ext --layers 24 --top 1 --strengths1=0.2 --n1 6 \
    --strengths2=0.2,0.3,0.4,0.6 --n2 150
$PY lib/python/colony_world/tools/constant_direction_transfer.py runs/caa-residual --stack $STACK \
    --vectors runs/caa-residual/caa_residual_tuned_stack12n.pt \
    --tasks gsm8k:1319,C:500,svamp:300,arc_challenge:1172,arc_easy:2376,gsm8k_std:1319 \
    --variants constant --label caa_res --tag tuned \
    --ref-json runs/constant-transfer/constant_transfer_stack12n.json,runs/caa/constant_transfer_stack12n.json,runs/caa-sweep/constant_transfer_tuned.json
```

Cada herramienta documenta sus opciones con `--help`. `runs/` no se versiona; los JSON de resultados (con el vector de aciertos por
pregunta, que permite rehacer cualquier McNemar) y los vectores (`.pt`, < 250 KB cada uno) están copiados en
`resultados/vector-direccion-12n/`.
