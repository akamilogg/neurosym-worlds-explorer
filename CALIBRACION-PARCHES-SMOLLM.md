# Calibración de granularidad de parches (`P_m`) en SmolLM2-135M

**Fecha:** 25/12/2026  
**Script:** [`lib/python/colony_world/tools/smol_patch_calibration.py`](lib/python/colony_world/tools/smol_patch_calibration.py)  
**Datos:** [`runs/smol-dream-phase1/patch_calibration/calibration_results.json`](runs/smol-dream-phase1/patch_calibration/calibration_results.json)

## 1. Pregunta

En `ProceduralColony` (`P_m = 32`), cada individuo actúa sobre un bloque contiguo de 32 neuronas MLP (`1.440` parches en `SmolLM2-135M`, `7.840` en `Qwen2.5-1.5B`) y emite **un único escalar de apagado** compartido por las 32 neuronas. Como las neuronas de un MLP son invariantes por permutación, un parche contiguo de 32 mezcla neuronas críticas y prescindibles.

Esta calibración mide en generación libre (`Modo B`, `max_new = 320`, `HELD_TEST = 96` preguntas inéditas incluyendo `16` de OpenBookQA 100 % OOD y verificador estricto de GSM8K) cuánto se degrada el modelo al apagar `10 %, 20 %, 30 %, 40 %` de neuronas según el tamaño de parche `P_m ∈ {32, 16, 8, 4, 1}` y un reagrupamiento no supervisado por similitud de columnas de `down_proj` (`p32_regroup_unsup`).

- **Saliencia sin fuga:** calculada estrictamente sobre `96` secuencias de `EVO` (`|u · ∂L/∂u|` con `L = (1 - cos_Qwen_13_26) + 0.5 · NLL`, `2.3 s`). Sin protección codificada de `L0` en los selectores aprendidos.
- **Controles aleatorios justos:** `rand_noL0_p32` y `rand_noL0_p1` (3 semillas cada uno) **protegiendo `L0`** para evitar colapsos triviales por capa 0.

## 2. Resultados en `HELD_TEST` (`96` preguntas inéditas, `max_new = 320`)

**Línea base `0 %` apagado:** `sim_self = 0.8511`, `cb_contrast = +0.0423`, `ended = 77 %`, `rep4 = 0.260`, `GSM8K estricto = 4/48`, `OpenBookQA OOD ended = 94 %`.

| Dosis | Variante | `sim_self` | `cb_contrast` | `ended` (EOS) | `rep4` ↓ | `GSM8K` | `OOD OB ended` |
|---:|---|---:|---:|---:|---:|---:|---:|
| **10 %** | `learned_p32` | `0.8412` | `+0.0348` | `83 %` | `0.301` | `1/48` | `94 %` |
| | `learned_p16` | `0.8437` | `+0.0361` | `65 %` | `0.339` | `0/48` | `88 %` |
| | `learned_p8` | `0.8442` | `+0.0370` | `79 %` | `0.292` | `1/48` | `94 %` |
| | `learned_p4` | `0.8476` | `+0.0388` | `83 %` | `0.271` | `3/48` | `100 %` |
| | **`learned_p1`** | **`0.8487`** | **`+0.0401`** | `76 %` | **`0.258`** | `2/48` | `94 %` |
| | `p32_regroup_unsup` | `0.8406` | `+0.0345` | `66 %` | `0.347` | `0/48` | `75 %` |
| | `rand_noL0_p32` (3s) | `0.8370` | `+0.0328` | `51 %` | `0.390` | `1.0/48` | `62 %` |
| | `rand_noL0_p1` (3s) | `0.8311` | `+0.0316` | `53 %` | `0.375` | `0.0/48` | `83 %` |
| **20 %** | `learned_p32` | `0.8097` | `+0.0241` | `23 %` | `0.614` | `0/48` | `44 %` |
| | `learned_p16` | `0.8218` | `+0.0263` | `41 %` | `0.508` | `0/48` | `81 %` |
| | `learned_p8` | `0.8289` | `+0.0286` | `46 %` | `0.472` | `1/48` | `62 %` |
| | `learned_p4` | `0.8376` | `+0.0324` | `65 %` | `0.330` | **`2/48`** | **`100 %`** |
| | **`learned_p1`** | **`0.8430`** | **`+0.0343`** | **`71 %`** | **`0.314`** | `1/48` | `88 %` |
| | `p32_regroup_unsup` | `0.8254` | `+0.0285` | `34 %` | `0.513` | `0/48` | `56 %` |
| | `rand_noL0_p32` (3s) | `0.8143` | `+0.0237` | `18 %` | `0.552` | `0.0/48` | `33 %` |
| | `rand_noL0_p1` (3s) | `0.8062` | `+0.0223` | `15 %` | `0.622` | `0.0/48` | `29 %` |
| **30 %** | `learned_p32` | `0.7816` | `+0.0157` | `3 %` | `0.802` | `0/48` | `0 %` |
| | `learned_p16` | `0.7912` | `+0.0173` | `6 %` | `0.753` | `0/48` | `6 %` |
| | `learned_p8` | `0.8150` | `+0.0228` | `29 %` | `0.576` | `0/48` | `69 %` |
| | `learned_p4` | `0.8211` | `+0.0257` | `42 %` | `0.510` | `1/48` | `88 %` |
| | **`learned_p1`** | **`0.8375`** | **`+0.0321`** | **`56 %`** | **`0.384`** | **`2/48`** | `75 %` |
| | `p32_regroup_unsup` | `0.7913` | `+0.0157` | `5 %` | `0.752` | `0/48` | `6 %` |
| | `rand_noL0_p32` (3s) | `0.7818` | `+0.0164` | `3 %` | `0.720` | `0.0/48` | `8 %` |
| | `rand_noL0_p1` (3s) | `0.7733` | `+0.0140` | `9 %` | `0.738` | `0.0/48` | `19 %` |
| **40 %** | `learned_p32` | `0.7678` | `+0.0109` | `2 %` | `0.839` | `0/48` | `6 %` |
| | `learned_p16` | `0.7704` | `+0.0106` | `1 %` | `0.864` | `0/48` | `0 %` |
| | `learned_p8` | `0.7861` | `+0.0144` | `1 %` | `0.831` | `0/48` | `0 %` |
| | `learned_p4` | `0.8074` | `+0.0201` | `20 %` | `0.655` | `0/48` | `25 %` |
| | **`learned_p1`** | **`0.8285`** | **`+0.0287`** | **`47 %`** | **`0.463`** | **`1/48`** | **`88 %`** |
| | `p32_regroup_unsup` | `0.7715` | `+0.0096` | `1 %` | `0.868` | `0/48` | `0 %` |
| | `rand_noL0_p32` (3s) | `0.7391` | `+0.0052` | `0 %` | `0.866` | `0.0/48` | `0 %` |
| | `rand_noL0_p1` (3s) | `0.7522` | `+0.0081` | `0 %` | `0.814` | `0.0/48` | `0 %` |

## 3. Conclusiones y decisión de arquitectura

1. **`P_m = 32` escalar colapsa a partir del 20 %:** al 20 % ya cae casi al nivel del azar (`ended = 23 %` vs `18 %` azar, `sim = 0.8097` vs `0.8143`), y al 30 % está completamente muerto (`3 %`). Eso explica directamente por qué el run anterior (`hybrid_push_off`) se estancó en `15 %` de apagado: no era un límite del modelo, sino del tamaño de parche contiguo de 32 neuronas con un único escalar.
2. **La ganancia es monótona hasta `P_m = 1` (neurona individual):**
   - Al **20 %**, bajar de `P_m = 32 → 4 → 1` lleva `ended` de `23 % → 65 % → 71 %` (azar `15 %`) y `sim_self` de `0.8097 → 0.8376 → 0.8430`.
   - Al **30 %**, `P_m = 1` mantiene `ended = 56 %` y `sim = 0.8375` frente a `3 %` de `P_m = 32` y `9 %` del azar.
   - Al **40 %**, solo `P_m = 1` sigue generando limpio (`ended = 47 %`, `OOD OpenBookQA = 88 %`, `cb = +0.0287`) mientras todos los demás (`P_m ≥ 8` y azar) están al `0–2 %`.
3. **El reagrupamiento estático por pesos (`p32_regroup_unsup`) no basta:** mejora algo al 20 % (`34 %` vs `23 %`), pero colapsa igual al 30 % (`5 %`). La importancia funcional de cada neurona depende del cómputo en tráfico, no solo de la geometría estática de `W_down`.
4. **Decisión documentada para `ProceduralColony` (desacoplar cobertura y granularidad de apagado):**
   - **Mantener la ventana espacial de cobertura en `32` neuronas por individuo** (así `N = 4.096` sigue cubriendo el `90 %` de `SmolLM2` y conserva el ancho `32` nativo de Triton).
   - **Cambiar la salida de apagado del individuo de 1 escalar a un vector de `32` puertas por neurona (`o_i ∈ [0, 1]^32`)** generado al vuelo desde su propio código `code` de 24 dimensiones y la base compartida (igual que ya genera su vector de escritura `d_i ∈ R^32`).
   - Resultado: **cobertura de parche 32 + velocidad Triton 32-wide + resolución efectiva de apagado `P_m_eff = 1` neurona**, sin necesidad de multiplicar ×32 el número de individuos ni de imponer sesgos por capas enteras.
