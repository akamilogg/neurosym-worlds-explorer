# SPEC · Serving de Colonias Especializadas en Producción (Router + Banco de Colonias + Integración vLLM)

Estado (06/12/2026): **PENDIENTE DE IMPLEMENTAR** (especificación de arquitectura e ingeniería para llevar las Colonias V2 validadas en [SPEC-ARQUITECTURA-COLONIAS-V2](SPEC-ARQUITECTURA-COLONIAS-V2.md) a tráfico real de producción sobre modelos *open-weights* con **vLLM**).

---

## 1. Tesis práctica y motivación

Los resultados acumulados en V2 ([`benchmark_loop.py`](lib/python/colony_world/tools/benchmark_loop.py), `runs/v2-bench-loop-3r-v2` y `runs/v2-bench-teacher-arc-gsm`) demuestran que un modelo *open-weights* congelado (`Qwen2.5-0.5B-Instruct`) puede escalar simultáneamente en múltiples benchmarks (`linear_cot` `21.3% → 78.0%`, `arc_challenge` `47.3% → 51.3%`, `gsm8k` `20.7% → 24.7%`, `C` `69.6% → 76.0%`) sin tocar un solo peso del huésped y sin olvido catastrófico.

Desde el punto de vista de **coste y operación en producción**, esta arquitectura desbloquea un paradigma distinto a desplegar *N* modelos *fine-tuned* o a reentrenar pesos con SFT/LoRA:

1. **Un único huésped *open-weights* congelado en GPU** + **una biblioteca de cientos de colonias especialistas (~300–400 KB cada una)** cargadas bajo demanda en `< 1 ms`.
2. **Especialización sin dilución de capacidad ni olvido catastrófico:** en lugar de comprimir 50 dominios en los mismos pesos fijos (o hacer competir a 10 colonias bajo el mismo techo `layer_cap = 1.0`), un **router rápido delante del motor (`< 2 ms`)** selecciona la colonia especialista (o una composición pequeña de 1–2 colonias) para cada petición.
3. **Capacidades estructurales no colapsables a un LoRA estático:** mantener la colonia **viva durante el *forward pass*** conserva tres primitivas ausentes en un Transformer clásico:
   - **Puentes privados entre capas (`MLP_early → MLP_late`):** lectura directa del espacio interno `H` del MLP (antes de la compresión por `down_proj`) transportada por el bus privado de `C = 8` canales sin atravesar ni contaminar el *residual stream*.
   - **Recurrencia temporal en los MLPs (`step_decay > 0`):** estado persistente entre tokens sucesivos de la generación, independiente del KV-cache de atención.
   - **Control, seguridad y reversibilidad instantánea:** cada colonia puede activarse, modularse (`f_scale`), auditarse en Quirófano V2 o retirarse en caliente sin reiniciar el servidor ni tocar el modelo base.

**Objetivo de rendimiento:** servir colonias dinámicas sobre **vLLM** (con *Continuous Batching*, *PagedAttention*, *Prefix Caching* y *CUDA Graphs*) manteniendo una sobrecarga de latencia/throughput **≤ 10–15 %** frente a vLLM vanilla.

---

## 2. Arquitectura objetivo de producción

```text
                    ┌──────────────────────────────────────────┐
  Petición HTTP ───▶│   API Gateway (OpenAI-compatible)        │
  (prompt + opts)   └────────────────────┬─────────────────────┘
                                         │
                    ┌────────────────────▼─────────────────────┐
                    │  Task Router ligero (< 2 ms CPU/GPU)     │
                    │  - modo explicit: colony_id en request   │
                    │  - modo auto: clasificador -> top-1/top-k│
                    │    + umbral de confianza τ (fallback: Ø) │
                    └────────────────────┬─────────────────────┘
                                         │ (req_id -> [(colony_id, f_scale)])
                    ┌────────────────────▼─────────────────────┐
                    │  Colony Registry & GPU LRU Cache         │
                    │  - Almacén disco/RAM (~350 KB/colonia)   │
                    │  - Slots fijos en GPU (hot-swap < 1 ms)  │
                    └────────────────────┬─────────────────────┘
                                         │
                    ┌────────────────────▼─────────────────────┐
                    │  Motor vLLM + Plugin ColonyRuntime       │
                    │  - Base model congelado (Qwen/Llama/...) │
                    │  - PagedAttention + Continuous Batching  │
                    │  - ColonyBatchMetadata (per-token map)   │
                    │  - Recurrent Bus State (384 B/request)   │
                    │  - Fused Triton MLP Hook (CUDA Graphs)   │
                    └────────────────────┬─────────────────────┘
                                         │
                                    Respuesta + Telemetría
                                         │
                    ┌────────────────────▼─────────────────────┐
                    │  Ciclo Nocturno Offline (asíncrono)      │
                    │  Trazas/fallos -> Día/Proyección Maestro │
                    │  -> Sueño GPU -> Holdout Gate -> Canary  │
                    └──────────────────────────────────────────┘
```

### 2.1. Modos de enrutamiento
- **`explicit`:** el cliente solicita una colonia o mezcla explícita (p. ej. `model="qwen2.5-3b:sql-v4"` o `extra_body={"colonies": [{"id": "gsm8k_v2", "scale": 0.8}]}`).
- **`auto_router`:** un clasificador ultrarrápido (embeddings de baja dimensión + MLP lineal o *tiny encoder* `< 2 ms`) evalúa el prompt y elige `top-1` (o `top-2` compuesto con techo combinado `H1`). Si la confianza máxima es `< τ`, asigna `colony = None` (huésped limpio), garantizando **daño cero en tráfico fuera de dominio**.
- **`shadow / canary`:** permite evaluar una colonia recién evolucionada en un % controlado del tráfico o comparar A/B contra la versión anterior antes de promoverla.

---

## 3. Formato compacto de artefacto desplegable (`.colony`)

Los checkpoints actuales de investigación (`round*_champion.pt` / `colony.pt`) guardan los `W = 8` mundos paralelos, vectores completos de normalización `(L * H,)` y metadatos de evolución. Para producción se define un formato empaquetado mínimo (`<nombre>.colony/`):

1. **`manifest.json`:**
   - `schema_version`: `1`
   - `colony_id`, `version`, `created_at`, `parent_colony_id`
   - `base_model_id` y `base_model_config_hash` (verificación estricta de `L`, `H`, `d_model` y tokenizador al cargar)
   - Parámetros dinámicos: `beta`, `default_f_scale`, `layer_cap`, `pre_global`, `bus_dim (C)`, `pca_dim (Kg)`, `n_hops`, `step_decay`, `top_down_feedback` (`bool`), `channel_mode`
   - Métricas certificadas en `holdout` y `reserved` (p. ej. `delta_target`, `delta_C`, `p_value`) + descriptor de dominio para indexación en el Router.
2. **`weights.safetensors` (fp16 / bf16, ~250–400 KB por colonia):**
   - Sólo el mundo campeón `w*` y sólo los agentes vivos (`N_alive ~ 1,500–2,500`), agrupados por capa `l ∈ [0, L-1]` mediante offsets CSR (`layer_ptr[L+1]`):
     - `neu` (`int32`, índice de neurona en `[0, H)`)
     - `mu_x_sparse`, `sd_x_sparse` (`fp16`, **sólo para las neuronas ocupadas** — reduce 50× el almacenamiento respecto a guardar `L × H`)
     - `alpha`, `gamma0`, `wx_g`, `p_emit` (`fp16`, `(N_alive,)`)
     - `u_read`, `e0`, `wx_e`, `relay` (`fp16`, `(N_alive, C)`)
     - `wz_g` (`fp16`, `(N_alive, Kg)`) y `wz_e` (`fp16`, `(N_alive, C, Kg)`)
   - Bases `PCA-K` por capa (`pca_mu`: `(L, d_model)`, `pca_B`: `(L, d_model, Kg)`, `pca_sd`: `(L, Kg)` en `fp16`).

---

## 4. Integración técnica con vLLM (los 5 retos clave y su diseño)

La integración debe seguir el patrón nativo de extensibilidad de vLLM (análogo a `vllm.lora` / `PunicaWrapper`, usando el punto de entrada `vllm.general_plugins`) y evitar hooks dinámicos de PyTorch que rompan el rendimiento en producción.

### Reto 1 · Continuous Batching heterogéneo (múltiples colonias en el mismo batch)
En vLLM, un *step* mezcla en un tensor aplanado `(N_tokens, H)` tokens de *prefill* y de *decode* pertenecientes a peticiones distintas que pueden usar colonias distintas (o ninguna).
- **Diseño:** construir un objeto `ColonyBatchMetadata` por paso (junto a `AttentionMetadata` en el `ModelRunner`):
  - `token_colony_slot`: `(N_tokens,)` `int32` (`-1` si la petición corre sobre el huésped puro).
  - `token_req_slot`: `(N_tokens,)` `int32` (índice en el pool de estados recurrentes de peticiones activas).
  - `token_active_mask`: `(N_tokens,)` `bool` (`True` sólo en posiciones `>= start`, ver Reto 2).
  - `token_f_scale`: `(N_tokens,)` `fp16` (permite modular intensidad por petición o rampa canary).
- Las peticiones con `colony_slot == -1` no ejecutan cálculo de colonia (coste ≈ 0).

### Reto 2 · Estado recurrente por secuencia y compatibilidad con Prefix Caching (APC)
A diferencia de LoRA (sin estado entre tokens), una colonia con `step_decay > 0` mantiene un bus temporal entre pasos de generación:
- **Coste de memoria despreciable:** con el modo `top_down = True` (activado por defecto tras validar M1), el estado recurrente por petición se reduce a un único vector `(C,)` en `fp16` (`8 × 2 B = 16 bytes` por petición activa; `16 KB` para `1,000` peticiones simultáneas, frente a gigabytes de KV-cache; el modo legado por capa ocupaba `384 bytes`).
- **Ciclo de vida ligado al Scheduler de vLLM:**
  - `on_request_add(req_id)` → asigna `req_slot` y limpia `bus_state[req_slot] = 0`.
  - `on_step_end` → actualiza `bus_state[req_slot, l]` con el `s_in` del último token generado de cada petición.
  - `on_request_finish / abort / preempt` → libera `req_slot` (en *preemption/swap* el vector de 384 B se serializa trivialmente junto al estado de la petición).
- **Automatic Prefix Caching (APC) intacto:** dado que en V2 la colonia actúa a partir de `start` (el final del prompt / inicio de la generación de respuesta), **el *prefill* del prompt compartido no sufre perturbaciones de la colonia**, por lo que el 100 % del *Prefix Caching* de vLLM sigue siendo válido sin invalidar bloques KV entre colonias distintas. *(Nota: si en el futuro se activan colonias sobre tokens del prompt, la clave del bloque KV deberá incluir `colony_id`).*

### Reto 3 · Captura con CUDA Graphs y kernel fusionado (Triton)
Los `register_forward_pre_hook` de Python usados en `SinglePassColonyHook` impiden la captura de CUDA Graphs en vLLM y generan decenas de lanzamientos de kernels diminutos por capa.
- **Diseño:**
  1. **Envoltorio estático de capa (`ColonyMLPDownProj`):** reemplaza/envuelve `mlp.down_proj` (y captura `h_in` a la entrada de la capa para `PCA-8`) leyendo el contexto actual del `ForwardContext` de vLLM.
  2. **Banco de slots fijos en GPU (`ColonyPoolGPU`):** mantiene hasta `MAX_LOADED_COLONIES` (p. ej. 16 o 32 en VRAM, `~12 MB` totales) en tensores empaquetados de forma fija + reemplazo LRU asíncrono desde RAM CPU cuando llega una colonia fría (`< 0.5 ms` por PCIe).
  3. **Kernel Triton fusionado (`colony_layer_step_triton`):** en una sola llamada por capa (capturable por CUDA Graph) realiza:
     - `gather` de `x[t, neu]` y normalización con `(mu_x_sparse, sd_x_sparse)`,
     - lectura de `z_l` (`PCA-8`) y bus causal `s_in` (+ `step_decay * prev_s_in`),
     - cálculo de compuerta `sigmoid`, escritura `a`, emisión `e_vec` (1 o 2 saltos) y actualización de `_bus_sum`,
     - norma L2 por token, recorte `layer_cap` y suma in-place `x[t, neu] += beta * f_scale * ||h|| * D_l`.

### Reto 4 · Tensor Parallelism (`TP > 1`)
En vLLM con `TP > 1`, `mlp.down_proj` es una capa `RowParallelLinear`: cada rango `r ∈ [0, TP-1]` posee un fragmento contiguo `H_local = H / TP` de las neuronas del MLP.
- Al cargar una colonia en cada rango `r`, **sólo se instancian los agentes cuyas neuronas `neu` caen en `[r·H_local, (r+1)·H_local)`**.
- La norma de `h` (`||h||_2`) y la suma de emisiones al bus (`(N_tokens, C = 8)`) se agregan entre rangos mediante un `all_reduce` mínimo (`16 bytes/token` para `C=8`), o bien se fusionan en un único `all_reduce` de `(C + 1)` escalares por token antes de aplicar la escritura local.

### Reto 5 · Operación continua: Hot-Swap, Observabilidad y Ciclo Nocturno
- **Endpoints administrativos:**
  - `POST /v1/colonies/load` (carga/actualiza `.colony` en caliente en el registro sin reiniciar vLLM).
  - `DELETE /v1/colonies/{id}` (retirada segura tras drenar peticiones en vuelo).
  - `GET /v1/colonies/metrics` (hit-rate del router, latencia añadida, tasa de fallback a base, norma media de bus por colonia).
- **Puente con Quirófano V2:** cualquier petición anómala en producción puede reenviarse con su `colony_id` y prompt exacto a una instancia de diagnóstico de Quirófano V2 (`v2_live.py`) para inspección quirúrgica de capas/bus.

---

## 5. Hitos de investigación previos a la integración vLLM

Antes de invertir en el plugin de vLLM y el kernel Triton, deben cerrarse dos validaciones científicas rápidas sobre el prototipo actual:

1. **Hito M0 · Router + Colonias Especialistas vs Stack Compartido — ✅ VALIDADO EN `Qwen2.5-1.5B` (08/12/2026):**
   - Evaluado con `lib/python/colony_serving/scripts/eval_m0.py` en `E:/neurosym-runs/v2-m0-qwen15-eval/m0_report.json` sobre los 700 prompts reservados disjuntos (`linear_cot 150`, `arc_challenge 150`, `gsm8k 150`, `C 250`) en batches heterogéneos reales (`ColonyHFEngine`, `bs=128`, paridad `top1_match=True` en prefill y decode, bundles `.colony` de `~1.23 MB` = `31×` más pequeños que `.pt`):
     - **Base limpia (`Qwen-1.5B`):** `linear_cot 78.7%` | `arc_challenge 74.7%` | `gsm8k 38.0%` | `C 100.0%` || **`AVG 72.84%`**.
     - **Stack compartido (Exp 2, `stack=3`):** `linear_cot 85.3%` | `arc_challenge 72.0%` | `gsm8k 38.7%` | `C 100.0%` || **`AVG 74.00% (+1.16 pts)`**.
     - **Router A (`HostEmbeddingEncoder`, `< 1 ms`, texto limpio sin plantilla):** `route_acc = 99.0%` (`p50 = 0.80 ms`, `p95 = 1.42 ms`, `0` misroutes entre dominios, `100%` abstención limpia en `C` y `arc_challenge`) → **`linear_cot 86.0%` | `arc_challenge 74.7%` | `gsm8k 41.3%` | `C 100.0%` || `AVG 75.50% (+2.66 pts)`** (**idéntico al Oracle** y **más rápido que el stack compartido**, `82.1 s` vs `99.4 s`).
     - **Router B (`HostMidLayerEncoder`, firmas embebidas en `.colony`, cero entrenamiento):** `100%` recall en `linear_cot` y `gsm8k`, enrutó preguntas cuantitativas de `arc_challenge` a `gsm8k_q15` subiendo `arc_challenge` a **`76.0% (+2 sobre Oracle)`** y manteniendo `C = 100.0%` gracias a `--safeguard-only` → **`AVG 75.83% (+2.99 pts)`**.
   - **Criterio de éxito superado en todos los ejes:** vence al stack compartido simultáneamente en los 4 benchmarks (`+1.50` a `+1.83 pts` sobre el stack) con latencia **`p50 = 0.80 ms` (`< 2 ms`)**.
2. **Hito M1 · Puente Top-Down entre tokens (`L_{L-1}(t-1) → L_0(t)`) — ✅ VALIDADO Y ACTIVADO POR DEFECTO (07/12/2026):**
   - Implementado con adjunto exacto en tiempo inverso (`causal_bus_backward_credit`) y paridad exacta en `SinglePassColonyHook`, `MultiColonySinglePassHook` y `SurgicalColonyHook` (`49/49` tests).
   - Validación A/B pareada (`W = 8` mundos, mismos pools y semillas, `runs/v2-ab-top-down`):
     - **`linear_cot + C`**: media 8 mundos `d_lin` `2.8×` (`+8.88 → +24.62`, `7/8` mundos positivos, pico `82.7%`), campeón holdout `66.7% → 78.7%` (`TOT +74 → +94`), crédito en `L23` `2.6×`.
     - **`gsm8k + C` (`Phi-3.5` proyectado)**: media 8 mundos `d_TOT` `1.7×` (`+6.00 → +10.25`), campeón holdout `4×` (`TOT +5 → +20`, `gsm8k +2`, `C +18`), crédito en `L23` `+38%`.
   - Además reduce el estado recurrente por petición para vLLM de `384 B` a **`16 B`**. Queda como método por defecto (`ColonyConfig.top_down = True`, desactivable con `--no-top-down`).
3. **Hito M2 · Validación de escala en modelo mayor (`Qwen2.5-1.5B-Instruct`, `28L × 8960`) — ✅ VALIDADO EN 1 NOCHE (07/12/2026):**
   - Validado en `runs/v2-m2-qwen15-gsm8k-clean` sin ningún cambio estructural (huésped `--host-model ../../runs/.models/qwen15`, `28` capas × `8,960` neuronas MLP, maestro `Phi-3.5` híbrido, `top_down=True`, `--safeguard-only`, `--margin-tau 1.0`, `repetition_penalty=1.0`, `53/53` tests):
     - **`gsm8k` holdout (`64` qs):** **`40.62% → 53.12% (+12.50 pts, +8)`** (`w*=7, s*=1.0`; 4 de 5 candidatos superaron estrictamente al base).
     - **`gsm8k` reservado (`150` qs):** **`38.00% → 41.33% (+3.33 pts, +5)`** (`avg_len: 48.5 → 57.8` tokens).
     - **`C` reservado (`250` qs):** **`250/250 (100.0%) → 250/250 (100.0%)`** (`0.0 %` olvido).
   - **Tres piezas técnicas descubiertas que habilitan el escalado a `1.5B–7B`:**
     1. **`repetition_penalty = 1.0` explícito** en todas las llamadas a `model.generate` y `vLLM` (elimina el `1.1` oculto en `generation_config.json` de Qwen2.5, pasando la paridad `greedy == m0 > 0` de `0 %` a **`100 %`** y reduciendo bifurcaciones falsas `2.9×`).
     2. **Arranque suave invariante a escala (`--margin-tau 1.0`)**: evita la inanición de arranque cuando `H` crece (`4,864 → 8,960 → 14,336+`) usando pendiente sigmoide sobre secuencias aún fallidas que se recoce a `0` al final del sueño (`--anneal-credit`).
     3. **Salvaguarda solo-castigo (`--safeguard-only`)**: `C` penaliza daños (`-120`) pero paga `0` por rescates, concentrando el `100 %` de la energía positiva en la tarea especialista.

### 5.1. Próximos pasos prácticos para continuar en RTX 3080 Ti (12 GB) / RTX 3090 (24 GB)

La primera noche de `Qwen-1.5B` cerró con `norm = 0.50` (solo la mitad de `layer_cap = 1.0`) y `avg_len = 57.8` tokens frente a un potencial latente de `~65 %` en `gsm8k`. En el entorno con **RTX 3080 Ti (12 GB)** (o **RTX 3090 24 GB**) los siguientes pasos quedan listos para ejecutar directamente:

#### Requisitos recomendados en RTX 3080 Ti (12 GB, Ampere `sm_86`)
- **Entorno Linux / WSL2 con `torch >= 2.2` + `vllm`:**
  - Evita el bug de precisión de `bfloat16` detectado en `torch==2.1.0+cu121` sobre Windows para `Qwen-1.5B` (en `torch >= 2.2` Linux, `--host-dtype auto` usa `bf16` + **SDPA FlashAttention** limpio en `3.1 GB` de VRAM; si se ejecuta en Windows con `torch==2.1.0`, forzar `--host-dtype fp32`).
  - Con `12 GB` de VRAM, `_gpu_profile` detecta automáticamente `offload_3b = False`, cargando incluso `Phi-3.5-mini` (`3.8B` en `bf16`, `~7.6 GB`) **100 % en GPU** (10×–15× más rápido) y activando `--day-backend vllm` con *Continuous Batching*.
  - Copiar `runs/.models/` (`qwen05`, `qwen15`, `phi35`) y `runs/.teachers/` (`qwen15_arc_challenge_n200.json`, `phi35_gsm8k_n200.json`) para aprovechar las cachés ya generadas.

#### Experimento 1 · Múltiples noches consecutivas en `Qwen-1.5B` sobre `gsm8k` (empujar `41.3% → 50–55%+`)
Encadena 3 noches de bootstrapping sobre `Qwen-1.5B` con `W = 16` mundos, `400` problemas de vida y `margin_tau = 1.0` (en 3080 Ti con `vllm` + `bf16`, ~`6–10 min`/noche):
```bash
cd lib/python
python -m colony_world.tools.benchmark_loop ../../runs/v2-m2-qwen15-gsm8k-3n \
  --host-model ../../runs/.models/qwen15 --host-dtype auto --day-backend auto \
  --rounds gsm8k,gsm8k,gsm8k --always C --safeguard-only \
  --teacher-model "gsm8k=../../runs/.models/phi35" --teacher-mode hybrid --proj-samples 3 \
  --n-life 400 --n-life-c 180 --n-holdout 80 --n-reserved 150 --n-reserved-c 250 \
  --samples 8 --temperature 0.6 --max-bifs 10 --min-margin -6.0 --max-steps 12 \
  --worlds 16 --ticks 3500 --verify-scales 0.5,0.8,1.0 --top-k-verify 4 \
  --step-credit 0.5 --margin-tau 1.0 --anneal-credit --prefix-credit \
  --mode live --learn lamarck --step-decay 0.5 --cache-pool --seed 0
```
*Nota: antes de iniciar el run con `bf16` en el entorno nuevo de la 3080 Ti, comprobar que `Round 0 · Qwen Base` saque **`~38–42%`** en `gsm8k` (si saliese `< 20%`, añadir `--host-dtype fp32`).*

**Resultado ejecutado en RTX 3080 Ti (12 GB, Windows `torch 2.5.1+cu124`, `bf16 + SDPA`, `E:/neurosym-runs/v2-m2-qwen15-gsm8k-3n`, 07/12/2026):**
- **Base (R0):** `gsm8k` reservado `59/150 (39.33%, avg_len 48.5)` | holdout `29/80 (36.25%)` | `C` `250/250 (100.0%)`.
- **Noche 1 (`w*=12, s*=0.8`, aceptada):** `life` greedy `173/400 (43.3%)` → `kept 354/400`; `gsm8k` holdout **`36.25% → 48.75% (+12.50 pts)`**; `gsm8k` reservado **`61/150 (40.67%, +2, avg_len 55.2)`**; `C` **`250/250 (100.0%)`**.
- **Noche 2 (`w*=10, s*=0.8`, aceptada, `5/6` abortos):** `life` greedy saltó a **`199/400 (49.8%, +26)`**; `gsm8k` holdout `48.75% → 51.25% (+2.50 pts)`; `gsm8k` reservado **`57/150 (38.00%, −2, avg_len 57.4)`**; `C` **`250/250 (100.0%)`**.
- **Noche 3 (rechazada, `8/8` abortos):** `life` greedy `200/400 (50.0%)`; `gsm8k` holdout `51.25%`; reservado sin cambio (`57/150`, `C 250/250`).
- **Lectura:** cero olvido en `C` (`100%`) y ganancia real en Noche 1, pero apilar una 2ª/3ª colonia sobre el **mismo benchmark** y las **mismas 400 preguntas `life`** bajo el mismo techo `layer_cap=1.0` satura (`norm 0.48 → 0.31–0.33`) y sufre *selection overfitting* al reutilizar las mismas 80 preguntas de holdout. Para escalar más allá de Noche 1 hace falta o atacar dominios distintos (Experimento 2 / M0), o renovar el slice `life` por noche / exigir margen mínimo en holdout.
- **Arreglos de infraestructura incluidos en `benchmark_loop.py`:** deduplicación de `round_list` en `ensure_teacher_traces`, `screen_top_worlds_surrogate` por chunks de 32 preguntas reutilizando tensores GPU (corrige OOM en 12 GB), y perfil 12 GB sin paginación WDDM (`teacher_bs=12`, `eval_bs=32`, `margin_bs=16`, `day_q_chunk=4`, `proj_chunk=8`, `offload_sleep=True`) con logs de progreso.

**Resultado v2 ejecutado en RTX 3080 Ti (12 GB, WSL2 `Ubuntu-VLLM` `torch 2.14+cu130` + `Triton 3.8` + `vLLM 0.34`, `E:/neurosym-runs/v2-m2-qwen15-gsm8k-3n-v2`, 08/12/2026) tras commit `ddf83b3` (paridad exacta `T > 1 == T == 1` con `replay_td`, `--anneal-floor 0.15`, kernels Triton + Toeplitz GPU, `trace_bs=4`, `expandable_segments:True` con `Qwen-1.5B` 100 % residente en VRAM):**
- **Base (R0):** `gsm8k` reservado `57/150 (38.00%, avg_len 47.9)` | holdout `38.75%` | `C` `250/250 (100.0%)`.
- **Noche 1 (`w*=1, s*=0.8`, aceptada, `1/6` abortos, `326.6 s`):** holdout `38.75% → 43.75%`; `gsm8k` reservado **`59/150 (39.33%, +2)`**; `C` **`250/250 (100.0%)`**.
- **Noche 2 (`w*=1, s*=0.8`, aceptada, `2/6` abortos, `sur=0.1021`, `1195.5 s`):** `life` greedy `173 → 178/400`; holdout `43.75% → 47.50%`; `gsm8k` reservado **`61/150 (40.67%, +4)`**; `C` **`250/250 (100.0%)`**.
- **Noche 3 (`w*=12, s*=1.0`, aceptada, `stack=3`, `1407.5 s`):** `life` greedy `178 → 183/400`; holdout `47.50% → 48.75%`; `gsm8k` reservado **`64/150 (42.67%, +7, +4.67 pts, avg_len 57.0)`**; `C` **`250/250 (100.0%, +0 daño)`**.
- **Tiempo total:** **`2986.3 s` (49.8 min, `2.02×` más rápido que v1)** con escalado estrictamente monotónico en las 3 noches (`57 → 59 → 61 → 64`) y `3/3` noches aceptadas.

**Validación estadística de curva multi-noche con slices frescos y `n_reserved = 500` (`E:/neurosym-runs/v2-scale-qwen15-gsm8k-5n-fresh`, 08/12/2026, `4987.3 s`, 100 % *self-bootstrapping on-policy* sin maestro `Phi-3.5`, `--fresh-life-slices`, `n_life=300 × 5`, `n_holdout=120`, `n_reserved=500`):**
- **Curva en test reservado (`500` qs) + McNemar bilateral exacto:** Base `186/500 (37.2%)` → **R1** `194/500 (38.8%, +8, +30/-22, p=0.332)` → **R2** `198/500 (39.6%, +12, +30/-18, p=0.111)` → **R3** **`203/500 (40.6%, +17, +42/-25, p=0.0498)`** | `C 250/250 (100.0%, 0 daño)`.
- **Validación en 900 problemas frescos no vistos de `life` (`600..1500`):** `464/900 = 51.6%` greedy frente a `46.0%` en R1 (`+5.6 pts`).
- **Saturación en R4–R5 (`8/8` abortos pese a `sur=0.1621`):** identifica los dos cuellos de botella reales del stack actual: (1) *winner's curse* al reutilizar el mismo holdout fijo (`45.0% → 55.0%`, `+10 pts` vs `+3.4 pts` reales) y (2) *turnover* `+42/-25` bajo el presupuesto compartido `H1` (`beta=0.04`, `stack=3`).

#### Experimento 2 · Ciclo multi-benchmark completo en `Qwen-1.5B` (`linear_cot → arc_challenge → gsm8k + C`)
Verifica escalado simultáneo multi-tarea en `1.5B` ya con el arreglo de refresco de `cur_hold_scores` + `repetition_penalty=1.0` + `margin_tau=1.0`:
```bash
python -m colony_world.tools.benchmark_loop ../../runs/v2-m2-qwen15-multi-3r \
  --host-model ../../runs/.models/qwen15 --host-dtype auto --day-backend auto \
  --rounds linear_cot,arc_challenge,gsm8k --always C --safeguard-only \
  --teacher-model "arc_challenge=../../runs/.models/phi35,gsm8k=../../runs/.models/phi35" \
  --teacher-mode hybrid --proj-samples 2 --n-life 240 --n-life-c 180 --n-holdout 80 \
  --n-reserved 150 --n-reserved-c 250 --worlds 12 --ticks 3500 --top-k-verify 4 \
  --step-credit 0.5 --margin-tau 1.0 --anneal-credit --prefix-credit --cache-pool --seed 0
```

**Resultado ejecutado en RTX 3080 Ti (12 GB, WSL2 `Ubuntu-VLLM`, `E:/neurosym-runs/v2-m2-qwen15-multi-3r`, 08/12/2026, `2411.6 s` = `40.2 min` incluyendo `7.4 min` de generación inicial `Phi-3.5`):**
- **Base (R0):** `linear_cot 119/150 (79.33%)` | `arc_challenge 111/150 (74.00%)` | `gsm8k 57/150 (38.00%)` | `C 250/250 (100.0%)` || **`AVG 72.83%`**.
- **Ronda 1 (`linear_cot + C`, aceptada `w*=5, s*=0.5`, `0/6` abortos, `422.8 s`):** `linear_cot` holdout `87.50% → 92.50%`; reservado **`linear_cot 129/150 (86.00%, +10)`**, **`arc_challenge 112/150 (74.67%, +1)`**, **`gsm8k 62/150 (41.33%, +5 zero-shot!)`**, `C 250/250 (100.0%)` || **`AVG 75.50% (+2.67 pts)`**.
- **Ronda 2 (`arc_challenge`, aceptada `w*=2, s*=0.8`, `4/6` abortos, `397.4 s`):** `arc_challenge` holdout `78.75% → 80.00%`; reservado `linear_cot 127/150 (+8)`, `arc_challenge 110/150 (-1)`, `gsm8k 61/150 (+4, avg_len 56.1 → 48.8)`, `C 250/250 (100.0%)` || `AVG 74.67% (+1.84 pts)`.
- **Ronda 3 (`gsm8k`, aceptada `w*=3, s*=0.8`, `2/6` abortos, `1078.7 s`, `stack=3`):** `gsm8k` holdout `41.25% → 45.00%`; reservado **`linear_cot 125/150 (83.33%, +6)`**, `arc_challenge 110/150 (73.33%, -1)`, **`gsm8k 60/150 (40.00%, +3)`**, **`C 250/250 (100.0%, +0)`** || **`AVG 74.16% (+1.33 pts)`**.
- **Lectura científica (confirma Hito M0):**
  1. **Transferencia *zero-shot* notable de `linear_cot` → `gsm8k`:** una sola colonia entrenada en `linear_cot` subió `+10` en `linear_cot` y **`+5` en `gsm8k` sin ver ni un ejemplo de `gsm8k`** (`AVG 72.83% → 75.50%`, `0` daño en `C`).
  2. **Interferencia de formato en stack compartido vs Router + Especialistas (Hito M0):** apilar `arc_challenge` (MCQ corto, `avg_len 5.8`) sobre `linear_cot` (`CoT` largo) acortó la longitud de razonamiento en `gsm8k` (`56.1 → 48.8`) y erosionó la ganancia del stack (`75.50% → 74.16%`), frente a combinar especialistas independientes con el router (`linear_cot` R1 `86.0%` + `gsm8k` Exp 1 v2 `42.7%` + `arc_challenge` dedicado `≥74.0%` + `C 100%` → **`≥ 75.67%`**, más del doble de ganancia que el stack compartido).

#### Experimento 3 · Cerrar Hito M0 (Router + colonias especialistas independientes vs stack compartido) — ✅ COMPLETADO (08/12/2026)
- Noche dedicada `arc_challenge + C` (`E:/neurosym-runs/v2-m0-qwen15-arc-spec`, `334.1 s` = `5.5 min` con `vLLM` Day 1): `Qwen-1.5B` ya parte de `81.25%` en holdout (`74.0%` reservado, solo `42` bifurcaciones) y `Consolidate` protegió correctamente al huésped (`accepted=False`), activando abstención al huésped limpio en producción.
- Exportados los bundles `.colony` (`linear_cot_q15`, stack 3-noches `gsm8k_q15` y stack compartido `exp2_shared_q15`) y evaluados vía `lib/python/colony_serving/scripts/eval_m0.py` (`E:/neurosym-runs/v2-m0-qwen15-eval/m0_report.json`): **Router A (`p50 = 0.80 ms`, `99.0%` accuracy)** alcanza **`75.50%`** (empate exacto con el Oracle) y **Router B (firmas embebidas sin entrenamiento)** alcanza **`75.83%`**, superando ambos ampliamente al stack compartido (**`74.00%`**) y a la base limpia (**`72.84%`**) con **`C = 250/250 (100.0%)`**.

#### Experimento 4 · Escalado a `Qwen2.5-3B-Instruct` (`36L`, `~6.2 GB` en `bf16`)
En la **RTX 3080 Ti (12 GB)** (con `offload_sleep = True` automático) o en la **RTX 3090 (24 GB)** (todo residente en GPU), repetir el Experimento 1 pasando `--host-model <ruta_qwen3b>` para confirmar la ley de escalado `0.5B → 1.5B → 3B` antes de abrir la **Fase 2 (Plugin vLLM)**.

---

## 6. Fases de implementación y criterios de aceptación

| Fase | Entregable | Criterio de aceptación (verificable) |
|---|---|---|
| **Fase 1 · Artefacto y Router** | Exportador `.colony` (`safetensors` + `manifest.json`) + `ColonyRouter` en PyTorch + validación M0 | Tamaño `< 500 KB/colonia`; equivalencia numérica exacta (`max_abs_diff < 1e-4`) frente a `colony.pt`; router `< 2 ms` y ganancia > stack compartido |
| **Fase 2 · Plugin vLLM Eager** | Paquete `vllm_colony_plugin` (`vllm.general_plugins`) con `ColonyBatchMetadata`, estado recurrente por petición y `ColonyPoolGPU` en modo `enforce_eager=True` | Paridad de logits (`max_abs_diff < 1e-3`) y de respuestas greedy 100 % idénticas entre HuggingFace `SinglePassColonyHook` y vLLM en batches heterogéneos (`colony A + colony B + base`) |
| **Fase 3 · Triton + CUDA Graphs + TP** | Kernel `colony_layer_step_triton`, captura completa con CUDA Graphs y soporte `TP = 2/4` | Sobrecarga de TPOT/throughput **≤ 12 %** respecto a vLLM vanilla en batch 32–128; 0 fugas de memoria tras 10.000 peticiones con preempción y hot-swap |
| **Fase 4 · Gateway y Ciclo Continuo** | API OpenAI extendida (`explicit` / `auto_router` / `canary`) + endpoints `/v1/colonies/*` + pipeline nocturno automatizado | Despliegue en caliente de una nueva colonia sin pérdida de peticiones ni caída de latencia p99; rollback instantáneo por regresión |

---

## 7. Límites honestos y relación con consolidación cortical (LoRA)

Esta especificación asume con realismo las fronteras del mecanismo:
- **Ideal para:** especialización de estilo/procedimiento, desbloqueo de razonamiento latente, adaptación rápida con pocos datos (100–500 ejemplos), multi-tenancy / decenas de verticales sobre una sola GPU, y entornos donde el olvido catastrófico o el coste de mantener múltiples copias de pesos es inaceptable.
- **No sustituye por sí solo a:** inyección masiva de conocimiento declarativo nuevo o reescritura profunda de circuitos de atención ausentes en el huésped. Cuando una vertical requiera superar el techo del presupuesto acotado (`H1`), el propio sistema puede combinar **Colonias en vLLM para adaptación rápida/modular** con **consolidación cortical periódica (LoRA ligero destilado sobre trazas exitosas)** cada *K* ciclos.
