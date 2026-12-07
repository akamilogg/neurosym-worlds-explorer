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

1. **Hito M0 · Router + Colonias Especialistas vs Stack Compartido:**
   - Entrenar colonias especialistas dedicadas (cada una con su 100 % de `layer_cap=1.0`, siempre con salvaguarda `C`) para `linear_cot`, `arc_challenge` (con `Qwen-1.5B`) y `gsm8k` (con `Phi-3.5` proyectado) y poner un router ligero delante.
   - **Criterio de éxito:** superar simultáneamente en el juez reservado al mejor stack compartido actual (`linear_cot ≥ 78%`, `arc_challenge ≥ 51.3%`, `gsm8k ≥ 25%`, `C ≥ 75%`) con latencia de router `< 2 ms`.
2. **Hito M1 · Puente Top-Down entre tokens (`L_{L-1}(t-1) → L_0(t)`) — ✅ VALIDADO Y ACTIVADO POR DEFECTO (07/12/2026):**
   - Implementado con adjunto exacto en tiempo inverso (`causal_bus_backward_credit`) y paridad exacta en `SinglePassColonyHook`, `MultiColonySinglePassHook` y `SurgicalColonyHook` (`49/49` tests).
   - Validación A/B pareada (`W = 8` mundos, mismos pools y semillas, `runs/v2-ab-top-down`):
     - **`linear_cot + C`**: media 8 mundos `d_lin` `2.8×` (`+8.88 → +24.62`, `7/8` mundos positivos, pico `82.7%`), campeón holdout `66.7% → 78.7%` (`TOT +74 → +94`), crédito en `L23` `2.6×`.
     - **`gsm8k + C` (`Phi-3.5` proyectado)**: media 8 mundos `d_TOT` `1.7×` (`+6.00 → +10.25`), campeón holdout `4×` (`TOT +5 → +20`, `gsm8k +2`, `C +18`), crédito en `L23` `+38%`.
   - Además reduce el estado recurrente por petición para vLLM de `384 B` a **`16 B`**. Queda como método por defecto (`ColonyConfig.top_down = True`, desactivable con `--no-top-down`).
3. **Hito M2 · Validación de escala en modelo mayor (`Qwen2.5-1.5B` o `3B` como huésped):**
   - Confirmar que el mismo pipeline sin cambios arquitectónicos transfiere la especialización a un huésped *open-weights* de tamaño de producción (`1.5B–7B`) donde las colonias operan sobre una base más fuerte.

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
