# SPEC · Arquitectura de Colonias V3: Simbionte Epigenético Móvil, Retinas Enchufables, Puente Conceptual y Consolidación On-Policy

**Estado (16/12/2026):** **Implementada y verificada en vLLM (`46/46` tests en `test_colony_v3.py` + Modo 1 intacto)** sobre `Qwen2.5-1.5B-Instruct` y maestro `Qwen2.5-7B-Instruct-AWQ` en GPU local (RTX 4060 8 GB). **Hitos V3.1, V3.2 y V3.3 completados:** motor único vLLM con `Null-Expert MoE` (`141 MB`, 4 LoRAs + `Advantage Router`) y apilado vivo **Suelo-MoE + Techo-Colonia** verificados.

Esta especificación unifica todas las piezas validadas en la línea V3 para fijar el **norte arquitectónico**, los **contratos estables**, la **evidencia empírica** y la **hoja de ruta** sin perder foco ni romper lo que ya funciona en producción.

---

## 1. Objetivo y Principios Invariantes (North Star)

El objetivo del sistema es **elevar de forma general, medible y acumulativa la capacidad de un modelo *open-weights* pequeño** mediante una simbiosis en dos tiempos (**Día** = control adaptativo en vivo con una colonia ligera; **Noche** = calibración sensorial + consolidación *on-policy* en pesos), manteniendo simultáneamente el modo de eficiencia ya consolidado.

### 1.1. Coexistencia estricta de dos modos en producción
1. **Modo 1 (`efficiency` — BLOQUEADO / ESTABLE):**
   - Implementado según [SPEC-ARQUITECTURA-COLONIAS-V2](SPEC-ARQUITECTURA-COLONIAS-V2.md) y [SPEC-SERVING-COLONIAS-VLLM](SPEC-SERVING-COLONIAS-VLLM.md) (`v2_sparse_vector`).
   - Objetivo: máxima eficiencia / compresión de tokens a paridad o ligera mejora del huésped con sobrecarga mínima en vLLM.
   - **Invariante:** Ningún cambio de V3 puede degradar ni alterar Modo 1 (`tests.test_vector_serving` y `tests.test_colony_serving` deben pasar al 100 % en cada commit).
2. **Modo 2 (`capability` — Arquitectura V3, objeto de esta Spec):**
   - Objetivo: **romper el techo de capacidad del huésped** en razonamiento duro (matemáticas, código, ciencia/MCQ, dominios OOD) mediante detección temprana de descarrilamiento, rescate *on-policy* y consolidación iterativa del suelo `1.0×`.

### 1.2. Cinco invariantes no negociables de V3
1. **Cero etiquetas de dominio y cero regexes en inferencia:** la colonia decide exclusivamente a partir de activaciones internas y propiocepción del huésped.
2. **Daño cero en preguntas triviales / control `C`:** la colonia debe aprender a permanecer callada cuando el huésped acierta a la primera (`C = 250/250`, `0` disparos innecesarios).
3. **Desacoplamiento estricto Retina ↔ Cerebro ↔ Runtime vLLM:** toda retina implementa [`SensoryRetina`](lib/python/colony_world/v3/retina.py) y se registra en `RETINA_REGISTRY`. Cambiar de sensor (auto-contrastivo, maestro misma familia o puente *cross-family*) **no toca una sola línea** del cerebro móvil ni del servidor vLLM.
4. **Consolidación estrictamente *on-policy* del huésped:** para subir los pesos del modelo pequeño (`E3`), solo se entrenan trazas generadas **por el propio huésped en su propia distribución de tokens** (nunca texto copiado *off-policy* de un modelo grande). El mecanismo que rescató la traza es agnóstico: valen rescates de `E1-Self`, de trasplante *cold-start* o del puente conceptual.
5. **Evaluación ciega y falsable:** splits de entrenamiento/prueba estrictamente disjuntos y deduplicados, control `C` siempre presente, McNemar exacto (`p`) sobre preguntas emparejadas y cero ajuste de hiperparámetros sobre test.

---

## 2. Arquitectura Modular de Cuatro Capas (Modo 2 · V3)

```text
═══════════════════════════════════════════════════════════════════════════════
  DÍA · INFERENCIA VIVA EN vLLM (0 maestro en GPU · 0 tags de dominio)
═══════════════════════════════════════════════════════════════════════════════

  Prompt ──▶ [1] Huésped congelado (o consolidado H_r) en vLLM + ConceptTap
                   │  Borrador greedy (Stage 1) + beats de 6 tok en capas podadas
                   ▼  (p. ej. L = [8, 12, 14, 18, 22]) + propiocepción
             [2] SensoryRetina enchufable (RETINA_REGISTRY)
                   │  contrastive_v1 | teacher_beat_v1 | concept_bridge_7b_v1 | cross_family_span_bridge_v1
                   ▼  Tensor canónico: X_slots (S*4, d_slot) + X_glob (22,)
             [3] Cerebro Móvil Epigenético (SeedCodeSymbiontColony · Organ 1A)
                   │  Genotipo compacto G(s,c) en GPU · parásitos migrados a capas óptimas
                   ├── Silencio (C / borrador sano) ──▶ Respuesta directa (1.0x coste)
                   └── Alarma de descarrilamiento ──▶ [4] Rescate On-Policy (Stage 2)
                                                           ├─ Start-0 (K=7): trazas cortas / código / MCQ
                                                           ├─ E2 v2 Anti-Poison Fork (4S0+3Fk): CoT largo
                                                           └─ Organ 1B (Selector + deliberación en reflejos)
                                                                     │
                                                                     ▼
                                                              Respuesta final

═══════════════════════════════════════════════════════════════════════════════
  NOCHE · SUEÑO SENSORIAL, EVOLUCIÓN Y CONSOLIDACIÓN PROFUNDA (E3)
═══════════════════════════════════════════════════════════════════════════════

  Trazas On-Policy del Huésped H_r (verificadas O filtradas por Puente Conceptual)
     ├──▶ (A) Calibrar SensoryRetina (OOF 5-fold / puente lineal student ↔ teacher)
     ├──▶ (B) Evolucionar Cerebro Móvil + poda de capas (pruned3) ──▶ bundle .colony
     └──▶ (C) Sueño Profundo E3 (LoRA RPO: DPO norm. + 0.25·NLL + anclas C)
                   └──▶ Merge de pesos ──▶ Huésped H_{r+1} (suelo 1.0x más alto)
                                                └──▶ Recalibrar Retina en Ronda r+1
```

### 2.1. Capa 1 — Captura Sensorial en vLLM (`ConceptTap`)
- **Código:** [`lib/python/colony_serving/vllm_plugin.py`](lib/python/colony_serving/vllm_plugin.py).
- Intercepta el *residual stream* en las capas activas elegidas por la colonia (p. ej. `[8, 12, 14, 18, 22]`) y comprime la trayectoria en *beats* conceptuales de 6 tokens (`mean-pooling` sobre el *decode*).
- Soporta `capture_prefill_chunks=True` (solo en fase de Noche) para extraer en una única pasada *prefill* los *beats* exactos de un modelo maestro sobre trazas del huésped.
- En inferencia de Día añade una sobrecarga total medida de **`1.34×` wall time** en lote heterogéneo real (`41.32 s → 55.54 s` en 100 preguntas), con `0` interferencia sobre PagedAttention ni sobre Modo 1.

### 2.2. Capa 2 — Contrato Enchufable `SensoryRetina` + `RETINA_REGISTRY`
- **Código:** [`lib/python/colony_world/v3/retina.py`](lib/python/colony_world/v3/retina.py).
- **Interfaz estable:**
  - `retina_type: str`, `layers: List[int]`, `d_slot: int`
  - `extract_single(proprio, comp_by_layer, *, max_tokens) -> (X_slots (S*4, d_slot), X_glob (22,))`
  - `extract_commit(proprios, comp_list_by_layer, *, max_tokens) -> (X_slots (M, S*4, d_slot), X_glob (M, 30))`
  - `state_dict(active_layers=None) -> Dict[str, Any]` / `from_state_dict(state) -> SensoryRetina`
- **Catálogo de retinas:**

| `retina_type` | Archivo | `d_slot` | Requiere maestro en Noche | Requiere maestro en Día | Papel en la arquitectura |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `pca_manifold_v1` | [`retina.py`](lib/python/colony_world/v3/retina.py) | `16` | No | No | Baseline Dream + ColBERT sobre manifold de aciertos |
| **`contrastive_v1`** (`E1-Self`) | [`contrastive_retina.py`](lib/python/colony_world/v3/contrastive_retina.py) | `24` | No | No | **Retina productiva por defecto:** direcciones contrastivas *pass-vs-fail* (5-fold OOF estricto) |
| `teacher_beat_v1` (`E1-7B`) | [`teacher_beat_retina.py`](lib/python/colony_world/v3/teacher_beat_retina.py) | `24` | Sí (misma familia) | No | Regresión en espacio crudo `1536-dim` contra $\Delta\text{NLL}$ del maestro |
| **`concept_bridge_7b_v1`** (Bloque A) | [`concept_bridge_retina.py`](lib/python/colony_world/v3/concept_bridge_retina.py) | `20` | Sí (misma familia) | No | Proyección lineal `W_bridge` a espacio conceptual del maestro + `W_dream_teacher` + predictor de deriva `w_cdrift` |
| **`cross_family_span_bridge_v1`** *(Hito V3.3)* | *por implementar* | `20` | Sí (**cualquier familia**) | No | Igual que Bloque A, pero alineado por **spans de texto / cláusulas / líneas** (offsets de caracteres → *mean-pooling* de tokens en cada modelo) + `Ridge / CCA / Procrustes` (`d_s → k ← d_t`) |

### 2.3. Capa 3 — Cerebro Móvil Epigenético (`SeedCodeSymbiontColony`)
- **Código:** [`lib/python/colony_world/v3/mobile_colony.py`](lib/python/colony_world/v3/mobile_colony.py).
- Población de individuos con genotipo compacto `G(s, c)` (kernels rápidos en GPU) que **migran libremente entre capas** durante la evolución:
  - **Descubrimiento emergente de sensores:** Órgano 1A converge espontáneamente a capas tardías de verificación conceptual (`[14, 18, 22]`, con pico en `L22`), mientras Órgano 1B combina capas tempranas de estructura (`[8, 12]`) y tardías (`[22]`).
  - **Poda estructural (`pruned3`):** elimina capas improductivas (`L4`, `L27`) y conserva solo `[8, 12, 14, 18, 22]` sin pérdida de rendimiento (`+62` vs `+63` netos en 3,400 preguntas) en un artefacto compacto de ~`3.3 MB` (`symbiont_e1_univ7_pruned3.colony`).
- **Epigenética:** preserva la adaptación adquirida en vida de los individuos al recodificar de vuelta a semilla, superando la replicación ciega sin memoria epigenética.

### 2.4. Capa 4 — Motor de Inferencia Viva (`TwoOrganAdaptiveEngine`) y Estrategias de Rescate
- **Código:** [`lib/python/colony_world/vllm_colony_engine.py`](lib/python/colony_world/vllm_colony_engine.py).
- **Dos regímenes de rescate complementarios:**
  1. **`Start-0` (`K=7`):** regeneración completa desde el principio cuando el borrador falla. Óptimo en respuestas cortas, código compacto (`MBPP`) y MCQ (con **deliberación en reflejos** cuando el borrador es un reflejo de < 10 tokens).
  2. **`E2 v2` Anti-Veneno (`Fork-at-First-Crossing` adaptativo, p. ej. `4S0+3Fk`):** usa el perfil temporal de deriva conceptual para bifurcar justo antes del **primer cruce** (`tau_cross = 1.0`), con compuerta anti-veneno (`tau_early = 0.75` en los primeros beats → *reset a 0* si el plan nace mal). Aplica únicamente a cadenas largas de razonamiento (p. ej. `MATH`), nunca a funciones cortas de código.

---

## 3. El Bucle Completo en Espiral (Suelo + Techo sin Contradicción)

El sistema integra el papel del maestro externo, la colonia móvil y la consolidación en pesos en un ciclo cerrado de 4 pasos:

1. **Arranque en frío (*Cold-Start*) y dominios sin verificador:**
   - Un maestro de mayor capacidad —**misma familia o distinta familia** mediante `cross_family_span_bridge_v1`— proyecta sus activaciones al espacio conceptual común con el huésped.
   - Esto ofrece dos apalancamientos inmediatos sin etiquetas humanas:
     - **Señal de alarma/acuerdo conceptual sin etiquetas:** permite calibrar una retina (`ConceptBridgeRetina`) y puntuar qué candidatos *on-policy* del huésped mantienen alto acuerdo conceptual con el maestro.
     - **Meta-política inicial (*cold-start*):** un cerebro entrenado en el maestro (`brain_7B`) transfiere su política de alarma en cadenas largas zero-shot (`MATH-500 +5.60 pp [29r/1b]`) antes de tener miles de ejemplos del huésped.
   - **Regla anti-ruido en dominios sin verificador:** como la señal conceptual tiene ~15–20 % de ruido frente a un oráculo exacto (`AUROC 0.78–0.86`), en dominios abiertos sin tests automáticos **solo se consolidan en LoRA los rescates en el percentil alto de margen de acuerdo conceptual**.
2. **Recolección de rescates *on-policy* agnóstica a la fuente:**
   - Toda traza correcta generada por el huésped `H_r` en su propia distribución es válida para consolidación, **sin importar si fue rescatada por `E1-Self`, por el puente conceptual o por un trasplante *cold-start***. Si distintas retinas rescatan subconjuntos distintos, sus rescates se suman.
3. **Sueño Profundo (`E3` — Consolidación On-Policy LoRA RPO):**
   - **Código:** [`lib/python/colony_world/tools/v3_e3_onpolicy_consolidation.py`](lib/python/colony_world/tools/v3_e3_onpolicy_consolidation.py).
   - Empareja el borrador *greedy* fallido (`rejected`) con el candidato ganador de **menor sorpresa** (`chosen`) del propio `H_r`, junto a anclas de aciertos y control `C` (`anchor NLL`).
   - Entrena LoRA BF16 (`r=16, alpha=32`, proyecciones atención + MLP, *ref logprobs* precalculados) con pérdida RPO (`DPO normalizado por longitud + 0.25·NLL(chosen) + NLL(anclas)`) y fusiona los pesos en `H_{r+1}`.
   - Resultado: **sube el suelo permanente a coste `1.0×`**.
4. **Recalibración en Ronda $r+1$:**
   - Sobre `H_{r+1}` se mide primero el apilado directo con la colonia anterior y después se **recalibra la retina + evoluciona la colonia sobre los fallos residuales de `H_{r+1}`**, desplazando la frontera del techo hacia arriba en cada ciclo.

### 3.1. Simbiosis Especulativa: `MTP + Colony-MoE` (Intercepción en *Streaming* `≤ 1.1×`)
La integración natural de esta arquitectura en modelos modernos con **MTP (*Multi-Token Prediction*)** coloca la Colonia-MoE **al cierre de cada bloque MTP ($M \in \{4..6\}$ tokens)** antes de consolidar los tokens en la respuesta:

1. **El MTP actúa como sensor de futuro gratuito:** entrega en una sola pasada el bloque *greedy* hacia el que se inclina el huésped $(\hat{h}_{t+1..t+M})$ sin esperar al final de la respuesta.
2. **Evaluación causal continua por bloque:** la `SensoryRetina` + Colonia evalúa el riesgo causal de descarrilamiento en *streaming* sobre cada bloque MTP:
   - **Bloque sano / `C` (`g = 0`):** acepta el bloque MTP de golpe (**aceleración especulativa `< 1.0×` y `0` daño en `C`**).
   - **Primer bloque que cruza `tau` (`g = 1`):** rechaza ese bloque *antes* de contaminar el resto de la traza, aplica la compuerta anti-veneno (si salta en los 2 primeros bloques resetea a `0`, si no conserva el prefijo limpio) y **conmuta al Experto MoE $k^*$ / inyección en `down_proj`** para la nueva pasada.
3. **Objetivo operativo:** capturar la precisión de `ARM 4b` (`+4.20 pp` en `MATH-500`, `C = 250/250`) eliminando el coste de generar un Stage 1 completo (~500 tokens descartados), llevando el coste neto a **`~1.01×–1.10×`** (o **`< 1.0×`** con MTP nativo).

---

## 4. Evidencia Empírica Consolidada (Ground Truth · 15/12/2026)

### 4.1. Colonia Universal `E1-Self` (`contrastive_v1`, `pruned3`, 0 maestro, 0 tags)
Evaluación ciega sobre **`3,400` preguntas (7 dominios) + `250` control `C`** (`runs/v3-e1-retina/summary.json`, `Qwen2.5-1.5B-Instruct`):

| Dominio (ciego) | $N$ | Base `1.0×` | `E1-Self pruned3` | $\Delta$ pp | Rescates / Daños | McNemar $p$ | AUROC 1A | Disparos |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `math500` | 500 | 49.2 % | **55.4 %** | **+6.20** | **32 / 1 (32:1)** | `< 1e-8` | **0.886** | 49.6 % |
| `gsm8k_std` | 500 | 76.6 % | **78.6 %** | **+2.00** | 13 / 3 | `0.021` | 0.822 | 31.4 % |
| `gsm_symbolic_calc` | 400 | 58.8 % | **60.8 %** | **+2.00** | 10 / 2 | `0.039` | 0.763 | 38.2 % |
| `mbpp` (tests reales) | 500 | 46.8 % | **48.6 %** | **+1.80** | **12 / 3 (4:1)** | `0.035` | 0.747 | 38.6 % |
| `arc_challenge` | 500 | 76.8 % | 77.2 % | +0.40 | 3 / 1 | `0.625` | 0.741 | 7.0 % |
| `commonsense_qa` | 500 | 69.0 % | 69.2 % | +0.20 | 2 / 1 | `1.000` | 0.663 | 10.8 % |
| `mmlu_pro` (10-way) | 500 | 31.6 % | 31.8 % | +0.20 | 5 / 4 | `1.000` | 0.699 | 53.2 % |
| **Total 7 dominios** | **3,400** | **58.38 %** | **60.21 %** | **+1.82** | **77 / 15 (5.13:1)** | **`3.3e-11`** | **0.760** | — |
| **Control `C`** | **250** | **100.0 %** | **100.0 %** | **0.00** | **0 / 0** | — | — | **0.0 %** |

- **Verificación en vivo en vLLM** (`runs/v3-e1-retina/live_e1_summary.json`, lote mixto ciego de 100 preguntas): **`4` rescates / `0` daños** (`math500 3r/0b`, `mbpp 1r/0b`, `C = 20/20 [0 trig]`), latencia **`1.34×`** (`41.32 s → 55.54 s`).

### 4.2. Puente Conceptual `1.5B ↔ 7B` (Bloque A · 0 `7B` en inferencia)
Evaluado sobre las `1,500` preguntas duras ciegas (`runs/v3-block-a-bridge/block_a_summary.json`):

| Dominio | $\cos(W_{\text{bridge}} h_{1.5}, z_{7B})$ (pass/fail) | Pearson $r$ deriva predicha (0 `7B`) | AUROC ColBERT conceptual (`7B` oracle) | AUROC `BridgeCombo` (0 `7B` test) | Posición detección temprana (`Concept` vs `Tok-NLL`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `math500` | `0.965 / 0.957` | **`0.758`** (`5×` vs Tok-NLL) | **0.788** (vs 0.747 NLL) | **0.893** | **`0.09–0.11`** vs `0.519` (**5× antes**) |
| `mbpp` | `0.973 / 0.967` | **`0.871`** | **0.726** (vs 0.669 NLL) | **0.784** *(récord código)* | `0.34–0.37` vs `0.382` |
| `mmlu_pro` | `0.983 / 0.983` | **`0.928`** | 0.557 | **0.701** | **`0.090`** vs `0.502` |

### 4.3. Trasplante de Cerebro `brain_7B → 1.5B` (Bloque B) y Fork Anti-Veneno `E2 v2` (Bloque C)
- **Bloque B (`runs/v3-block-b-transplant/block_b_summary.json`):**
  - `B1a` (`brain_7B` 100 % congelado → `1.5B` zero-shot): en **`MATH-500` logra `+5.60 pp` (`29r/1b`, `23.0%` trig)**, superando a `B0` entrenado desde cero en el mismo espacio (`+4.20 pp`, `23r/2b`, `30.8%` trig).
  - En `mmlu_pro` falla zero-shot (`-2.20 pp`, `AUROC 0.400`) por inversión de signo en `X_glob` (`7B` genera CoT de varias líneas mientras `1.5B` emite reflejos de 5 tokens). La **Quimera** (`1A_1.5B + 1B_7B`) corrige `C = 250/250 (0 trig)` y suma **`+22` netos** (`p = 0.014`).
- **Bloque C (`runs/v3-block-c-antipoison/block_c_summary.json`):**
  - En **`MATH-500`** (`254` fallos ciegos, `K=7`): `avg_prefix` cae de `40.9 %` a **`6.8 %`** (`27` envenenados tempranos reseteados a 0) y las 3 mezclas adaptativas superan a `Start-0` (`111`): **`4S0+3Fk = 115/254 (+4 netos, -1.8 % tokens)`**.
  - En **`MBPP`** (funciones cortas ~120 tok): mantener `36.9 %` del prefijo sigue fijando malas firmas/algoritmos, por lo que `Start-0` (`84`) gana a `E2 v2` (`79` adaptativo / `40` puro). **Regla operativa:** activar `E2 v2` únicamente en trazas largas (> 200 tokens / CoT).

### 4.4. Consolidación Profunda `E3` Ronda 1 (LoRA RPO `399` pares + `398` anclas · `3,650` ciegas)
Evaluación ciega a coste **`1.0×`** (`runs/v3-e3-consolidation/e3_eval_summary.json` y `e3_stack_colony_summary.json`):

| Dominio (ciego `1.0×`) | Régimen `E3` | $N$ | Base `1.0×` | `E3 Merged 1.0×` | $\Delta$ pp | Ganadas / Perdidas | McNemar $p$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gsm_symbolic_calc` | **OOD cero-shot** | 400 | 60.0 % | **62.3 %** | **+2.25** | 28 / 19 (+9) | `0.243` |
| `commonsense_qa` | **OOD cero-shot** | 500 | 69.2 % | **71.2 %** | **+2.00** | 29 / 19 (+10) | `0.193` |
| `mbpp` (tests reales) | In-domain | 500 | 47.0 % | 47.8 % | +0.80 | 11 / 7 (+4) | `0.481` |
| `mmlu_pro` | In-domain | 500 | 30.8 % | 31.0 % | +0.20 | 29 / 28 (+1) | `1.000` |
| `arc_challenge` | In-domain | 500 | 76.0 % | 76.0 % | 0.00 | 15 / 15 (0) | `1.000` |
| `math500` | In-domain | 500 | 49.6 % | 49.2 % | -0.40 | 18 / 20 (-2) | `0.871` |
| `gsm8k_std` | In-domain | 500 | 76.8 % | 75.4 % | -1.40 | 11 / 18 (-7) | `0.265` |
| **Total 7 dominios** | Mixto | **3,400** | **58.44 %** | **58.88 %** | **+0.44** | **141 / 126 (+15)** | **`0.392` *(n.s.)*** |
| **Subtotal 2 OOD puros** | **OOD cero-shot** | **900** | **65.11 %** | **67.22 %** | **+2.11** | **57 / 38 (+19)** | **`0.064`** |
| **Control `C`** | Ancla | **250** | **100.0 %** | **100.0 %** | **0.00** | **0 / 0** | — |

- **Apilado en vivo sin recalibrar (`qwen15_e3_merged + symbiont_e1_univ7_pruned3.colony`, 200 preguntas):** **`+5` netos (`7r / 2b`)**, manteniendo **`C = 40/40 (0 trig)`** y rescatando `math500 4r/0b`, `gsm8k_std 2r/0b`, `mbpp 1r/0b`, pero con `0r/2b` en `gsm_symbolic_calc` (donde los pesos de `E3` ya habían desplazado activaciones, confirmando que la retina debe recalibrarse tras cada consolidación).
- **Experimento de control `E3-v2` Escalado (`1,528` pares *on-policy* + `1,358` anclas KL, `LCP + DPOP + KL`, `r=8, lr=1.5e-5, 1 ep`, `runs/v3-e3-scaled/e3_v2_eval_summary.json`):**
  - El *churn* cayó casi a la mitad (`267 → 152` cambios) y **`C = 250/250 (0g/0l)`** quedó intacto.
  - Ganó donde existía un **hábito conductual transferible** (`mmlu_pro`: `30.8% → 32.4%`, **`+1.60 pp`, `13g/5l`, `p = 0.096`**; `commonsense_qa` OOD: `+0.80 pp`, `8g/4l`).
  - Pero en razonamiento duro (`math500` `-2 [18g/20l]`, `gsm8k_std` `-3 [11g/14l]`, `mbpp` `+1 [7g/6l]`) quedó plano: **Total 7 dominios = `+4` netos (`78g/74l`, `+0.12 pp`, `p = 0.808`)**, **OOD = `-1` (`24g/25l`)**.
- **Conclusión científica firme (`E3-v1` + `E3-v2` vs Colonia Viva `E1-Self`):**
  - En un huésped pequeño **ya post-entrenado con RL** (`Qwen2.5-1.5B-Instruct`), un **único LoRA global** (`g ≡ 1`) con DPO *offline* no logra subir el suelo `1.0×` en matemáticas/código por **interferencia destructiva entre regímenes** (si es agresivo rompe `266` aciertos; si es tímido con KL apenas mueve `dpo`).

### 4.5. Avance Clave: *Colony-Routed Null-Expert MoE* (Nivel A · `3,650` preguntas ciegas, 0 tags)
Sustituyendo el LoRA único por **`E = 4` expertos LoRA descubiertos sin etiquetas** (K-Means esférico en `L18` *Beat-0* sobre los `1,528` fallos: `c0` MCQ/corto, `c1` aritmética verbal, `c2` 100 % `mbpp`, `c3` 100 % `math500`) + **Experto Nulo `0` (huésped congelado)** enrutado por la colonia (`runs/v3-moe-probe/moe_probe_summary.json`):

| Brazo (ciego `3,650` preg., 0 tags) | Coste | `math500` (500) | `mbpp` (500) | `mmlu_pro` (500) | `gsm_sym` **[OOD]** (400) | `csqa` **[OOD]** (500) | **Total 7 Dom (3,400)** | McNemar $p$ | **Control `C`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E3-v2` (1 LoRA tímido + KL) | `1.0×` | `-0.40 pp` (`-2`) | `+0.20 pp` (`+1`) | `+1.60 pp` (`+8`) | `-1.25 pp` (`-5`) | `+0.80 pp` (`+4`) | `+4` (`78g/74l`) | `0.808` | `250/250` |
| **ARM 1 · `E=1` Agresivo sin router (`g≡1`)** | `1.0×` | `+0.40 pp` (`+2`) | `+2.00 pp` (`+10`) | `-4.40 pp` (`-22`) | `+5.25 pp` (`+21`) | `-4.80 pp` (`-24`) | `-29` (`237g/266l`) | `0.212` | `250/250` |
| **ARM 2 · `E=4` MoE sin puerta nula (`g≡1`)** | `1.0×` | **`+4.20 pp` (`+21`)** | `-0.20 pp` (`-1`) | `-1.60 pp` (`-8`) | **`+5.25 pp` (`+21`)** | `-5.60 pp` (`-28`) | `+2` (`290g/288l`) | `0.967` | `250/250` |
| **ARM 3 · `E=4` *Null-Expert MoE* (Router `L18`)** | **`1.0×` PURO** | **`+4.20 pp` (`+21`, `p=0.031`)** | `0.00 pp` (`0`) | `-0.60 pp` (`-3`) | **`+2.75 pp` (`+11`)** | `0.00 pp` (`0`) | **`+32` (`+0.94 pp`, `129g/97l`)** | **`0.039`** | **`250/250 (0%)`** |
| **ARM 4a · `E=1` + Router Colonia (`Organ 1A`)** | `~1.3×` (`1` pass) | `0.00 pp` (`0`) | **`+1.80 pp` (`+9`, `p=0.049`)** | `+0.20 pp` (`+1`) | `+1.75 pp` (`+7`) | `-1.20 pp` (`-6`) | `+13` (`96g/83l`) | `0.370` | **`250/250 (0%)`** |
| **ARM 4b · `E=4` *Null-Expert MoE* + Colonia (`1A`)** | `~1.3×` (`1` pass) | **`+4.20 pp` (`+21`, `36g/15l`, `p=0.0046`)** | `+1.00 pp` (`+5`) | `+1.00 pp` (`+5`) | **`+3.00 pp` (`+12`)** | `-0.80 pp` (`-4`) | **`+40` (`+1.18 pp`, `129g/89l`)** | **`0.0081`** | **`250/250 (0%)`** |

- **Tres pruebas causales en una sola tabla:**
  1. **La especialización MoE (`E=4` vs `E=1`) rompe el techo estático:** en `math500`, `E=1` agresivo dio `+2`, mientras `MoE_c3` (descubierto sin etiquetas) saltó a **`+4.20 pp` (`245 → 266/500`, `p = 0.031`) a `1.0×` puro** — y transfirió **OOD puro** a `gsm_symbolic_calc` (`+5.25 pp`, `p = 0.020`).
  2. **La puerta nula (*Null-Expert*, `g = 0` en lo sano y `C`) elimina el daño colateral:** convierte `+2` (`ARM 2`) en **`+32` (`p = 0.039`) a coste `1.0×` exacto** (`ARM 3`, `0` tokens extra) y en **`+40` (`p = 0.0081`)** con `Organ 1A` en **`1` sola pasada de experto** (`ARM 4b`, sustituyendo `K=7` muestras de Stage 2, con `C = 250/250 [0%]`).
  3. **Unificación Modo 1 + Modo 2:** confirma que el camino correcto para actualizar los pesos del huésped sin destruir lo aprendido es un **MoE disperso con Experto Nulo gobernado por la Colonia** (no un LoRA monolítico).

### 4.6. Simbiosis Especulativa `MTP-6 + MoE` (Paso 1 · `2,150` preguntas ciegas)
Prueba causal en *streaming* cada `6` tokens (`runs/v3-mtp-streaming-moe/mtp_streaming_summary.json`, `tau_mtp = 0.750` calibrado solo en `TRAIN`, `C_train max = -0.468`, **0 `7B` en inferencia**):

| Estrategia (`2,150` ciegas, `C = 250/250 [0%]`) | `math500` (500) | `gsm_sym` **[OOD]** (400) | `mbpp` (500) | `mmlu_pro` (500) | **4 Hard+OOD (`1,900`)** | **Tokens** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MTP-A` · Cambio in-place (`@pos=29%`, mantiene prefijo) | `+0.60 pp` (`+3`) | `-0.50 pp` (`-2`) | `0.00 pp` (`0`) | `+0.60 pp` (`+3`) | `+4` (`63g/59l`, `p=0.79`) | `1.074×` (`0.99×` MATH) |
| `MTP-B` · Anti-veneno (`reset 0` si `t* ≤ 2`) | `+0.60 pp` (`+3`) | `0.00 pp` (`0`) | `0.00 pp` (`0`) | `+0.20 pp` (`+1`) | `+4` (`64g/60l`, `p=0.79`) | `1.077×` |
| `MTP-C` · Aborto temprano (`@pos=29%`) + reinicio `0` | **`+2.40 pp` (`+12`)** | **`+2.50 pp` (`+10`)** | `-0.60 pp` (`-3`) | `+0.20 pp` (`+1`) | **`+20` (`108g/88l`, `p=0.175`)** | `1.252×` (`1.16×` MATH) |
| *Ref.* `ARM 3` (Router `L18` en `t = 0`, `1.0×` puro) | **`+4.20 pp` (`+21`, `p=0.031`)** | **`+2.75 pp` (`+11`)** | `0.00 pp` (`0`) | `-0.60 pp` (`-3`) | **`+29`** | **`1.000×`** |
| *Ref.* `ARM 4b` (`Organ 1A` completo + reinicio `0`) | **`+4.20 pp` (`+21`, `p=0.0046`)** | **`+3.00 pp` (`+12`)** | **`+1.00 pp` (`+5`)** | **`+1.00 pp` (`+5`)** | **`+43`** | `~1.45×` |

- **Ley física demostrada:** **cambiar de experto a mitad de traza heredando un prefijo largo (`@pos = 29%`) anula ~85 % de la ganancia del experto** (`+3` vs `+12`/`+21`), porque el experto `MoE_c3` rescata corrigiendo el planteamiento en los primeros `~10–20` tokens y queda atrapado en el KV-cache ya envenenado del base.
- **Implicación directa para MTP:** el punto óptimo donde la Colonia-MoE debe interceptar el *lookahead* MTP es **al final del primer paso MTP (`t = 0 / Beat 0 + Beat 1`, `≤ 6–12` tokens)** — donde el coste de descartar el bloque inicial es `~1.01×` y el Experto $k^*$ arranca **limpio desde el token `0`** (o modula `down_proj` desde el primer token).
- **Prueba del gate calibrado `B0 / MTP-1 (6 tok) / MTP-2 (12 tok)` (`runs/v3-mtp1-gate/mtp1_gate_summary.json`, 5-fold OOF en `TRAIN`, `2,150` ciegas, `C = 250/250 [0.0%]`):**
  - **Éxito rotundo en código (`MBPP`, funciones cortas ~110 tok):** **`MTP-2` (`12` tok, `tau_k`)** alcanza **`235 → 243/500 (+1.60 pp, 9g/1l [9:1], p = 0.0215)` a solo `1.032×` tokens** (igualando el `+1.80 pp` del Stage 2 `K=7` a `4.51×`!). Global 4 dominios: `+21` (`97g/76l`, `1.096×`, `C = 250/250 [0%]`).
  - **Hallazgo clave en `MATH-500` (Dificultad del *prompt* ≠ Rescatabilidad):** aunque `MoE_c3` rescata `+19` netos (`51g/32l`) y `B0` obtuvo `AUROC = 0.818`, `B0` solo capturó `+1` (`18g/17l`) porque entrenar el gate con `y = Base_fail` clasifica **dificultad del *prompt*** (`both_fail[206] = +0.291 > lost[32] = +0.002 > gained[51] = -0.108 > both_pass[211] = -0.534`), gastando los disparos en problemas imposibles (`both_fail`) en vez de los rescatables (`gained`).
  - **Regla de diseño resultante para routers tempranos (`B0 / MTP-1 / MTP-2`):** el router MoE temprano **no debe entrenarse con `y = Base_fail`**, sino directamente con la **ventaja del experto** (`Advantage = ok(Expert_k) - ok(Base)`: `+1` en `gained`, `-1` en `lost + C`, **`0` en `both_fail`**).

### 4.7. Validación Controlada del *Advantage Router* (`FAIL` vs `ADV` · `3,650` ciegas, partición 3-vías disjunta)
Experimento causal controlado (`runs/v3-moe-adv-router/adv_router_summary.json`): los routers se entrenan en **`ROUTER_VAL` (`2,188` preguntas frescas con 0 solape contra train de expertos y 0 solape contra las `3,650` de test)** y se evalúan a ciegas sobre los 7 dominios + `250 C` (**0 tags de dominio**, **`C = 250/250 [0.0% trig]`** en todos los brazos):

| Router (3-vías disjunta, `3,650` ciegas) | Tokens | `math500` (500) | `gsm8k` (500) | `gsm_sym` **[OOD]** (400) | `mmlu_pro` (500) | `arc` (500) | `csqa` **[OOD]** (500) | **7 Dom (`3,400`)** | McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FAIL · B0` (`0` tok, `tau_k`) | `1.066×` | `+1` | `+4` | `+17` | `+5` | `+4` | `-4` | `+27` (`132g/105l`) | `0.091` |
| **`ADV · B0` (`0` tok, `tau_k` · `1.0×` puro)** | **`1.025×`** | **`+8`** (`+1.6 pp`) | **`+10`** (`+2.0 pp`) | **`+17`** (`+4.25 pp`) | **`+9`** (`+1.8 pp`) | **`+6`** (`+1.2 pp`) | `-2` | **`+48` (`+1.41 pp`, `134g/86l`)** | **`0.00147`** |
| `FAIL · MTP-1` (`6` tok, `tau_glob`) | `1.034×` | `+3` | `0` | `+1` | `-2` | `0` | `0` | `+3` (`28g/25l`) | `0.784` |
| **`ADV · MTP-1` (`6` tok, `tau_glob`)** | **`1.066×`** | **`+9`** (`+1.8 pp`) | **`+7`** (`+1.4 pp`) | **`+19`** (`+4.75 pp`, `p=0.032`) | **`+5`** | `+3` | `-1` | **`+41` (`+1.21 pp`, `144g/103l`)** | **`0.0108`** |
| `FAIL · MTP-2` (`12` tok, `tau_k`) | `1.028×` | `+2` | `+2` | `-2` | `+1` | `0` | `0` | `+3` (`54g/51l`) | `0.845` |
| **`ADV · MTP-2` (`12` tok, `tau_glob`)** | **`1.075×`** | **`+16`** (`30g/14l`, `p=0.023`) | **`+9`** | **`+15`** (`+3.75 pp`) | **`+5`** | **`+8`** | `-2` | **`+50` (`+1.47 pp`, `150g/100l`)** | **`0.00188`** |
| **`ADV · MTP-2` (`12` tok, `tau_k`)** | **`1.042×`** | **`+15`** (`+3.0 pp`) | **`+12`** (`+2.4 pp`) | **`+13`** (`+3.25 pp`) | **`+8`** (`+1.6 pp`) | **`+7`** (`9g/2l`) | **`+1`** (`1g/0l`) | **`+56` (`+1.65 pp`, `144g/88l`)** | **`0.000287`** |

- **Hito histórico:** `ADV · MTP-2 (tau_k)` captura el **`90 %` de la ganancia total de `E1-Self` Stage-2 `K=7` (`+56` vs `+62` netos sobre exactamente las mismas `3,400` preguntas ciegas)** a solo **`1.042×` tokens (`~4×` más barato)**, con **`7/7` dominios no negativos (`0` regresiones)**, **`C = 250/250 (0.0% trig)`** y `p = 0.000287`; y `ADV · B0` ya alcanza **`+48` netos (`p = 0.00147`) a `1.025×`** sin siquiera esperar *lookahead* MTP.

### 4.8. Hito V3.3 — Serving Nativo en Motor Único vLLM (`NullExpertMoEEngine`) y Apilado Vivo
Implementado en [`lib/python/colony_serving/null_expert_moe.py`](lib/python/colony_serving/null_expert_moe.py) + `lora_requests` en [`vllm_colony_engine.py`](lib/python/colony_world/vllm_colony_engine.py) (`enable_lora=True`, `max_loras=4`, `enable_prefix_caching=True`, `ConceptTap` intacto, bundle portable `141.4 MB` = **`85×` más compacto** que los 4 checkpoints fusionados):

- **Modo 2A en vivo (`live_moe_all7_summary.json`, `3,650` ciegas, 1 solo motor vLLM, 0 recargas):**
  - **Total 7 dominios (`3,400`):** **`1,994 → 2,040 (+1.35 pp, MACRO +1.38 pp, +46 netos [157g/111l], p = 0.00588)`**, tiempo real **`1.52×`** (`230.7 s → 351.8 s`), **`C = 250/250 (0.0 % routed, 0.61× wall)`**.
  - Destacados: `gsm8k_std +2.60 pp (+13)`, `gsm_symbolic_calc [OOD] +2.25 pp (+9)`, `arc_challenge +2.00 pp (13g/3l, p = 0.021, 1.03× wall)`, `math500 +1.80 pp (+9)`, `mmlu_pro +1.40 pp (+7)`.
- **Modo 2B en vivo — Apilado Suelo-MoE + Techo-Colonia (`live_stacked_summary.json`, `1,350` ciegas: `MATH-500 [500]`, `MBPP [200]`, `GSM-Sym OOD [200]`, `MMLU-Pro [200]`, `C [250]`):**
  - **Pooled (`1,100` hard+OOD):** `Base = 525 (47.73 %)` → `MoE = 536 (48.73 %, +11)` → **`STACKED = 559 (50.82 %, +34 vs Base [87g/53l, p = 0.0051] y +23 ADICIONALES sobre MoE [62g/39l, p = 0.0281])`**, **`C = 250/250 (0 flag, 0 daño)`**.
  - En `MATH-500 (500)`: `STACKED` suma **`+20` sobre `MoE` (`37g/17l, p = 0.0091`)**; en `gsm_symbolic_calc [OOD]`: `MoE` sube **`+5.0 pp` (`121 → 131/200`)**.
- **Lección técnica verificada (SVD post-merge vs LoRA sin pérdida):** reconstruir adaptadores LoRA por SVD desde un checkpoint ya fusionado en BF16 pierde ~`58 %` de norma en ruido de cuantización ULP (`mean_rel_err = 0.58`, costando `~10` puntos netos frente a los `+56` sin pérdida de §4.7). **Regla fija:** guardar siempre el adaptador PEFT nativo (`model.save_pretrained(adapter_dir)`) *antes* de `merge_and_unload()` (ya parcheado en `v3_moe_null_expert_probe.py`).

---

## 5. Qué Queda Descartado (Lecciones para No Desviarnos)

1. **Copiar trazas *off-policy* de un maestro grande directo a los pesos del alumno:** introduce *exposure bias* de dialecto; siempre rescatar o proyectar al idioma *on-policy* del huésped antes de consolidar.
2. **PCA ciego `1536 → 96` delante de los sensores de descarrilamiento:** descarta direcciones discriminativas y cuesta `6–12` puntos de AUROC en dominios duros; las proyecciones deben ser contrastivas (`E1-Self`) o alineadas al maestro (`Bloque A`).
3. **Bifurcar en el pico tardío de NLL (`argmax_t`, ~41–52 % de la traza):** la bifurcación conceptual errónea ocurre en torno al `10 %`; bifurcar tarde hereda un plan ya envenenado.
4. **Trasplantar `X_glob` crudo (longitud/entropía) entre modelos con hábitos de verbosidad incompatibles:** si un modelo razona en CoT y el otro en reflejos cortos, los estadísticos globales invierten el signo; requieren normalización por régimen o `1A` calibrado en el huésped.
5. **LoRA monolítico (`g ≡ 1`) para subir el suelo `1.0×` en un huésped multi-dominio ya RL-alineado:** tanto `E3-v1` (`+15`, `p = 0.39`), `E3-v2` (`+4`, `p = 0.81`) como `ARM 1` agresivo (`-29`) demuestran que un único adaptador global sufre interferencia destructiva entre regímenes. Queda reemplazado por el **MoE con Experto Nulo gobernado por la Colonia (`V3-MoE`, §4.5)**, que sí rompe el suelo `1.0×` con significación estadística (`+32` a `1.0×` puro, `p = 0.039`; `+40` con `Organ 1A`, `p = 0.0081`).

---

## 6. Verificación Obligatoria y Hoja de Ruta Priorizada

### 6.1. Puerta de regresión (obligatoria antes de cada commit)
```bash
PYTHONPATH=lib/python ~/.venv-colony-vllm/bin/python -m unittest \
  tests.test_colony_v3 tests.test_vector_serving tests.test_colony_serving
```
- **Condición de paso:** `100 %` verde (`45/45` en `test_colony_v3` + Modo 1 intacto), `C = 250/250` en evaluaciones completas y cero etiquetas de dominio en el camino de inferencia.

### 6.2. Hoja de ruta estricta (4 hitos)
1. **Hito V3.1 y V3.2 — `E3` monolítico vs *Null-Expert MoE* Nivel A (cerrados · evidencia en §4.4–§4.5):**
   - Descartado el LoRA monolítico (`+4`, `p = 0.81`). Validado el **Null-Expert MoE gobernado por la Colonia** (`E = 4` expertos no supervisados + `Experto 0` congelado): **`+32` netos a `1.0×` puro (`p = 0.039`, `MATH-500 +4.20 pp`)** y **`+40` netos con `Organ 1A` (`p = 0.0081`, `MATH-500 36g/15l`, `C = 250/250`)**.
2. **Hito V3.3 — Serving MoE Nativo en Motor Único vLLM y Apilado Vivo (completado · evidencia en §4.8):**
   - Implementados `NullExpertMoEBundle` (`141 MB`), `NullExpertMoEEngine` (Modos 2A y 2B en un único motor vLLM con `enable_lora=True` + `ConceptTap` + `test_18`). Verificados en vivo: **`+46` netos (`p = 0.0059`, `1.52×` wall, `C = 250/250`)** en Modo 2A (`3,650` ciegas) y **`+34 vs Base (p = 0.0051) / +23 sobre MoE (p = 0.028)`** en Modo 2B apilado. Queda parcheado el guardado *lossless* del adaptador PEFT pre-merge para futuras rondas (recuperando los `~10` pts perdidos por cuantización BF16 del SVD).
3. **Hito V3.4 — Puente Conceptual *Cross-Family* sin Etiquetas (`cross_family_span_bridge_v1`):**
   - Implementar alineado por **spans de texto / cláusulas / líneas** (offsets de caracteres → *mean-pooling* por span) + proyector lineal (`Ridge / CCA / Procrustes`) entre familias distintas (`Qwen2.5-1.5B-Instruct ↔ Phi-3.5-mini-instruct` en `runs/.models/phi35`).
   - Alimentar los expertos del *Null-Expert MoE* y la calibración de retinas con rescates obtenidos **sin verificador humano** (solo desacuerdo conceptual *cross-family*).
4. **Hito V3.5 — Fusión de Retinas (`contrastive_v1` + `concept_bridge`) y Escalado Multi-Ronda del MoE:**
   - Combinar la señal auto-contrastiva (`MATH AUROC 0.886`) con la deriva conceptual (`MBPP AUROC 0.784`, `5×` detección temprana) y recalibrar expertos/retinas por rondas sobre los fallos residuales del suelo MoE.
