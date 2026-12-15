# SPEC · Arquitectura de Colonias V3: Simbionte Epigenético Móvil, Retinas Enchufables, Puente Conceptual y Consolidación On-Policy

**Estado (15/12/2026):** **Implementada y verificada en vLLM (`45/45` tests en `test_colony_v3.py`, Modo 1 intacto)** sobre `Qwen2.5-1.5B-Instruct` y maestro `Qwen2.5-7B-Instruct-AWQ` en GPU local (RTX 4060 8 GB). **Hito V3.1 (`E3` Ronda 1) completado** sobre `3,650` preguntas ciegas + apilado en vivo (`E3 + E1`).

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
- **Diagnóstico clave (Colonia vs LoRA con pocos datos):**
  - La colonia viva `E1-Self` (3.3 MB, sin tocar pesos) es quirúrgica (**`77r/15b = 5.13:1`**, `p = 3.3e-11`).
  - Un LoRA `r=16` (`lr=3e-5`) sobre solo **`399` pares** (~80/dominio) genera demasiado *churn* global (`141` arriba / `126` abajo = `1.12:1`), aunque **protege perfectamente `C = 250/250`** gracias a las anclas y **muestra señal OOD prometedora (`+19` netos en 900 OOD)**.
  - **Acción derivada para `E3` Ronda 2:** escalar volumen de pares *on-policy* (`≥ 2,000–3,000` pares, combinando verificación exacta + puente conceptual) y usar un LoRA más conservador (`r=8`, `lr=1e-5`, mayor peso de anclas/KL) para colapsar el *churn* de `126` pérdidas a `< 30`.

---

## 5. Qué Queda Descartado (Lecciones para No Desviarnos)

1. **Copiar trazas *off-policy* de un maestro grande directo a los pesos del alumno:** introduce *exposure bias* de dialecto; siempre rescatar o proyectar al idioma *on-policy* del huésped antes de consolidar.
2. **PCA ciego `1536 → 96` delante de los sensores de descarrilamiento:** descarta direcciones discriminativas y cuesta `6–12` puntos de AUROC en dominios duros; las proyecciones deben ser contrastivas (`E1-Self`) o alineadas al maestro (`Bloque A`).
3. **Bifurcar en el pico tardío de NLL (`argmax_t`, ~41–52 % de la traza):** la bifurcación conceptual errónea ocurre en torno al `10 %`; bifurcar tarde hereda un plan ya envenenado.
4. **Trasplantar `X_glob` crudo (longitud/entropía) entre modelos con hábitos de verbosidad incompatibles:** si un modelo razona en CoT y el otro en reflejos cortos, los estadísticos globales invierten el signo; requieren normalización por régimen o `1A` calibrado en el huésped.

---

## 6. Verificación Obligatoria y Hoja de Ruta Priorizada

### 6.1. Puerta de regresión (obligatoria antes de cada commit)
```bash
PYTHONPATH=lib/python ~/.venv-colony-vllm/bin/python -m unittest \
  tests.test_colony_v3 tests.test_vector_serving tests.test_colony_serving
```
- **Condición de paso:** `100 %` verde (`45/45` en `test_colony_v3` + Modo 1 intacto), `C = 250/250` en evaluaciones completas y cero etiquetas de dominio en el camino de inferencia.

### 6.2. Hoja de ruta estricta (4 hitos)
1. **Hito V3.1 — `E3` Ronda 1 (completado · diagnóstico en §4.4):**
   - Validado `C = 250/250` (cero olvido), señal OOD positiva (`+2.11 pp` en `900` OOD, `p = 0.064`) y supervivencia de la colonia en vivo sobre pesos modificados (`7r/2b`, `C = 40/40`), pero **`399` pares con `r=16, lr=3e-5` resultó sub-escalado** (`+15` netos `141/126`, `p = 0.392`).
2. **Hito V3.2 — Escalar `E3` (`≥ 2,000` pares + LoRA conservador) y Espiral Ronda 2:**
   - Escalar volumen de pares *on-policy* (`≥ 2,000–3,000` pares) con LoRA más conservador (`r=8`, `lr=1e-5`, mayor anclaje/KL) para lograr una ganancia `1.0×` estadísticamente significativa con bajo *churn*; luego recalibrar `contrastive_v1` sobre el huésped subido `H_{r+1}` para comprobar la espiral ascendente suelo → techo → suelo.
3. **Hito V3.3 — Puente Conceptual *Cross-Family* sin Etiquetas (`cross_family_span_bridge_v1`):**
   - Implementar alineado por **spans de texto / cláusulas / líneas** (offsets de caracteres → *mean-pooling* por span) + proyector lineal (`Ridge / CCA / Procrustes`) entre familias distintas (primera prueba local: `Qwen2.5-1.5B-Instruct ↔ Phi-3.5-mini-instruct` ya disponible en `runs/.models/phi35`).
   - Validar el bucle completo **sin verificador humano**: calibración de retina por desacuerdo conceptual → rescate en el huésped → filtrado por percentil alto de acuerdo → consolidación `E3` en LoRA.
4. **Hito V3.4 — Consolidación de Serving Unificado (Modo 1 + Modo 2):**
   - Integrar el ensamble de retinas (`contrastive_v1` + `concept_bridge`) y el disparo condicional de `E2 v2` (solo CoT largo) en `TwoOrganAdaptiveEngine` detrás del mismo router HTTP de producción ([SPEC-SERVING-COLONIAS-VLLM](SPEC-SERVING-COLONIAS-VLLM.md)), manteniendo Modo 1 y Modo 2 seleccionables por petición.
