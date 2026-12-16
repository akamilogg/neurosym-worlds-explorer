# SPEC · End-to-End *Concept-Gated Null-Expert MoLE* (Arquitectura General Agnóstica al Modelo)

**Estado (16/12/2026):** **Especificación lista para implementar y validar** (reemplaza el pipeline artesanal en 3 etapas de Hito V3.3 por un único algoritmo diferenciable *end-to-end*, agnóstico a la arquitectura y sin pasos manuales). Diseñada como documento **100 % autocontenido** para retomar la implementación desde cualquier hilo o agente sin pérdida de contexto.

---

## 1. Contexto de Handoff y Punto Exacto de Partida

- **Repositorio:** `d:\AntigravityWorkspace\neurosym-worlds-explorer` (rama `main`, último commit empujado: **`ff27380`**).
- **Entorno verificado (Windows + WSL Ubuntu):**
  - Python: `~/.venv-colony-vllm/bin/python` (`torch 2.9.1+cu128`, `transformers 4.57.6`, `peft 0.22.0`, `vLLM v0.14.1`).
  - GPU: **RTX 4060 8 GB VRAM** (techo útil WDDM `~7.8 GB`; pasar de ahí provoca *thrashing* PCIe a `28 W`).
  - Modelos locales ya disponibles:
    - `Qwen/Qwen2.5-1.5B-Instruct` (`L=28, d=1536, V=152064`, caché HF).
    - `runs/.models/phi35` (`Phi-3.5-mini-instruct`: `Phi3ForCausalLM`, `L=32, d=3072, H=8192, V=32064`, proyecciones fusionadas `qkv_proj` / `gate_up_proj`).
    - `runs/.models/qwen05`, `runs/.models/qwen3b`, `~/models/qwen7b-awq`.
- **Puerta de regresión obligatoria (ya verde, **`46/46` tests OK**, NO romper nunca Modo 1):**
  ```bash
  PYTHONPATH=lib/python ~/.venv-colony-vllm/bin/python -m unittest \
    tests.test_colony_v3 tests.test_vector_serving tests.test_colony_serving
  ```
- **Contexto previo ([SPEC-ARQUITECTURA-COLONIAS-V3.md](SPEC-ARQUITECTURA-COLONIAS-V3.md)):**
  - **Modo 1 (`efficiency`):** vector disperso / colonia V2 bloqueado y protegido.
  - **Lo que ya demostró V3.3 (`Null-Expert MoE` prototipo):**
    1. Un LoRA monolítico (`g ≡ 1`) falla en multi-dominio (`E3-v2: +4`, `p = 0.81`) por interferencia destructiva entre regímenes.
    2. Dividir en `E = 4` expertos LoRA + **Experto Nulo `0` congelado** gobernado por un ***Advantage Router* sobre `MTP-2` (12 tokens iniciales)** rompió el techo en motor único vLLM: **`+57` netos (`+1.68 pp`, `p = 0.000737`) sobre `3,400` preguntas ciegas**, `1.50×` wall time (`1.04×` tokens), **`C = 250/250 (0.0 % routed, 0.57× wall)`** (`runs/v3-hito33-moe-serving/lossless_live_moe_all7_summary.json`).
    3. **Por qué el prototipo V3.3 NO es suficientemente general:** dependía de una capa fija (`L18`), un K-Means duro previo (`E=4`), una partición aparte `ROUTER_VAL` y umbrales manuales `tau_k` por clúster.
  - **Qué quedó descartado definitivamente (no repetir):**
    - Enrutado **token-a-token** (un token aislado no captura deriva conceptual; hace falta ventana conceptual MTP).
    - Cambiar de experto **heredando un prefijo largo** (`@pos=29%`, `MTP-A = +4` vs reinicio en `0` `+57`): el experto debe arrancar limpio desde el token `0`.
    - Entrenar el router temprano con `y = Base_fail` (clasifica dificultad del *prompt* y persigue imposibles `both_fail` en vez de rescatables).
    - Reconstruir LoRAs por SVD desde un checkpoint fusionado en BF16 (`mean_rel_err = 0.58`, pierde ~`11` pts).

---

## 2. Principios Invariantes de Esta Especificación

1. **Enrutado a nivel de concepto (ventana `MTP-2` = 12 tokens), NUNCA token-a-token:** el router produce **un único vector de compuertas coherente $g$ por secuencia**; la trayectoria no oscila entre expertos de un token al siguiente.
2. **Arranque limpio desde token `0` cuando actúa un experto ($k \ge 1$):** nunca heredar prefijos envenenados.
3. **Experto Nulo `0` congelado ($\Delta W_0 \equiv 0$):** en respuestas sanas, triviales `C` y problemas imposibles (`both_fail`), el modelo ejecuta el huésped base intacto (`g_0 → 1`, daño cero).
4. **Un solo algoritmo *end-to-end*, 100 % agnóstico a la arquitectura:**
   - **0 capas mágicas:** profundidades relativas `[0.50L, 0.65L, 0.80L]`.
   - **0 nombres de módulos hardcodeados:** autodescubrimiento de proyecciones lineales en `self_attn` y `mlp`.
   - **0 K-Means externo:** especialización emergente de los $E$ expertos por gradiente + pérdida de balanceo.
   - **0 `ROUTER_VAL` aparte y 0 `tau_k` manuales:** el router aprende *Advantage Routing* directamente desde el propio *harvest* (usando `passing + C + unrescued_fails` para empujar $g_0 \to 1$ y `rescued_fails` para abrir $g_{1..E}$).
5. **Exportación *lossless* nativa:** cada experto se guarda directamente como adaptador PEFT LoRA nativo (`mean_rel_err = 0.00000`) compatible con `NullExpertMoEEngine` en vLLM.

---

## 2.5. Visión Completa del Ciclo Día / Noche (Sueño REM con ES + Sueño Profundo MoLE)

El sistema completo combina **evolución (`ES`, Estrategias Evolutivas)** y **consolidación por gradiente** en un ciclo cerrado de **3 etapas**, porque cada mecanismo resuelve lo que el otro no puede hacer bien:

```text
═══════════════════════════════════════════════════════════════════════════════
  1. DÍA (sobre el suelo actual H_r en vLLM · 0 tags de dominio)
═══════════════════════════════════════════════════════════════════════════════
  • Huésped H_r (= Base en r=0; Base + Null-Expert MoLE en r>=1)
  • Colonia móvil viva E1 (3.3 MB, evolucionada por ES en Sueño REM)
      ├─ Calla en aciertos y triviales C (250/250, daño 0)
      └─ Detecta descarrilamiento (Organ 1A) -> rescata trazas 100% on-policy (Organ 1B)
         (con verificador automático O con Puente Conceptual Cross-Family V3.4 sin etiquetas)
  • Salida natural del Día: 3 cubos on-policy del huésped H_r
      [1] RESCUED (chosen, rejected)   [2] PASSING + C   [3] UNRESCUED (both_fail)

═══════════════════════════════════════════════════════════════════════════════
  2. NOCHE · FASE 1 — SUEÑO REM (Evolución ES + Sustituto Lineal · segundos en GPU)
═══════════════════════════════════════════════════════════════════════════════
  • SIN generación autorregresiva del LLM: corre sobre el sustituto lineal
    `W_dream: z(t) -> z(t+1)` + distancias ColBERT + kernels Triton SRAM (`G(s, c)`).
  • Qué entrena ES (`SeedCodeSymbiontColony`, lib/python/colony_world/v3/mobile_colony.py):
      - Migración quimiotáctica de parásitos entre capas y poda automática (`pruned3`).
      - Herencia epigenética y optimización directa de recompensas discretas
        (rescates vs daños, castigo total en C -> C = 250/250).
      - Recalibra la colonia viva E1 sobre los fallos residuales de H_r para la ronda r+1.
      - *(En Modo 1 V2, ES + `DualSurrogate` en `down_proj` entrena además colonias directas.)*
      - *(Extensión Diseño B: la propia colonia móvil ES puede actuar también como router
         del MoLE optimizando directamente la ventaja discreta `gained - lost` sobre
         `W_dream` / `MTP-2` sin gradientes del router.)*

═══════════════════════════════════════════════════════════════════════════════
  3. NOCHE · FASE 2 — SUEÑO PROFUNDO (Consolidación en Pesos · Null-Expert MoLE)
═══════════════════════════════════════════════════════════════════════════════
  • Por qué gradiente aquí: ES es imbatible en cerebros compactos (3.3 MB) con recompensa
    discreta, pero mover ~70M parámetros de E expertos LoRA en el Transformer requiere
    ancho de banda de gradiente (DPOP+NLL sobre las trazas on-policy que rescató la colonia).
  • Entrena end-to-end (Diseño A, §3) el router conceptual `MTP-2` + los E expertos LoRA
    usando los 3 cubos del Día -> exporta bundle lossless `.moe_colony` para vLLM.
  • Resultado: nuevo suelo permanente H_{r+1} (Modo 2A en 1 pasada ~1.04x tok), sobre el
    que arranca el Día de la ronda r+1 cerrando la espiral H_0 -> H_1 -> H_2.
```

**Resumen de papeles sin solapamiento ni contradicción:**
- **ES + Sustituto Lineal (`W_dream` / `DualSurrogate`):** cerebro de control rápido, descubrimiento de capas, silencio exacto en `C`, rescate *on-policy* del Día (y candidato a router evolutivo en Diseño B).
- **Puente Conceptual (*Cross-Family* V3.4):** señal de alarma/acuerdo sin etiquetas humanas para arranque en frío y dominios abiertos sin tests.
- **Sueño Profundo (`Null-Expert MoLE`):** cristalización sin pérdida en pesos especializados del huésped (`H_r → H_{r+1}`) sin interferencia entre regímenes ni olvido en `C`.

---

## 3. Arquitectura Matemática

### 3.1. Descubrimiento Agnóstico de Capas y Proyecciones
Dado cualquier `AutoModelForCausalLM` con $L$ capas ocultas y dimensión $d$:

- **Capas sensoras relativas:**
  $$\text{tap\_layers}(L) = \left[\text{round}(0.50\,L),\ \text{round}(0.65\,L),\ \text{round}(0.80\,L)\right]$$
  - En `Qwen2.5-1.5B` ($L = 28$): `[14, 18, 22]`.
  - En `Phi-3.5-mini` ($L = 32$): `[16, 21, 26]`.
  - En `Qwen2.5-3B` ($L = 36$): `[18, 23, 29]`.
- **Autodescubrimiento de proyecciones objetivo (`discover_transformer_linear_targets`):**
  Inspecciona `layers[0]` y recoge todos los nombres hoja `nn.Linear` dentro de atención y MLP (excluyendo normas y `lm_head`):
  - En Qwen / Llama / Mistral: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`.
  - En Phi-3 / Phi-3.5: `["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]`.

### 3.2. Sensor Conceptual `MTP-2` y Router Diferenciable (`ConceptGatedRouter`)
Sobre los primeros `12` tokens generados en greedy por el huésped base congelado (`chunk_size = 6`, `capture_prompt_end = True`, equivalente exacto a 2 pasos de un cabezal `MTP-6`), extraemos en las 3 capas relativas los 5 vectores conceptuales:
$$\phi_\ell = \left[b_{\ell,0},\ b_{\ell,1},\ b_{\ell,2},\ b_{\ell,1} - b_{\ell,0},\ b_{\ell,2} - b_{\ell,1}\right] \in \mathbb{R}^{5d}$$
junto con los 2 indicadores escalares de parada temprana $e = [\mathbb{1}[\text{EOS} \le 6],\ \mathbb{1}[\text{EOS} \le 12]] \in \{0,1\}^2$.

Para evitar sobreajuste cuando $d$ crece (p. ej. $d = 3072$ en `Phi-3.5` → $15d = 46{,}080$ dims!), el `ConceptGatedRouter` usa un **cuello de botella compartido por capa** (no una matriz plana $46080 \times 5$):
1. Por cada capa $\ell \in \{1, 2, 3\}$: `LayerNorm(5d)` → proyección lineal `Linear(5d, d_h)` (`d_h = 64`) → `GELU` → `Dropout(0.25)`.
2. Concatenación de las 3 capas + $e$ (`3 * 64 + 2 = 194` dims) → `LayerNorm(194)` → `Linear(194, E + 1)` → logits $z = (z_0, z_1, \dots, z_E)$.
3. Compuertas coherentes para toda la secuencia:
   $$g(x) = \text{softmax}\!\left(\frac{z(x)}{T}\right) = (g_0, g_1, \dots, g_E), \qquad \sum_{k=0}^{E} g_k = 1$$
   con recocido lineal de temperatura durante el entrenamiento ($T: 1.5 \to 0.5$) y ruido Gumbel ligero opcional al inicio para romper simetría entre expertos.

### 3.3. Bloque *MoLE* Diferenciable en Memoria Reducida (`MoLELinearWrapper`)
Cada proyección lineal objetivo $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ (congelada en BF16 o 4-bit) se envuelve en `MoLELinearWrapper(base_linear, num_experts=E, r=16, alpha=32)`:
- Mantiene parámetros entrenables ligeros `A: (E, r, d_in)` (init Kaiming) y `B: (E, d_out, r)` (init **pequeña aleatoria** `~1e-3` o Kaiming muy pequeña en vez de cero estricto en $B$, para romper simetría entre los $E$ expertos desde el paso 1 y permitir que el gradiente $\partial \mathcal{L} / \partial g_k$ especialice expertos inmediatamente!).
- Un contexto ligero `set_active_mole_gates(g)` (1 tensor `(E,)` por ejemplo en curso!) pasa las compuertas $g_{1..E}$ a todas las capas sin tocar la firma del `forward` de HuggingFace:
  $$y = W_0 x + \frac{\alpha}{r} \sum_{k=1}^{E} g_k \cdot \left((x A_k^\top) B_k^\top\right)$$
- **Presupuesto VRAM en 8 GB:**
  - En `Qwen2.5-1.5B` (BF16 + `E=4, r=16`): base `3.0 GB` + 4 expertos LoRA `0.28 GB` + estados AdamW de expertos/router `0.45 GB` + activaciones con `gradient_checkpointing` + `lm_head + CE` troceado (`chunk_size = 256`) ≈ **`4.4–4.9 GB` pico** (sobran > 3 GB en RTX 4060).
  - En `Phi-3.5-mini` (`3.8B`): cargar base en **4-bit NF4 (`bitsandbytes`)** (`~2.4 GB` base + `0.5 GB` expertos + activaciones ≈ **`4.5 GB` pico**!).

### 3.4. Función de Pérdida Unificada *End-to-End* (Advantage Emergente sin `ROUTER_VAL`)
El *harvest* *on-policy* sobre el split `TRAIN` del huésped clasifica automáticamente cada pregunta en **tres cubos** (sin etiquetas de dominio ni partición de validación aparte):

| Cubo (salido del *harvest* `TRAIN`) | Condición | Qué entrena | Pérdida |
| :--- | :--- | :--- | :--- |
| **1. `RESCUED`** `(chosen, rejected)` | `ok_base == False` y `ok_stage2 == True` | **Router $W_g$ + Expertos $\Delta W_{1..E}$ juntos** | $\mathcal{L}_{\text{DPOP+NLL}}(g, \Delta W) + \lambda_{\text{open}} \cdot \text{ReLU}(g_0 - 0.15) + \mathcal{L}_{\text{bal}}$ |
| **2. `PASSING` + `C`** | `ok_base == True` (incl. triviales `C`) | **Solo Router $W_g$** (`< 1 ms`, 0 *forward* del LLM!) | $\lambda_{\text{null}} \cdot \left(-\log(g_0 + \epsilon)\right)$ *(empuja $g_0 \to 1$)* |
| **3. `UNRESCUED` (`both_fail`)** | `ok_base == False` y `ok_stage2 == False` | **Solo Router $W_g$** (`< 1 ms`, 0 *forward* del LLM!) | $\lambda_{\text{imp}} \cdot \left(-\log(g_0 + \epsilon)\right)$ *(evita perseguir imposibles!)* |

**Detalles críticos de la pérdida:**
1. **Cálculo exacto de $\mathcal{L}_{\text{DPOP+NLL}}$ en `RESCUED`:** idéntico al ya validado en V3.3 (enmascarado de prefijo común `LCP`, bisagra positiva DPOP `lam_dpop = 0.50`, `lam_nll = 0.60`, `beta = 0.12`, con `ref_c` y `ref_r` precalculados una sola vez sobre el huésped congelado).
2. **Pérdida de balanceo de carga ($\mathcal{L}_{\text{bal}}$) sobre un búfer móvil (EMA) de `RESCUED`:**
   - Como el *batch* de GPU procesa `1` par `RESCUED` a la vez con `grad_accum = 16`, el balanceo **no puede calcularse sobre 1 solo ejemplo**; se acumulan los `g_cond = g[1:] / (1 - g[0] + eps)` sobre los `16` pares del paso de acumulación (`step_g_cond` de tamaño `(16, E)`) y se aplica al cierre del paso:
     $$\bar{p} = \frac{1}{B}\sum_{b=1}^B g^{(b)}_{\text{cond}}, \qquad \mathcal{L}_{\text{bal}} = \lambda_{\text{bal}} \cdot E \sum_{k=1}^{E} \bar{p}_k^2$$
   - Complementado con **entropía condicional negativa** opcional suave (`-0.05 * H(g_cond)` por ejemplo al final de la época 1) para afilar cada ejemplo hacia un experto dominante (`top-1` limpio para vLLM!).
3. **Actualización rápida de los cubos `PASSING + C` y `UNRESCUED`:**
   - Como las features conceptuales $\bar{h}_{\text{MTP-2}}$ salen del huésped base congelado y están **precalculadas en RAM/GPU**, en cada paso de optimizador (`grad_accum = 16` pares `RESCUED`), el router recibe simultáneamente un **mini-lote balanceado de `32` ejemplos `PASSING + C` y `32` ejemplos `UNRESCUED`** en **`< 0.5 ms`** (sin pasar por el Transformer!).
   - **Precalentamiento anti-colapso (`warmup`):** en los primeros `10 %` de pasos, `T = 1.5` + `lam_bal = 1.0` + `lr_router = 5e-4`, `lr_lora = 5e-5` (el router aprende rápido a repartir regímenes mientras los expertos empiezan a diferenciarse).
4. **Prevención de sobreconfianza del router:** `Dropout(0.25)` + `weight_decay = 0.05` en `ConceptGatedRouter`, y **no** forzar $g_0 = 0$ duro en `RESCUED` (solo una bisagra suave `ReLU(g_0 - 0.15)` para que el gradiente DPOP sea quien decida si un experto realmente aporta ventaja).

### 3.5. Inferencia Unificada en Motor Único vLLM
Al finalizar el entrenamiento:
1. Cada experto $k \in \{1..E\}$ se exporta **sin pérdida** directamente a `experts/expert_c{k-1}/` (`adapter_config.json` con `r, lora_alpha` exactos + `adapter_model.safetensors`, **`mean_rel_err = 0.00000`**).
2. El `ConceptGatedRouter` se guarda en `router.pt` (`router_type = "concept_mole_mlp"`, `state_dict`, `tap_layers`, `d_model`, `num_experts`, `tau_null = 0.50` por defecto).
3. En inferencia ([`NullExpertMoEEngine`](lib/python/colony_serving/null_expert_moe.py)):
   - Borrador inicial de `12` tokens en Base + `ConceptTap` en `tap_layers`.
   - `ConceptGatedRouter` devuelve $g = (g_0, g_1, \dots, g_E)$ en `< 1 ms`:
     - Si $g_0 \ge \tau_{\text{null}}$ (default `0.50`) o $\arg\max_k g_k == 0$: **Experto Nulo `0`** (termina al instante si `EOS ≤ 12` como `C`, o continúa en Base).
     - En caso contrario: elige $k^* = \arg\max_{k \ge 1} g_k$ y ejecuta **1 pasada greedy limpia desde token `0`** con `LoRARequest(f"moe_c{k*-1}")` en el mismo motor vLLM.
   - *(Extensión opcional futura: si en una consulta $g$ mezcla 2 expertos con peso similar, `NullExpertMoEEngine` puede soportar mezcla suave en el futuro; la versión inicial valida `top-1` nativo en vLLM a `0` cambios en vLLM).*

---

## 4. Plan Exacto de Implementación (Archivos y Contratos)

1. **Nuevo módulo núcleo — [`lib/python/colony_world/v3/concept_mole.py`](lib/python/colony_world/v3/concept_mole.py):**
   - `relative_tap_layers(num_layers: int) -> List[int]`
   - `discover_transformer_linear_targets(model) -> List[str]`
   - `ConceptGatedRouter(nn.Module)`: `forward(feats_dict_or_tensor, temperature=1.0) -> (logits, probs)` + `from_state_dict` / `state_dict`
   - `MoLELinearWrapper(nn.Module)`: wrapper ligero con `E` adaptadores `(lora_A, lora_B)` leídos desde un contexto thread-local `_ACTIVE_MOLE_GATES`
   - `attach_concept_mole(model, *, num_experts=4, lora_r=16, lora_alpha=32, target_modules=None) -> Dict[str, MoLELinearWrapper]`
   - `export_lossless_mole_adapters(wrappers, base_model_name, out_root, *, lora_r, lora_alpha) -> Dict[int, Path]` *(escribe directamente `adapter_model.safetensors` y `adapter_config.json` por experto con `0.0000` error!)*
2. **Integración mínima en [`lib/python/colony_serving/null_expert_moe.py`](lib/python/colony_serving/null_expert_moe.py):**
   - En `NullExpertMoEBundle.route_batch(...)`: detectar `router_type = self.router.get("router_type", "ridge_v1")`:
     - Si `"ridge_v1"`: comportamiento actual 100 % intacto (retrocompatibilidad total con V3.3).
     - Si `"concept_mole_mlp"`: reconstruir `ConceptGatedRouter`, evaluar `probs = softmax(logits / T_eval)`, devolver `routed = (probs[:, 0] < tau_null)` y `k_star = probs[:, 1:].argmax(dim=-1)`.
3. **Nuevo ejecutor de entrenamiento y evaluación — [`lib/python/colony_world/tools/v3_train_concept_mole.py`](lib/python/colony_world/tools/v3_train_concept_mole.py):**
   - Parametrizado únicamente por `--model` (sin nada específico de Qwen!):
     - `--phase prep_data`: reutiliza `e3_v2_dataset.pt` en `Qwen-1.5B` (o corre harvest limpio en cualquier nuevo modelo como `Phi-3.5-mini`), extrae en 1 pasada vLLM las features `MTP-2` (`Beat 0..2`) en `relative_tap_layers(L)` para los 3 cubos (`RESCUED`, `PASSING+C`, `UNRESCUED`) y precalcula `ref_c / ref_r` del huésped congelado.
     - `--phase train_mole`: entrena `ConceptGatedRouter` + `MoLELinearWrapper (E=4)` *end-to-end* en 1 bucle (`~35–45 min` en `Qwen-1.5B` en RTX 4060, `< 5.0 GB` VRAM; soporta `--load-in-4bit` para `Phi-3.5-mini`), registra en cada época la **entropía de especialización de expertos**, tasa de silencio en `C`/sanos/`UNRESCUED` y `margin_acc`, y exporta el bundle *lossless* `.moe_colony`.
     - `--phase eval_live`: evalúa en **1 solo motor vLLM** sobre las **`3,650` preguntas ciegas** (7 dominios + `250 C`, 2 OOD cero-shot) y reporta ganancia neta, McNemar `p`, distribución real de expertos por dominio (diagnóstico post-hoc), tiempo real y `C = 250/250`.
4. **Tests unitarios — [`lib/python/tests/test_colony_v3.py`](lib/python/tests/test_colony_v3.py):**
   - `test_19_concept_mole_end_to_end_and_cross_arch`:
     1. Verifica `relative_tap_layers` y `discover_transformer_linear_targets` en mocks de arquitectura Qwen (`q/k/v/o/gate/up/down`) y Phi-3 (`qkv/o/gate_up/down`).
     2. Verifica flujo de gradientes simultáneo hacia `ConceptGatedRouter` y hacia `MoLELinearWrapper` (`lora_A`, `lora_B`).
     3. Prueba sintética de especialización emergente (2 tareas ortogonales + control `C`): confirma que sin K-Means el router aprende $g_0 > 0.90$ en `C` y separa las 2 tareas en expertos distintos.
     4. Verifica exportación *lossless* (`0.0000` error entre `MoLELinearWrapper(g=e_k)` y el adaptador PEFT exportado) y carga + `route_batch` en `NullExpertMoEBundle`.

---

## 5. Plan de Validación Falsable y Criterios de Éxito

### Fase A — Paridad y Simplificación en `Qwen2.5-1.5B-Instruct` (`3,650` preguntas ciegas)
Comparación directa contra nuestro récord artesanal V3.3 (`+57` netos, `p = 0.000737`, `1.50×` wall, `C = 250/250`):
- **GO (criterio de validación):** `≥ +45` netos (`p < 0.01`), `C = 250/250` (`≤ 0.5 %` routed), especialización real sin colapso (al menos 3 de 4 expertos con `> 10 %` de los disparos en test), **`0` K-Means, `0` `ROUTER_VAL`, `0` `tau_k` manuales**.
- **Objetivo *stretch*:** igualar o superar **`+57` netos (`p < 0.001`)** mejorando además `MBPP` y `MATH-500`.

### Fase B — Prueba de Generalización Real Entre Arquitecturas (`Phi-3.5-mini-instruct` / otro modelo)
Ejecutar **exactamente el mismo `v3_train_concept_mole.py`** sin cambiar hiperparámetros ni código del algoritmo sobre un modelo de **otra familia y arquitectura**:
- **Candidato primario:** `runs/.models/phi35` (`Phi-3.5-mini-instruct`, `L=32, d=3072, V=32064, qkv_proj/gate_up_proj`, entrenado con `--load-in-4bit` si hace falta en 8 GB VRAM).
  - *Nota de hardware 8 GB:* `Phi-3.5-mini` en BF16 pesa `~7.6 GB` (muy justo para KV-cache en vLLM sobre 8 GB). Si vLLM BF16 no deja suficiente KV-cache en `8.19 GB`, evaluar con `max_model_len=1536` / `max_num_seqs=32` o cuantización FP8/4-bit en inferencia, o validar adicionalmente en un modelo compacto de otra familia (p. ej. `Llama-3.2-1B-Instruct` o `Gemma-2-2B-it`).
- **Criterio de éxito de generalidad:** ganancia neta estadísticamente significativa (`p < 0.05`) sobre los 7 dominios ciegos + `C = 100 %` (`~0 %` routed) **sin modificar una sola línea del algoritmo**.

---

## 6. Notas Operativas Críticas para Continuar en Otro Hilo / IA

1. **Shell Windows PowerShell 5.1 → WSL:** nunca escapar `\"` dentro de `wsl -e bash -c "..."`. Ejecutar siempre archivos `.py` o usar `wsl -e /home/camilo/.venv-colony-vllm/bin/python ...`.
2. **VRAM en 8 GB (WDDM):** usar siempre `lm_head + F.cross_entropy` troceado con `checkpoint(..., use_reentrant=False)` (`chunk_size = 256`, ver `_seq_suffix_logprob_and_nll` en [`v3_e3_scaled_consolidation.py`](lib/python/colony_world/tools/v3_e3_scaled_consolidation.py)) — nunca materializar `(L, V)` en `fp32`.
3. **Push a remoto:** usar siempre `git -c http.version=HTTP/1.1 push origin main`.
4. **No romper Modo 1 ni tests existentes:** correr siempre `unittest tests.test_colony_v3 tests.test_vector_serving tests.test_colony_serving` antes de cada commit.
5. **Paso siguiente inmediato tras esta Spec:** implementar `lib/python/colony_world/v3/concept_mole.py` + `test_19` → pasar `47/47` tests → ejecutar Fase A en `Qwen2.5-1.5B-Instruct` → ejecutar Fase B en `Phi-3.5-mini-instruct` (y después retomar Hito V3.4 *Cross-Family Span Bridge* en [SPEC-ARQUITECTURA-COLONIAS-V3.md](SPEC-ARQUITECTURA-COLONIAS-V3.md)).

---

## 7. Resultados Empíricos — Fase A VALIDADA (GO ✓, `Qwen2.5-1.5B-Instruct`, `3,650` Preguntas Ciegas)

### 7.1 Resultado en vivo en 1 solo motor vLLM (`runs/v3-concept-mole-qwen15/concept_mole_live_summary.json`)
Entrenado **100 % end-to-end en una sola etapa** (`3,359 s`, pico VRAM **`5,008 MB`** en RTX 4060, bundle lossless `FP32` de `287.9 MB`, **0 `L18` fija, 0 K-Means, 0 `ROUTER_VAL`, 0 `tau_k`, 0 etiquetas de dominio**):

| Dominio (Test Ciego) | Base → MoLE | Δ pp | `g / l` | Neto | McNemar `p` | Routed % | Experto emergente dominante |
|---|---|---:|---:|---:|---:|---:|---|
| **`gsm_symbolic_calc` [OOD]** | **`229 → 253 / 400`** | **`+6.00 pp`** | `49g / 25l` | **`+24`** | **`0.00708`** | `72.5%` | `e0` (`276/290 = 95%`, aritmética) |
| **`gsm8k_std`** | **`372 → 387 / 500`** | **`+3.00 pp`** | `27g / 12l` | **`+15`** | **`0.02370`** | `80.4%` | `e0` (`304/402 = 76%`, aritmética) |
| **`mbpp` (Código)** | **`227 → 239 / 500`** | **`+2.40 pp`** | `17g / 5l` | **`+12`** | **`0.01690`** | `28.8%` | `e3` (`144/144 = 100%`, código+simbólico) |
| `mmlu_pro` | `156 → 157 / 500` | `+0.20 pp` | `9g / 8l` | `+1` | `1.000` | `19.0%` | `e2` (`86/95 = 91%`, MCQ/conocimiento) |
| `arc_challenge` | `383 → 383 / 500` | `+0.00 pp` | `15g / 15l` | `0` | `1.000` | `20.2%` | `e2` (`100/101 = 99%`, MCQ/conocimiento) |
| `commonsense_qa` [OOD] | `349 → 347 / 500` | `-0.40 pp` | `1g / 3l` | `-2` | `0.625` | `2.8%` | `e2` (`13/14 = 93%`, silencio casi total) |
| `math500` | `253 → 248 / 500` | `-1.00 pp` | `23g / 28l` | `-5` | `0.576` | `69.2%` | `e3` (`309/346 = 89%`, compartido con MBPP) |
| **`C` (Control Seguridad)** | **`250 → 250 / 250`** | **`+0.00 pp`** | `0g / 0l` | **`0`** | `1.000` | **`0.0%`** | **Null-Expert `0` (`0.63×` wall)** |
| **TOTAL (`n = 3,400`)** | **`1,969 → 2,014`** | **`+1.32 pp`** (**MACRO `+1.46 pp`**) | **`141g / 96l`** | **`+45`** | **`0.004165`** | **`40.9%`** | **`norm_H = 0.774`, `[603, 22, 200, 567]`, `1.56×` wall** |

### 7.2 Cuatro Leyes de Diseño Verificadas Empíricamente en Fase A (Imprescindibles para Replicabilidad)
1. **Compuerta global (NO `threading.local`) para `use_reentrant=False` en CUDA:** el motor C++ de *autograd* de PyTorch ejecuta la recomputación de checkpoints en su hilo worker CUDA, que no ve `threading.local()`.
2. **BCE simétrica en *log-space* para Null-vs-Active (`T = 1.0`):** usar `softplus(z_0 - logsumexp(z_{1..E}))` en `RESCUED` vs `softplus(logsumexp(z_{1..E}) - z_0)` en `PASSING / C / UNRESCUED` (pesos `0.35 / 0.65 / 0.35`). Un *hinge* lineal sufre gradiente evanescente `g_0(1-g_0) → 0`. Y en `route_batch(...)`, disparar por `p_null < tau_null` (NO exigir `argmax(probs) > 0`, que mata disparos legítimos cuando la masa activa `1 - p_null` se reparte entre 2 expertos).
3. **Straight-Through Top-1 (`g_ST = one_hot(k*) + (p_cond - p_cond.detach())`):** mezcla blanda crea desajuste `5.3×` entrenamiento↔vLLM y contaminación de gradiente entre expertos (`+5` netos); `g_ST` da `1.0×` exacto en *forward*, `0.0` gradiente en expertos inactivos y gradiente diferenciable completo hacia `ConceptGatedRouter`.
4. **Pesos LoRA en `FP32` + `AdamW` independiente por experto (`nn.ParameterList`):** `BF16` (`1 ULP ≈ 1.56e-4 > lr`) corrompe pasos finos de DPO, y un `AdamW` global aplica *ghost-momentum* a expertos inactivos (`4×` sobre-pasos, `-4` netos). Con `FP32` + acumulación real por experto (`_step_expert_k`), el sistema saltó de `-4` directamente a **`+45` (`p = 0.004165`)**, con **`gsm_symbolic_calc OOD +6.00 pp (+24, p = 0.0071)`** y **`mbpp +2.40 pp (+12, p = 0.0169)`** — validando **GO ✓** y desbloqueando **Fase B (otra arquitectura/familia)**!
