# SPEC-COLONIAS-CONDICIONALES-LATENTES (Colony-V3)

> Contrato de diseño vivo para **Colonias Especialistas de Disparo Condicional con Loop Latente Top-Down**.
> Cualquier desviación o simplificación respecto a los 5 bloques aquí definidos debe quedar explícitamente documentada y aprobada antes de implementarse.

---

## 1. Motivación desde primeros principios (por qué abandonamos seguir escalando LoRA greedy)

Cuatro líneas independientes (V1 merge denso `+52`, V2 `H_0` congelado `+51` media, V2.1 Gen 5 con `833` pares nuevos `k=16` `e0=+3`, y V2.2 Maestro `Qwen2.5-3B` greedy `961` trazas `e0=+3` con `NLL=0.1206`) confirmaron el mismo techo greedy de `~+50` en `Qwen2.5-1.5B-Instruct`:
- Con `300–1,000` trazas y un verificador binario (`1 bit / 400 tokens`), cualquier edición en pesos compartidos del modelo `Instruct` entra en *churn* simétrico (`gained ≈ lost`) una vez cosechados los `+52` iniciales.
- Sin embargo, **`Pass@4` sí subió de `436 -> 455/600` (`+19`, equivalente a `~+108` preguntas en `3,400`)**, confirmando que el margen real del “mono ilustrado” (`Pass@1 = 58%` vs `Pass@4 = 75–76%`, `~+530` preguntas ciegas) sigue vivo dentro del soporte de `Qwen2.5-1.5B`.
- Por otro lado, la colonia viva siempre-encendida de Gen 5 rescató `+14` problemas en `tau=0.0`, pero rompió `-10` en `anc` (`56 -> 46`) por apagar neuronas en el 100% de los tokens, incluso cuando el huésped iba seguro.

---

## 2. Contrato de arquitectura (5 bloques obligatorios)

### Bloque A — Huésped congelado + Aislamiento por regímenes Beat-0 + Seguridad Ley 18
- **Huésped congelado:** `H_3^v2` (`H_0` congelado + los 4 adaptadores acumulativos validados `+52`, `p=0.0048`) cargado mediante `lib/python/colony_world/v3/regime_host.py`.
- **Enrutado no supervisado:** Beat-0 relativo `[0.50L, 0.65L]` (`[14, 18]` en Qwen-28L, `K=4`) + `RelativeLey18Guard` *fail-closed* que garantiza `C = 250/250` con intervención exacta `0.0`.
- **Invariante:** ningún peso del huésped vuelve a mutar; toda la plasticidad nueva vive en las colonias.

### Bloque B — Silencio por defecto + Disparo condicional por entropía + Loop latente *top-down*
- **Implementación:** `lib/python/colony_world/v3/procedural_colony.py` (`observe_only`, `F_init/Z_init`, `ColonyHost.generate_gated`) y `lib/python/colony_world/v3/procedural_kernels.py` (`observe_u_ema`).
- **Física causal por paso `t` (`T=1` sobre la misma KV cache):**
  1. **Iteración 0 (`observe_only=True`):** el huésped corre 100% intacto (`0.000000` de perturbación sobre `u`). La colonia actualiza en modo solo-lectura `(ema, A, Az, life, u_ema)` y acumula el campo de mensajes de toda la profundidad `(F_top, Z_top)` (capas `0..L-1`).
  2. **Si $H_t^{(0)} < \tau_H$ (~85–92% de los tokens):** se acepta el token intacto del huésped (cero daño en `anc`, cero interferencia).
  3. **Si $H_t^{(0)} \ge \tau_H$ (~8–15% de los tokens = bifurcaciones críticas):** la colonia despierta (`on=1`) y re-evalúa **solo ese paso `T=1`** en la misma ranura `c` de KV cache, realimentando el campo *top-down* `(F_top, Z_top)` de la capa final de vuelta a la capa 0, hasta `latent_loops` iteraciones (con parada temprana en cuanto $H_t < \tau_H$).
- **Paridad en entrenamiento (Mode-A):** se calcula $H_t^{(0)}$ (y `(F_top, Z_top)`) en 1 pasada `no_grad` y se aplica exactamente `on_t = 1[H_t^(0) >= tau_H]`, concentrando el 100% del crédito causal (`amp.grad` + aprendizaje Baldwin `code -> birth`) en las bifurcaciones reales.

### Bloque C — Puentes *cross-layer*, *concept beats* temporales y sensor de deriva
- Reutiliza íntegramente `ProceduralColony`: `SharedProceduralBasis`, `species`, `birth`/`code`, puentes móviles `(layer_r, res_patch, mlp_patch, layer_w >= layer_r, mlp_w)`, EMA multiescala `RHOS = (0.0, 0.5, 0.85, 0.96)` (ventanas conceptuales de `1..25` tokens), campo de mensajes `(A, Az)`, plasticidad en vida `h_life` (`eta`) y compuerta sensorial por neurona `sensory_off`.
- **Extensión opcional tras Hito 1/2:** añadir distancia al manifold de aciertos `d_pass(h_t)` (`mobile_colony.py:fit_multilayer_passing_manifold`) como segundo disparador para capturar errores "seguros pero desviados" donde $H_t^{(0)} < \tau_H$.

### Bloque D — Dos huéspedes (`SmolLM2-135M -> Qwen2.5-1.5B`) + Islas ortogonales + Calibración especialista
- **Fase 1 en `SmolLM2-135M` (`smol_dream_phase1.py`):** evolucionar **3 islas topológicas ortogonales** bajo el protocolo `on_t = 1[H_t^(0) >= tau_H]` (sin `poff_floor` artificial — objetivo puro de fidelidad vectorial hacia `Qwen` en bifurcaciones + estabilidad `ended/rep4`):
  - Isla A: puentes tempranos-medios (cambio de planteamiento),
  - Isla B: puentes medios-tardíos (resolución aritmética/lógica),
  - Isla C: puentes largos + apagado selectivo (ruptura de bucles).
- **Fase 2 en `Qwen2.5-1.5B` (`qwen_transplant_phase2.py` / calibrador especialista):**
  - Trasplante real del genoma germinal (`ProceduralColony.transplant(..., from_germline=True)`) de las 3 islas sobre `H_3^v2` congelado.
  - Calibración especialista corta por régimen Beat-0 (`G_cal = 3–4`):
    - **Mode-A focalizado en bifurcaciones:** `on_t = 1[H_t^(0) >= tau_H]`, pérdida NLL/margen concentrada en los tokens disparados + ventana causal de 16 tokens tras cada disparo (reutilizando trazas verificadas on-policy + `teacher_proj_q3b/teacher_harvest_dataset.pt`).
    - **Mode-B con cobertura marginal:** Colonia 1 maximiza rescate neto (`res_acc` con `anc_drop <= 1%` y `C = 100%`); Colonias 2 y 3 maximizan **rescates complementarios** sobre los fallos restantes de `H_3^v2` + colonias previas.

### Bloque E — Inferencia en dos niveles + Selector sin verificador en test
- **Nivel 1 (1 pasada condicional, `~1.12×`):** `H_3^v2` + Colonia especialista #1 del régimen `k` despertando solo en $H_t^{(0)} \ge \tau_H$.
- **Nivel 2 (Exploración causal multi-colonia + `CrossAttnSelectorV2`, `~1.8–2.2×` medio):**
  - Preguntas fáciles (entropía pico baja en pasada 0 de `H_3^v2`) → terminan en 1 pasada (`1.0×`).
  - Solo preguntas inciertas → lanzan en paralelo las 3 colonias especialistas ortogonales (`tau = 0.0` determinista o baja T) y `CrossAttnSelectorV2` (`lib/python/colony_world/v3/selector_v2.py` + `entropy_pivots.py`, **cero verificador ni parser en test**) elige la trayectoria ganadora.

---

## 3. Puertas de falsación (Hito 1 → Hito 4)

| Hito | Qué valida | Criterio de paso |
|---|---|---|
| **Hito 1** | Bloque B en `CAL_VAL` (`102` Qs, `H_3^v2`) | Paridad exacta `0/102` con `tau_H=1e9`; recuperación de `anc` frente al `-10` de `always_on`; medición real de `fire_rate`, `flip_rate` y `H_bef -> H_aft` |
| **Hito 2** | Bloque D en régimen `e0` (`math500 + gsm8k_std`) | 3 islas condicionales en `SmolLM2` → trasplante real → 3 colonias especialistas calibradas en `Qwen` con cobertura complementaria real y `anc_drop <= 1%` |
| **Hito 3** | Bloque E en el blind real de `e0` (`1,000` Qs) | Medir Nivel 1 vs Oráculo causal `[H_3^v2 + 3 colonias]` vs `Pass@4` térmico (`T=0.75`) vs Nivel 2 real con `CrossAttnSelectorV2` sin verificador |
| **Hito 4** | Escalado a `K=4` regímenes y `3,650` ciegos + `C=250/250` | Solo si Hito 3 bate limpiamente a `H_3^v2` y al control térmico equivalente |
