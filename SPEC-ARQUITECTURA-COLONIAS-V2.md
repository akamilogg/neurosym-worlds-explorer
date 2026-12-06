# SPEC · Arquitectura de Colonias V2: hábitat completo de 24 capas, red causal propia y sustituto dual (sueño + día)

Estado (05/12/2026): **implementada y probada con suite unitaria (`test_colony_net.py`)**. Migra la línea de simbiontes desde los prototipos incrementales de 11 capas (`0:11`) hacia la arquitectura objetivo descrita en [VISION-SUENO-Y-CONSOLIDACION](VISION-SUENO-Y-CONSOLIDACION.md) y [SPEC-PARASITOS-CANAL-SINERGIA](SPEC-PARASITOS-CANAL-SINERGIA.md).

## 1. Correcciones previas aplicadas sobre la línea existente (auditoría de `f2945ab` y `6613b7c`)

Antes de construir V2 se cerraron los defectos detectados en el código actual:

1. **Crédito de rescates en el sustituto de respuesta entera (`parasite_ps1.py`):** en `seq_n`, `kst = argmin_k(m_k + shift_k)` era correcto para *daños* pero atribuía *rescates* al paso con menor margen positivo residual (a menudo un paso que nunca falló). Ahora los rescates acreditan exclusivamente a los pasos que fallaban antes ($m_k \le 0$) y cruzaron 0.
2. **Eliminación de rescates fantasma a `-1e-4` en `cmd_day` (`parasite_nights.py`):** en el sustituto de 1 token, cuando `right != (m_real > 0)` (fallo de tercer token o de paso posterior), `life_valid` marca la pareja mundo-pregunta como inerte en lugar de dejarla en `-1e-4` con `G` activa.
3. **Verificación en `holdout` disjunto y post-homeostasis (`parasite_nights.py`):**
   - `round_questions` reserva un `holdout` disjunto de la cola de cada ronda para `--verify`, garantiza cuota mínima de `C` (`--min-c 50`) y corrige la fuga latente de grupos extendidos (`Lin`) en cadenas que no los listan en `days`.
   - `--verify` evalúa el candidato real **después** de aplicar la rebaja homeostática `H1` y pondera equilibradamente por grupo.
   - `H1` escala por el **máximo** de norma por capa (`nl.max(1)`) en lugar de la media sobre capas ocupadas (que desactivaba `H1` en pilas mixtas `0:11 + 0:24`).
   - `cmd_init` añade `--seq`, `--always`, `--verify-holdout` y `--min-c`; `cmd_judge` reporta `p_over_A` (sobre los clústeres independientes de `A`) y `p_questions` (test de signos sobre preguntas) junto a `se_worlds`.
   - `parasite_ps1.py` guarda `layers=f"{lo}:{hi}"` en `writes.pt` y usa `merit_net` en métricas de `merit-net-*`.
4. **Sondas de generación (`parasite_gen_probe.py`):** separa `d1_pos` (al final del prompt) de `d1_neg` (tras `-`), añade `sign_k0` real (`-` vs dígito en `k = 0`) y añade sonda no lineal `--mlp` (1 capa oculta) para verificar si existen dígitos codificados de forma no lineal en capas `10–17`.

## 2. Arquitectura V2: red de parásitos sin restricciones de capa y con conexiones propias

Implementada en [`lib/python/colony_world/colony_net.py`](lib/python/colony_world/colony_net.py):

### 2.1. Hábitat completo (`0:24`) sin regiones fijas + presupuesto que preserva la densidad
- **Sin división manual de papeles:** cualquier parásito vive en cualquier capa $l \in [0, L-1]$ (24 capas completas por defecto) y puede migrar tanto por aristas del sustrato como mediante saltos largos de capa (`p_jump = 0.05`). Evoluciona libremente su amplitud de escritura en Qwen ($\alpha_i$), su puerta contextual ($\gamma_i, u_i, w_{x,i}$), su emisión al bus privado ($p_i^{\text{emit}}, e_i$) y su modulación no lineal de relevo ($m_i$).
- **Presupuesto global que preserva la densidad (`budget_mode="global"`):** sustituye el antiguo `1 / sqrt(cnt_layer)` (que daba la misma norma `1,0` a una capa con 40 parásitos que a una con 400) por una escala base común por mundo `1 / sqrt(node_cap * max(n_w / L, 1))`, más techo de seguridad por capa (`layer_cap = 1.0`) y techo global RMS entre capas (`global_cap = 1.0`). Así la evolución **puede apagar capas innecesarias** (norma $\to 0$) y concentrar presupuesto donde rinda, sin que 24 capas inyecten el doble de energía que 11.
- **Compuerta abierta de inicio (`gate_bias = +1.5`):** arranca en $\sigma(1,5) \approx 0,82$, evitando la inanición de veredictos en Darwin detectada en `COMPOSICION §16.6`.

### 2.2. Conexiones propias de los parásitos: bus causal multi-salto + crédito direccional hacia atrás
- **Bus causal privado por suma prefija (`causal_bus_forward`):** cada parásito en la capa $l$ publica $p_i^{\text{emit}} e_i(s) \in (-1, 1)^C$ ($C = 8$ por defecto) en el bus privado de la colonia. La suma prefija exclusiva por capas (`cumsum` en GPU, $O(W \cdot B_s \cdot L \cdot C)$, $< 0,05\text{ ms}$) entrega a la capa $l$ la señal agregada de **todas las capas estrictamente anteriores $l' < l$**:
  - **Atajos directos en 1 salto ($l_1 \to l_2$):** una colonia puede puentear directamente de capa 1 a capa 22 sin pasar por las 20 capas intermedias de Qwen ni interferir en su residual stream.
  - **Cómputo no lineal en 2 saltos (`n_hops = 2`):** los parásitos en capas intermedias combinan multiplicativamente su propia percepción local $x_{i,s}$ con el bus entrante $s_{\text{in}}$ y republcan al bus, habilitando interacciones bilineales/condicionales dentro de la propia red de parásitos.
  - **Recurrencia temporal (`step_decay`):** opcionalmente conserva estado del bus entre pasos sucesivos de la misma respuesta (signo $\to$ cifra 1 $\to$ cifra 2).
- **Crédito direccional hacia atrás exacto (`causal_bus_backward_credit`):** la sensibilidad de cada actuador respecto al bus ($\partial a_{j,s}/\partial s_{\text{in}}$) se propaga hacia atrás en una sola suma prefija inversa por capas (`reverse cumsum`), con signo estricto y conservación exacta de energía. Un emisor puro con $\alpha_i = 0$ (que no escribe nada en Qwen) sobrevive y se reproduce cobrando por la ayuda que sus emisiones provocan en actuadores posteriores.
- **Controles falsables integrados:** `live`, `cut` ($S_{\text{in}} = 0$), `shuffle` (bus permutado entre preguntas) y `no_credit` ($\lambda = 0$), más `--diagnostic-split` opcional sólo para ablaciones.

## 3. Aceleración de sueño, trazado, día y verificación (`dual_surrogate.py`)

Implementada en [`lib/python/colony_world/dual_surrogate.py`](lib/python/colony_world/dual_surrogate.py) y el ejecutor [`lib/python/colony_world/tools/colony_sleep.py`](lib/python/colony_world/tools/colony_sleep.py):

1. **Trazado `fast_seq_trace` (1 pasada + poda de pasos inalcanzables):** una sola pasada *forward* sobre `pid + ref[:-1]` compartida por todos los pasos $k$ de la respuesta, saltando la retropropagación en pasos con $m_k > 8.0$ (imposibles de voltear bajo cota 4 %), y capturando simultáneamente $X_{\text{step}}$ y $Z_{\text{step}}$ (PCA-8 sin supervisión por capa y paso).
2. **Día, verificación y juez exactos en 1 pasada (`forced_steps_exact`, `--fast-day`):** sustituye la generación autorregresiva de 8 pasos (`generate_rows`) por una única pasada *teacher-forced* usando la equivalencia exacta $\text{greedy\_right} \iff \min_k m_k > 0$ ($\sim 5\times$ más rápido).
3. **Sustituto dual cuadrático (`DualSurrogate`) para sueño y día rápido:** combina el núcleo lineal de respuesta entera con calibración cuadrática de región de confianza $(\alpha_g, \gamma_g, b_g)$ ajustada por *ridge* en $< 1\text{ ms}$ sobre un pequeño conjunto ancla exacto (p. ej. 24–40 preguntas). Incluye una **compuerta automática de región de confianza** (`gate_ok`, `median_gap_calibrated`, `step_agree_calibrated`) y cribado rápido de 11 escalas post-homeostasis en $< 0,1\text{ s}$.
4. **Sueño acelerado y regularizado:** muestreo priorizado cerca de la frontera $|m| = 0$ (`--prio-temp 1.5`) + sueño ruidoso (`--margin-noise 0.15`, Hoel / *World Models*).
5. **Ejecución real en una sola pasada (`SinglePassColonyHook`):** ejecuta una `ColonyNet` congelada directamente dentro de un único *forward* de Qwen, leyendo activaciones vivas capa a capa, actualizando el bus causal propio e inyectando escrituras en `down_proj` sin segunda pasada.
6. **Banco condicional `mem1` (`parasite_world/tasks.py`):** pares simétricos de memoria de 1 bit con techo estático $\approx 0$ garantizado por construcción ([SPEC-BANCO-MEMORIA-SIMBIONTE](SPEC-BANCO-MEMORIA-SIMBIONTE.md)).

## 4. Comandos de uso (sobre GPU con Qwen2.5-0.5B-Instruct)

```bash
cd lib/python

# 1. Trazado rápido multi-paso de las 24 capas (incluyendo mem1, T, C y mid3)
python colony_world/tools/colony_sleep.py trace ../../runs/v2-pool \
  --groups "T=archivedp4+archivedp8;C=table1+add2+compare2+update2last+update2first;L=mid3;M=mem1"

# 2. Fase de sueño V2 (24 capas libres, bus causal de 2 saltos, sueño ruidoso y repaso priorizado)
python colony_world/tools/colony_sleep.py sleep ../../runs/v2-live \
  --pool ../../runs/v2-pool/pool_v2.pt --train-groups T,L,M,C \
  --mode live --budget-mode global --ticks 2000 --margin-noise 0.15 --prio-temp 1.5

# Controles falsables (misma semilla y presupuesto)
python colony_world/tools/colony_sleep.py sleep ../../runs/v2-cut \
  --pool ../../runs/v2-pool/pool_v2.pt --train-groups T,L,M,C --mode cut --ticks 2000
python colony_world/tools/colony_sleep.py sleep ../../runs/v2-shuffle \
  --pool ../../runs/v2-pool/pool_v2.pt --train-groups T,L,M,C --mode shuffle --ticks 2000

# 3. Calibración del sustituto dual en anclas exactas + evaluación en vivo SinglePassColonyHook
python colony_world/tools/colony_sleep.py day-verify ../../runs/v2-verify \
  --pool ../../runs/v2-pool/pool_v2.pt --colony ../../runs/v2-live/colony.pt --anchors 32

# 4. Noches sucesivas ya corregidas (con --seq, holdout disjunto y --fast-day 5x más rápido)
python colony_world/tools/parasite_nights.py init ../../runs/nights-v2 \
  --pool runs/parasite-nights/pool24/pool.pt --days T,L,Q --seq --homeostasis \
  --verify 0,0.25,0.5,1 --verify-holdout 48 --min-c 50
python colony_world/tools/parasite_nights.py day ../../runs/nights-v2 --round 2 --fast-day
```
