# SPEC · Arquitectura de Colonias V2: hábitat completo de 24 capas, red causal propia y sustituto dual (sueño + día)

Estado (06/12/2026): **implementada, verificada (`44/44` tests en `test_parasite_reciprocity.py` + `test_colony_net.py`) y validada experimentalmente en GPU (`Qwen2.5-0.5B-Instruct` y maestro `Qwen2.5-1.5B-Instruct`)**. Migra la línea de simbiontes desde los prototipos incrementales de 11 capas (`0:11`) hacia la arquitectura objetivo descrita en [VISION-SUENO-Y-CONSOLIDACION](VISION-SUENO-Y-CONSOLIDACION.md) y [SPEC-PARASITOS-CANAL-SINERGIA](SPEC-PARASITOS-CANAL-SINERGIA.md).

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
- **Presupuesto global que preserva la densidad (`budget_mode="global"`):** sustituye el antiguo `1 / sqrt(cnt_layer)` (que daba la misma norma `1,0` a una capa con 40 parásitos que a una con 400) por una escala base común por mundo `1 / sqrt(max(n_w / L, 1))`, más techo de seguridad por capa (`layer_cap = 1.0`) y techo global RMS entre capas (`global_cap = 1.0`). Así la evolución **puede apagar capas innecesarias** (norma $\to 0$) y concentrar presupuesto donde rinda, arrancando con norma útil ($\sim 0,45$) sin que 24 capas inyecten el doble de energía que 11.
- **Compuerta abierta de inicio (`gate_bias = +1.5`) y lectura del bus silenciosa al nacer (`u_read` atenuado):** arranca en $\sigma(1,5) \approx 0,82$, evitando la inanición de veredictos en Darwin (`COMPOSICION §16.6`), mientras `W0[:, 4:4+C] *= 0.05` y `U[:, :, 4:4+C] *= 0.25` impiden que emisiones aleatorias tempranas contaminen las puertas locales.

### 2.2. Conexiones propias de los parásitos: bus causal multi-salto + crédito contingente hacia atrás
- **Bus causal privado por suma prefija (`causal_bus_forward`):** cada parásito en la capa $l$ publica $p_i^{\text{emit}} e_i(s) \in (-1, 1)^C$ ($C = 8$ por defecto) en el bus privado de la colonia. La suma prefija exclusiva por capas (`cumsum` en GPU, $O(W \cdot B_s \cdot L \cdot C)$, $< 0,05\text{ ms}$) entrega a la capa $l$ la señal agregada de **todas las capas estrictamente anteriores $l' < l$**:
  - **Atajos directos en 1 salto ($l_1 \to l_2$):** una colonia puede puentear directamente de capa 1 a capa 22 sin pasar por las 20 capas intermedias de Qwen ni interferir en su residual stream.
  - **Cómputo no lineal en 2 saltos (`n_hops = 2`):** los parásitos en capas intermedias combinan multiplicativamente su propia percepción local $x_{i,s}$ con el bus entrante $s_{\text{in}}$ y republcan al bus, habilitando interacciones bilineales/condicionales dentro de la propia red de parásitos.
  - **Recurrencia temporal (`step_decay`):** conserva estado del bus entre pasos sucesivos de la misma respuesta (signo $\to$ dígito 1 $\to$ dígito 2 o pasos de razonamiento).
- **Crédito direccional contingente hacia atrás (`causal_bus_backward_credit`):** la sensibilidad de cada actuador respecto al bus ($\partial a_{j,s}/\partial s_{\text{in}}$) se propaga hacia atrás en una sola suma prefija inversa por capas (`reverse cumsum`), con signo estricto y conservación exacta de energía. Crucialmente, la tasa transferida es **contingente al uso real del bus**, $\lambda_{\text{eff}} = \lambda \cdot \frac{|u \cdot s_{\text{in}}|}{|u \cdot s_{\text{in}}| + |\gamma_q| + 1}$, eliminando el impuesto plano del 40 % que penalizaba `live < cut` cuando bastaba percepción local.
- **Gradiente Lamarckiano completo y crédito parcial acotado (`--step-credit`, `--prefix-credit`):**
  - El modo `--learn lamarck` propaga el gradiente direccional completo por actuadores, emisores del bus y proyecciones `PCA-8` (`z_s`) en `fp16 bmm` en GPU.
  - En respuestas multi-token que todavía fallan ($M_{\text{old}} \le 0$ y $M_{\text{new}} \le 0$), `--step-credit` añade un crédito acotado $\pm (\text{step\_credit}/K)\cdot\kappa$ por cada token que cruza $0$, **sin diluir nunca el castigo completo $-1{,}0\cdot\kappa$ por daños en `C` ni el premio $+1{,}0\cdot\kappa$ de respuesta completa** (coste adicional: `0,0 ms`). La opción `--prefix-credit` restringe este crédito parcial hasta la primera bifurcación fallida $k^*$ en orden causal autorregresivo.
- **Controles falsables integrados:** `live`, `cut` ($S_{\text{in}} = 0$), `shuffle` (bus permutado entre preguntas) y `no_credit` ($\lambda = 0$), más `--diagnostic-split` opcional sólo para ablaciones.

## 3. Aceleración de sueño, trazado, día y verificación (`dual_surrogate.py`)

Implementada en [`lib/python/colony_world/dual_surrogate.py`](lib/python/colony_world/dual_surrogate.py) y el ejecutor [`lib/python/colony_world/tools/colony_sleep.py`](lib/python/colony_world/tools/colony_sleep.py):

1. **Trazado `fast_seq_trace` (1 pasada + poda de pasos inalcanzables):** una sola pasada *forward* sobre `pid + ref[:-1]` compartida por todos los pasos $k$ de la respuesta, saltando la retropropagación en pasos con $m_k > 8.0$ (imposibles de voltear bajo cota 4 %), y capturando simultáneamente $X_{\text{step}}$ y $Z_{\text{step}}$ (PCA-8 sin supervisión por capa y paso).
2. **Día, verificación y juez exactos en 1 pasada (`forced_steps_exact`, `--fast-day`):** sustituye la generación autorregresiva de 8 pasos (`generate_rows`) por una única pasada *teacher-forced* usando la equivalencia exacta $\text{greedy\_right} \iff \min_k m_k > 0$ ($\sim 5\times$ más rápido).
3. **Sustituto dual cuadrático (`DualSurrogate`) para sueño y día rápido:** combina el núcleo lineal de respuesta entera con calibración cuadrática de región de confianza $(\alpha_g, \gamma_g, b_g)$ ajustada por *ridge* en $< 1\text{ ms}$ sobre un pequeño conjunto ancla exacto (p. ej. 24–40 preguntas). Incluye una **compuerta automática de región de confianza** (`gate_ok`, `median_gap_calibrated`, `step_agree_calibrated`) y cribado rápido de 11 escalas post-homeostasis en $< 0,1\text{ s}$.
4. **Sueño acelerado y regularizado:** muestreo priorizado cerca de la frontera $|m| = 0$ (`--prio-temp 1.5`) + sueño ruidoso (`--margin-noise 0.15`, Hoel / *World Models*).
5. **Ejecución real en una sola pasada (`SinglePassColonyHook`):** ejecuta una `ColonyNet` congelada directamente dentro de un único *forward* (y en decodificación autorregresiva incremental `model.generate` con KV-cache y lotes `start` por fila), leyendo activaciones vivas $x_l$ y proyecciones `PCA-8` causales de entrada de capa $z_l$, actualizando el bus causal + `step_decay` e inyectando escrituras en `down_proj` sin segunda pasada.
6. **Consolidación agnóstica de trazas de razonamiento (`lib/python/colony_world/tools/onpolicy_sleep.py`):** implementa el ciclo general Día (trazas *on-policy* de producción o trazas de un maestro de la misma familia) $\to$ poda automática de bifurcaciones ($m_0 \le 1{,}5$, conservando todos los $m_0 \le 0$ y podando $\sim 88\text{–}89\,\%$ de la prosa ya *greedy*) $\to$ Sueño V2 en $W$ mundos paralelos $\to$ selección del campeón desplegable $w^* = \arg\max_w \text{holdout\_bal}$ $\to$ evaluación en **generación *greedy* libre real** sobre reservadas no vistas.
7. **Banco condicional `mem1` (`parasite_world/tasks.py`):** pares simétricos de memoria de 1 bit ([SPEC-BANCO-MEMORIA-SIMBIONTE](SPEC-BANCO-MEMORIA-SIMBIONTE.md)).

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

# 4. Noches sucesivas V2 completas (T -> L -> Q -> Lin + C) y on-policy Day-Replay
python colony_world/tools/colony_sleep.py nights ../../runs/v2-nights-live-lamarck \
  --pool ../../runs/v2-nights-pool/pool_v2.pt --days T,L,Q --always C \
  --mode live --budget-mode global --worlds 8 --learn lamarck --ticks 2000

python colony_world/tools/onpolicy_sleep.py collect ../../runs/v2-onpolicy-lin-pool --target linear
python colony_world/tools/onpolicy_sleep.py run ../../runs/v2-onpolicy-lin-sc00 \
  --pool ../../runs/v2-onpolicy-lin-pool/onpolicy_pool.pt --mode live --worlds 8 --step-credit 0.0 --ticks 2500
```

## 5. Evidencia experimental V2 en `Qwen2.5-0.5B-Instruct` (RTX 4060 8 GB, 06/12/2026)

Todas las evaluaciones son sobre conjuntos reservados **no vistos** y `holdout` estrictamente disjunto. Velocidades medidas en GPU: Sueño 24L × 8 mundos × 2 saltos = **45–117 s** (2000–3000 ticks), Fast-Day `DualSurrogate` = **11–39 s** (`agree = 0,970–0,996`, `gate_ok = True`), Juez exacto de 1 pasada sobre 1100–1300 reservadas = **122–162 s**.

### 5.1. Cadena de 3 y 4 noches sucesivas (`T → L(mid3) → Q(archivedq8) → Lin(linear)`, ensayando `C`, 24L desde cero)

Base Qwen reservadas (`pool_v2_lin.pt`): `T=102/200`, `C=449/500`, `L=69/200`, `Q=104/200`, `Lin=3/200`.

| Corrida (24L libres, `W=8`, desde cero salvo legado) | `T` (200) | `C` (500) | `L` (200) | `Q` (200) | `Lin` (200) | **Total** | Notas clave |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Legado `R-H1-V` (11L, parte de `A` preentrenada) | `+32.0` | `+8.2` | `+38.1` | `+16.8` | — | `+95.1` | Referencia histórica 3 noches |
| V2 3 noches `cut` (Lamarck) | `+26.1` | `+11.1` | `+44.5` (91% ret) | `+15.8` (`p_q=0.29`) | — | `+97.5` | Supera legado desde cero |
| **V2 3 noches `live` (Lamarck + bus contingente)** | `+24.6` | `+9.5` | **`+45.0`** (98% ret) | **`+19.4`** (`p_q=0.042`) | — | **`+98.5`** | Supera `cut` y legado; `Q` significativo por preguntas |
| Legado `R24-Lin` (4.ª noche en 24L) | `+28.6` | **`-13.4`** | `+57.2` | `+15.6` | `+1.8` | `+89.8` | Colapsó `C` por verificación pre-`H1` / fuga `Lin` |
| V2 4.ª noche `cut` (`--per-step`, `step_credit=0`) | `+25.1` | `+10.0` | `+44.6` | `+17.6` | `+1.5` | `+98.8` | Sin daño a `C` |
| **V2 4.ª noche `live` (`--per-step`, `step_credit=0`)** | `+24.8` | **`+10.2`** | **`+47.0`** | **`+18.9`** | `+1.2` (`p_q=0.065`) | **`+102.1`** | Récord 4 noches; `C` protegido (+23.6 vs legado) |
| V2 4.ª noche `live` (`--per-step`, `step_credit=0.3`) | **`+26.4`** | `+9.4` | `+46.1` | `+18.8` | `+1.1` (`p_q=0.022`) | `+101.8` | `0,0 ms` extra (`103,6 s` vs `102,7 s`) |

En `Lin + C` independiente (respuesta directa, 3000 ticks): `--step-credit 0.3` elevó `Lin` de `+3.0 ± 0.6` (`p_q=0.0023`) a **`+4.0 ± 0.6`** (`8+/0-`, `p_q=0.0013`) y duplicó `C` (`+3.5 → +7.2 ± 2.3`, Total `+26.4` vs `+22.5`, `SinglePass w0: +30` vs `+21`) con **0,0 ms de sobrecoste** (`117,0 s` vs `118,2 s`), desbloqueando en reservadas `sign(-)` (`-0.2 → +4.5`) y unidades `d2` (`+7.2 → +11.7`). Sin embargo, la respuesta directa sigue limitada porque Qwen-0.5B no computa `a*x + b*y + c` en un solo salto sin pasos intermedios (`d1`/`d2` con mediana $m_0 \approx -2{,}2$).

### 5.2. Coexistencia condicional en `mem1 + C` (`live` vs `cut`, 24L, Lamarck)

- **`live`:** `M: +94.5 ± 0.5`, `C: -3.2 ± 0.8` | **Total `+91.2`** (`SinglePass w0: M:+95, C:-3 | +92`).
- **`cut`:** `M: +90.8 ± 1.0`, `C: -7.6 ± 0.7` | **Total `+83.1`** (`SinglePass w0: M:+90, C:-10 | +80`).
- **Auditoría metodológica:** el bus `live` redujo a menos de la mitad el daño colateral en `C` y sumó `+8.1` netos sobre `cut`. No obstante, la dirección media estática obtuvo `M:+59, C:-87` (porque Qwen base fallaba 37/40 escribiendo el nombre de clave `k41` en lugar del valor), por lo que `mem1` demuestra enrutamiento condicional frente a conflicto con `C`, pero aún requiere una variante sin atajo de formato para techo estático estrictamente cero.

### 5.3. Consolidación agnóstica de razonamiento (*On-Policy* `0.5B` y maestro de misma familia `1.5B` *tal cual*)

Evaluado en **generación autorregresiva *greedy* libre real** (`SinglePassColonyHook`, `model.generate(do_sample=False)`) sobre **700 reservadas no vistas**: `R = 200 linear` con instrucción genérica concisa (`Qwen base: 40/200 = 20.0%, len 12.1`) y `C = 500` preguntas directas de 5 familias (`Qwen base: 351/500 = 70.2%`).

- **Poda automática e impuesto de estilo dentro de la misma familia:**
  - Trazas *on-policy* propias de `0.5B` (`154/200` en `pass@8`): **89,1 % podado** (`3,9` pasos/traza, `2,3` bifurcaciones $m_0 \le 0$).
  - Trazas `raw` **tal cual** de `Qwen2.5-1.5B-Instruct` (misma familia, `114/200 = 57,0 %` *greedy*, `151/200` tras 4 reintentos): **87,6 % podado** (`5,1` pasos/traza, `3,9` bifurcaciones $m_0 \le 0$).
  - Trazas `raw` **tal cual** de `microsoft/Phi-3.5-mini-instruct` (otra familia, `177/200 = 88,5 %` *greedy*): **87,0 % podado** (`5,6` pasos/traza, `4,3` bifurcaciones $m_0 \le 0$).
  - Trazas de `Phi-3.5-mini` **proyectadas al dialecto de `0.5B`** (1 pasada offline de `28,6 s`, `170/177` reescritas verificadas): **86,7 % podado** (`5,1` pasos/traza, **`3,3` bifurcaciones $m_0 \le 0$** — ¡incluso por debajo de `Qwen-1.5B raw`!).

| Fuente de trazas / Variante (`24L`, `W=8`, `lamarck`, `2500` ticks) | Sueño | Media `R` (200) | Media `C` (500) | **Total medio** | Campeón `w*` (por `holdout`) → `R` reserv. | `C` reserv. (`w*`) | **Total `w*`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen-0.5B base (sin colonia) | — | `40/200` (`20.0%`) | `351/500` (`70.2%`) | `0` | `40/200` (`20.0%`, `len 12.1`) | `351/500` (`70.2%`) | `0` |
| *On-policy* `0.5B` · `live` · `sc=0.0` | `89.9 s` | `+17.4 ± 11.7` | `+13.6 ± 6.4` | `+31.0` | `w*=7`: `131/200` (`+91`, `65.5%`) | **`403/500` (`+52`, `80.6%`)** | **`+143`** |
| *On-policy* `0.5B` · `cut` · `sc=0.0` | `203.0 s` | `+18.1 ± 15.6` | `+0.9 ± 3.2` | `+19.0` | `w*=1`: **`158/200` (`+118`, `79.0%`)** | `358/500` (`+7`, `71.6%`) | `+125` |
| *On-policy* `0.5B` · `live` · `sc=0.3` | `99.5 s` | `+9.4 ± 15.2` | `+1.1 ± 1.9` | `+10.5` | `w*=3`: `154/200` (`+114`, `77.0%`) | `346/500` (`-5`, `69.2%`) | `+109` |
| *On-policy* `0.5B` · `live` · `prefix=0.3` | `95.4 s` | `+22.5 ± 10.9` | `+0.0 ± 3.0` | `+22.5` | `w*=4`: `110/200` (`+70`, `55.0%`) | `342/500` (`-9`, `68.4%`) | `+61` |
| Maestro `Qwen-1.5B` `raw` · `live` · `sc=0.0` | `109.6 s` | **`+33.8 ± 18.1`** | `+3.8 ± 3.6` | `+37.5` | `w*=7`: **`153/200` (`+113`, `76.5%`)** | `362/500` (`+11`, `72.4%`) | `+124` |
| Maestro `Qwen-1.5B` `raw` · `live` · `prefix=0.3` | `108.9 s` | `+8.6 ± 9.6` | `+12.8 ± 6.4` | `+21.4` | `w*=3`: `115/200` (`+75`, `57.5%`) | `386/500` (`+35`, `77.2%`) | `+110` |
| Maestro `Phi-3.5` `raw` (otra familia) · `live` · `sc=0.0` | `113.4 s` | `+7.2 ± 15.7` (`2+/5-`) | `+14.1 ± 7.8` | `+21.4` | `w*=7`: `116/200` (`+76`, `58.0%`) | `400/500` (`+49`, `80.0%`) | `+125` |
| **Maestro `Phi-3.5` proyectado a `0.5B` · `live` · `sc=0.0`** | `102.9 s` | **`+29.1 ± 12.0` (`p_w=0.046`)** | **`+18.0 ± 5.6` (`p_w=0.014`)** | **`+47.1`** | `w*=6`: `112/200` (`+72`, `56.0%`) | `374/500` (`+23`, `74.8%`) | `+95` (`w7:+113`) |

### 5.4. Conclusiones clave de la línea V2

1. **Sin pesos modificados, de `20%` a `76.5%–79.0%` en una sola pasada *greedy*:** una colonia de ~2200 parásitos entrenada en ~90–110 s sobre trazas propias o de un maestro de la misma familia iguala el `pass@8` de `0.5B` (`77%`) y supera incluso al maestro `1.5B` en *greedy* (`57%`), manteniendo o mejorando simultáneamente 5 tareas directas en `C` (`+52` en `w*=7` *on-policy* `live`).
2. **Papel consistente del bus causal propio (`live` vs `cut`):** en las cuatro pruebas independientes (`T→L→Q`, `T→L→Q→Lin`, `mem1+C` y *on-policy* `R+C`), `live` con crédito contingente supera sistemáticamente a `cut` en **coexistencia multitarea** (protegiendo y mejorando `C` mientras ejecuta la nueva tarea).
3. **Evolución paralela de `W` mundos + campeón `w*` por `holdout`:** dado que las transiciones de fase conductuales (*respuesta perezosa* $\to$ *razonamiento conciso*) son bimodales entre semillas, correr `W = 8–16` mundos en paralelo en GPU (~90 s) y desplegar `w* = argmax_w holdout_bal` captura consistentemente la transición sin sobreajuste.
4. **Crédito parcial (`--step-credit` / `--prefix-credit`):** acelera respuestas multi-token en frontera (`Lin` directo `+3.0 → +4.0`) y sube la tasa de encendido *on-policy* con puerta causal (`4/8` mundos en `prefix=0.3`), pero en trazas de razonamiento largas donde las bifurcaciones críticas ya son pocas (`2–4`) el crédito binario de secuencia completa (`sc=0.0`) logra el mejor equilibrio global entre `R` y `C`.
