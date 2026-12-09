# SPEC-FORMALIZACION-ESCALADO-COLONIAS

**Estado:** Borrador formal v1.0 (08/12/2026)  
**Ámbito:** Fundamento matemático del control simbiótico mediante Colonias V2 + Bus *Top-Down* + Router System 1, análisis de sus mecanismos de escalado y fronteras teóricas/empíricas verificadas.  
**Referencias directas en el repositorio:**
- Implementación del controlador y evolución: `lib/python/colony_world/colony_net.py`, `lib/python/colony_world/dual_surrogate.py`, `lib/python/colony_world/triton_ops.py`
- Bucle empírico multi-noche: `lib/python/colony_world/tools/benchmark_loop.py`
- Serving modular y router System 1: `lib/python/colony_serving/` (`bundle.py`, `router.py`, `runtime.py`, `scripts/eval_m0.py`)
- Registro experimental acumulado: `SPEC-SERVING-COLONIAS-VLLM.md` (§5–§5.1)

---

## 1. Propósito y disciplina científica

Este documento formaliza en lenguaje matemático qué hace exactamente el método de **Colonias Conectadas V2**, por qué produce propiedades no triviales observadas empíricamente (cero olvido en salvaguardas, escalado multi-noche, transferencia *zero-shot* entre tareas y escalado multi-dominio sin interferencia vía router), y **dónde están sus techos reales**.

Para mantener rigor científico, se distinguen explícitamente tres niveles en todo el texto:
1. **Propiedades demostrables (Teoremas / Proposiciones):** consecuencias matemáticas directas de la estructura del operador, sus cotas de norma y su dinámica recurrente.
2. **Hechos empíricamente medidos:** resultados reproducibles con tamaños muestrales y significación estadística explícita.
3. **Hipótesis falsables de ley de escala:** predicciones cuantitativas aún pendientes de verificación experimental (sección 8).

---

## 2. Formulación agnóstica a la arquitectura

### 2.1. Sustrato congelado abstracto
Sea un modelo huésped congelado $\mathcal{F}_\theta$ compuesto por $L$ bloques secuenciales evaluados en pasos discretos $t \in \{1, \dots, T\}$:
$$r_{l+1}(t) = \Phi_l\!\big(r_l(t),\, \mathcal{H}_l(<t);\, \theta_l\big), \qquad l \in \{0, \dots, L-1\},$$
donde $h_l(t) \in \mathbb{R}^H$ es un vector interno accesible del bloque $l$ (en un Transformer, la activación intermedia del bloque MLP; en un SSM/Mamba, la proyección interna del bloque selectivo; en una RNN/CNN/política RL, las activaciones de canal o capa) y $\mathcal{H}_l(<t)$ denota cualquier memoria propia del huésped (KV-cache, estado oculto recurrente, etc.).

**Condición mínima de aplicabilidad (agnosticismo de arquitectura):** el método no presupone atención, matrices $QKV$ ni arquitectura Transformer. Solo requiere:
1. Un conjunto de sitios internos $\{h_l(t) \in \mathbb{R}^H\}_{l=0}^{L-1}$ donde leer y sumar una perturbación aditiva.
2. Un escalar de margen diferenciable $m_k(\mathcal{F})$ en cada paso de decisión $k$ (en generación de lenguaje, $m_k = \ell_{y_k^*} - \max_{y \neq y_k^*} \ell_y$), que permite calcular la sensibilidad exacta de primer orden $G_{k,l} = \nabla_{h_l(t_k)} m_k \in \mathbb{R}^H$.
3. Un verificador externo $V(q, \hat{y}) \in \{0, 1\}$ para filtrar trazas exitosas en `Day` y aceptar/rechazar colonias en `Consolidate`.

### 2.2. Colonia dispersa con Bus Causal *Top-Down*
Una colonia $\mathcal{C} = (\mathcal{A}, \Omega)$ consta de una población dispersa de $n = |\mathcal{A}| \ll L \cdot H$ agentes vivos (típicamente $n \approx 2{,}200$ frente a $L \cdot H = 250{,}880$ en `Qwen2.5-1.5B`, densidad $< 0.9\%$), cada uno anclado a un sitio $(l_i, u_i) \in \{0,\dots,L-1\} \times \{0,\dots,H-1\}$.

1. **Percepción local estandarizada + contexto residual compacto:**
   $$x_i(t) = \mathrm{clip}\!\left(\frac{h_{l_i, u_i}(t) - \mu_{l_i, u_i}}{\sigma_{l_i, u_i}},\, -3,\, 3\right) \in \mathbb{R}, \qquad z_l(t) = \mathrm{clip}\!\left(\big(B_l^\top (r_l(t) - \mu^{(r)}_l)\big) \oslash \sigma^{(r)}_l,\, -3,\, 3\right) \in \mathbb{R}^{K_g},$$
   con $K_g = 8$ componentes principales por capa.

2. **Bus causal intra-paso y lazo *top-down* inter-paso (2 saltos):**  
   Sea $C$ la dimensión del bus privado ($C = 8$) y $\rho \in [0, 1)$ el factor de decaimiento temporal ($\rho = 0.5$). En el salto 1, cada agente emite $e_i^{(1)}(t) = \tanh(\eta_i(x_i(t), z_{l_i}(t))) \in (-1, 1)^C$ con probabilidad de emisión $p_i^{\text{emit}} \in (0,1)$. El bus estrictamente causal en capa $l$ recibe la suma ponderada de capas estrictamente anteriores:
   $$S_l^{(1)}(t) = \frac{1}{d_l} \sum_{l' < l} \sum_{i \in \mathcal{A}_{l'}} p_i^{\text{emit}} e_i^{(1)}(t), \qquad S_{\text{end}}^{(1)}(t) = \frac{1}{d_{\text{all}}} \sum_{l'=0}^{L-1} \sum_{i \in \mathcal{A}_{l'}} p_i^{\text{emit}} e_i^{(1)}(t),$$
   y acopla el paso previo mediante la recurrencia *top-down* (que comunica la salida de toda la jerarquía en $t-1$, incluida la última capa $L-1$, hacia todas las capas en $t$, incluida $l = 0$):
   $$s_l^{(1)}(t) = S_l^{(1)}(t) + \rho \, \tilde{s}^{(1)}(t-1), \qquad \tilde{s}^{(1)}(t) = \rho \, \tilde{s}^{(1)}(t-1) + S_{\text{end}}^{(1)}(t), \quad \tilde{s}^{(1)}(0) = 0.$$
   En el salto 2 (*relay* no lineal), cada agente combina su percepción local con el bus entrante:
   $$e_i^{(2)}(t) = \tanh\!\Big(\eta_i(x_i(t), z_{l_i}(t)) + r_i \odot \big(x_i(t)\, s_{l_i}^{(1)}(t) + s_{l_i}^{(1)}(t)\big)\Big),$$
   generando el estado final del bus $s_l(t) = S_l^{(2)}(t) + \rho \, \tilde{s}^{(2)}(t-1)$.

   *Forma matricial exacta en secuencia:* sobre $B_s$ pasos de una misma pregunta, la recurrencia temporal equivale a multiplicar por la matriz triangular estricta inferior de Toeplitz $(M_\rho)_{t, t'} = \mathbb{I}[t > t' \land q(t)=q(t')]\, \rho^{t - t'}$, garantizando **paridad exacta entre entrenamiento vectorizado ($T > 1$) e inferencia autorregresiva ($T = 1$)** siempre que $s_{\text{td}}$ se reproduzca en trazado multi-noche (`replay_td`).

3. **Escritura modulada y presupuesto preservador de densidad ($H_1$):**
   $$a_i(t) = \alpha_i \, \sigma\!\big(\gamma_i(x_i(t), z_{l_i}(t)) + \langle u_i^{\text{read}}, s_{l_i}(t) \rangle\big), \qquad \tilde{w}_l(t) = \sum_{i \in \mathcal{A}_l} a_i(t)\, \mathbf{e}_{u_i} \in \mathbb{R}^H.$$
   La inyección efectiva sobre el huésped es:
   $$h'_l(t) = h_l(t) + \delta_l(t), \qquad \delta_l(t) = \beta \, \|h_l(t)\|_2 \, f_{\text{scale}} \, c_l(t) \, \tilde{w}_l(t),$$
   donde $c_l(t) > 0$ aplica la proyección global preservadora de densidad (`density_preserving_scales`) tal que:
   $$\|\delta_l(t)\|_2 \le \beta \, f_{\text{scale}} \, \kappa_{\text{layer}} \, \|h_l(t)\|_2 \quad \forall l, t, \qquad \sqrt{\frac{1}{L}\sum_{l=0}^{L-1} \left(\frac{\|\delta_l(t)\|_2}{\beta f_{\text{scale}} \|h_l(t)\|_2}\right)^2} \le \kappa_{\text{global}}.$$

4. **Aprendizaje híbrido Darwin + Lamarck con adjunto exacto del bus:**  
   Sea $v_q \in \{-1, 0, +1\}$ el veredicto exacto de secuencia completa de la pregunta $q$ bajo el modelo linealizado $m_k^{\text{new}} = m_k^{(0)} + \sum_l \langle G_{k,l}, \delta_l(t_k)\rangle$ (más *shaping* suave de margen $\tau$ sobre secuencias aún fallidas con compuerta causal de prefijo). El crédito de actuadores $J_{\text{act}}$ se propaga hacia atrás en tiempo y profundidad mediante el adjunto exacto del operador de Toeplitz $M_\rho^\top$ y del bus causal (`causal_bus_backward_credit`), combinando:
   - **Lamarck:** descenso/ascenso direccional continuo sobre el código $c_i \in \mathbb{R}^{K}$ de cada agente con varianza independiente de $H$.
   - **Darwin:** selección discreta de nichos $(l_i, u_i)$, nacimientos/muertes y especiación guiados por energía neta (incluyendo penalización dura $-\kappa$ por daños).

---

## 3. Cuatro propiedades formales base

### Teorema 1 · Garantía geométrica de no-olvido en salvaguardas (*Zero-Forgetting Margin Bound*)
Sea $\mathcal{C}_{\text{sg}}$ un conjunto de tareas de salvaguarda donde el huésped congelado $\mathcal{F}_\theta$ acierta con margen de secuencia mínimo $\varepsilon(q) = \min_{k} m_k^{(0)}(q) > 0$ para todo $q \in \mathcal{C}_{\text{sg}}$. Supóngase que el margen $m_k$ es $L_2$-suave con constante de Lipschitz del gradiente $M_H$ en la bola de radio $R_l = \beta f_{\text{scale}} \kappa_{\text{layer}} \|h_l\|_2$. Entonces, para cada paso $k$ de $q \in \mathcal{C}_{\text{sg}}$:
$$m_k(\mathcal{F}_\theta \oplus \delta) \ge m_k^{(0)}(q) - \left|\sum_{l=0}^{L-1} \langle G_{k,l}(q),\, \delta_l(t_k) \rangle\right| - \frac{M_H}{2} \sum_{l=0}^{L-1} \|\delta_l(t_k)\|_2^2.$$
En particular, si la colonia mantiene las perturbaciones en el cono casi-ortogonal a los gradientes de salvaguarda:
$$\left|\sum_{l=0}^{L-1} \langle G_{k,l}(q),\, \delta_l(t_k) \rangle\right| + \frac{M_H}{2} \beta^2 f_{\text{scale}}^2 \kappa_{\text{layer}}^2 \sum_{l=0}^{L-1} \|h_l(t_k)\|_2^2 < \varepsilon(q) \qquad \forall k, \, \forall q \in \mathcal{C}_{\text{sg}},$$
entonces **el veredicto sobre $\mathcal{C}_{\text{sg}}$ permanece invariante con olvido exactamente cero** ($\mathrm{acc}(\mathcal{C}_{\text{sg}}) = 100\%$).

*Interpretación operativa:*
- El término cuadrático es $\mathcal{O}(\beta^2)$ (con $\beta = 0.04$, $\beta^2 = 1.6 \times 10^{-3}$), despreciable frente a márgenes típicos $\varepsilon(q) \sim 2\text{--}10$.
- El modo `--safeguard-only` fija la recompensa positiva en $0$ para $q \in \mathcal{C}_{\text{sg}}$ y preserva la penalización completa $-\kappa$ ante cualquier paso con $m_k^{(0)} + \Delta m_k \le 0$. Así, la dinámica evolutiva empuja $\delta_l$ hacia el subespacio ortogonal $\mathrm{span}\{G_{k,l}(q) : q \in \mathcal{C}_{\text{sg}}\}^\perp$ sin gastar energía en sobre-optimizar $\mathcal{C}_{\text{sg}}$.
- **Confirmación empírica:** `250/250 (100.0%, 0 daños)` sostenido a través de 3 noches apiladas en Exp 1 v2, 3 dominios en Exp 2, 5 noches en la curva `n=500`, e incluso cuando `Router B` envió prompts de `C` a las colonias especialistas en M0.

---

### Teorema 2 · Separación de expresividad del Bus *Top-Down* frente a PEFT / Steering estático
Compárense dos clases de perturbadores sobre el mismo huésped congelado $\mathcal{F}_\theta$ con presupuesto acotado $\|\delta_l(t)\|_2 \le \beta \|h_l(t)\|_2$:
- **Clase $\mathcal{M}_{\text{stat}}$ (Steering estático / adaptador sin estado inter-token):** $\delta_l(t) = g_l(h_l(t))$ depende únicamente de la activación instantánea en el paso $t$ (incluye *activation steering* aditivo $g_l(h)=b_l$ y adaptadores LoRA puramente feed-forward por token).
- **Clase $\mathcal{M}_{\text{td}}(C)$ (Colonia V2 con bus *top-down*):** $\delta_l(t) = g_l(h_l(t), s_l(t))$ con estado recurrente $s_0(t) = \rho\, S_{\text{end}}(t-1) \in \mathbb{R}^C$.

**Afirmación (Separación estructural):**
1. $\mathcal{M}_{\text{stat}} \subsetneq \mathcal{M}_{\text{td}}(C)$ para todo $C \ge 1, \rho > 0$ (tomando $u_i^{\text{read}} = 0$ se recupera exactamente $\mathcal{M}_{\text{stat}}$).
2. Existen familias de secuencias con dos prefijos distintos $u \neq v$ que inducen representaciones localmente indistinguibles en capas tempranas ($\|h_l(t; u) - h_l(t; v)\| \le \epsilon$ para $l < l^*$) pero estados divergentes en capas profundas ($h_{L-1}(t-1; u) \neq h_{L-1}(t-1; v)$). Todo perturbador en $\mathcal{M}_{\text{stat}}$ produce una escritura idéntica $\delta_l(t; u) \approx \delta_l(t; v)$ en $l < l^*$, mientras un controlador en $\mathcal{M}_{\text{td}}(C)$ discrimina ambos contextos en $l = 0$ desde el paso $t$ usando solo $2C$ bytes de estado ($16\text{ B}$ en fp16 con $C=8$).

*Consecuencia empírica observada:*
- Explica el salto de **$2.8\times$ a $4\times$** validado en el A/B pareado del Hito M1 (`top_down=True` vs `False`) y el aumento de crédito en la capa final $L-1$ ($2.6\times$).
- Explica la **transferencia *zero-shot* (`linear_cot → gsm8k`: `+5` en reserved sin ver un solo ejemplo de `gsm8k`)**: el bus *top-down* regula la política temporal de generación (alargando el razonamiento `47.9 → 56.1` tokens cuando el estado profundo indica cómputo incompleto), una política estructural reutilizable entre tareas matemáticas distintas.

---

### Proposición 3 · Boosting funcional en espacio de activaciones y dinámica de saturación en $R$
Considérese una cadena de $R$ noches sobre un mismo dominio $\mathcal{D}$. En cada noche $r$, el operador compuesto es:
$$\mathcal{F}^{(r)} = \mathcal{F}^{(r-1)} \oplus \mathcal{C}_r, \qquad \mathcal{F}^{(0)} = \mathcal{F}_\theta,$$
donde `Trace r` calcula los gradientes exactos $G^{(r)} = \nabla_h m(\mathcal{F}^{(r-1)})$ **con la recurrencia *top-down* del stack previo activa** (`replay_td`).

Sea $p_r = \mathbb{P}_{q \sim \mathcal{D}}[V(q, \mathcal{F}^{(r)}(q)) = 1]$ la precisión greedy tras $r$ noches y $p^*(\mathcal{F}_\theta, \mathcal{D}) = \mathbb{P}_{q \sim \mathcal{D}}[\exists \text{ trayectoria alcanzable en } \mathcal{B}_\beta]$ el **techo latente alcanzable** dentro de la bola de confianza del huésped congelado. Al añadir la colonia $\mathcal{C}_r$, descomponemos el cambio de precisión en tasa de rescate $b_r$ y tasa de daño (*turnover*) $c_r$:
$$p_r - p_{r-1} = \underbrace{\mathbb{P}\!\big[\neg V_{r-1} \land V_r\big]}_{b_r \;\text{(rescates)}} - \underbrace{\mathbb{P}\!\big[V_{r-1} \land \neg V_r\big]}_{c_r \;\text{(daños)}}.$$

**Condición de progreso estricto y leyes de saturación:**
1. **Necesidad de paridad exacta en el gradiente:** si `Trace r` omite la recurrencia *top-down* de $\mathcal{F}^{(r-1)}$, el gradiente trazado $\tilde{G}^{(r)}$ diverge del verdadero $G^{(r)}$ en $\mathcal{O}(\rho \|\partial S / \partial h\|)$, degradando el ratio $b_r / c_r$ por debajo de $1$ (confirmado empíricamente: antes del fix `T > 1 == T == 1`, Exp 1 regresó en R2 y abortó `8/8` en R3; tras el fix, escaló monotónicamente `R1 → R2 → R3`).
2. **Ecuación de saturación por *turnover* y presupuesto compartido $H_1$:** bajo un presupuesto de norma conjunto compartido entre las $R$ colonias del stack ($\|\sum_{j=1}^R \delta_l^{(j)}\|_2 \le \beta \kappa_{\text{layer}} \|h_l\|_2$), añadir la colonia $R$ reescala efectivamente las colonias $1,\dots,R-1$ por un factor $\gamma_R < 1$, lo que induce un piso de daño $c_R$ creciente con $R$ mientras el conjunto de bifurcaciones alcanzables restantes $(p^* - p_{R-1})$ decrece. El progreso neto cesa en el primer $R^*$ donde $b_{R^*} \le c_{R^*}$.
3. **Sesgo de selección en holdout fijo (*Winner's Curse*):** si `Consolidate` selecciona $(w^*, s^*) = \arg\max_{(w,s) \in \mathcal{G}} \widehat{p}_{\text{hold}}(w, s)$ reutilizando el mismo conjunto fijo de tamaño $m_{\text{hold}}$ en rondas sucesivas, el sesgo acumulado de selección crece aproximadamente como:
   $$\mathbb{E}\big[\widehat{p}_{\text{hold}}(\mathcal{F}^{(R)}) - p(\mathcal{F}^{(R)})\big] \approx \sum_{r=1}^{R} \sigma_{\text{hold}} \sqrt{2 \ln |\mathcal{G}_{\text{eff}}|}, \qquad \sigma_{\text{hold}} = \sqrt{\frac{p(1-p)}{m_{\text{hold}}}}.$$
   Cuando el listón inflado $\widehat{p}_{\text{hold}}(\mathcal{F}^{(R)})$ supera $p(\mathcal{F}^{(R)}) + \Delta_{\max}$, toda colonia nueva válida en la distribución real es rechazada por el criterio estricto $\widehat{p}_{\text{hold}} > \widehat{p}_{\text{hold}}^{\text{prev}}$.

*Diagnóstico exacto confirmado en la curva `n = 500` (08/12/2026):*
- R1→R3 escalaron monotónicamente en test real (`186 → 194 → 198 → 203 / 500`, `p = 0.0498`), con ratio `+42 / -25` (`b/c = 1.68`).
- Simultáneamente el holdout fijo (`m=120`) se infló `+10.0 pts` (`45.0% → 55.0%`, frente a `+3.4 pts` reales), provocando `8/8` abortos en R4 y R5 pese a que `Sleep 4` obtuvo el mayor *surrogate* de todo el run (`0.1621`).

---

### Proposición 4 · Ley de escala multi-dominio en $K$: Stack Compartido vs Router System 1
Sean $K$ dominios especializados $\mathcal{D}_1, \dots, \mathcal{D}_K$ más una distribución general/salvaguarda $\mathcal{D}_0$ (con distribución de mezcla $\pi_0, \dots, \pi_K$).

1. **Pérdida por interferencia en Stack Compartido:**  
   Al componer $K$ colonias activas simultáneamente sobre todo prompt, la variación de margen esperada en el dominio $j$ incluye términos cruzados de las colonias $i \neq j$:
   $$\mathbb{E}_{q \sim \mathcal{D}_j}[\Delta m(q)] = \underbrace{\mathbb{E}_{q \sim \mathcal{D}_j}[\langle G_j, \delta^{(j)}\rangle]}_{\text{ganancia propia } > 0} + \sum_{i \neq j} \underbrace{\mathbb{E}_{q \sim \mathcal{D}_j}[\langle G_j, \delta^{(i)}\rangle]}_{\text{transferencia o interferencia}}.$$
   Cuando dos dominios tienen regímenes de longitud/formato opuestos (p. ej. `arc_challenge` MCQ de `5.8` tokens vs `linear_cot`/`gsm8k` CoT de `40–56` tokens), el término cruzado es negativo y la degradación crece con el número de dominios en conflicto $K$ (visto en Exp 2: `AVG 75.50% → 74.67% → 74.16%`).

2. **Cota de *Regret* en Arquitectura Modular (Router System 1 + Abstención OOD):**  
   Sea un router $\hat{r}: \mathcal{X} \to \{0, 1, \dots, K\}$ con tasa de error $\epsilon_j = \mathbb{P}_{q \sim \mathcal{D}_j}[\hat{r}(q) \neq j]$ y abstención al huésped limpio ($0$) cuando la certeza cae por debajo del umbral $\tau_{\text{cert}}$ o de la cota OOD. Si $p_j^{\text{spec}}$ es la precisión de la colonia especialista $j$ (con $p_0^{\text{spec}} = p_0^{\text{base}}$), entonces el *regret* multi-dominio frente al Oráculo está acotado por:
   $$\mathrm{Regret}(\hat{r}) = \sum_{j=0}^{K} \pi_j \big(p_j^{\text{spec}} - p_j(\hat{r})\big) \le \sum_{j=0}^{K} \pi_j \, \epsilon_j \, \Delta_j^{\max},$$
   donde $\Delta_j^{\max} = \max_{i \neq j}(p_j^{\text{spec}} - p_j(\mathcal{C}_i))$ está a su vez acotado por el Teorema 1 (para $j=0$, $\Delta_0^{\max} = 0$ gracias a `--safeguard-only`).

   **Consecuencia de escala en $K$:** el coste por dominio añadido es $\mathcal{O}(1)$ en latencia de inferencia (solo se ejecuta 1 especialista activo por petición, `< 1 ms` de router) y $\mathcal{O}(K)$ en almacenamiento compacto (`~1.23 MB`/colonia en `Qwen-1.5B`), con **cero degradación estructural de los $K$ dominios previos**.
   - **Confirmación empírica (Hito M0, 08/12/2026):** en 700 prompts reservados, `Router A` logró $\epsilon = 1.0\%$ (`99.0%` accuracy, `p50 = 0.80 ms`), $\mathrm{Regret} = 0.00\text{ pts}$ (idéntico al Oracle: `75.50%`), venciendo al Stack Compartido (`74.00%`) en los 4 benchmarks simultáneamente y siendo además más rápido (`82.1 s` vs `99.4 s`).

---

## 4. Tabla consolidada de evidencia empírica (07–08/12/2026)

| Experimento | Huésped | Configuración clave | Resultado reservado | Evidencia que aporta |
|---|---|---|---|---|
| **Hito M1** (`v2-ab-top-down`) | `Qwen-0.5B` | A/B pareado `top_down` vs sin puente (`W=8`) | `linear_cot` `2.8×` media (`66.7→78.7%`); `gsm8k+C` `4×` campeón | Valida **Teorema 2** (expresividad recurrente) |
| **Exp 1 v2** (`v2-m2-qwen15-gsm8k-3n-v2`) | `Qwen-1.5B` | 3 noches `gsm8k + C`, `Phi-3.5` híbrido, `replay_td`, `n=150` | `57 → 59 → 61 → 64 / 150` (`38.0% → 42.7%`, `+4.7 pts`); `C 250/250` | Valida **Teorema 1** y **Proposición 3.1** (paridad `T>1==T==1`) |
| **Exp 2** (`v2-m2-qwen15-multi-3r`) | `Qwen-1.5B` | Stack compartido `linear_cot → arc → gsm8k + C`, `n=150` | R1: `lin +10`, **`gsm8k +5` zero-shot**, `AVG 75.50%` → R3: `AVG 74.16%` | Valida transferencia *zero-shot* (**T2**) e interferencia en stack (**P4.1**) |
| **Exp 3 / M0** (`v2-m0-qwen15-eval`) | `Qwen-1.5B` | Router A (`0.80 ms`) y B (firmas embebidas) vs Stack, `700` qs | Base `72.84%` · Stack `74.00%` · **Router A `75.50%`** (`99.0%` acc) · **Router B `75.83%`** · `C 100%` | Valida **Proposición 4.2** (escalado modular sin interferencia) |
| **Curva 5N fresca** (`v2-scale-qwen15-gsm8k-5n-fresh`) | `Qwen-1.5B` | 5 slices frescos `300×5`, **sin maestro**, `n=500` + McNemar | `186 → 194 → 198 → 203 / 500` (`+17`, **`p = 0.0498`**); R4–R5 saturadas (`8/8` aborts); `C 250/250` | Confirma señal real sin destilación y diagnostica techo (**Proposición 3.2–3.3**) |
| **A/B 5N v2** (`v2-scale-qwen15-gsm8k-5n-fresh-v2`) | `Qwen-1.5B` | `--fresh-holdout-slices` + `--damage-mult 2.0`, `n=500` | `5/5` aceptadas (`stack=5`), pero `norm` colapsó `0.53→0.13` y test quedó en `192–194/500 (+6..+8, p=0.34–0.54)`; `C 250/250` | **Confirma** que holdout fresco desbloquea R4–R5 y **falsifica** `--damage-mult 2.0` (default permanece `1.0`) |

---

## 5. Hipótesis de ley de escala y 4 pruebas falsables pendientes

Los resultados actuales establecen un **mecanismo real, reproducible y estadísticamente significativo**, pero **aún no constituyen por sí solos una ley de escala completa**. Para confirmar o refutar si existe una ley de escala general sobre $(N, R, K, \text{arquitectura})$, quedan cuatro experimentos falsables decisivos:

1. **Test 1 · Desbloqueo de la saturación en $R$ (profundidad multi-noche):**
   - *Hipótesis:* la meseta observada en `R4–R5` (`n=500`) se debe a (a) *winner's curse* del holdout fijo y (b) falta de salvaguarda explícita sobre problemas `gsm8k` ya acertados (`-25` de *turnover*) + compresión del presupuesto $H_1$ compartido.
   - *Prueba:* rotar también el holdout por ronda + penalizar asimétricamente el daño sobre trazas `gsm8k` con $m_0 > 0$ (o probar composición con radio decreciente $\beta_r$ independiente en vez de reescalar $H_1$ conjunto).
   - *Criterio de falsación:* si aun eliminando *winner's curse* y reduciendo el *turnover* el test `n=500` no supera `43–45%` en `R5`, entonces el techo `~+4–5 pts` es intrínseco a la bola de primer orden $\beta = 0.04$ sobre `1.5B`.

2. **Test 2 · Ley de escala respecto al tamaño del huésped $N$ (`0.5B → 1.5B → 3B → 7B`, Exp 4):**
   - *Hipótesis:* la brecha latente recuperable $G_{\max}(N) = p^*(N) - p_0(N)$ y la ganancia absoluta $\Delta(N)$ **crecen o se sostienen** al escalar $N$ en tareas de razonamiento multi-paso (`gsm8k`, código), mientras el tamaño del bundle escala solo como $\mathcal{O}(L \cdot K_g \cdot d_{\text{model}} + n)$ ($\ll N$).
   - *Prueba:* ejecutar exactamente el mismo protocolo en `Qwen2.5-3B-Instruct` (y opcionalmente `7B`) y ajustar $\Delta(N)$ frente a $N$.

3. **Test 3 · Frontera Pareto frente a LoRA / GRPO / Steering estático:**
   - *Hipótesis:* con los mismos datos de entrenamiento (`300–400` ejemplos) y mismo test (`500 gsm8k + 250 C`), Colonias V2 domina o iguala la frontera Pareto *(ganancia en tarea vs olvido en `C` vs transferencia zero-shot vs tamaño en MB vs coste de serving multi-tenant)*.
   - *Prueba:* entrenar LoRA (`r = 2, 4`, SFT sobre las mismas trazas verificadas y/o GRPO) y *Activation Steering* sin bus sobre `Qwen2.5-1.5B` y evaluar en el mismo juez de `500 + 250`.

4. **Test 4 · Agnosticismo real fuera de Transformers:**
   - *Hipótesis:* el formalismo de la sección 2 no depende de la arquitectura Transformer.
   - *Prueba:* aplicar `ColonyNet` sin modificar la dinámica de `Sleep` a un huésped **no-Transformer** (p. ej., un modelo **Mamba / SSM** pequeño o una red recurrente/convolucional con verificador exacto). Una ganancia significativa con `0` daño en salvaguarda validaría experimentalmente el carácter universal del principio.

---

## 6. Comandos reproducibles para continuar en otro entorno (Linux / WSL2 + CUDA)

Requisitos mínimos: `torch >= 2.2` (CUDA), `triton`, `transformers`, `safetensors`, `requests` (y opcionalmente `vllm` para acelerar `Day` con `stack=0`). Todos los tests de paridad y regresión se verifican con:
```bash
PYTHONPATH=lib/python python -m unittest lib/python/tests/test_colony_net.py lib/python/tests/test_colony_serving.py
```

1. **Curva multi-noche limpia (`--fresh-life-slices` + `--fresh-holdout-slices` + `--damage-mult 1.0`, `n_reserved=500`, sin maestro):**
   ```bash
   PYTHONPATH=lib/python python -u -m colony_world.tools.benchmark_loop runs/v2-scale-qwen15-gsm8k-5n-clean \
     --host-model runs/.models/qwen15 --host-dtype auto --day-backend auto \
     --rounds gsm8k,gsm8k,gsm8k,gsm8k,gsm8k --always C --safeguard-only \
     --fresh-life-slices --fresh-holdout-slices --damage-mult 1.0 \
     --n-life 300 --n-life-c 180 --n-holdout 120 --n-reserved 500 --n-reserved-c 250 \
     --samples 8 --temperature 0.6 --max-bifs 10 --min-margin -6.0 --max-steps 12 \
     --worlds 16 --ticks 3000 --verify-scales 0.5,0.8,1.0 --top-k-verify 4 \
     --step-credit 0.5 --margin-tau 1.0 --anneal-credit --anneal-floor 0.15 --prefix-credit \
     --mode live --learn lamarck --step-decay 0.5 --cache-pool --seed 0
   ```
2. **Test 2 · Escalado a `Qwen2.5-3B-Instruct` (`Exp 4`):** mismo comando cambiando `--host-model runs/.models/qwen3b` (en 12 GB usa `offload_sleep=True` automáticamente; en 24 GB corre 100 % en VRAM).
3. **Evaluación modular Hito M0 (Router A `< 1 ms` + Router B firmas embebidas vs Stack compartido):**
   ```bash
   PYTHONPATH=lib/python python -u lib/python/colony_serving/scripts/eval_m0.py \
     --out runs/v2-m0-eval --host-model runs/.models/qwen15 \
     --lin-ckpt <ruta_lin>/round1_champion.pt \
     --gsm-ckpts <ruta_gsm>/round1_champion.pt,<ruta_gsm>/round2_champion.pt,<ruta_gsm>/round3_champion.pt \
     --shared-ckpts <ruta_exp2>/round1_champion.pt,<ruta_exp2>/round2_champion.pt,<ruta_exp2>/round3_champion.pt \
     --batch-size 128
   ```

---

## 7. Avance empírico: desbloqueo `sqrt(R)`, transferencia 0-shot y automejora on-policy (`Qwen2.5-1.5B`)

Sobre `Qwen2.5-1.5B-Instruct` (`bfloat16 + SDPA + Triton`, RTX 4060 8 GB en WSL2, **100 % on-policy sin teacher externo**), se implementaron tres extensiones estructurales — nuevos benchmarks reales (`svamp`, `openbookqa`, `commonsense_qa`), presupuesto de stack `--stack-budget {shared,sqrt,independent}` (con paridad `<1e-5` en `StackedColonyOp`), sondas 0-shot puras `--zero-shot-probes` y muestreo adaptativo `--min-discoveries` + no-regresión de `hold_bal` en `Consolidate` — obteniendo tres validaciones directas de la Sección 3 y Test 1:

1. **Prueba causal de `--stack-budget sqrt` sobre exactamente las mismas 6 colonias** (`runs/v2-multidomain-6n-sqrt-q15`, 5 dominios `linear_cot, gsm8k, openbookqa, commonsense_qa, arc_challenge` + `C` + sonda 0-shot `svamp`):
   - `R1..6 shared (cap=1.0)`: `AVG = 72.56% (+0.67 pts)` (`linear_cot +7`, `gsm8k -2`, `C = 250/250`).
   - `R1..6 sqrt (cap=2.45)`: **`AVG = 74.00% (+2.11 pts)`** (`linear_cot +14, p=0.0066`, `gsm8k +4`, `commonsense_qa +5`, **`C = 250/250`**) — **triplica la ganancia neta** sin romper el Teorema 1 de olvido cero.
   - `R1..6 independent (cap=3.0)`: `AVG = 73.89% (+2.00 pts)` — confirma que `sqrt(R)` ya captura el óptimo.
2. **Sinergia super-aditiva multi-dominio y transferencia 0-shot significativa en `svamp[ZS]`** (nunca visto en `Day`, `Sleep` ni `Consolidate`):
   - `R1` (`linear_cot` solo): `104/150 (+7, +8/-1, p=0.039)` · `R6` (`gsm8k #2` solo): `103/150 (+6)` · `R1+R6` (solo math): `100/150 (+3)`.
   - **`R1 + R4 + R6` (`linear_cot + commonsense_qa + gsm8k #2`)**: **`108/150 (72.0%, +11, +13/-2, McNemar p=0.0074)`** (+7,33 pts 0-shot puros, `AVG = 74.22%`, `C = 250/250`).
3. **Escalado por volumen de experiencia on-policy (`--min-discoveries 28 --max-life 640`, `runs/v2-transfer-scale-6n-q15`, doble sonda 0-shot `svamp,arc_easy`, 4/6 rondas aceptadas):**
   - **`AVG(6)`: `71.89% → 76.33% (+4.44 pts)`** (2,1× respecto a `n_life=160` fijo), con **`C = 250/250 (100.0%)`** en las 6 rondas.
   - Dos benchmarks alcanzan significancia estadística individual **100 % on-policy (*self-play* / consolidación de estrategias latentes sin teacher)**:
     - `linear_cot`: `78.7% → 95.3%` (`118 → 143/150`, **`+25`, `+27/-2`, `p = 1.62e-6`**).
     - `gsm8k`: `38.0% → 44.7%` (`57 → 67/150`, **`+10`, `+15/-5`, `p = 0.0414`**).
   - `commonsense_qa`: `68.0% → 71.3%` (`+5`, pico R3 `72.7%, p=0.065`) · `arc_challenge`: `74.7% → 75.3% (+1)` · `openbookqa`: `72.0% → 71.3% (-1)`.
   - **Nota sobre interferencia específica:** `R3 (openbookqa)` elevó 5 benchmarks a la vez (`AVG 74.11% → 76.00%`, `arc_easy[ZS] 135/150 = 90.0%, +3/-0`), pero bajó `svamp[ZS]` (`104 → 94`), motivando evaluar *System-1 Router* o *Joint Multi-Domain Sleep* como siguiente paso.
   - **Comando reproducible:**
     ```bash
     PYTHONPATH=lib/python python -u -m colony_world.tools.benchmark_loop runs/v2-transfer-scale-6n-q15 \
       --host-model runs/.models/qwen15 --host-dtype auto --day-backend hf \
       --rounds linear_cot,commonsense_qa,openbookqa,gsm8k,arc_challenge,gsm8k \
       --always C --safeguard-only --zero-shot-probes svamp,arc_easy \
       --stack-budget sqrt --stack-cap-max 2.5 --fresh-life-slices --fresh-holdout-slices \
       --damage-mult 1.0 --n-life 160 --min-discoveries 28 --max-life 640 --n-life-c 160 \
       --n-holdout 120 --n-reserved 150 --n-reserved-c 250 --rehearsal-cap 64 \
       --samples 8 --temperature 0.6 --max-bifs 10 --min-margin -6.0 --max-steps 12 \
       --worlds 12 --ticks 2500 --verify-scales 0.5,0.8,1.0 --top-k-verify 4 \
       --step-credit 0.5 --margin-tau 1.0 --anneal-credit --anneal-floor 0.15 --prefix-credit \
       --mode live --learn lamarck --step-decay 0.5 --cache-pool --seed 0
     ```
4. **Joint Multi-Domain Sleep (`+` en `--rounds`, co-evolución simultánea de 4 dominios en cada tick · `runs/v2-joint-multidomain-3n-q15`, 3 noches, 3/3 aceptadas monótonamente, 57,1 min):**
   - **Progresión monótona en `AVG(5)` (`linear_cot, commonsense_qa, openbookqa, gsm8k, C`):** `71.33% → 73.87% (+2.54) → 74.80% (+3.47) → 76.13% (+4.80 pts)`, manteniendo **`C = 250/250 (100.0%)`** en las 3 rondas.
   - **R1 sola (1 colonia generalista de ~600 KB):** alcanzó significancia estadística simultánea en `linear_cot` (`129/150, +11, p=0.0074`) y `commonsense_qa` (`109/150, +7/-0, p=0.0156`, cero daño), más `+2` en `gsm8k`, `+2` en `svamp[ZS]` y `+1/-0` en `arc_easy[ZS]`.
   - **Eliminación de la interferencia `openbookqa ↔ svamp[ZS]`:** en R3 ($R=3$), `openbookqa` pasó por primera vez a claramente positivo (`108 → 112/150 = 74.7%, +4/-0`), `linear_cot` llegó a `141 (+23, p=1.5e-5)`, `gsm8k` a `66 (+9, p=0.078)` y **`svamp[ZS]` se mantuvo positivo (`101/150, +4`)** junto a `arc_easy[ZS]` (`133/150, +1/-0`) sin sufrir el colapso `-10` del entrenamiento secuencial.
   - **Contraste 1:1 en los mismos 8 benchmarks (`1.300` preguntas reservadas):** empate técnico entre Joint (`76.33%, +40` netas, 3 colonias, 57 min, `arc_challenge` 0-shot) y Secuencial (`76.42%, +41` netas, 4 colonias, 71 min), con 25 % menos colonias y 20 % menos tiempo en Joint; único trade-off observado: deriva de `commonsense_qa` (`109 → 106 → 102`) en R2–R3 al optimizar solo la media de los 4 dominios sin cota de no-regresión por dominio.
   - **Comando reproducible:**
     ```bash
     PYTHONPATH=lib/python python -u -m colony_world.tools.benchmark_loop runs/v2-joint-multidomain-3n-q15 \
       --host-model runs/.models/qwen15 --host-dtype auto --day-backend hf \
       --rounds linear_cot+commonsense_qa+openbookqa+gsm8k,linear_cot+commonsense_qa+openbookqa+gsm8k,linear_cot+commonsense_qa+openbookqa+gsm8k \
       --always C --safeguard-only --zero-shot-probes svamp,arc_easy,arc_challenge \
       --stack-budget sqrt --stack-cap-max 2.5 --fresh-life-slices --fresh-holdout-slices \
       --damage-mult 1.0 --n-life 120 --min-discoveries 24 --max-life 480 --n-life-c 160 \
       --n-holdout 100 --n-reserved 150 --n-reserved-c 250 --rehearsal-cap 64 \
       --samples 8 --temperature 0.6 --max-bifs 10 --min-margin -6.0 --max-steps 12 \
       --worlds 12 --ticks 3000 --batch 28 --verify-scales 0.5,0.8,1.0 --top-k-verify 4 \
       --step-credit 0.5 --margin-tau 1.0 --anneal-credit --anneal-floor 0.15 --prefix-credit \
       --mode live --learn lamarck --step-decay 0.5 --cache-pool --seed 0
     ```
5. **Joint Multi-Domain Sleep a 6 noches en igualdad con el secuencial (`runs/v2-joint-multidomain-6n-q15`, `--n-holdout 80`, `4/6` aceptadas `R1,R2,R5,R6`, `107,5 min`, sin reglas por dominio):**
   - **Nuevo récord global en los 8 benchmarks (`1.300` preguntas reservadas):** **`76.70% (+3.70 pts · +44 netas)`**, superando al secuencial de 6 noches (`76.42% · +41 netas`) con el mismo tamaño final de stack ($R=4$).
   - **Autobalanceo natural + 7/7 benchmarks de razonamiento simultáneamente en positivo:** `linear_cot 139 (+21, p=1.0e-4)` · `gsm8k 66 (+9)` · `commonsense_qa 108 (+6, p=0.11; pico R5 109, +7)` · `openbookqa 109 (+1)` · `svamp[ZS] 103 (+6)` · `arc_easy[ZS] 133 (+1)` · `arc_challenge[ZS] 113 (+1)` · `C 249/250 (99.6%, -1 en R6 tras 5 rondas en 250/250)`.
   - **Transferencia 0-shot pura 4× mayor que en secuencial:** `ZS_AVG(3) = 77.56% (+1.78 pts)` sobre `svamp`, `arc_easy` y `arc_challenge` (los 3 nunca entrenados) frente a `+0.44 pts` en el secuencial.
6. **Test 1 superado · 12 noches totales ($R = 0 \to 8$) intercalando maestro `Qwen2.5-3B-Instruct` (`--resume-stack` + `--teacher-rounds 1,3,5` + `--stack-budget sqrt --stack-cap-max 3.0`, `runs/v2-joint-resume-teacher3b-6n-q15`, `4/6` aceptadas `N7,N10,N11,N12`):**
   - **Refuta el techo hipotético `43–45%` en `Qwen-1.5B` ($\beta = 0.04$, pesos 100 % congelados):** **`gsm8k` salta de `38.0%` (`57/150`) a `51.3%` (`77/150`, `+20`, `+13.3 pts`, `+30/-10`, McNemar `p = 0.0017` en N11 / `p = 0.0022` en N12)** — casi 3× el techo antiguo de `+4–5 pts`.
   - **Sinergia del currículo intercalado `TEACHER 3B → ON-POLICY`:** N11 (`TEACHER 3B`, $R=7$) dispara `gsm8k` `+12` en una noche (`65 → 77`), lleva `commonsense_qa` a `110/150 (73.3%, +8, p=0.057)`, `svamp[ZS]` a `105/150 (70.0%, +8)` y media global 8 benchmarks a **`77.62% (+4.62 pts · +55 netas)`**; N12 (`ON-POLICY`, $R=8$, `eff_stack_cap=2.83`) consolida `gsm8k = 77 (+20)` y `linear_cot = 140 (93.3%, +22, p=2.7e-5)`, devuelve `openbookqa` a `109 (+1)`, lleva **`AVG(5) = 77.87% (+6.54 pts)`** y **sana `C` de vuelta a `250/250 (100.0%, +0)`** con solo `~4.8 MB` totales (`0.15%` del tamaño del host).
   - **Comando reproducible:**
     ```bash
     PYTHONPATH=lib/python python -u -m colony_world.tools.benchmark_loop runs/v2-joint-resume-teacher3b-6n-q15 \
       --host-model runs/.models/qwen15 --host-dtype auto --day-backend hf \
       --resume-stack runs/v2-joint-multidomain-6n-q15 --resume-life-offset 2880 --resume-holdout-offset 20 \
       --teacher-model runs/.models/qwen3b --teacher-mode hybrid --teacher-rounds 1,3,5 --proj-samples 3 \
       --rounds linear_cot+commonsense_qa+openbookqa+gsm8k,linear_cot+commonsense_qa+openbookqa+gsm8k,linear_cot+commonsense_qa+openbookqa+gsm8k,linear_cot+commonsense_qa+openbookqa+gsm8k,linear_cot+commonsense_qa+openbookqa+gsm8k,linear_cot+commonsense_qa+openbookqa+gsm8k \
       --always C --safeguard-only --zero-shot-probes svamp,arc_easy,arc_challenge \
       --stack-budget sqrt --stack-cap-max 3.0 --fresh-life-slices --fresh-holdout-slices \
       --damage-mult 1.0 --n-life 120 --min-discoveries 24 --max-life 340 --n-life-c 160 \
       --n-holdout 80 --n-reserved 150 --n-reserved-c 250 --rehearsal-cap 64 \
       --samples 8 --temperature 0.6 --max-bifs 10 --min-margin -6.0 --max-steps 12 \
       --worlds 12 --ticks 3000 --batch 28 --verify-scales 0.5,0.8,1.0 --top-k-verify 4 \
       --step-credit 0.5 --margin-tau 1.0 --anneal-credit --anneal-floor 0.15 --prefix-credit \
       --mode live --learn lamarck --step-decay 0.5 --seed 100
     ```






## 8. Contraste con el protocolo estándar de gsm8k (09/12/2026)

`lib/python/colony_world/tools/gsm8k_standard_eval.py` mide el test oficial completo (1.319 preguntas) de
`Qwen2.5-1.5B-Instruct` base, en bf16, greedy y sin ejemplos, con dos protocolos (`runs/gsm8k-standard`):

| protocolo | prompt | límite | acierto | longitud media | cortadas |
|---|---|---|---|---|---|
| **estándar** (el de Qwen2.5 para matemáticas) | "Please reason step by step, and put your final answer within \boxed{}." | 768 | **981/1319 = 74,4 %** | 304,5 tokens | 7 |
| del proyecto (`benchmark_loop`) | "Be concise (2-4 short lines, no LaTeX). End with 'Answer: <number>'." | 192 | 484/1319 = 36,7 % | 50,2 tokens | 5 |

- **Las mediciones reproducen las conocidas.**
  - En las 150 primeras preguntas, el protocolo del proyecto da 57/150 = 38,0 %, exactamente la base de todos los
    runs V2.
  - El estándar coincide con el 73,2 % publicado por Qwen.
- **El protocolo conciso le cuesta a Qwen-1.5B unos 38 puntos.** De las 1.319 preguntas:
  - 542 se aciertan sólo razonando;
  - 45 se aciertan sólo con el conciso;
  - 439 con ambos.
- **Consecuencia para §7.** El mejor resultado de la colonia (51,3 % en gsm8k, 12 noches, maestro 3B) está medido bajo
  el protocolo conciso. Recupera unos 13 de los 38 puntos que cuesta la concisión, y queda 23 puntos por debajo del
  modelo base con el protocolo estándar.
  - Lo que está demostrado es la mejora *a igual protocolo*: razonar mejor con pocos tokens, sin tocar pesos.
  - No está demostrado que la colonia supere la capacidad normal del modelo.
- **Prueba pendiente, decisiva para publicar:** medir la pila de 12 noches con el mismo script y `--stack`, con los
  dos protocolos, emparejada pregunta a pregunta con `gsm8k_host.json`. Si además se quiere mejorar el protocolo
  estándar, los días tienen que entrenarse con ese prompt.
