# Step 4 Final Results — Hint-Guided Self-Play (`Arm B`) vs Clean Control (`Arm A1`, `tanh_fail`) & 5-Seed Vector Soup

Evaluated end-to-end on `Qwen2.5-1.5B-Instruct` (`bfloat16 + vLLM 0.14.1 + Triton 3.5.1`, RTX 4060 8 GB WSL2) using `experiments/step4_hint_handoff/harvest.pt` (zero test leakage; all test suites completely blind).

---

## 1. Paired 5-Seed Holdout Acceptance (`250` qs `gsm8k_calc[1600..1850)`, base = `71.60%`, `C = 99.60%`)

| Arm | Pool | `s200` | `s201` | `s202` | `s203` | `s204` | Accepted | Mean Holdout |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`armA1_tanh`** | `own_40` (`tanh_fail`, `tau=0.35`) | 75.20% (`s*=3.0`) | **80.40%** (`s*=1.0`) | 75.60% (`s*=1.5`) | 74.80% (`s*=1.0`) | **82.80%** (`s*=2.0`) | **5/5** | **77.76%** (`+6.16 pp`) |
| **`armB_tanh`** | `own_40 + hint_14` (`tanh_fail`, `tau=0.35`) | 71.60% *(rej.)* | 76.40% (`s*=3.0`) | 72.00% (`s*=1.5`) | 77.20% (`s*=1.5`) | 72.40% (`s*=1.5`) | **4/5** | 74.50% (ITT-5: 73.92%) |

---

## 2. Full Blind Evaluation Comparison (`Arm A0` Step 2 vs `Arm A1` vs `Arm B`)

| Blind Benchmark (`N`) | **Arm A0** (Step 2 · `sigmoid`, `4/5`) | **Arm A1** (`own_40` · `tanh_fail`, **`5/5`**) | **Arm B** (`own+hint_14` · `tanh_fail`, `4/5`) |
|---|---:|---:|---:|
| **`gsm8k_calc_512` (`1,319`) · `@champ` (accepted)** | `67.97 ± 3.92%` (`+1.40 pp` vs `66.57%`) | `66.97 ± 2.03%` (`+0.94 pp` vs `66.03%`) | `65.73 ± 1.26%` (`-0.30 pp` vs `66.03%`) |
| **`gsm8k_calc_512` (`1,319`) · ITT-5 (`@champ`)** | `67.69%` (`+1.12 pp`) | `66.97%` (`+0.94 pp`) | `65.79%` (`-0.24 pp`) |
| **`gsm8k_calc_512` (`1,319`) · Fixed Dose `@d1`** | `67.61 ± 3.15%` (`+1.04 pp`, 4 seeds) | **`67.67 ± 1.42%` (`+1.64 pp`, 5/5 > host!)** | `66.75 ± 1.30%` (`+0.72 pp`, 4 seeds) |
| **`gsm8k_calc_512` (`1,319`) · Fixed Dose `@d2`** | `67.11 ± 5.10%` (`+0.54 pp`) | `67.08 ± 2.09%` (`+1.05 pp`) | `65.79 ± 3.04%` (`-0.24 pp`) |
| **`gsm8k_calc_512` (`1,319`) · Fixed Dose `@d3`** | `66.30 ± 7.85%` (`-0.27 pp`) | `65.49 ± 3.15%` (`-0.54 pp`) | `63.86 ± 3.84%` (`-2.17 pp`) |
| **`gsm8k_std` (`1,319`, `\boxed{}`)** | `74.34%` (`-0.03 pp`) | **`74.47%` (`+0.10 pp`)** | `73.52%` (`-0.85 pp`) |
| **`gsm_symbolic_calc` (`300`)** | `62.25%` (`+1.58 pp`) | **`61.53%` (`+2.20 pp` vs `59.33%`)** | `59.50%` (`-2.17 pp` vs `61.67%`) |
| **`svamp_calc` (`300`)** | **`80.41%` (`+2.74 pp`)** | `77.20%` (`-0.47 pp`) | `77.83%` (`+1.50 pp`) |
| **`asdiv_calc` (`500`)** | `95.15%` (`-0.05 pp`) | `95.32%` (`-0.28 pp`) | `94.25%` (`-1.35 pp`) |
| **`arc_challenge` (`300`)** | `74.58%` (`-0.42 pp`) | `74.13%` (`-0.87 pp`) | `73.25%` (`-2.42 pp`) |
| **`openbookqa` (`300`)** | `72.33%` (`-0.34 pp`) | `72.20%` (`-0.47 pp`) | `71.41%` (`-1.26 pp`) |
| **`C` safeguard (`250`)** | `99.80%` (`-0.20 pp`) | `99.92%` (`-0.08 pp`) | **`100.00%` (`+0.00 pp`)** |

---

## 3. Arm A1 5-Seed Vector Soup (`vector_soup_experiment.py`, `s200..s204`)

- **Residual-stream alignment:** **10/10** seed pairs had positive global residual cosine (`+0.0146` to `+0.0729`, mean layer cosine `+0.0060` to `+0.0399`), confirming high directional consistency under `tanh_fail`.
- **Bundle sizes:** `v_s204` `13.5 KB` · `soup_top2` (`s204 + s201`) `24.9 KB` · `soup_all` / `soup_weighted` (all 5 seeds) `53.9 KB`.
- **Untouched validation (`250` qs `train[1850..2100)`):** host `77.20%` → `v_s204@1` `81.20%` → winner `soup_weighted@2` `83.60%` (`uniform` 4-band).

### Blind Confirmation on Full Test Suites

| Config | `gsm8k_calc_512` (`1,319`) | `gsm8k_std` (`1,319`) | `svamp_calc` (`300`) | `gsm_symbolic_calc` (`300`) |
|---|---:|---:|---:|---:|
| `host` | `66.11%` (103t) | `74.83%` (304t) | `77.00%` (59t) | `61.67%` (109t) |
| `v_s204@1` (best single) | `68.23%` (`+96/-68, p=0.0347`) | `74.98%` (`+68/-66`) | **`79.00%`** (`+19/-13`) | `63.33%` (`+27/-22`) |
| `ctrl_s204_rand@2` (matched-norm ctrl) | `67.17%` (`+118/-104, p=0.383`) | `74.00%` (`+83/-94`) | `77.67%` (`+19/-17`) | `63.00%` (`+32/-28`) |
| `soup_weighted@2` (val winner) | `69.14%` (`+155/-115, p=0.0175`) | `73.54%` (`+99/-116`) | `76.67%` (`+19/-20`) | `62.67%` (`+36/-33`) |
| **`soup_all@1`** (5-seed avg, fixed `d=1`) | **`69.07%`** (`+128/-89, p=0.0097`, 115t) | `74.68%` (`+79/-81`) | `77.67%` (`+18/-16`) | **`64.00%`** (`+32/-25`) |
| **`soup_top2@1.5`** (`s204+s201`, `24.9 KB`) | **`69.37%`** (`+133/-90, p=0.0048`, 121t) | **`75.74%`** (`+97/-85`) | `76.67%` (`+20/-21`) | **`64.00%`** (`+35/-28`) |

### Live System 1 Auto-Routed Multi-Domain vLLM (`1,750` Mixed Prompts, `soup_weighted@2`)

| Domain (`N`) | Routed % | Clean Host % | Always-On Soup % | **System 1 Routed %** | Routed vs Host |
|---|---:|---:|---:|---:|---|
| `gsm8k_calc_300` (300) | 99.7% | 69.33 | 71.00 | **70.33** | `+27/-24` (`p=0.78`) |
| `svamp_calc` (300) | 99.7% | 76.33 | 77.00 | **76.33** | `+21/-21` (`p=1`) |
| `gsm_symbolic_calc` (300) | 100.0% | 60.00 | 61.00 | **61.33** | `+37/-33` (`p=0.72`) |
| `arc_challenge` (300) | 3.0% | 75.33 | 73.00 | **76.67** | `+5/-1` (`p=0.219`) |
| `openbookqa` (300) | 0.0% | 72.67 | 72.33 | **72.00** | `+1/-3` (`p=0.625`) |
| `C` (250) | 30.4% | 100.00 | 100.00 | **100.00** | `+0/-0` (`p=1`) |

---

## 4. Scientific Takeaways

1. **Adding 14 high-bifurcation hint traces (`mean_bifs=10.14`, `max_bifs=15`) diluted Sleep and hurt blind generalization (`Arm B` < `Arm A1` across almost all blind suites):**
   - Surrogate scores in `Arm B` dropped ~40% (`0.045–0.067` vs `0.080–0.110` in `Arm A1`), turning `gsm8k_calc` (`@champ`) from `+0.94 pp` to `-0.30 pp`, `gsm_symbolic_calc` from `+2.20 pp` to `-2.17 pp`, and doubling side-task damage. Hard teacher-hint traces should stay tightly within the student's reachable bifurcation manifold (`<= 6–8` bifs) or be consolidated in separate staged rounds rather than mixed directly at equal weight with low-bifurcation on-policy traces.
2. **`partial_mode="tanh_fail"` on clean on-policy traces (`Arm A1`) dramatically improved reliability & reduced seed variance:**
   - **5/5** seeds accepted (vs 4/5 in Step 2), **5/5** seeds beat host at `@d1` (**`67.67 ± 1.42%`**, `+1.64 pp`, 95% CI strictly positive `[+0.22, +3.06]`), **10/10** residual-stream pairs positively aligned, and **<50%** the across-seed CI width of Step 2 (`±1.42` vs `±3.15` at `@d1`).
3. **Holdout dose selection (`s* ∈ {2.0, 3.0}`) systematically overfits on 250 holdout qs:**
   - Across all 3 arms (14 colonies), fixed `@d1` strictly dominated `@d2` and `@d3` on blind `1,319` test; similarly in Arm A1 Soup, fixed **`soup_all@1` (`69.07%, p=0.0097, 115t`)** matched validation-tuned `soup_weighted@2` (`69.14%, 130t`) while preserving `gsm8k_std` (`74.68%` vs `73.54%`) and `svamp_calc` (`77.67%` vs `76.67%`) with 15 fewer tokens.
4. **Comparison vs Step 3 (`sigmoid` Soup):**
   - Step 3 `soup_top2@1` remains slightly higher on `gsm8k_calc_512` (`70.43%` vs `69.37%`) and `svamp_calc` (`84.00%` vs `76.67–77.67%`), while Arm A1 `soup_top2@1.5` set a new high on **`gsm8k_std` (`75.74%` vs `75.21%`)** and proved much higher multi-seed stability (`5/5` positive at `d=1`).
