# Step 4 Handoff — Hint-Guided Self-Play & `partial_mode="tanh_fail"`

## 1. Estado actual del proyecto (Pasos 1–4)

- **Paso 1 y Paso 2 (commit `8628fd7`, completado):**
  Endurecimiento de extractores/trazado + experimento 5 semillas `--discovered-only` en `gsm8k_calc` (`Qwen2.5-1.5B-Instruct`, `s200..s204`). Ver resumen completo en `step2_armA_summary.md`.
- **Paso 3 (commit `3282b8b`, completado):**
  Vector soup (`soup_top2 = s201 + s203`, `25.5 KB` bundle `v2_sparse_vector`) + evaluacion en vivo con router System 1 en `vLLM` (`1,750` prompts heterogeneos, 0 daño en tareas laterales). Ver `step3_soup_summary.md`.
- **Paso 4 (en curso, pausado limpiamente):**
  1. **Harvest 100% agnostico completado (`harvest.pt`, 559 KB):**
     Escaneo de `1,200` preguntas de `gsm8k_calc` train con `Qwen2.5-1.5B-Instruct` (`934` greedy + `189` `pass@8` = `1,123/1,200`, dejando `77` fallos duros `0/8`). `Qwen2.5-7B-Instruct-AWQ` (sin tope de brevedad) resolvio `41/77 (53.2%)`. Usando unicamente un **corte estructural del 35% inicial** (`extract_minimal_hint`, cero heuristicas de modelo/idioma), `1.5B` resolvio **`26/41 (63.4%)`** en su propio dialecto (`14` dentro de `<= 15` bifurcaciones, `mean_bifs=10.14`) junto a `40` rescates propios de `train[0..320)` (`mean_bifs=4.83`).
  2. **Arreglo fisico general en `ColonyNet.sleep_tick` (`partial_mode="tanh_fail"`):**
     Se diagnostico por que la destilacion y los pools duros (`min_m0 <= -0.5`) se estancaban en `norm=0.36, net=+0.00`: el credito parcial `sigmoid / n_steps_q` caia a `|dc|=0.0005` (~200x menor que `sigma=0.10`) y `prefix_credit=True` filtraba por `mk <= 0` inicial sin desbloquear bifurcaciones posteriores. Con `partial_mode="tanh_fail"` (`margin_tau=0.35`, sin premiar inflar tokens ya positivos), el score sustituto en `hint_14 ONLY` salto **18x** (`+0.0119 -> +0.2155`) y el 100% de las semillas encienden (`norm=0.84-0.89`, `bus=0.20-0.23`).
  3. **Semillas completadas antes de pausar (base holdout 250 = `71.60%`, `C = 99.60%`):**

| Brazo | Pool | `s200` | `s201` | `s202` | `s203` | `s204` |
|---|---|---:|---:|---:|---:|---:|
| **`armA1_tanh`** | `own_40` solo (control) | **78.40%** (`s*=3.0`) | **75.20%** (`s*=1.5`) | **75.20%** (`s*=0.5`) | *pendiente* | *pendiente* |
| **`armB_tanh`** | `own_40 + hint_14` | **79.20%** (`s*=2.0`) | **73.60%** (`s*=1.0`) | **75.20%** (`s*=1.0`) | 71.60% (rej.) | *pendiente* |
| **`armBpure_tanh`** | `hint_14` solo (piloto) | 71.60% (rej.) | 71.60% (rej.) | — | — | — |

---

## 2. Como reanudar en otro equipo

### Requisitos previos en el otro equipo
- Clonar / actualizar el repo en `main`:
  ```bash
  git pull origin main
  ```
- Entorno Python Linux/WSL2 con PyTorch CUDA, Triton y `vllm` (instalado en el venv, p. ej. `PY=/path/to/venv/bin/python`).
- Modelo estudiante local **`Qwen/Qwen2.5-1.5B-Instruct`** en `$HOST_MODEL`.
  **NO necesitas descargar ni ejecutar `Qwen2.5-7B-Instruct-AWQ`**: `experiments/step4_hint_handoff/harvest.pt` (559 KB) ya contiene todo el harvest verificado y regenera `trace_pool_b15.pt` (~754 MB) automaticamente en ~35s en la GPU del nuevo equipo.

### Opcion A — Reanudar directamente solo desde Git (sin copiar nada extra)
El script copia `harvest.pt` y `base_hold.json` a `$OUT_DIR`, regenera `trace_pool_b15.pt` (~35s) y ejecuta las 5 semillas pareadas de `armB_tanh` y `armA1_tanh`:
```bash
OUT_DIR=/ruta/rapida/v2-calc-5seed-hint \
HOST_MODEL=/ruta/a/Qwen2.5-1.5B-Instruct \
PY=/ruta/a/venv/bin/python \
RUN_EVAL=1 \
bash experiments/step4_hint_handoff/resume_step4.sh
```

### Opcion B — Saltar las semillas ya entrenadas (`s200..s202` de `armA1` y `s200..s203` de `armB`)
Si copias desde este equipo las carpetas (en total ~212 MB):
- `E:\neurosym-runs\v2-calc-5seed-hint\armA1_tanh\` (`106 MB`)
- `E:\neurosym-runs\v2-calc-5seed-hint\armB_tanh\` (`106 MB`)

dentro de `$OUT_DIR/` en el nuevo equipo y lanzas exactamente el mismo comando de la Opcion A, `resume_step4.sh` detecta los `done.json` existentes y **solo entrena las 3 semillas que faltan** (`armA1_tanh/s203`, `armA1_tanh/s204`, `armB_tanh/s204`), pasando despues a la evaluacion ciega completa (`RUN_EVAL=1`).

---

## 3. Verificacion y siguientes pasos al terminar
1. **Tests unitarios (deben pasar todos):**
   ```bash
   PYTHONPATH=lib/python "$PY" -m unittest \
     tests.test_colony_net tests.test_hint_self_play \
     tests.test_benchmarks_and_trace tests.test_vector_serving
   ```
2. **Evaluacion ciega completa (`1,319` `gsm8k_calc`, `1,319` `gsm8k_std`, `svamp_calc`, `gsm_symbolic_calc`, `asdiv_calc`, `arc_challenge`, `openbookqa`, `C`):**
   Lanzada automaticamente si `RUN_EVAL=1` en `resume_step4.sh` (usa `colony_world.tools.eval_5seed_calc`).
3. **Comparacion final del Paso 4:**
   - Pareada **Arm A0 (Paso 2 `sigmoid`) vs Arm A1 (`own_only`, `tanh_fail`) vs Arm B (`own + hint`, `tanh_fail`)** con media de 5 semillas ± IC 95%, ITT-5 y McNemar pareado.
   - Probar **`soup(Arm A + Arm B)`** (`vector_soup_experiment.py`) para verificar si las direcciones aprendidas con `tanh_fail` / pistas del 7B superan `soup_top2` (`70.43%` `gsm8k_calc`, `84.00%` `svamp_calc`).
4. **Restriccion de diseno obligatoria:** mantener 100% generalidad (cero heuristicas, regexes ni limpieza especifica de modelo, arquitectura o idioma).
