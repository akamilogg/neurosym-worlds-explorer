# Receta E1 a nivel MoLE: la colonia elige entre el borrador, los expertos y muestras del huésped

Herramienta: `lib/python/colony_world/tools/v3_mole_colony_select.py` (usa `v3_rem_stacked.py` y `v3_fresh_eval.py`).
El código entregado en 6d0aa97 no se toca: los lanzadores copian estas tres herramientas a una copia limpia de 6d0aa97 y la ejecutan desde ahí.

## Qué hace

Para cada pregunta hay 8 candidatos terminados:

- El borrador greedy del huésped (Qwen2.5-1.5B-Instruct, pesos congelados). Hace de experto nulo.
- Las respuestas greedy completas de los 4 expertos del MoLE entregado (`runs/v3-mole-keep/base_s44`), cada una desde el token 0.
- 3 muestras del huésped a temperatura 0,75, con el prompt sin añadidos.

Una colonia nueva se entrena con el método entregado de E1:

- Retina contrastiva sobre las capas [4,8,12,14,18,22,27], estilo ColBERT.
- `SeedCodeSymbiontColony` epigenética, con fitness `rescates − 3 × daños`.
- Receta REM apilada: épocas joint, joint, joint, single, joint, joint. Una época se descarta si empeora la puntuación en un 20 % reservado de las preguntas de entrenamiento.
- Poda a 3 capas y recalibrado al final.

La colonia decide si salta la alarma y con qué candidato se queda. El router del MoLE no interviene.

Se probaron las semillas 42, 43 y 44. Se exportó la 44 por su puntuación en el 20 % reservado, nunca por las preguntas nuevas.

Al servirla se usa `use_deliberation=False`. El `delib_suffix` que figura en el manifest no se emplea.

## Datos

- **Entrenamiento** (`pool_ids.json`): 2.974 preguntas que no se usaron en ningún entrenamiento ni evaluación anterior, más 250 de C como control.

  | Familia | Preguntas |
  |---|---|
  | gsm8k | 600 |
  | gsm_symbolic | 600 |
  | math | 574 |
  | mmlu_pro | 600 |
  | commonsense_qa | 600 |

- arc y mbpp no tienen preguntas libres, así que en esas dos familias la colonia se evalúa sin haberlas visto al entrenar.
- **Evaluación**: las 4.391 preguntas nuevas de `v3_fresh_eval.build_fresh()` más 249 de C, todas en la misma pasada con 4 brazos:

  | Brazo | Qué es |
  |---|---|
  | `host_a` | Huésped solo, primera pasada (la referencia) |
  | `select` | La colonia nueva |
  | `e1_plain` | E1 entregado, sin la frase manual |
  | `host_b` | Huésped solo, segunda pasada (mide el ruido) |

## Resultado (`report.txt`)

| Brazo, frente a host_a | Rescates / daños | Neto | Ratio | p (McNemar) |
|---|---|---|---|---|
| select | +121 / −53 | +68 | 2,28 | <0,0001 |
| e1_plain | +143 / −100 | +43 | 1,43 | 0,0069 |
| host_b (ruido) | +65 / −96 | −31 | — | — |

- select frente a e1_plain: +150 / −125, neto +25, p = 0,15. La diferencia no es significativa.
- Alarmas en C: 0.
- No llega al objetivo de 3:1. Por familia:

  | Familia | Rescates / daños |
  |---|---|
  | mmlu_pro | +20 / −4 |
  | gsm8k | +11 / −3 |
  | arc (sin verla al entrenar) | +9 / −3 |
  | commonsense_qa | +9 / −4 |
  | gsm_symbolic | +41 / −23 |
  | math | +28 / −14 |
  | mbpp (sin verla al entrenar) | +3 / −2 |

- El mismo E1 dio 2,21:1 en una pasada anterior sobre las mismas preguntas (`runs/v3-e1-fresh`). Una sola pasada varía mucho.

## Archivos

| Archivo | Contenido |
|---|---|
| `select.colony/` | La colonia exportada |
| `e1_univ7_pruned3.colony/` | Copia de la colonia E1 entregada usada como comparación |
| `records/{familia}.json` | Aciertos por pregunta de cada brazo, y alarmas y cambios de select y e1 |
| `evolve_log.json`, `logs/evolve.txt` | Cada época, si se mantuvo o se descartó, y la puntuación reservada |
| `logs/harvest.txt` | Aciertos del borrador, los expertos y las muestras, y preguntas rescatables por familia |
| `launchers/` | Cómo se lanzó: WSL, venv `~/.venv-colony-vllm`, copia limpia en `~/e1_repro_code` |

Para reproducir la evaluación hacen falta además los 4 adaptadores LoRA de `runs/v3-mole-keep/base_s44`, unos 284 MB, que no están en el repositorio.

## Reproducir

```
bash launchers/_msel.sh --phase harvest
bash launchers/_msel.sh --phase tensors
bash launchers/_msel.sh --phase evolve
bash launchers/_msel.sh --phase eval
bash launchers/_msel.sh --phase report
```
