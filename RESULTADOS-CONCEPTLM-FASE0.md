# ConceptLM · Fase 0: ¿faltan pasos o faltan datos?

Diseño en [DISENO-CONCEPTLM-DATOS-COPIA.md](DISENO-CONCEPTLM-DATOS-COPIA.md). Código: [conceptlm_phase0.py](lib/python/colony_world/tools/conceptlm_phase0.py). Datos y codificadores de general01, solo lectura; salida en [phase0_01](runs/spiral-graph/state_traffic_01/predictor/phase0_01/), registro en `phase0.log`. Semilla 103 y tasa igual a general_train las tres primeras épocas, luego constante a la mitad. Se elige por validación y se puntúa el test una sola vez, en la mejor época. Duró unos 15 min de GPU.

## Resultado

**Ambas cosas, pero el límite final son los datos.** Con más épocas el modelo mejora mucho: el mínimo de validación llega hacia la época 11–12, no en la 4. A partir de ahí sobreajusta: la pérdida de entrenamiento sigue bajando (2,04 bits en la época 23) y la de validación sube (4,02).

| Brazo | Tokens de entrenamiento | Mejor época | Validación | Test, bits/token | Test con 4 épocas (general01) |
|---|---:|---:|---:|---:|---:|
| T, 100 % | 731.674 | 11 | 3,848 | **4,063** | 4,333 |
| V, 100 % | 731.674 | 12 | 3,788 | **3,997** | 4,278 |
| V, 50 % | 367.098 | 9 | 4,189 | 4,393 | |
| V, 25 % | 186.473 | 8 | 4,566 | 4,748 | |

- Entrenar bien ahorra unos 0,28 bits por token frente a los modelos publicados (V 4,278 → 3,997; T 4,333 → 4,063). V sigue ganando a T por 0,066.
- **Curva de datos:** cada duplicación ahorra 0,355 bits (25 → 50 %) y 0,396 (50 → 100 %). No hay rendimientos decrecientes visibles en este tramo. Por dominio: GSM8K 3,17 → 2,82 → 2,46; CommonsenseQA 8,29 → 7,86 → 7,34; OpenBookQA, fuera del entrenamiento, 7,84 → 7,50 → 7,05.
- **Extrapolación (supuesto, no medida):** si la pendiente se mantiene, 2× datos daría unos 3,6 bits y 4× unos 3,2.

Límites: una sola semilla (entre semillas los informes previos varían ~0,015 bits), el panel de test ya se había consultado antes y la paciencia fija de 12 épocas completas.

## Decisión

Según la regla fijada en el diseño, el mínimo llega antes de la época 16 con la pérdida de entrenamiento aún bajando, así que **el límite son los datos**. Se justifican la Fase 3 (más tráfico) y la herencia de Qwen (1a/1b), que ataca el mismo límite sin tráfico nuevo. A partir de ahora las comparaciones deberían usar el mejor número de épocas, no cuatro.
