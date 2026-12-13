# HALLAZGOS · Colonias sobre un huésped congelado: qué se sostiene al 12/12/2026

Reúne en un solo sitio lo que concluyen los informes de las colonias V2 sobre `Qwen2.5-1.5B-Instruct`, con los pesos siempre congelados, y lo que cada
revisión corrigió. Si un informe anterior contradice a este documento, vale este. Los detalles y los datos están en las fuentes (§7).

## 1. En cuatro frases

1. Una colonia entrenada una noche **solo con rescates del propio huésped** aprende una dirección fija que le hace escribir el cálculo en vez de soltar
   un número. Con el prompt conciso, gsm8k pasa de 36 a 51 %, y a 61 % con el triple de fuerza.
2. **Pedirlo en el prompt consigue más, gratis:** añadir «Show your calculations.» al mismo prompt lleva al huésped sin colonia al 66 %.
3. **Las dos cosas se suman en la mejor colonia:** A100d a dosis 2 con esa frase llega al 71 % con 136 tokens. El mejor prompt largo da 74 % con 305.
   En la otra colonia (A101d) no hay ganancia clara.
4. **Nada ha subido el techo del huésped** (~74 %). Lo que se gana es acierto por token, no capacidad nueva.

## 2. Acierto según el límite de tokens

gsm8k, test completo (1319), vLLM, colonia en vivo, RTX 4060. Solo cuentan las respuestas terminadas dentro del límite, salvo en la última columna, que es
el acierto publicado. Prompt conciso: 1 pasada; con la frase: media de 2. En negrita, el mejor valor de cada columna.

| prompt | configuración | tokens | ≤ 64 | ≤ 96 | ≤ 128 | ≤ 192 | ≤ 256 | hasta 512 |
|---|---|---|---|---|---|---|---|---|
| conciso | huésped | 51 | **22.7** | 32.5 | 35.3 | 36.2 | 36.2 | 36.2 |
| conciso | A100d, dosis 1 | 76 | **22.7** | **40.8** | 47.7 | 50.3 | 50.4 | 50.6 |
| conciso | A100d, dosis 3 | 105 | 8.3 | 34.0 | 48.4 | 59.6 | 61.1 | 61.3 |
| conciso | A101d, dosis 3 | 93 | 12.1 | 29.3 | 39.3 | 48.1 | 50.9 | 51.8 |
| conciso + frase | huésped | 103 | 13.9 | 38.3 | **52.2** | 63.1 | 65.2 | 65.8 |
| conciso + frase | A100d, dosis 1 | 119 | 7.9 | 31.2 | 49.1 | **64.7** | 68.2 | 69.4 |
| conciso + frase | A100d, dosis 2 | 136 | 4.2 | 23.8 | 42.5 | 63.0 | **69.4** | 71.4 |
| conciso + frase | A100d, dosis 3 | 151 | 2.8 | 16.7 | 35.0 | 58.4 | 69.0 | **71.9** |
| conciso + frase | A101d, dosis 1 | 122 | 8.8 | 28.6 | 45.7 | 61.5 | 66.3 | 67.8 |
| conciso + frase | A101d, dosis 3 | 174 | 2.7 | 13.5 | 24.9 | 46.3 | 58.5 | 65.3 |

Los prompts largos, sin colonia y con hasta 768 tokens: 68.1 % sin «Be concise» (227 tokens) y 73.8 % con el estándar de Qwen (305).

**Qué elegir:** hasta ~100 tokens, la colonia a dosis 1; con 128, el huésped con la frase; con 192, la frase sola, porque lo que añade A100d no es
significativo (p = 0.13 y 0.18 en las dos pasadas); de 256 en adelante, la frase y A100d a dosis 2.

Comparaciones pareadas (McNemar exacto, una p por pasada):

| comparación | diferencia | p |
|---|---|---|
| huésped con la frase − A100d a dosis 3 sin ella | +4.4 / +4.6 | 0.001 / 0.0008 |
| con la frase: A100d a dosis 2 − huésped | +5.5 / +5.7 | 10⁻⁵ / 3·10⁻⁶ |
| lo mismo, cortando a 192 tokens | −0.1 / −0.2 | 1 / 0.95 |
| con la frase: A101d a dosis 1 − huésped | +2.0 / +2.0 | 0.08 / 0.07 |
| con la frase: A101d a dosis 3 − huésped | −0.1 / −1.1 | 1 / 0.44 |
| A100d a dosis 2 con la frase − huésped con el prompt estándar | −3.3 / −1.6 | 0.008 / 0.22 |

**La puntuación importa.** El verificador admite texto tras el número. Si se exige que la respuesta acabe justo en `Answer: N`, ninguna configuración
con la frase se separa (53–58 %, con y sin colonia): se pierden sobre todo las que escriben la unidad («Answer: 18 dollars»). Admitiendo la unidad, la
ventaja vuelve: 65.0 el huésped y 69.9 A100d a dosis 2.

## 3. Lo que se sostiene

| hallazgo | evidencia | alcance |
|---|---|---|
| La pila de 8 colonias equivale a **un vector fijo por capa** (13 938 números) | 50.5 frente a 48.8 % de la pila; una dirección aleatoria no hace nada | una pila, un huésped |
| **La dirección importa, no solo alargar la respuesta** | aleatoria ×1–×3: 0 puntos. A101d a dosis 3 con la frase escribe 70 tokens más que el huésped y no gana nada | 2 vectores aleatorios |
| **Las colonias escriben por debajo de su mejor fuerza** | ×3 en A100d: 50.6 → 61.3; ×3 en A101d: 43.4 → 51.8; ×2 en el vector de R8: 50.3 → 56.1 | dos equipos |
| **Entrenar solo con rescates** gana a incluir los aciertos a la primera | +11.5 y +6.7 puntos (p ≤ 2·10⁻⁸) | 2 semillas |
| **Los rescates propios ganan a las trazas del 7B**, también a igual fuerza | A100d−B100d y A101d−B101d en el A/B; y otra prueba con las mismas 22 preguntas en los dos brazos: +39/−14 | 3 parejas, con el sesgo de §5 |
| **Sumar dos colonias a igual fuerza** mejora a la mejor de ellas | 62.2 frente a 57.2 % a 192 tokens (p = 7·10⁻⁵) | una pareja; con 12 tokens más |
| **El beneficio depende del prompt** | conciso +14.3, con la frase +3.6, sin «Be concise» +3.3, estándar +1.3 (A100d, dosis 1) | gsm8k |

## 4. Lo que se ha corregido o ha caído

- **«Un maestro mayor no enseña nada».** No. B101d sí aprendió algo útil (46.9 % a dosis 12), y las colonias del 7B escribían entre 2 y 5 veces más flojo.
  Aquí sus trazas dan peor señal, pero el ensayo tiene un sesgo en su contra (§5) y solo dos semillas.
- **«La colonia da respuestas breves mejores que las que da el huésped».** Solo frente al mismo prompt. Con la frase, el huésped la supera a
  partir de 128 tokens. **Ese control faltaba en todos los informes anteriores.**
- **«Acierto y longitud van juntos (r = 0.98)».** Solo con el prompt conciso. En las siete configuraciones con la frase, r = −0.01.
- **«El vector no aporta nada encima de la frase».** Lo sugería el piloto con R8, 192 preguntas y 192 tokens. Con A100d y más espacio sí aporta.
- **«La evolución encuentra lo que el gradiente no puede».** Sigue sin aislarse. La ventaja sobre LoRA y sobre el vector por gradiente (+10.0 y +9.3) es
  real en esos artefactos, con el prompt conciso, pero cambian a la vez datos, objetivo, fuerza y selección. Con el prompt estándar no hay diferencia.
- **Seguir apilando noches** no subió gsm8k: de R8 a R13, entre −0.3 y +1.1 puntos con el 3B y con el 7B en dos modos (p ≥ 0.35).
- **El estado de la colonia** (bus y recurrencia) no aporta en inferencia. No se ha probado si ayuda durante el entrenamiento.

## 5. Defectos encontrados

| defecto | efecto | estado |
|---|---|---|
| `prefix_credit` pagaba pasos posteriores al primer fallo, hasta el segundo | afecta al entrenamiento de las 31 colonias, en los dos brazos; tamaño desconocido | **corregido en `ed874f2` sin opción para volver atrás:** entrenar desde ese commit ya usa otra regla. Evaluar no cambia |
| Las trazas del 7B se admiten con hasta 15 fallos y Sleep solo recibe 12 | una traza puede contar como reparada sin estarlo. En el A/B solo afecta al brazo B | abierto |
| El verificador lee mal algunos formatos («42.» al final de frase, «Answer: 2+3=5», «Answer: Because A») | en gsm8k con el prompt conciso, ≤ 0.15 puntos | abierto; hay lector corregido para los informes |
| El holdout de unas noches pasa a ser entrenamiento de las siguientes al reanudar | optimismo al aceptar colonias. El test no está afectado | abierto |
| El holdout de 80 preguntas no distingue mejoras de 1–3 puntos | aceptó 15 colonias que no suben el test | abierto |
| `gsm8k_prefix_eval` reutilizaba medidas si solo cambiaba `MAX_NEW` | riesgo al repetir; no hay indicios de que pasara | corregido |
| El informe de rescates llamaba «de entrenamiento» a preguntas de test (svamp, openbookqa, arc_challenge) y de validación (commonsense_qa) | etiqueta errónea. La dosis se eligió con gsm8k de entrenamiento, no con ellas | corregido |

## 6. Qué falta, por orden

1. **Repetir el A/B con los defectos resueltos** y al menos 5 semillas por brazo. Todo lo dicho sobre maestros descansa en dos parejas de colonias.
2. **Entrenar con la frase ya puesta en el prompt.** Las colonias actuales aprendieron sobre todo a escribir el cálculo, y eso ya lo da la frase. Es la forma
   directa de ver si aprenden algo que el prompt no da.
3. **Incluir siempre el huésped con la frase como control**, y dar el acierto a varios límites de tokens.
4. **Varias parejas de mezclas**, con la frase y a igual coste medio, y una mezcla con un vector aleatorio.
5. **El router** con la dosis de cada colonia. A dosis alta hay daño en opción múltiple (arc_challenge, openbookqa).

**Límites comunes a todo lo anterior:** un huésped, gsm8k casi siempre, y dos semillas por brazo en el mejor caso. Los p comparan colonias concretas, no
métodos. El test de gsm8k se ha consultado muchas veces: una confirmación final necesita preguntas nuevas.

## 7. Fuentes y cómo repetirlo

| documento | qué contiene |
|---|---|
| [INFORME-VECTOR-DIRECCION-COLONIAS](INFORME-VECTOR-DIRECCION-COLONIAS.md) | la pila como vector fijo; CAA, LoRA y gradiente |
| [INFORME-RESCATES-VS-MAESTRO](INFORME-RESCATES-VS-MAESTRO.md) | el A/B de rescates y maestro, los prompts y la dosis |
| [REVISION-ENSAYOS-COLONIAS](REVISION-ENSAYOS-COLONIAS-2026-12-12.md) | revisión externa del diseño, el código y la Spec |
| [INFORME-AMPLIFICACION-VECTOR](INFORME-AMPLIFICACION-VECTOR-2026-12-12.md) | dosis de R8, mezcla, la frase en el prompt y preguntas emparejadas con el maestro (otro equipo, RTX 3080 Ti) |
| [VERIFICAR](resultados/rescates-vs-maestro/VERIFICAR.md) | cómo comprobarlo en otra máquina |

**Comprobado en los dos equipos** (HF, 192 tokens, vectores fijos):

| | RTX 3080 Ti | RTX 4060 |
|---|---|---|
| huésped con la frase | 63.6 | 63.4 |
| mezcla A100d + A101d | 62.2 | 62.2 |
| A100d, dosis 3 | 56.7 | 57.2 |

La tabla de §2 con la frase sale de `bash lib/python/colony_world/tools/prompt_dose_tests.sh calc` (~25 min en una RTX 4060); la del prompt conciso, de
`… prompt_dose_tests.sh vllm`. Aciertos por pregunta: [con la frase](resultados/rescates-vs-maestro/prompt_calc_per_question.json),
[conciso](resultados/rescates-vs-maestro/dosis_vllm_per_question.json) y
[la repetición en HF](resultados/amplificacion-vector-12n/replica_rtx4060.json).
