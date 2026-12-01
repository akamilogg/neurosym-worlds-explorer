# SPEC · Especialización hacia delante en benchmarks reales

Estado (01/12/2026): **propuesta, pendiente de validar por el usuario. No se toca código hasta entonces.**
- Nace de una revisión externa que pregunta si lo aprendido en SPEC-COLONIA-HUESPED §30–§31 escala a benchmarks
  públicos.
- Las afirmaciones de esa revisión se tratan aquí como **hipótesis**, no como hechos.

## 1. La tesis, y qué tiene ya a favor

**Tesis.** Un genoma compacto (90–1 000 números) que escribe una dirección fija en las activaciones de un LLM
congelado, acotada por β‖h‖, buscado sin gradiente y verificado en exacto, puede mejorar un benchmark público real sin
fine-tuning y sin dañar otro benchmark ajeno.

**A favor** (SPEC-COLONIA-HUESPED):
- **B1** (§30.5–§30.7): 29–36 rescates frente a 3 daños de 200 preguntas nuevas, con 3 bases. Con veredicto binario
  también (§30.12).
- **La dirección mixta** (§30.15): mejora el nicho (68 / 9 en libre) y las tareas competentes (36 / 4) a la vez.
- **B3a-s** (§31.11–§31.12): una población que vive de su ayuda verificada mejora a Qwen exacto en libre.

**En contra, o sin probar:**
- **Todo fue en una familia de tareas sintéticas** con un sesgo dominante: la recencia de Qwen en las tablas (§30.9).
  Dos tercios del efecto de B1 eran calibración de ese sesgo. En un benchmark sin un sesgo así, el margen puede ser
  mucho menor.
- **`linear` (Qwen acierta el 1 %) no se movió.** Lo que el modelo no sabe no aparece con una dirección fija.
- **Leer la entrada (B2) aportó poco sobre una buena dirección fija,** y la búsqueda no lo encontró (§30.17–§30.19).
  Si un benchmark necesita intervenciones distintas por pregunta, este método puede quedarse corto.

**Lo que se espera, sin suponerlo:** el efecto será grande donde haya un sesgo sistemático de formato o de calibración,
y pequeño (o nulo) donde el fallo dependa del contenido de cada pregunta. La revisión dice "+2 a +8 puntos" en
benchmarks generales; es una conjetura y se mide.

**Encaje con la literatura,** a comprobar antes de presentar resultados: activation steering (ActAdd, CAA),
representation engineering, ReFT/LoReFT y DPO. Lo propio de esta línea:
- la búsqueda sólo con forwards y con el veredicto;
- genomas compactos por nicho, servidos en el mismo lote;
- la criba fuera de línea con el sustituto y la verificación exacta;
- la ecología que los mantiene (B3).

## 2. Dos regímenes

### 2.1 Régimen A · respuesta corta u opción múltiple

ARC-Challenge, MMLU, BoolQ, HellaSwag.

- **Margen:** la decisión está en el primer token de la respuesta: m = logit(letra correcta) − max sobre las otras
  letras de las opciones (no sobre todo el vocabulario).
- **Sustituto:** el mismo de B1 y B3a-s, con A_{q,l} = B_lᵀ Σ_t cota · g. Por pregunta, menos de 1 KB.
- **Juez exacto:** la letra que sale en generación libre greedy, con un formato que pide sólo la letra. También el
  margen forzado entre letras.
- **Contra el atajo de la letra (Goodhart):**
  - cada partición se evalúa con las opciones permutadas al azar, de forma determinista por pregunta, y además con un
    reparto equilibrado de la letra correcta;
  - se informa del acierto por letra correcta, para ver si el genoma sólo ha aprendido "elegir C";
  - un genoma que sólo calibra el sesgo de letra es un resultado legítimo, pero se dice como tal.

### 2.2 Régimen B · generación larga con verificador

GSM8K (número final), MBPP / HumanEval (tests) e IFEval (validador). El margen de un token no sirve: la escritura
cambia la trayectoria, y hay muchas respuestas válidas.

- **El sustituto de trayectorias propias** (la propuesta de la revisión):
  - en desarrollo, Qwen genera K muestras por pregunta (K = 8, temperatura 0,7) y el verificador las juzga;
  - en las preguntas con al menos una correcta (y⁺) y una incorrecta (y⁻), el margen es
    m = (1/|y⁺|) log p(y⁺ | x) − (1/|y⁻|) log p(y⁻ | x), normalizado por longitud;
  - con un forward y un backward con las dos trayectorias forzadas, se obtiene g, y de ahí A_{q,l} igual que antes.
- **El margen es un indicador indirecto del acierto.** Que suba m no garantiza que suba pass@1. Por eso **la puerta
  (SPEC-COLONIA-HUESPED §27) es obligatoria:** en un subconjunto de desarrollo se mide, para direcciones al azar y
  buscadas, la correlación entre el cambio que predice el sustituto y el cambio exacto de m, y entre ese cambio y el de
  pass@1 greedy.
- **Fuentes propias:** las trayectorias son del propio Qwen y el veredicto es del verificador. No entra ninguna
  solución humana. El sustituto usa el gradiente de esas trayectorias, y eso es criba del operador, como en B1 con
  sustituto; nunca entra en una población (B3).

## 3. El diseño

**La interfaz:**
- la escritura de B1: f · β‖h‖ · normalize(B_l c_l), en el espacio de filas de W_down, en todos los tokens (prompt y
  generación);
- **capas abiertas a las 24.** Las 0–10 eran herencia del hábitat del mundo 46. En las tablas, las capas 11–22 tenían
  el 32–38 % del alcance (§29.7), pero en un benchmark real puede ser distinto. Antes de nada se hace el perfil de
  ‖g_l‖ por capa en cada benchmark;
- k ∈ {8, 16, 64} por capa.

**Las búsquedas,** primero sobre el sustituto (memoria `feedback-surrogate-first`):
- la forma cerrada (la proyección del gradiente medio);
- ES con φ y con el veredicto binario (§30.12);
- opcionalmente, la economía de B3a-s.

Lo mejor de cada una pasa al juez exacto.

**El juez exacto:**
- sobre la partición de test del benchmark, nunca vista;
- elección forzada y generación libre;
- rescates y daños frente a Qwen solo, con la prueba de signo y McNemar.
- **Daño colateral:** un segundo benchmark ajeno (por ejemplo ARC si el nicho es GSM8K, o BoolQ si es ARC) y las
  tareas competentes de §30.13.
- **Controles:** el genoma sin buscar, genomas al azar de la misma norma y la forma cerrada.

**Potencia.**
- Para ver +2–3 puntos netos hacen falta del orden de 1 000 preguntas de test: con unos 100 cambios de decisión, 65
  frente a 35 da p ≈ 0,003.
- ARC-Challenge tiene 1 172 de test y GSM8K, 1 319. MMLU da de sobra.
- Si un benchmark no llega, se dice "sin potencia" antes de lanzar (SPEC-VALIDEZ-MEDIDA Y4).

**La generación larga necesita caché de claves y valores.** El juez actual repite el forward completo en cada token:
vale para respuestas de 2–8 tokens, no para 256. Hace falta que `Writer` escriba también en los pasos de decodificación
con caché (secuencia de 1 token, posición absoluta ≥ start). Hoy el corte `y[:, start:]` en un paso de un token deja la
escritura vacía.

## 4. Fases

| fase | qué | coste estimado |
|---|---|---|
| **E0 · datos y líneas base** | descarga (con permiso, §6), formato de prompt, acierto de Qwen solo en cada benchmark, sesgo de letra, perfil de ‖g_l‖ en 24 capas | minutos |
| **E1 · régimen A** | ARC-Challenge (o un subconjunto de MMLU con Qwen entre el 35 y el 65 %): sustituto (forma cerrada, ES φ y binaria, k 8–64, 24 capas) y juez exacto en test, con opciones permutadas y daño colateral en BoolQ y las tareas competentes | ~1 h |
| **E2 · régimen B** | GSM8K: K muestras por pregunta de desarrollo, el sustituto de trayectorias, la puerta (margen frente a pass@1), la búsqueda, y el juez exacto de pass@1 greedy en test con caché y con daño colateral en ARC | ~2–4 h |
| **E3 · varios especialistas** | un genoma por benchmark, servidos en el mismo lote: la matriz de daño cruzado (cada genoma en cada benchmark) y, si hace falta, la compuerta de nicho (B2a) | ~1–2 h |
| **E4 · in vivo (opcional)** | la economía de B3 con el verificador de un benchmark como pago | por calibrar |

**Criterio de éxito de E1 y E2:** en la partición de test, rescates frente a daños significativos (p < 0,01) y una
mejora neta de pass@1 o de acierto. Sin daño significativo en el benchmark de control ni en las tareas competentes. Y
con las opciones permutadas (E1), para descartar el atajo de la letra.

## 5. Riesgos

- **Que sólo encuentre calibración de formato** (la letra, la longitud, el "The answer is"). Es útil, pero no es
  "mejorar el razonamiento". Se separa con las permutaciones, el acierto por letra y el benchmark de control.
- **Que el indicador del régimen B no siga a pass@1.** La puerta lo mide; si falla, la búsqueda tiene que ser exacta
  (más cara) o el régimen B queda fuera de alcance con este método.
- **Que una dirección fija no baste en benchmarks heterogéneos.** Sería el límite de B1 y llevaría a B2 (compuerta o
  transformación afín de bajo rango U_l · tanh(V_l h̃ + b)), que aquí todavía no se ha encontrado por búsqueda.
- **Coste de la generación larga en exacto.** Sin caché es inviable; con caché, GSM8K con 33 filas y 256 tokens se
  estima en unos 2–4 s por pregunta.

## 6. Datos (requiere permiso del usuario)

No hay benchmarks descargados en local. Habría que descargar desde el Hub de Hugging Face, con `datasets`, ya
instalada en el entorno del usuario. Las licencias, a confirmar en cada ficha:
- **ARC-Challenge** (`allenai/ai2_arc`, CC BY-SA 4.0): unos 1 100 de train, 300 de validación y 1 172 de test;
- **GSM8K** (`openai/gsm8k`, MIT): 7 473 de train y 1 319 de test;
- **BoolQ** (`google/boolq`, CC BY-SA 3.0), como control;
- y, si se usa, **MMLU** (`cais/mmlu`, MIT).

Los datos irían a `runs/.datasets/`, fuera del control de versiones. La descarga la confirma el usuario antes de
hacerla.

## 7. Preguntas para validar

1. ¿Empezar por E0 + E1 (ARC-Challenge, régimen A) y dejar E2 (GSM8K) para después de ver E1?
2. ¿Qué benchmarks? Propuesta: ARC-Challenge como nicho, BoolQ como control, GSM8K para E2, y MMLU sólo si ARC queda
   fuera del rango útil.
3. ¿Autorizas la descarga de esos conjuntos a `runs/.datasets/`, o prefieres hacerla tú?
4. ¿Capas 0–23 con el perfil previo, y k ∈ {8, 16, 64}?
