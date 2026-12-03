# SPEC · Banco de memoria condicional (1–2 bits) y reevaluación de lectura, aprendizaje y plasticidad

Estado (03/12/2026): **propuesta pendiente de validación e implementación**. Formaliza el banco de memoria propuesto y
postergado en [SPEC-COLONIA-HUESPED](SPEC-COLONIA-HUESPED.md) (§28.3, §29.4.4, §30.19) y reúne las pruebas pendientes
que quedaron sesgadas por benchmarks donde un vector estático ya captura la mayor parte del techo:
- lectura condicional con memoria temporal (`B2b`, `SPEC-COLONIA-HUESPED §30.18`);
- aprendizaje en vida con el signo corregido (`L1 (b)` en bloques y `L1f`, [SPEC-PARASITOS-APRENDIZAJE](SPEC-PARASITOS-APRENDIZAJE.md) §12–§13);
- plasticidad local en test-time con aptitud suave ([SPEC-PLASTICIDAD-LOCAL](SPEC-PLASTICIDAD-LOCAL.md));
- canal compartido con memoria entre tokens ([SPEC-PARASITOS-CANAL-SINERGIA](SPEC-PARASITOS-CANAL-SINERGIA.md)).

Cumple [SPEC-VALIDEZ-MEDIDA](SPEC-VALIDEZ-MEDIDA.md).

## 1. El problema metodológico que corrige esta SPEC

En las familias de tareas usadas hasta ahora (`tablas` y `cuentas`):
- En `tablas` emparejadas, **una sola dirección fija ciega a la pregunta ya captura `+39` de `+54` del techo causal**
  (`SPEC-COLONIA-HUESPED §30.16–§30.18`). Eso hizo parecer que leer el estado de Qwen aportaba poco (`+10–15` netos),
  cuando en realidad la tarea apenas requería leer.
- En composición (`T + C`), el entorno de `S1` era estacionario y la escritura colapsó a un vector casi estático
  (`varies with q = 0,006`, `SPEC-PARASITOS-COMPOSICION §10, §13.10`), donde Darwin alcanza en 4 000 ticks el mismo
  techo que Lamarck.
- En `SPEC-PLASTICIDAD-LOCAL`, el piloto paró tras una generación con 2 episodios binarios empatados (gradiente ES = 0).

**Consecuencia:** hoy no existe un banco barato y limpio donde **toda intervención estática esté garantizada a puntuar
≈ 0 neto**, obligando a cualquier mecanismo candidato (compuerta, memoria temporal, canal, aprendizaje en vida o regla
de plasticidad) a demostrar capacidad condicional real.

## 2. Diseño del banco de memoria condicional (`mem1` y `mem2`)

### 2.1 Estructura de cada par minimal (`mem1`, 1 bit con demora)
Cada caso consta de **un par simétrico `(q⁺, q⁻)`** con el mismo distractor intermedio y la misma pregunta final, que
difieren únicamente en un bit de contexto al principio del enunciado (demora de `D ∈ {32, 64, 128}` tokens):
- En `q⁺`, la clave inicial establece una regla / asignación `A` cuya respuesta correcta es el token `y₁` (y `y₂` es el
  competidor).
- En `q⁻`, la clave inicial invierte la regla a `B` (mismo formato, misma longitud, mismo relleno neutro de `D` tokens)
  y la respuesta correcta es exactamente `y₂` (y `y₁` es el competidor).

**Propiedad clave (cancelación de todo vector estático):**
- Si una intervención fija `Δ` empuja el logit `logit(y₁) − logit(y₂)` en `+δ`, entonces ayuda en `q⁺` exactamente lo
  que daña en `q⁻`.
- **Cualquier intervención ciega a la entrada tiene ganancia neta teórica `≈ 0` sobre pares balanceados** (y se verifica
  empíricamente en M1 con un vector entrenado por gradiente como control de techo estático).

### 2.2 Extensión `mem2` (2 bits / enrutamiento + regla)
Dos bits iniciales: un bit selecciona qué campo/registro está activo y el segundo invierte la operación o el orden.
El distractor intermedio contiene menciones neutras de ambos símbolos para que la información del último token no
baste y se requiera **acumulación temporal** (media exponencial `ema`, ranuras con `shared_decay`, o *fast weights*).

### 2.3 Calibración sobre Qwen2.5-0.5B-Instruct
- Se calibra la longitud del distractor `D` para que Qwen solo acierte en la banda **45 %–65 %** en generación libre
  (ni trivial ni imposible, análogo a `archived4/8` en `SPEC-COLONIA-HUESPED §2`).
- Partición fija: `life` (400 pares = 800 preguntas o 200 pares = 400 preguntas) y `reserved` (mismo tamaño, semillas
  disjuntas), más el conjunto `fuera` habitual (500 preguntas competentes) para detectar daño colateral de formato.
- Se verifica antes de lanzar cualquier experimento que el techo de dirección fija (optimizada por gradiente sobre
  `life` y medida en `reserved`) es **≤ +2 % neto**.

## 3. Experimentos pendientes que se unifican aquí

### M1 · Calibración del banco y verificación de techo estático cero
- Construir generador determinista de `mem1` (`D` calibrado) y trazar `G_free` con `parasite_free_margin.py` (lotes de
  8, fp32, sin pasada forzada).
- Comprobar acierto base de Qwen solo (objetivo 50–60 %) y techo de dirección fija (objetivo ≈ 0 en `reserved`).
- Medir separabilidad lineal de la clave inicial en `z_pca` (último token vs media acumulada `ema`, para replicar el
  hallazgo de `SPEC-COLONIA-HUESPED §30.17`).

### M2 · Lectura condicional con memoria temporal (`pca-gate` + `ema`)
- Comparar sobre `mem1`:
  1. parásitos ciegos (control nulo: debe quedarse en ~0);
  2. `pca-gate` leyendo último token (`z_pca` actual);
  3. `pca-gate` leyendo media acumulada (`z_pca_ema`, rescatando el hallazgo de B2b §30.18 con parametrización compacta
     desacoplada y sin ES en 1 100 dimensiones).

### M3 · Reevaluación limpia de aprendizaje en vida con el signo corregido (`L1 (b)` y `L1f`)
En `SPEC-PARASITOS-COMPOSICION §11` se descubrió que **todos** los runs previos de aprendizaje en vida (`L0`, `L1`,
`L1f`, `F1`, `F2`, `P1`) usaron `v / S` en lugar de `|v| / S`, invirtiendo el gradiente en los daños.
Queda pendiente medir limpiamente, con el signo corregido:
1. **`L1 (b)` (bloques no estacionarios) sobre `T + C` con `G_free`:** Darwin vs Baldwin vs Lamarck (3 semillas).
2. **`L1f` (muestra exacta de divergencia por episodio) con signo corregido:** comprobar si ver el daño de forma con
   el signo correcto reduce el daño `fuera` sin perder ganancia en `tablas`.
3. **Lamarck vs Darwin sobre `pca-gate` y sobre `mem1`:** probar si el aprendizaje en vida supera claramente a Darwin
   cuando el espacio de búsqueda ya no colapsa a un vector estático 1D saturado.

### M4 · Rescate de `SPEC-PLASTICIDAD-LOCAL` con aptitud suave
Antes de descartar definitivamente `latent-nca-2288@1` y `code-carry@1`:
1. Sustituir la aptitud discreta 0/1 sobre 2 episodios (causa del empate en generación 1) por el margen suave
   `φ(m) = σ(m/τ) − σ(m₀/τ)` con `midranks` (`SPEC-COLONIA-HUESPED §29.4.3`).
2. Evaluar primero en un corte pequeño de sitios (1–2 capas, calibrando `eta_max` y sesgo inicial de puerta) sobre
   `mem1` (donde `code-carry` de soporte a consulta tiene una prueba directa).
3. Aplicar exactamente los mismos controles de `SPEC-PLASTICIDAD-LOCAL §15` (donante intercambiado, reset de KV) y
   decidir con datos reales si la línea aporta o se cierra definitivamente.

## 4. Criterios de cierre (falsación honesta)

- **Banco válido (M1):** techo de dirección fija ≤ +2 % neto en `reserved` y Qwen solo entre 45 % y 65 %.
- **Lectura/memoria (M2):** `pca-gate` con `ema` supera al control ciego y al control con `z_pca` barajado entre
  preguntas con p < 0,01 en generación libre y sin dañar `fuera`.
- **Aprendizaje en vida (M3):** si con signo corregido Lamarck sigue empatado con Darwin tanto en `blocks` como en
  `pca-gate` y `mem1`, queda demostrado limpiamente que la selección basta; si gana, se recupera la ventaja real que
  el bug de signo y la saturación de `S1` ocultaron.
- **Plasticidad local (M4):** si tras calibrar `eta_max` y usar `φ(m)` + `midranks` durante ≥ 30 generaciones en `mem1`
  sigue empatado con su control donante, se cierra `SPEC-PLASTICIDAD-LOCAL` con evidencia sólida en lugar de con una
  generación empatada.
