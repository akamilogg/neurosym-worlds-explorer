# SPEC · Simbiontes de Plasticidad Local

**Swarm-Driven Test-Time Plasticity**

Estado (26/11/2026): **runtime de referencia en implementación, piloto evolutivo pendiente**. La ruta
`lib/python/symbiont_runtime` ejecuta Qwen2.5-0.5B con factor-graph, código local, mensajes y KV estática.
Se ha probado la captura del forward y del enjambre en RTX 3080 Ti con 7.168 sitios en eager y 114.688 en eager
y CUDA Graph. El subcomando `search` ejecuta la fusión Triton y ES por lotes en GPU. Se verificó una generación
de integración con 16 candidatos y 114.688 sitios por candidato en dos episodios, con fitness empatado. La campaña
de selección/confirmación, las garantías completas de replay y la transferencia a 32B siguen pendientes.
Los apartados siguientes especifican el objetivo completo.
El piloto incluye individuos que **aprenden y se organizan durante su ejecución, manteniendo esa adaptación
representada de forma compacta**. El laboratorio evalúa esa arquitectura completa: generación procedural de operadores,
aprendizaje del código individual, comunicación local y plasticidad continua del huésped.
El motor de simulación y evolución es autónomo y ejecuta su bucle numérico en GPU. El arnés es un cliente opcional,
fuera del camino crítico: no interviene por token, por simbionte ni para resolver una generación evolutiva.

## 1. Objetivo y arquitectura que se debe implementar

Un enjambre de microagentes habita el grafo funcional de un LLM preentrenado congelado. Cada simbionte observa actividad
local, pesos y estado propio, intercambia señales con sus vecinos funcionales y modifica temporalmente una conexión.
Comparte con los demás un pequeño generador de operadores y una regla de aprendizaje local. Cada individuo adapta
su propio código continuo `c`: éste genera sus pesos efectivos y hace que su comportamiento pueda cambiar con la
experiencia. La regla exterior se evoluciona sin backpropagation en un huésped pequeño y se transfiere, sin reajustar
sus parámetros, a un huésped grande; los códigos individuales siguen aprendiendo allí durante cada tarea.

La arquitectura admite también evolución directamente sobre instancias grandes, con trayectorias verificadas y
presupuesto propio. «Pequeño → grande» es la estrategia inicial de coste; no limita el motor a ese recorrido (§16.1).
La búsqueda exterior transforma las reglas; la estructura funcional de estados, mensajes y adaptaciones se desarrolla
dentro de cada huésped. La trayectoria es la ejecución real de cada candidato, no un texto fijo que todos reutilizan.

El artefacto aprendido exteriormente es **el procedimiento de aprendizaje y plasticidad del enjambre**. Dentro de
cada vida se aprenden códigos individuales, se organiza memoria y se producen intervenciones sobre el huésped.
El piloto prueba también conservar sólo esos códigos entre una fase de experiencia y consultas nuevas del mismo
episodio (§9.1). No hereda estado entre casos independientes ni modifica el checkpoint preentrenado.

Los cuatro pilares son requisitos:

| Pilar | Contrato de implementación |
| --- | --- |
| **Huésped / entorno** | LLM congelado; grafo de neuronas, conexiones, cabezas o factores funcionales. Ninguna vecindad se deduce de cercanía en una matriz 2D. |
| **Simbionte / agente local** | Genoma compartido de pocos miles de parámetros; código adaptable propio que genera sus operadores, además de memoria local. Aprende durante su vida sin ejecutar ES ni backpropagation en ese bucle. |
| **Metabolismo / percepción y acción** | Activaciones pre/post, pesos, memoria y mensajes locales; actualización causal del código, modificación del huésped, retención y comunicación. |
| **Motor / hardware** | Operadores generados y consumidos por tiles en registros/shared memory; nunca se almacenan todos los pesos de todos los autómatas en VRAM. Simulación y ES numérica en GPU, arnés opcional. |

«Agente» aquí significa una unidad local de percepción, memoria y actualización; no una llamada a un LLM por sinapsis
ni un proceso del orquestador. El comportamiento del conjunto resulta de muchas aplicaciones de la misma regla,
acopladas por la actividad del huésped y por mensajes locales. Una mera suma hebbiana fija sin estado propio es un
control, no la implementación de esta arquitectura.

Se deben evaluar cinco hipótesis separadas:

- **Aprendizaje durante la vida:** actualizar el código mejora el desempeño y parte de esa adaptación sirve al
  transportar sólo el código a consultas nuevas; no basta con que `c` cambie.
- **Organización colectiva:** la comunicación y las interacciones desarrolladas tienen efectos útiles comprobables;
  una visualización compleja o una correlación entre agentes no basta.
- **Estabilidad:** el enjambre opera durante secuencias prolongadas sin divergencia ni regresiones inaceptables.
- **Transferencia:** una regla evolucionada en 0.5B mejora un huésped de la escala de 27–32B sin reajustarla allí.
- **Utilidad frente al coste:** la ganancia se sostiene al medir memoria, latencia y alternativas de cómputo comparable.

Que una hipótesis falle no elimina su implementación ni autoriza a reemplazarla por un objetivo más fácil. Un salto
a 1.5B puede ser una comprobación intermedia; no cierra la prueba «ratón → elefante».

## 2. Qué está validado y qué sigue siendo una hipótesis

La construcción es matemáticamente posible. Los [fast weights](https://arxiv.org/abs/1610.06258) ofrecen memoria
temporal; la [búsqueda de reglas hebbianas](https://arxiv.org/abs/2007.02686) muestra una forma de aprender reglas de
adaptación; los [Neural Cellular Automata](https://distill.pub/2020/growing-ca/) ilustran cómo una regla local compartida,
estado y comunicación pueden producir comportamiento colectivo. Son antecedentes de componentes, no evidencia de
que el enjambre aquí especificado mejorará un LLM congelado o transferirá de 0.5B a 32B.

La inspiración en NCA se traslada a un **grafo funcional**, sin adoptar una cuadrícula espacial. La regla local usa
una MLP cuyos pesos se generan a partir de un código adaptable; el generador y el actualizador del código son
compartidos. La especialización de los individuos ocurre por su historia, actividad y vecindad, no mediante una
lista de funciones cognitivas asignadas por el operador.

[HyperNCA](https://arxiv.org/abs/2204.11674) desarrolla pesos de redes mediante autómatas neuronales.
[MetaNCA](https://arxiv.org/html/2607.07743v1) aprende reglas locales sobre pesos y estados del grafo y estudia
generalización entre arquitecturas. Su entrenamiento exterior usa backpropagation y sus actualizaciones no se
condicionan directamente en las activaciones de los datos. Es un antecedente de organización local, no una prueba de
esta adaptación online de LLMs. Los [autómatas localmente adaptables](https://arxiv.org/abs/2306.07067) aportan otro
antecedente del acoplamiento entre estado y reglas que cambian localmente.

El paper [Fractal Neural Synthesis](https://arxiv.org/pdf/2611.32393) motivó la conversación, pero no fundamenta una
compresión arbitraria de un LLM en una semilla. Estudia generación procedural y ahorro de almacenamiento persistente,
con matrices materializadas en SRAM al arrancar un microcontrolador. La propuesta aprovecha generación procedural
de los **operadores pequeños del simbionte**, que se consumen en memoria rápida de GPU. No obliga a utilizar
Mandelbrot ni demuestra que todo PRNG sea superior. El piloto adopta un generador continuo explícito (§3.3), con
PRNG reproducible para inicializar sus bases; un código aprendido no se usa como semilla entera de un PRNG.

Aprender directamente `c` mantiene la adaptación dentro de la familia `G(c)`. No requiere comprimir después una
matriz aprendida libremente, ni garantiza que cualquier cambio de esa matriz tenga una semilla equivalente. Un
código pequeño puede generar matrices complejas; su capacidad de conservar experiencia sigue siendo finita.

Precisiones que **no cambian la arquitectura**:

1. Independencia del tamaño del genoma permite instanciar la regla en otras anchuras; no garantiza que siga siendo útil.
2. Una regla pequeña no prueba ausencia de especialización en las tareas usadas para evolucionarla. Su función es adaptar
   conocimiento existente, pero las pruebas deben detectar si sólo aprendió un truco de una familia.
3. Acotar la norma de los cambios acota su acción local. No demuestra que cada salida cambie menos de ese porcentaje,
   ni garantiza estabilidad semántica del LLM completo.
4. Las permutaciones válidas deben preservar las operaciones conectadas, las cabezas y otras estructuras del huésped.
   No toda permutación de filas y columnas de un Transformer es una simetría.
5. El genoma compartido y los operadores individuales generados se reutilizan en memoria rápida dentro de un kernel.
   Los códigos y estados de muchos individuos persisten en VRAM entre ticks. SRAM/shared memory pertenece a los SM y
   bloques: no se presupone residencia permanente entre kernels. Fusión y generación evitan tráfico de operadores
   materializados, pero no eliminan el de códigos, mensajes, caché o pesos base. Se mide el resultado.
6. Evolucionar directamente en un huésped grande es posible, pero puede ser demasiado caro para este presupuesto.
   Evolucionar en pequeño y transferir es la estrategia del proyecto, no un teorema de imposibilidad de otras estrategias.

## 3. Grafo del enjambre y contrato de un simbionte

### 3.1. Sitios, vecinos y estado

Un sitio `e=(u,v,role)` corresponde a una conexión funcional instrumentada. Posee:

```
w0_e       peso de referencia, inmutable
delta_e    modificación rápida de esa conexión
s_e[4]     memoria interna del simbionte, inicialmente cero
c_e[8]     código continuo aprendido por el individuo, inicialmente cero
w_e        w0_e + delta_e
T_e        G_phi(c_e): pesos efectivos del controlador local; transitorios, no almacenados por sitio
```

El modelo contiene un único genoma `theta=(phi,psi)`: generador y regla de aprendizaje del código. ES sólo modifica
ese genoma entre candidatos; durante una vida permanece fijo. Los operadores `T_e` sí cambian al aprender `c_e`.
El estado `(delta,s,c)` es privado por `(episode_id, candidate_id, branch_id, module_id, site_id)`; un request ordinario
es un episodio de una rama. Se inicializa a cero para cada caso independiente. Sólo las fronteras declaradas de
`code-carry@1` permiten exportar/importar `c` (§9.1); el código de otro episodio sólo se admite como control donante
explícito de §9.5. Terminar, cancelar o fallar libera el estado
residente; los snapshots durables quedan como artefactos, nunca como memoria implícita del siguiente cliente.

Dos sitios son vecinos cuando comparten un extremo del grafo instrumentado. En la realización comprimida, los sitios
de entrada y salida de un mismo factor comparten el nodo latente. La topología declara roles y conexiones: no conecta
capas por proximidad de índice ni tiles de memoria por adyacencia física.

Cada sitio publica `s_e[0:2]`. Recibe dos mensajes, `m_u[2]` y `m_v[2]`: medias de esos canales en los **otros** sitios
incidentes en cada extremo. Un extremo sin otros sitios produce cero. Se usa el estado del tick anterior; no se leen
escrituras parciales de vecinos del tick actual. Puede implementarse por reducción por nodo y exclusión del propio
sitio, sin construir un grafo explícito de pares de aristas.

### 3.2. Percepción local

El contrato es:

```
perceive(e, activations_t, state_t, topology) -> features_e
generate(phi, c_e) -> T_e                      # fusionable con su consumo; sin matriz global por individuo
rule(T_e, features_e) -> delta_s_proposal_e
learn_code(psi, features_e, c_e) -> c_proposal_e
commit(proposals, state_t, bounds) -> state_(t+1)
```

La regla ve 18 escalares, en este orden:

```
[pre, post, base_weight, effective_weight, delta,
 s0,s1,s2,s3, m_u0,m_u1,m_v0,m_v1,
 depth, phase, role, degree_u, degree_v]
```

Normalización `local-features@1`, con `eps=1e-6`:

- `pre/post`: activación escalar dividida por RMS del grupo funcional de origen/destino en ese token; clip a `[-5,5]`.
- Pesos y delta: divididos por `sigma_e=max(RMS(W0_role),eps)`, calculado una vez para esa matriz o factor de referencia;
  clip a `[-5,5]`. La regla recibe tanto el peso original como el efectivo.
- `s` y mensajes: ya acotados a `[-1,1]`.
- `depth`: posición de la capa en las capas neuronales elegibles, dividida por `max(1,n_elegibles-1)`.
- `phase`: `-1` en prompt, `+1` en continuación. No revela si el token de continuación es generado o teacher-forced.
- `role`: `0` para sinapsis directa, `-1` para factor de entrada, `+1` para factor de salida.
- Grados: `min(log2(1+grado)/16,1)`. Describen conectividad, no el identificador de una neurona ni su ubicación en RAM.

Las reducciones RMS son observaciones del grupo funcional, no acceso global al razonamiento ni a la evaluación.
No hay targets del verificador, pérdidas, gradientes, veredictos ni activaciones de otra petición entre las entradas.
Los ejemplos resueltos del soporte son texto observado por el huésped, como cualquier dato del prompt. Sus efectos
llegan mediante activaciones locales, sin un canal privilegiado de etiquetas hacia el actualizador del código.

### 3.3. `latent-nca-2288@1`: aprender operadores mediante un código compacto

El piloto completo utiliza tres componentes. Los índices de las pequeñas matrices siguientes pertenecen al
controlador, no definen vecindad entre neuronas del LLM.

**Generador `G_phi`.** Parte de dos matrices base aumentadas con bias, `M1[32,19]` y `M2[7,33]` (839 parámetros).
Cada una tiene ocho pares de vectores aprendibles: `U1[32,8], V1[8,19], U2[7,8], V2[8,33]` (728 parámetros).
Al materializar un candidato se normaliza cada columna de U y cada fila de V dividiéndola por
`max(norm2(vector),1e-6)`. Es una transformación determinista de sus parámetros crudos, no aprendizaje adicional.

```
K = 8; rho = .25
M_l(c) = M_l + (rho/K) * U_l * diag(c) * V_l
z      = tanh(M_1(c) * [features; 1])
output = M_2(c) * [z; 1]
```

Los pares normalizados tienen norma como máximo 1. Con `c` en `[-1,1]^8`, la modificación de cada matriz del
controlador tiene norma espectral como máximo `rho`. Esto acota su modulación, no demuestra estabilidad del huésped.
Los mismos ocho coeficientes pueden coordinar cambios en ambas capas; los operadores efectivos difieren por sitio.
Evaluar `M_l*v + (rho/K)*U_l*(c*(V_l*v))` evita construir M_l(c). Es generación procedural factorizada y se comprueba
contra la materialización explícita en fixtures. El diseño no exige que un PRNG regenere 839 pesos en cada tick.

**Acción local.** Los siete valores de `output` se interpretan así:

```
(a, g_raw, retain_raw, h0,h1,h2,h3) = output
g       = sigmoid(g_raw)
lambda  = 0.9 + 0.1 * sigmoid(retain_raw)
delta'  = lambda * delta + eta_max * sigma_e * g * tanh(a)
s'      = (1-g) * s + g * tanh([h0,h1,h2,h3])
```

`eta_max=.01`. **Aprendizaje local `U_psi`.** Una MLP compartida `26 -> 16 -> 17`, con biases, `tanh` oculta y salida
lineal, consume `[features; c]`. Tiene `26*16+16+16*17+17=721` parámetros. Devuelve ocho propuestas `u`, ocho
retenciones `v` y un gate `b`. Sin gradientes, optimizador ni evaluación exterior por tick:

```
(u[8], v[8], b) = U_psi([features; c])
g_c       = sigmoid(b)
lambda_c  = .99 + .01*sigmoid(v)
c'        = clip(lambda_c*c + .05*g_c*tanh(u), -1, 1)
```

El genoma tiene **839 + 728 + 721 = 2.288 parámetros**. `c` aprende en cada sitio mientras `phi,psi` permanecen
fijos. No se necesita ES durante la vida: ES aprende exteriormente cómo aprender, a partir de resultados de episodios.
Una modificación de `c` sólo se llamará aprendizaje útil si supera las comprobaciones de §9; movimiento del código
por sí solo es adaptación de estado.

Ambas propuestas usan `features_t,c_t,s_t,delta_t` y mensajes del tick anterior. La acción del tick t usa `G(c_t)`;
`c_(t+1)` se utiliza a partir del tick siguiente. Se calculan todas las propuestas, se limita delta por módulo y
se publican `(delta',s',c')`. El límite del huésped no reescala `c` ni `s`. Las siguientes observaciones contienen
el delta aceptado. Valores no finitos invalidan el caso antes de clip; no se sanea un NaN convirtiéndolo en cero.

El estado rápido por sitio son **13 escalares FP32**: ocho de código, cuatro de comunicación/memoria y uno de
intervención. La compacidad se mide respecto de almacenar 839 pesos de controlador por individuo y una corrección
densa del LLM. El total de códigos crece con el número de individuos: no es una única semilla constante para todo
el enjambre. Un snapshot sólo de `c` conserva la política individual adquirida, no la trayectoria, KV ni delta.

La regla no está obligada a descubrir Hebb ni a mantener una relación monótona entre activación y escritura. Las
ecuaciones anteriores definen su espacio inicial de búsqueda, no una explicación de lo que acabará aprendiendo. El código
del intérprete, sus ecuaciones y parámetros se exportan de forma legible; interpretar funcionalmente una MLP requiere
además contrastar sus efectos.

El flag de control `off` devuelve la ruta original, sin actualización ni corrección. No se intenta representar el
apagado exacto mediante una sigmoid muy pequeña. La anterior `local-nca-839@1`, con regla fija y sólo delta/s,
queda como control. No es el piloto completo. No hay implementación ni runs que obliguen a mantener su ABI; cualquier
otro controlador declara su esquema e intérprete y no cambia el genoma exterior de una trayectoria ya iniciada.

### 3.4. Qué se deja emerger y qué puede ajustar la regla

La infraestructura proporciona sitios, conectividad funcional y primitivas acotadas. La regla determina cuándo,
dónde, con qué signo y cuánto intervenir; cómo aprender `c`; qué retener; y qué información circulará en `s`. Los patrones
de intervención y comunicación pueden organizarse sin que el operador escriba una estrategia para cada problema.
La topología física del huésped sigue congelada: «estructura emergente» significa aquí organización funcional dentro
de ese soporte, no que la implementación pueda añadir por sí sola capas o memoria ilimitada.

Además de los factores rápidos, el ABI inicial ya produce dos ajustes de hiperparámetros por sitio y tick:
`eta_effective=eta_max*g` y `lambda`. Se guardan como acciones del enjambre, con su evolución temporal. `eta_max`,
la cota de norma, el presupuesto y el evaluador son restricciones exteriores que el simbionte no puede ampliar.
El aprendizaje de `c` produce además `g_c` y ocho `lambda_c` por sitio: el individuo regula su propia adaptación.
Temperatura de decoding, rango y selección arbitraria de capas no son salidas del ABI inicial; un perfil
que quiera evolucionarlos debe declarar otros actuadores, rangos y esquema. No se afirmará que esta primera regla
optimiza cualquier hiperparámetro del huésped sólo por ajustar su plasticidad.

## 4. Dos realizaciones del mismo diseño local

Se implementan una referencia sináptica y una realización comprimida para el piloto. Comparten percepción, regla,
estado y semántica temporal. **No son matemáticamente equivalentes entre sí:** cambian los sitios y las intervenciones
representables. La referencia comprueba la semántica del enjambre; la comprimida busca una implantación escalable.

### 4.1. `synapse-graph@1`: una unidad por conexión instrumentada

Para un módulo `W0` de forma `[d_out,d_in]`:

```
y = (W0 + Delta_t) x + b
site(j,i): pre=x_i, post=y_j, w0=W0[j,i], delta=Delta_t[j,i]
```

Cada sinapsis tiene `s[j,i,4]` y `c[j,i,8]`. Se instrumenta sólo el subconjunto declarado de módulos; el resto
del huésped permanece inalterado. Tras proponer `Delta'`, se aplica:

```
q = ||W0||F / sqrt(min(d_in,d_out))
k = 1                              si ||Delta'||F <= beta*q
k = beta*q / ||Delta'||F           en otro caso
Delta_next = k * Delta'
```

`beta=.25`. Si `q=0`, la corrección se mantiene en cero. Esto proporciona `||Delta x||2 <= beta*q*||x||2`, salvo
tolerancia numérica. No se escribe sobre `W0`. La referencia usa FP32 para corrección/estado y aplica el resultado
en la precisión del huésped. Su coste de estado es proporcional al número de sinapsis instrumentadas.

### 4.2. `factor-graph@1`: unidades locales sobre un subespacio del huésped

Se añaden nodos latentes funcionales de rango `r=16`. Para cada módulo se construyen, una vez:

```
B0: [r,d_in], filas ortonormales, desde una semilla procedural fijada
A0 = W0 * B0^T                       # [d_out,r]
A_t = A0 + DeltaA_t
B_t = B0 + DeltaB_t
D_t = A_t * B_t - A0 * B0
y = W0*x + b + A_t*(B_t*x) - A0*(B0*x)
```

`B0` se obtiene de ruido gaussiano reproducible seguido de QR de la matriz transpuesta, con convención de signo
positiva en la diagonal de R. Se rechaza si `r>min(d_in,d_out)` o si el perfil no verifica ortonormalidad. El PRNG,
transformación normal y algoritmo numérico están versionados; los factores reales se conservan por hash. No basta
con guardar la semilla para reconstruir los mismos bytes entre librerías.

Esto ancla el subespacio en el huésped mediante `A0`, sin entrenar el controlador con datos del destino. Inicialmente
`DeltaA=DeltaB=0`, de modo que `D=0`. La ruta vacía retorna el output base directamente, evitando cancelaciones numéricas.

Los simbiontes siguen siendo unidades con memoria y comunicación:

- Sitio de entrada `(k,i)`: `w0=B0[k,i]`, peso efectivo `B_t[k,i]`, pre `x_i`, post `h_k=(B_t*x)_k`.
- Sitio de salida `(j,k)`: `w0=A0[j,k]`, peso efectivo `A_t[j,k]`, pre `h_k`, post `y_j` del módulo completo.
- Cada sitio tiene `delta`, `s[4]` y `c[8]`. Los vecinos se derivan de `x_i -> h_k -> y_j`; los canales de mensajes conectan
  sitios que comparten esos nodos, incluidas ambas mitades del subespacio.

El peso que observa un simbionte comprimido es el de **su conexión en el subespacio**, no un `W0[j,i]` inventado.
Su relación con el huésped queda definida por las ecuaciones. El controlador compartido no contiene matrices que
crezcan al cambiar `d_in` o `d_out`; crece el número de instancias y sus estados.

### 4.3. Límite de la corrección comprimida

La corrección tiene rango como máximo `2r`, no necesariamente `r`. Para las propuestas `DeltaA',DeltaB'`:

```
L = DeltaA' * B0 + A0 * DeltaB'
Q = DeltaA' * DeltaB'
a = ||L||F; b = ||Q||F
k = 1                              si a+b <= beta*q
k = beta*q / (a+b)                 en otro caso
DeltaA_next = k * DeltaA'
DeltaB_next = k * DeltaB'
```

Entonces `D_next=k*L+k²*Q` y `||D_next||F <= k*a+k²*b <= beta*q`. Es una cota conservadora: puede limitar aunque
L y Q se cancelasen. Se adopta por ser explícita y comprobable. `q` y `beta` son los de la realización sináptica.

Las normas se calculan con factores y matrices de Gram, sin materializar una corrección `d_out*d_in`. Para `D=UV`,
`||D||F²=tr((U^T U)(V V^T))`; para L se concatenan `[DeltaA',A0]` y `[B0;DeltaB']`. Se acumula en FP32; un negativo
de redondeo se lleva a cero sólo dentro de `1e-5 * max(||U||F*||V||F,eps)^2`. Fuera de esa tolerancia se registra fallo.

La proyección es una salvaguarda del host, no otra inteligencia que decide cuándo pensar. Se registra su frecuencia:
si casi toda escritura acaba limitada, la regla puede estar operando contra el tope en lugar de autorregularse.

El runtime puede exportar un estado concreto como LoRA estática de rango como máximo `2r`:
`U=[A_t,A0]`, `V=[B_t;-B0]`, de modo que `UV=D_t`. La escala efectiva del export es 1; si se usa la convención
`alpha/rank`, se escribe `alpha=rank=2r`. Se conservan huésped, petición, tick y regla que produjo los factores.
Ese snapshot captura una intervención; para continuar adaptando hacen falta además el genoma, los códigos y `s`.
Exportarlo no demuestra que funcione en otras tareas ni autoriza a sumarlo de nuevo a una ejecución que ya aplica D.

### 4.4. Qué no cuenta como implementación del enjambre

La anterior propuesta `local-outer-fifo`, con 340 parámetros y una cola de escrituras de rango uno, queda retirada
como arquitectura principal. Puede reintroducirse como baseline explícito; no requiere compatibilidad porque esta
spec aún no tiene implementación ni runs. Tampoco equivalen al diseño requerido quitar `s` o el aprendizaje de `c`,
usar operadores independientes del código, omitir pesos locales, desconectar mensajes, congelar toda adaptación tras
el prompt o sustituir la regla por una constante del host.
Esas intervenciones son ablaciones con nombres e identidades propios.

## 5. Tiempo: plasticidad durante la inferencia

El calendario central es `causal-online@1`, un tick por token válido, tanto en el prompt como durante la continuación.
No exige una segunda lectura, no congela el enjambre al empezar a responder y no reconstruye la caché después de cada
escritura. La caché es parte del estado histórico de este modelo dinámico.

Para un token `z_t`:

1. Ejecutar el forward causal del huésped con los estados rápidos `S_t`, obteniendo activaciones y logits del siguiente
   token. Las proyecciones instrumentadas incluyen la corrección vigente.
2. Construir observaciones y mensajes desde `S_t=(delta_t,s_t,c_t)`, consumir los operadores `G(c_t)`, proponer acción
   y aprendizaje de código y aplicar límites. Publicar `S_(t+1)`; el código nuevo no altera la acción ya calculada.
3. Elegir el siguiente token a partir de los logits **ya calculados**; esa escritura no cambia retroactivamente su
   distribución. Procesar ese siguiente token con `S_(t+1)`. Continuar hasta EOS o el límite.

Esto implica una latencia causal de una actualización: los logits del primer token de respuesta son los obtenidos
al procesar el último token del prompt, antes de su commit. Score y generate deben respetar exactamente ese orden.
En una implementación por módulo se puede preparar el estado siguiente al terminar ese módulo, siempre que ninguna
lectura de ese mismo tick acceda al estado nuevo. La referencia usa doble buffer; la versión fusionada debe probar
la misma frontera lógica.

Todos los sitios de un tick observan un snapshot coherente de vecinos. El padding no genera ticks ni modifica
mensajes, estadísticas, índices, cachés o estados. El batching opera sobre peticiones independientes.

Para puntuar una solución por teacher forcing, el evaluador alimenta su prefijo token a token con el mismo calendario.
La regla no recibe la etiqueta del siguiente token, su pérdida ni el veredicto. El prefijo correcto ya alimentado sí
forma parte de la trayectoria: es el significado del teacher forcing y difiere de los errores que el modelo puede
generar por sí mismo. Por eso NLL es una guía de búsqueda, y las respuestas generadas deciden si hay mejora práctica.

Una evaluación de score y una de generate pueden compartir un checkpoint de prefijo, pero deben bifurcar estado,
caché y RNG: la continuación correcta de score no contamina la generación. Cambiar un target futuro no cambia ningún
estado anterior a la alimentación de ese token. Después sí puede cambiarlo.

Se entrega también `prompt-only@1` como ablación: mismo procesamiento online del prompt y mismo logit de frontera;
después se congelan delta, `s` y `c`. No reencodea el prompt. Procesar bloques con estado constante o reencodear con
el estado final define calendarios distintos y no se presenta como una optimización equivalente a `causal-online@1`.

## 6. Motor GPU: parte de la arquitectura, no trabajo opcional

### 6.0. Frontera del motor autónomo

La unidad ejecutable es un runtime Python/PyTorch/Triton independiente del investigador y de Node. Se puede cargar,
ejecutar, evolucionar y producir un informe básico sin arrancar el arnés, sus herramientas ni un servidor HTTP.

| Camino numérico, residente en GPU | Control exterior, fuera del camino por token |
| --- | --- |
| Huésped, KV, activaciones y sampling | Carga inicial de pesos y manifiestos, tokenización previa |
| Códigos, generación/consumo de operadores, aprendizaje local, mensajes, factores y límites | Reserva de presupuesto y envío de un plan completo |
| Verificador GPU y fitness de las tareas compatibles | Verificadores externos de otros perfiles, en fronteras explícitas |
| Población, ruido ES, rangos, momentos y actualización | Persistencia de checkpoints, informes y supervisión |
| Máscaras de fin, contadores y métricas | Cancelación y control de admisión de trabajo |

El modo `gpu_closed@1` exige que todos los cálculos de una generación, incluido su verificador, se ejecuten en GPU.
La CPU prepara y despacha trabajo, y persiste resultados en fronteras declaradas; no decide cada paso de la simulación.
No significa que desaparezcan el sistema operativo, el almacenamiento o el lanzamiento de kernels.

Un perfil cuyo verificador llame a un compilador, una herramienta o un servicio CPU es `external_eval@1`. Conserva
la simulación GPU y el mismo protocolo de evidencia, pero no se anuncia como una generación enteramente cerrada en
GPU. El piloto sintético debe ofrecer `gpu_closed@1`; Qwenputer con su verificador externo tiene su perfil explícito.

Se entregan **dos backends del mismo operador**: referencia PyTorch y ejecución fusionada. La referencia sirve para
depurar y comprobar ecuaciones; no satisface por sí sola el pilar de hardware. El cierre de esa entrega requiere
kernels, paridad numérica y un perfil real de sus accesos y recursos.

El backend fusionado inicial usa Triton sobre CUDA, instalado y versionado en el perfil de la máquina del junior.
No es una dependencia del core TypeScript ni se instala desde instrucciones de un candidato. Los kernels son código
revisado del host; los genomas son datos. La [documentación de memoria de CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
es la referencia de implementación para registros, shared memory, memoria global y efectos de spills.

### 6.1. Flujo de kernels

Para `factor-graph@1`, por módulo y tick:

1. Aplicar factores actuales y de referencia reutilizando `x` y el intermedio latente; sumar la corrección a la
   proyección base. No construir `D` densa ni otro checkpoint. Compartir los pesos base entre peticiones.
2. Reducir RMS de activaciones y mensajes por nodo desde `s_old`. Se reutilizan estos resúmenes entre sus sitios.
3. Procesar sitios por tiles: reutilizar `theta=(phi,psi)` en memoria on-chip, cargar `c_old` y construir características
   en registros. Generar/consumir los operadores mediante las dos contracciones de §3.3 y ejecutar `U_psi` en el mismo
   kernel de percepción/propuesta. Escribir sólo propuestas de delta, `s` y `c`. No materializar tensores globales
   `[n_sitios,18]`, `[n_sitios,32]`, `[n_sitios,839]` ni matrices de operador por individuo en VRAM.
4. Calcular las pequeñas matrices de Gram, obtener el factor de límite y finalizar las escrituras. La reducción
   global y su frontera pueden requerir kernels separados; no se promete fundir dependencias que necesitan barrera.

La fusión se exige en percepción + generación/acción + aprendizaje de código + propuesta, y en factores compatibles;
no exige reescribir
todo el GEMM cuantizado del proveedor. Se registra el número de lanzamientos, cargas/almacenamientos globales, shared
memory, registros por hilo, ocupación y spills. Una MLP pequeña permite reutilización, pero el compilador decide la
asignación real: se comprueba el binario/perfil, no se afirma que todo está en registros por intención del código.

Los estados `(delta,s,c)` viven en VRAM entre ticks y se cargan por tiles. Se conservan allí los códigos aprendidos,
no sus operadores expandidos. El genoma compartido ocupa 9.152 bytes en FP32; cargarlo y reutilizarlo puede ser mejor
que regenerar sus constantes. Las matrices individuales se calculan implícitamente y sus intermedios permanecen
on-chip hasta consumirse. La referencia materializa G(c) sólo en fixtures pequeños para comprobar equivalencia.

La residencia on-chip se garantiza durante la ejecución del tile, no entre todos los kernels del huésped. Un backend
con kernel persistente puede ampliar esa vida, pero no es condición para la corrección del piloto ni permite ocultar
su efecto sobre ocupación. Se mide tráfico adicional de códigos, estados, mensajes y trazas; no se llama «cero tráfico»
a regenerar operadores mientras se transfieren esos datos. El PRNG inicializa bases, no reconstruye experiencia.

### 6.2. Huella y presupuesto

Con ocho coordenadas de código, cuatro canales internos y delta FP32, el estado lógico por rama activa es:

```
sum_modulos [ r*(d_in+d_out) * (1+4+8) * 4 bytes ]
```

En cuatro módulos 896×896, `r=16`, hay 114.688 individuos: **5,6875 MiB por rama**, o **182 MiB para 32 ramas activas**.
Sólo sus códigos ocupan **3,5 MiB**; son ocho escalares por individuo, no ocho para todo el huésped. Son bytes de un
estado lógico: doble buffer/propuestas, referencias A0/B0, mensajes, caché, activaciones, logits, trazas y snapshots
de códigos de soporte se añaden. Las consultas de un episodio pueden ejecutarse en serie reutilizando ese snapshot.
La realización sináptica en esos cuatro módulos necesita **159,25 MiB por rama** sólo para delta, `s[4]` y `c[8]`.
Estas cuentas explican la realización comprimida sin confundirla con coste cero.

Una instancia de huésped por GPU para evolucionar en 0.5B; las peticiones/candidatos se reparten entre workers.
Población y microbatch son independientes. Se empieza por una pareja candidato/caso activa por worker y se aumenta
tras probar equivalencia. No se suman las dos VRAM como si fueran un único dispositivo.

`profile` mide el caso máximo permitido, prompt y generación online, score, mensajes y trazas. Reserva margen de
memoria del 20 % por dispositivo y propone microbatch. Publica pico asignado/reservado, tiempo por token y desglose
de base, factores, comunicación, generación/acción, aprendizaje de código, límites y registro. Compara los operadores
materializados y su evaluación factorizada en un fixture acotado, y reporta bytes evitados y coste de generación.
No se promete «cientos de generaciones por hora».

Objetivos medibles del perfil eficiente inicial: estado adicional lineal en `r*(d_in+d_out)`, ninguna matriz rápida
densa, ningún tensor de pesos por agente, y pico total de VRAM no superior a 1,10 veces la base con el mismo batch,
longitudes, precisión y trazado comparable. El 10 % es un objetivo de ingeniería de esta spec, no un resultado previsto.
Si no se alcanza se entrega el backend y el diagnóstico, marcando el objetivo incumplido; no se elimina del informe.
La latencia y el acierto se comparan conjuntamente en §10.

### 6.3. Batching, captura y evolución en dispositivo

La ejecución tensoriza los ejes `(candidato, caso, repetición)`; cada fila activa tiene su genoma y estado privado.
Los genomas se reúnen por índice de candidato, nunca por copia de sus pesos en cada sinapsis. Los pesos del huésped
se comparten. EOS, longitudes, fase, límites por fila y disponibilidad de slots son tensores/máscaras de dispositivo.
Una fila terminada no actualiza estado, RNG ni puntuación por padding.

Se compilan y capturan ventanas de ejecución con formas y buffers estables. El plan fija buckets de longitud,
microbatches y ventanas antes de medir. Un launcher puede despachar ventanas sin leer sus tensores; no se permite
volver a un bucle Python que consulte el resultado de cada token para decidir cómo continuar. La captura tiene que
abarcar también los hooks de plasticidad, mensajes y sampling, no sólo el forward base.

En `gpu_closed@1` se prohíben dentro del camino por tick: `.item()`, `.cpu()`, conversión a NumPy/JSON, impresión de
tensores, callbacks de herramientas y sincronización con el host para decidir EOS o aplicar la regla. Se comprueba con
profiling. [CUDA Graphs de PyTorch](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs) permite reducir el
despacho CPU, pero requiere respetar las restricciones de captura, direcciones y formas; capturar sólo una parte no
elimina los viajes al host que queden fuera.

Las generaciones se calculan en GPU: perturbaciones, evaluación, reducción de fitness, ordenación con empates,
estimador ES, momentos Adam, proyección y siguiente centro. Se preserva la misma matemática de §11. Los PRNG usan
claves lógicas `(search,generation,candidate,case,rep,token,stream)`; padding o reordenar microbatches no cambia el ruido
ni las muestras de otra fila. Toda implementación concreta y su versión se registran.

En varias GPU se distribuyen candidatos/casos y se intercambian fitness, genomas y estado ES mediante colectivas de
dispositivo. Una GPU designada reduce/actualiza y distribuye el centro; no hay selección en TypeScript. El reparto de
un huésped grande entre dispositivos es otro eje y se declara aparte. Las colectivas, transferencias PCIe/NVLink y
sincronizaciones entre GPU cuestan tiempo; no se promete paralelismo gratis.

El plan reserva una época acotada de trabajo, inicialmente una generación completa con su máximo de tokens y bytes.
Puede agrupar varias generaciones tras `profile`, con los mismos límites. Entre épocas se persisten recibos y se
reconcilian presupuestos. El arnés puede desaparecer durante una época y el runtime debe terminarla según el plan
reservado, sin pedirle decisiones ni fondos adicionales.

El prefill online sigue teniendo dependencia causal entre tokens: los estados del token anterior importan. Estar
en GPU no hace que esos pasos sean independientes. El paralelismo proviene de sitios, filas, candidatos y casos; un
prefill con estado congelado por bloques es otro algoritmo y se mide como tal.

### 6.4. Aceptación de rendimiento independiente del arnés

Ejecutar el mismo plan/semillas una vez desde el CLI nativo y otra desde el adaptador del arnés debe producir los
mismos candidatos, observaciones y resultados dentro del perfil numérico. Se informa tiempo GPU y extremo a extremo
de ambos. La traza de ejecución debe mostrar cero callbacks al arnés y cero decisiones CPU basadas en tensores por
token o por celda. La evaluación por caso tampoco vuelve al arnés para resolver su fitness.

El coste de persistencia se separa del tiempo numérico, pero se incluye en el throughput sostenido. Se informan tanto
peticiones y tokens útiles como trabajo desperdiciado por padding y slots inactivos. Una captura sin sincronización
CPU puede seguir siendo lenta por mala ocupación o memoria: cumplir el contrato no sustituye medir el resultado.

## 7. Perfil del piloto y transferencia «ratón → elefante»

### 7.1. Huésped de evolución

`Qwen/Qwen2.5-0.5B-Instruct`, BF16, eval, sin dropout ni autograd, sin adaptador estático inicial. Su
[configuración](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) declara 24 capas y anchura 896.
Se instrumentan las cuatro últimas `self_attn.o_proj`, capas 20–23, mediante `factor-graph@1`. No se atribuye a esas
capas una función cognitiva universal: es el alcance inicial de intervención.

Perfil inicial: `latent-nca-2288@1`, `causal-online@1`, rango 16, `c[8]`, `s[4]`, mensajes de dos canales,
`rho=.25`, paso de código `.05`, `eta_max=.01`, `beta=.25`, regla/estado FP32, pesos BF16, greedy,
máximo 512 tokens por prompt de soporte/consulta y 64 por respuesta. Ejecuta `online` y `code-carry@1` (§9.1).
Los casos que excedan el perfil se rechazan antes de buscar; no se recortan para que un candidato pase.

Checkpoint, tokenizer, plantilla, módulos, factores, formas y dependencias se resuelven a bytes/revisiones inmutables.
Se rechazan alias duplicados y módulos incompatibles. Las normalizaciones y la política de selección de capas se
fijan antes de evolucionar. La referencia sináptica se ejecuta en fixtures y módulos acotados; no se exige que quepa
una población sináptica completa para iniciar el piloto comprimido.

### 7.2. Huésped grande requerido

Se entrega un perfil de transferencia a [Qwen2.5-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-32B-Instruct/blob/main/config.json),
que concreta el «elefante» en un modelo existente de la misma familia. Su configuración declara 64 capas y anchura
5120. Se seleccionan las últimas cuatro `o_proj` por la misma regla, sin buscar capas ganadoras en el destino.
Un destino de 27B diferente puede declararse como otro perfil, con su checkpoint real y topología compatible.

El perfil destinado a 2×3090 admite cuantización de pesos base a 4 bits con implementación y parámetros fijados antes
de medir, y reparto explícito por capas entre dispositivos. Los factores y la regla permanecen en FP32 inicialmente.
El backend accede a las proyecciones efectivas para construir A0, sin mantener una segunda copia densa completa de
todo el huésped. Cada dispositivo mantiene los estados de sus módulos. La viabilidad de carga, KV y transferencias se
prueba en `profile`; si no cabe, se informa `resource_blocked` y la prueba grande queda pendiente, no satisfecha por 1.5B.

Se conserva **exactamente el mismo `rule_id`**, sus 2.288 valores, generador, actualizador, tamaños de código/estado,
rango, normalización, mensajes, límites y calendario. Regenerar binding y A0/B0 es instanciación estructural, no
evolución de theta. Cada episodio del destino empieza con c/s/delta a cero y permite el aprendizaje local ya definido;
eso es ejecución de la regla transferida, no entrenamiento exterior en el destino. No se trasplanta un campo de
códigos de 0.5B a sitios de 32B de forma arbitraria. Se compara contra la base del mismo destino y precisión.
Retocar phi/psi, elegir semilla del subespacio por sus aciertos o ajustar límites allí invalida la etiqueta zero-shot.

La transferencia de huésped se evalúa primero en las mismas familias reservadas para separar tamaño de tarea; una
evaluación adicional cruza ambos cambios. La cuantización se declara como diferencia del destino: el control pareado
permite medir utilidad allí, pero no atribuir todo cambio de magnitud exclusivamente al número de parámetros.
Un modelo intermedio de 1.5B es un test de integración opcional, nunca sustituto del perfil grande.

### 7.3. Piloto completo y orden de ejecución

El manifiesto `plasticity-complete-pilot@1` concreta estos perfiles y la suite de §9, sin código pendiente de elegir
por el investigador. Entrega tres búsquedas independientes, semillas `11,29,47`, con 40 generaciones como máximo,
16 hijos por generación y los mismos casos comunes por candidato. La selección sigue §11. Los límites positivos de
GPU-ms, pared, tokens y bytes se fijan en el plan a partir de `profile`; no se inicia con límites omitidos ni se
reducen capacidades para encajar. Esto define un experimento ejecutable, no autoriza su lanzamiento costoso.

El orden es: fixtures y paridad; perfil real GPU; búsqueda en 0.5B; selección de un finalista por búsqueda;
controles y prueba de código transportable; confirmación cerrada; instanciación sin reajuste en 32B y evaluación.
Cada búsqueda tiene una contraparte del control `state-nca-1359@1` de §9.5, con igual número de evaluaciones,
semilla y episodios, y reserva separada incluida en el plan. No se confunde una ablación del finalista con volver
a entrenar ese control. Su objetivo, calendario, selección y límites del huésped son los mismos.
El cierre incluye las tres búsquedas y sus resultados, incluidos fallos; no publica sólo la semilla favorable.
Si falta presupuesto o hardware, identifica las etapas no ejecutadas, sin declarar completo el piloto.

El camino principal mantiene siempre **código adaptable, operadores dependientes de c, mensajes, plasticidad en
generación, ES exterior y ejecución fusionada GPU**. Desactivarlos sirve para controles. Aprender sólo delta con
un controlador fijo no satisface el objetivo aunque mejore alguna tarea.

## 8. Artefactos, identidades y contratos del servicio

Se añade `plasticity@1` como laboratorio de artefactos. Los investigadores ordinarios estudian el comportamiento
del enjambre, proponen reglas y abren búsquedas. Los microagentes viven dentro del worker GPU; no son nuevos roles
senior/junior ni heredan sus presupuestos de llamadas a LLM.

| Formato | Contenido |
| --- | --- |
| `symbiont-rule@1` | ABI, esquema del genoma, parámetros, padres y procedencia |
| `symbiont-code@1` | Campo c aprendido, regla, binding, fase de soporte, orden de sitios, snapshot y linaje; sin KV, delta ni s |
| `symbiont-topology@1` | Realización, módulos y roles, extremos, vecindades, binding A0/B0 cuando corresponda |
| `plasticity-host@1` | Checkpoint, tokenizer, plantilla, precisión, cuantización, runtime y reparto de dispositivos |
| `plasticity-protocol@1` | Percepción, mensajes, calendario, límites de corrección, decoding y trazado |
| `plasticity-suite@1` | Casos/grupos/particiones, verificador, objetivos y promoción |
| `plasticity-search@1` | Algoritmo, semilla, población, lotes, hiperparámetros y presupuesto |
| `plasticity-bundle@1` | Regla, huésped, topología y protocolo cerrados, más procedencia y evidencia |

Regla inicial:

```ts
interface SymbiontRule {
  format: 'symbiont-rule@1';
  abi: 'local-code-state-messages@1';
  genome_schema: 'latent-nca-2288-f32le@1';
  parameters: BlobId;
  provenance: { parents: string[]; origin: 'researcher' | 'random' | 'es'; reason: string; sources: string[] };
}
```

El blob contiene 9.152 bytes, en orden `M1[32,19],M2[7,33],U1[32,8],V1[8,19],U2[7,8],V2[8,33],
H1[16,26],b1[16],H2[17,16],b2[17]`, filas contiguas, FP32 little-endian. H/b parametrizan U_psi. Se importan
2.288 valores finitos en `[-5,5]`, redondeados una vez a FP32 y con `-0` normalizado a `0`. Las bases U/V del blob
son crudas; el intérprete normaliza como §3.3 y preserva también la representación efectiva para replay. El schema
fija orden de salidas, dimensiones, rho, paso de código y normalización. No admite código Python arbitrario.

`symbiont-code@1` conserva `rule_id`, `execution_id`, `episode_id`, fase/tick de origen, hash de soporte, partición,
`payload_kind: operator-code`, forma `[sites,8]`, orden canónico de sitios y bytes FP32 de c. Importarlo requiere
exactamente la misma regla y binding, valores finitos en `[-1,1]` y una frontera de episodio autorizada.
No contiene instrucciones ni se interpreta como
genoma ES. Un cambio de código inicial cambia la identidad de ejecución de la rama, aunque no cambie `rule_id`.
El payload `memory-tail` está reservado al control de §9.5. Los códigos heredan la privacidad del soporte: un blob
de confirmación no se publica al investigador ni se reutiliza en búsqueda por el hecho de no contener texto.

```
rule_id       = hash(abi, esquema, parámetros efectivos)
execution_id  = hash(rule_id, host, topología, protocolo, intérprete y kernels)
branch_id     = hash(execution_id, episodio, fase/consulta, control, código inicial o zero, semillas)
evaluation_id = hash(execution_id, suite, partición, episodios/ramas, modo, control, código inicial o zero, semillas)
search_id     = hash(host, topología, protocolo, suite de búsqueda, búsqueda, reglas iniciales)
```

Se reutilizan serialización canónica, SHA-256 y `BlobStore`. Procedencia no altera `rule_id`, pero sí la identidad
del documento de edición. Una transferencia conserva regla y cambia ejecución. Un hash sin sus bytes no cierra
un bundle. Compilador, flags, binarios/kernels y perfil real se conservan para distinguir replay de reejecución.

Las identidades de contenido de códigos/ramas se cierran al persistir el recibo. Dentro de la época GPU se utilizan
slots y claves lógicas `(episode,mode,query,control)` ya fijadas en el plan, junto a las claves de §6.3. No se descarga
c ni se espera su SHA-256 por consulta para decidir el RNG o continuar. Los recibos enlazan esas claves con los hashes.

El coordinador envía `operation_id`, ejecución, suite/partición/casos autorizados, `score|generate`, control, semillas
y límites. Para code-carry incluye el plan de soporte/consultas y las fronteras de reset. El servicio resuelve IDs
de sus almacenes; no acepta rutas, comandos ni targets del investigador.
Devuelve recibo por caso con identidad cargada, resultado terminal, métricas/tokens, trazas y gasto. Repetir una
operación con los mismos inputs devuelve su recibo; reutilizar el id con otros inputs se rechaza.

## 9. Evaluación: búsqueda observable, causal y sin contaminación

### 9.1. Experiencia, consultas nuevas y adaptación compacta

Se entrega `context-episodes@1`, determinista y verificable sin LLM. Cada episodio tiene **soporte observable y dos
consultas nuevas**, sin incluir las respuestas de esas consultas en el soporte:

- **Bindings:** soporte con 8/16/32 claves únicas `kNN` y sus valores enteros entre -999 y 999; las consultas preguntan
  dos claves distintas de esa tabla. Es recuperación de información observada, no generalización a claves ausentes.
- **Operaciones definidas:** soporte con `f(a,b)=p*a+q*b+c`, `p,q` entre -3 y 3 no ambos cero, `c` entre -9 y 9,
  y dos ejemplos resueltos. Las consultas usan dos pares distintos entre -20 y 20, ausentes de los ejemplos.
- **Transferencia reservada:** soporte con semántica de `ADD_X k`, `MUL_Y k`, `SWAP`; dos consultas contienen sus
  propios registros iniciales entre -9 y 9 y programas distintos de 2–6 instrucciones, `k` entre -3 y 3. Piden X final.

En las dos primeras familias: 512 episodios de entrenamiento, 128 de selección y 256 de confirmación, equilibrados.
La tercera aporta 128 de transferencia. Asignar grupos a particiones antes de generar variantes: tabla completa
canónica en bindings, terna `(p,q,c)` en operaciones. Todas las consultas y variantes de un soporte quedan juntas;
los nombres y el orden no permiten cruzar particiones. El piloto genera un episodio por grupo canónico; si otro perfil
usa variantes de un grupo, las agrega en una sola unidad de comparación. Las consultas nunca son réplicas independientes.

Cada episodio se ejecuta por dos recorridos separados, ambos parte del piloto y de la búsqueda:

1. **`online`:** cada consulta empieza desde cero, recibe soporte más consulta y genera con c/s/delta activos.
2. **`code-carry@1`:** desde cero, procesar sólo el soporte con plasticidad online y sin generar una respuesta;
   al terminar su último tick, preservar c. Para cada consulta, abrir una rama nueva con **s=0, delta=0, KV vacía,
   posiciones/contadores reiniciados, RNG nuevo por identidad y sólo c importado**. Ningún resumen, estadística de
   activaciones ni buffer mutable del soporte se hereda. Recibe consulta y formato de respuesta, sin repetir soporte,
   ejemplos, fórmula, tabla ni resumen. Continúa aprendiendo y actuando online. Cada consulta parte de una copia
   idéntica del código de soporte; no hereda el resultado de otra consulta y no modifica el snapshot original.

Los bytes tokenizados del soporte, las consultas y los prompts completos se fijan con la plantilla. No se presupone
que concatenar tokenizaciones equivalga a tokenizar una concatenación. Se registra qué tokens produjeron el snapshot.
La respuesta correcta nunca entra en la rama generate; el verificador devuelve su resultado sólo al optimizador.

Conservar c cambia los operadores del autómata, no aplica automáticamente una LoRA del soporte: la nueva rama vuelve
a construir su intervención sobre el huésped mediante sus activaciones. Exportar c y reimportarlo en un proceso
limpio debe reproducir esa rama dentro del mismo perfil numérico. No debe necesitar un registro residente oculto.

El verificador acepta un único entero con espacios exteriores; el resto puntúa cero. Plantillas, PRNG, semillas,
episodios, respuestas, asignaciones a modos y controles se materializan por hash antes de buscar.

El montaje incluye un verificador tensorial `context-episodes-gpu@1`: consume tokens generados, sus longitudes y targets
enteros ya cargados, y produce acierto/validez en GPU. Se construye previamente una tabla de piezas de bytes del
tokenizer y sus longitudes; el parser GPU implementa el mismo autómata de signo, dígitos y espacios exteriores que
la referencia CPU, con rechazo de texto adicional y overflow. EOS y tokens especiales siguen el contrato de decoding.
No se sustituye igualdad del entero por igualdad de una sola tokenización ni se descarga texto para puntuar cada caso.
La paridad se prueba con todas las piezas relevantes y respuestas válidas/inválidas compuestas; el tokenizer forma
parte de la identidad del verificador. La partición privada se carga sólo en el proceso de confirmación.

Soporte, copia/reset de códigos y bifurcación de consultas se resuelven en GPU mediante un plan estático de fases y
máscaras. No se necesita exportar c a CPU para alimentar la consulta; el blob durable se persiste fuera del tick.
Los targets se mantienen en buffers del evaluador que no aparecen entre los argumentos de los kernels del simbionte.

Se incluyen secuencias máximas del perfil para observar estabilidad temporal. Se entrega además `reversal@1`, sólo
diagnóstico del finalista: tras un soporte, otro lo contradice explícitamente (valores nuevos para las mismas claves
o nueva función); se consulta el segundo. Se compara conservar c/s/delta frente a reiniciar antes del segundo soporte.
Las consultas son nuevas y los subepisodios pertenecen a la misma partición. En esta prueba el segundo soporte inicia
un prefijo con KV vacía en ambas ramas: sólo difiere conservar o reiniciar c/s/delta, sin arrastrar texto contradictorio
en una sola caché. Soporte nuevo más consulta no supera 512 tokens. Mide plasticidad frente a interferencia;
no cambia silenciosamente el objetivo de búsqueda. Acertar estas tareas no equivale a mejorar investigación general.

### 9.2. Evolucionar sobre trayectorias del huésped

El objetivo central es `rollout-verified@1`: cada candidato procesa el prompt y genera su propia continuación con
plasticidad activa. La trayectoria incluye tokens, activaciones, códigos, estados y acciones. Para cada episodio,
`accuracy_e` es la media de sus dos consultas generadas, en `[0,1]`. El piloto usa
`F(theta,B)=mean_estratos(mean_episodios(accuracy_e))`, con cuatro estratos de igual peso:
`bindings/online`, `bindings/code-carry`, `operaciones/online`, `operaciones/code-carry`.
Cada respuesta incompleta o inválida puntúa cero; un fallo numérico invalida el candidato del lote. Soporte y ambas
consultas cuentan en el coste, aunque sólo las consultas deciden fitness. No se premian diversidad, norma de c,
complejidad visual, cantidad de mensajes ni consumo de GPU. Los candidatos numéricamente inválidos quedan debajo
de todos los válidos.

La recompensa se calcula al terminar la trayectoria y llega sólo al optimizador exterior. El simbionte no accede
al evaluador. En otras tareas el contrato permite recompensas parciales verificadas, definidas antes de buscar;
no usa la impresión de «parece razonar bien» como sustituto automático del resultado.

Se mantiene `teacher-forced-nll@1` como objetivo alternativo explícito para búsquedas con señal más densa:

```
F_nll(theta,B) = mean_c [L_base(c) - L_theta(c) - .01*KL_c(base || theta)]
```

L es media NLL de tokens de respuesta; KL usa vocabulario completo y los mismos prefijos correctos, en FP32. Primero
se promedian consultas dentro de episodio y después los cuatro estratos con igual peso. Para code-carry la base
teacher-forced usa la consulta sin soporte y estado vacío; es una referencia de ese recorrido, no la base práctica
con acceso al contexto completo. El fitness elegido forma parte del manifiesto. Cambiarlo crea otra rama y no se
presenta como continuidad del mismo experimento. Ambos son supervisión exterior; sólo `rollout-verified` mide
directamente trayectorias generadas durante
la selección evolutiva. Sus costes y resultados se distinguen. No se mezclan sus escalas en un ranking.

Score mantiene la adaptación online y el calendario causal; no congela el enjambre para obtener un único forward.
Es una trayectoria distinta de generate y bifurca sus estados. NLL y KL pueden medirse como diagnósticos sin decidir
el fitness de rollout. Empates por recompensa no justifican introducir a escondidas una función auxiliar.

Selección en los 128 episodios con ambos recorridos y generación real: mayor F, después menor norma media de
intervención, después candidato más antiguo. La base sin simbiontes participa siempre, con soporte en online y sólo
consulta en code-carry; la comparación práctica se reporta aparte. NLL es un diagnóstico adicional; selección influye
en la búsqueda y no se llama confirmación. Los fallos y resultados incompletos permanecen visibles.

**Una traza antigua no es una evaluación de un nuevo genoma.** Cambiar la regla altera activaciones, KV y decisiones
posteriores. Reproducir sus entradas congeladas sólo permite estudiar respuestas locales o proponer semillas.
Para comparar utilidad, se vuelve a ejecutar el huésped con cada candidato, desde un estado inicial común. Un
checkpoint de prefijo sólo se comparte si su identidad incluye la regla que lo produjo o si ese prefijo se ejecutó
con plasticidad apagada según un protocolo explícito; no se reutiliza la KV del incumbente para sus descendientes.

«Reasoning trace» designa aquí lo observable: tokens realmente generados, actividad y estados capturados y resultado.
Una respuesta verbal sobre su razonamiento no equivale a acceso a un proceso interno oculto. El runtime requiere
acceso al forward del huésped y sus tensores; una API remota de texto por sí sola no ofrece ese acceso.

### 9.3. Confirmación

Un finalista cerrado por búsqueda se mide en los 256 episodios privados. Se reutiliza `paired-cases@2` con componentes
por familia, valor por caso igual al acierto medio de sus dos consultas, `direction=up`, `target=1`, `bad=0`,
`tolerance=0`, `alpha=.05`, 10.000 permutaciones, semilla 1 y una repetición greedy. Se informan por separado la
comparación práctica online frente al huésped base con soporte y las comparaciones de mecanismo de §9.5. Las
consultas de un episodio se permutan como un bloque; no se cuentan como muestras independientes. Los tres finalistas
se reportan individualmente, sin elegir a posteriori al ganador según confirmación ni agruparlos como si fueran más
episodios independientes. Se extrae el cálculo puro de `junior/competence.ts` a `core/paired-cases.ts`, conservando API y
fixtures del junior; no se inventan casos junior para forzar el esquema de este nuevo mundo.

El trabajador de búsqueda y las ramas no montan la partición privada. El operador confirma; los canales, artefactos
documentales y trazas públicas no revelan targets o resultados privados. Reanudar buscando tras leer confirmación
declara esa exposición y requiere otro conjunto de confirmación. El verificador no puede ser modificado por theta.

### 9.4. Controles que distinguen qué aporta el enjambre

Se implementan y quedan disponibles como intervenciones del operador:

| Control | Pregunta que ayuda a responder |
| --- | --- |
| Huésped intacto y wrapper `off` | ¿La instrumentación cambia el resultado antes de aprender? |
| Hebb fijo `delta_next=.99*delta+.001*sigma*clip(pre*post,-1,1)`, mismo grafo/límites | ¿Se necesita aprender una regla? |
| `code-frozen-zero`: c=0 en todos los ticks, sin U_psi; delta/s normales | ¿Aporta adaptar los operadores frente a usar la regla base compartida? |
| `code-write-off`: en consultas code-carry conserva c importado, sin actualizarlo | ¿La adaptación guardada es útil sin volver a aprender c en la consulta? |
| Regla con `s` y mensajes a cero, conservando aprendizaje de c | ¿Aporta s por encima de la memoria contenida en c? |
| Mensajes siempre cero, conservando `s` | ¿Aporta comunicación vecinal? |
| Pesos base/efectivo/delta ocultos a la percepción, actuación idéntica | ¿Aporta observar el estado de la conexión? |
| `prompt-only@1` | ¿Aporta seguir adaptando durante la respuesta? |
| Regla inicial aleatoria sin evolución, tres semillas fijadas | ¿Aporta la búsqueda exterior? |

Los controles se aplican al mismo finalista y no se usan después para escoger otro. Son intervenciones sobre un
sistema que puede depender de todas sus señales: degradarse con una ablación apoya su relevancia, no identifica
por sí solo una explicación completa. Se preservan resultados por familia y trayectoria.

Para comparar con perturbaciones ajenas al contenido, se entrega además `random-update@1`: en cada tick se reemplaza
la propuesta de delta por ruido en el mismo soporte, de la misma norma por matriz que la propuesta original, antes
de aplicar los mismos límites. Tres semillas fijas, ambas ramas desde cero, coste completo de obtener las normas
incluido. No se atribuye automáticamente a «regularización» un empate con ese control.

Los resultados distinguen `technical`, `stability`, `task_gain`, `lifetime_learning`, `compact_carry`, `state_use`,
`message_use`, `collective_use`, `online_use`, `task_transfer`, `large_host_transfer` y `hardware_goal`,
con `passed|failed|inconclusive|not_measured|resource_blocked`.
Una ablación puede no aportar y aun así la arquitectura haber sido implementada. No se declara emergido un mecanismo
colectivo sólo por usar la palabra enjambre.

### 9.5. Cómo se comprueba aprendizaje y organización, sin confundirlos con actividad

**Código que conserva experiencia.** En los 256 episodios cerrados de bindings/operaciones, ejecutar code-carry con:

- su código de soporte;
- c a cero;
- código de otro soporte de la misma familia y número de claves cuando corresponda, usando una permutación cíclica
  fija de episodios del mismo estrato/partición, sin puntos fijos y con tarea latente distinta.

Todos comparten regla, binding, reset de s/delta/KV y presupuesto. Los códigos donantes se generan con el mismo
finalista y sólo desde sus soportes; no proceden de respuestas de consulta. Se registra la asignación y todo su
coste. Un estrato sin al menos dos tareas distintas se rechaza al crear la suite. `compact_carry` pasa si el código
propio mejora frente a ambos controles mediante el cálculo pareado, sin regresión por familia; se corrige con Holm
el conjunto de contrastes favorables de este criterio. Un empate sin potencia es `inconclusive`, no éxito.

`lifetime_learning` exige además efecto favorable frente a `code-frozen-zero` en online, sin regresión por familia.
Así se distingue que c transporte información de que aprenderlo ayude durante el uso ordinario. `code-write-off`
informa cuánto trabajo adicional hace U_psi al responder; no es obligatorio que congelarlo empeore.

Estos controles detectan adaptación compacta, no superioridad frente a dar al LLM los datos que necesita. La mejora
práctica se mide contra la base con soporte completo; su repetición/prefill y coste se incluyen. Se conserva también
el recorrido online del propio enjambre para cuantificar qué pierde al resumir la experiencia en c. El piloto no
declara compresión sin pérdida del soporte ni de toda la investigación.

**Organización colectiva.** En las trayectorias cerradas se preservan evolución de c, mensajes, gate/retenciones,
patrones de delta y frecuencia de límites. Se registran dispersión de códigos por módulo, normas de mensajes y
actividad por nodo/factor. Son descriptores, nunca fitness ni una prueba por sí mismos.

Se añaden dos intervenciones sobre la comunicación, fijadas antes de evaluar:

1. En todo el episodio, fijar a cero los mensajes recibidos por todos los sitios, manteniendo estado/código local.
2. Silenciar, sólo después del soporte, los mensajes incidentes en un cuarto de los nodos latentes de cada módulo
   (4 de 16), seleccionados por PRNG del binding con semilla 73; los demás mensajes y las acciones siguen activos.

La segunda intervención opera sobre nodos funcionales, no filas contiguas de memoria; en la referencia sináptica usa
un cuarto de nodos de salida. La máscara se conserva por hash. Se vuelve a ejecutar el huésped completo bajo cada
intervención; pasar activaciones de la trayectoria intacta al controlador no produce el contrafactual del LLM.
`message_use` informa el primer contraste. `collective_use` requiere efecto favorable del sistema intacto frente a
ambas intervenciones, comprobado por episodios y con Holm en ese criterio. El informe adjunta las trayectorias que
permiten localizar el efecto. Eso apoya organización funcional útil en la topología dada, no demuestra que hayan
aparecido módulos cognitivos universales, conciencia o una topología nueva.

Se incluye un control de capacidad entrenado por separado: `state-nca-1359@1`, sin c ni generador, con s[12], dos
canales de mensajes y MLP fija `26 -> 32 -> 15` (1.359 parámetros). La percepción concatena los 18 campos originales
(s0..s3 en sus posiciones originales) y s4..s11. Su salida es `(a,g_raw,retain_raw,h[12])`, con las mismas ecuaciones
de delta/s, normalizaciones y límites. Tiene los mismos 13 escalares persistentes por sitio; en code-carry
transporta los ocho últimos canales s y pone a cero los cuatro primeros, delta y KV. Recibe igual presupuesto ES y
los mismos episodios; sus FLOPs y parámetros distintos se informan. Ayuda a distinguir la utilidad de generar
operadores de la utilidad de añadir memoria. No se exigirá que la representación de código sea superior para admitir
que hubo aprendizaje; si empatan, se informa que no se ha demostrado ventaja del generador.

Este control usa schema `state-nca-1359-f32le@1`: matrices con biases aumentados `[32,27]`, `[15,33]`, en ese orden,
FP32 por filas (5.436 bytes). Su ABI es `local-memory12-messages@1`; el descriptor de carry etiqueta
`payload_kind: memory-tail` frente a `operator-code` del piloto. Nunca importa esos canales como c de otra regla.
Los mismos contratos de identidad, finitud, rango, procedencia y reset se aplican a ambos schemas.

## 10. Ganancia frente al coste

Se informa acierto, NLL, longitud, pico de VRAM, GPU-ms y latencia por petición, incluyendo mensajes, controlador,
generación de operadores, actualización de c, soporte, copias/reset, proyecciones, límites y registro. Se informa
el tamaño de c frente a los pesos individuales expandidos, el soporte tokenizado y la KV: ser compacto frente a una
red por individuo no garantiza ocupar menos bytes que el texto del soporte. El benchmark no compara una ruta trazada
contra una base artificialmente ralentizada:
se muestran la base normal, la base con registro comparable y el enjambre con su registro real.

La comparación práctica utiliza la misma tarea y huésped contra dos alternativas declaradas: un presupuesto mayor
de razonamiento textual y muestreo múltiple. Sus prompts/decoding se fijan antes de medir, con su parser del mismo
resultado semántico. Un voto se calcula sólo de las respuestas del modelo; usar el verificador para elegir la mejor
se informa aparte como selección asistida por oráculo, no como capacidad de inferencia ordinaria.

Se trazan acierto y coste para configuraciones cuyo coste medido rodee al del enjambre; no se equiparan por mero
número de tokens. Las alternativas también gastan su presupuesto. El objetivo es comprobar si la plasticidad aporta
una mejora útil y a qué coste, sin asumir que una regla pequeña sea barata cuando se ejecuta millones de veces.

## 11. Evolución exterior de la regla

Se entrega `antithetic-es@1`, inspirado en [Evolution Strategies](https://arxiv.org/abs/1703.03864), como implementación
nativa inicial. Cumple la estrategia OpenES/ES de optimización numérica sin backpropagation; CMA-ES es un posible
backend del mismo contrato, no un requisito para que la primera búsqueda sea válida. El motor no consulta System 2
por cada sitio ni por cada candidato. System 2 puede proponer semillas o interpretar resultados mediante el arnés.
El optimizador y su estado numérico residen en GPU según §6.3; TypeScript no ejecuta las actualizaciones de población.
El objetivo inicial es `rollout-verified@1` equilibrado entre familias y recorridos; `teacher-forced-nll@1` se
selecciona sólo mediante otro manifiesto. El optimizador nunca recibe c_final como si fueran parámetros phi/psi.

- `P=16`, `m=8`, `sigma=.1`; materializar perturbaciones normales independientes de 2.288 dimensiones. Candidatos
  `theta_plus/minus=clip(mu +/- sigma*epsilon,-5,5)`.
- Inicio desde una regla propuesta o pesos/bases crudas normales de desviación `.1`; biases cero salvo el gate de
  acción `-4`, la retención de delta `+2` y las ocho retenciones de código `+2`. Gate de código empieza en cero.
  El bias es la última columna de M1/M2 y b1/b2 en U_psi. Guardar parámetros crudos y efectivos normalizados;
  c/s/delta iniciales son cero, no parámetros adicionales de la búsqueda. Ninguna semilla contiene casos privados.
- Cada generación usa ocho episodios comunes, cuatro por familia, de permutaciones sembradas de entrenamiento.
  Se ejecutan ambos recorridos y ambas consultas de cada episodio. Centro, incumbente y candidatos reciben los
  mismos episodios, fronteras de reset y presupuesto; no se comparan códigos aprendidos en soportes diferentes.
- Rangos centrados `u=rank/(P-1)-.5`, empates por rango medio, inválidos numéricos debajo de todos los válidos.
  `g=sum_i((u_plus-u_minus)*epsilon_i)/(2*m*sigma)`. Ascenso Adam, paso `.02`, betas `.9/.999`, epsilon `1e-8`,
  corrección de bias y proyección del centro a `[-5,5]`.
- Una generación completa precede a actualizar Adam. Si todos son inválidos, no se actualiza: se cierra con diagnóstico.
  Los fallos de infraestructura no se convierten en fitness ni en malos candidatos.
- Cada cinco generaciones y al terminar, el mejor hijo de la última generación completa y el centro pasan a selección
  frente al incumbente. Duplicados se reutilizan por identidad. Sin fondos para completar selección se conserva el
  incumbente anterior y se entregan candidatos pendientes, sin proclamar una mejora no medida.

No se comparan directamente fitness de generaciones con casos distintos. La evolución guarda población, centro,
momentos, contador de Adam, ruido, candidatos y recibos. Reanudar no vuelve a sortear ni a gastar trabajos ya terminados.
La reproducción de la búsqueda desde recibos no necesita inferencia nueva.

El control de 1.359 parámetros usa el mismo algoritmo con esa dimensión, igual inicialización de gates/retención
aplicables y sin parámetros del generador ni U_psi. Su identidad y archivo son independientes.

Se conserva el archivo completo de candidatos y sus medidas por familia. El investigador puede volver a una línea
anterior sin que el motor le imponga una política cognitiva. Se distinguen genomas propuestos por System 2, aleatorios
y descendientes evolutivos. No se afirma que ES garantice creatividad ni escape de mínimos locales.

## 12. Encaje en el repositorio y herramientas

Se separan **runtime autónomo** y **adaptador del arnés**. El primero contiene la simulación, las tareas tensoriales,
ES, planes, checkpoints y resultados; no importa TypeScript ni requiere el investigador para ejecutar generaciones.
El segundo expone ese motor como `plasticity@1`, con cuadernos, mensajes, ramas y protocolos de artefactos existentes.
Ninguna llamada `act` entra en un tick GPU: se entrega un plan de trabajo y se reciben resultados en sus fronteras.

El runtime recibe `submit(plan)` y ofrece `status(job)`, `cancel(job)`, `resume(checkpoint)` y `export(job)`. El CLI
nativo y el cliente del arnés consumen el mismo contrato de archivos/recibos; HTTP es un transporte opcional para
máquinas remotas, no una dependencia de simulación. No hay viajes HTTP por token, sitio, caso o generación.

El investigador estudia el comportamiento de reglas y decide qué trabajo solicitar después. Puede ausentarse sin
detener el plan ya autorizado. El motor no decide qué hipótesis científica perseguir ni recibe llamadas de System 2
para resolver su política local. El modelo explicativo y el producto ejecutable siguen siendo artefactos distintos.

Capacidades del mundo:

| Operación | Efecto |
| --- | --- |
| `inspect` | Leer reglas, topologías y observaciones autorizadas |
| `change` | Nueva versión de regla con motivo; validar esquema y 2.288 valores antes de ejecutar |
| `run` | Medir un candidato en score/generate sobre casos autorizados |
| `trace` | Consultar actividad, códigos, estados, mensajes e intervenciones ya registradas |
| `export_code`, `import_code` | Preservar/reutilizar código en las fronteras declaradas de un episodio, con regla/binding/procedencia compatibles |
| `evolve` | Abrir rama ES con regla inicial y reserva explícita |
| `status`, `cancel`, `continue_from` | Gestionar la misma operación, sin duplicar gasto |
| `check` | Evaluar artefacto según criterio del operador |

Las intervenciones usan `act`; las lecturas, instrumentos de consulta. Las clases de `Lab.requests` conservan el
vocabulario actual: cambios/ejecuciones/búsquedas/checks como `experiment`, inspección de evidencia como `observation`,
estado del trabajo como `recall`, mensajes como `exchange`. Los contadores distinguen edición, evaluación y consulta.

La dependencia va del adaptador hacia el motor. Reutilización concreta, fuera del camino numérico:

- `artifacts/store.ts`: el adaptador versiona `rule.json` y `theta.json`, con motivos y padres, e importa reglas
  producidas por el runtime sin cambiar sus bytes. El runtime valida/materializa FP32 por el contrato compartido.
- `junior/package.ts`: el adaptador importa los blobs cerrados en `BlobStore`. El runtime posee almacenamiento por
  contenido compatible y comprobado con fixtures comunes; no necesita ejecutar `BlobStore` de Node durante un run.
- `junior/jobs.ts`: el adaptador reserva el plan completo y liquida sus recibos de época. El runtime limita el trabajo
  desde ese plan sin consultar la bolsa en cada candidato. Sus evaluaciones son detalle del gasto reservado, no otra
  bolsa que vuelva a cobrar lo mismo. El modo nativo aplica esos límites sin `JobLedger`.
- `learn/lab.ts`: mismos episodios, objetivos, `recorded`/`effects` y replay de respuestas del mundo.
- `junior/competence.ts`: el adaptador aplica el cálculo pareado a resultados exportados; el worker no se autopromueve.
  El informe nativo muestra medidas y comparaciones por caso sin necesitar Node. El veredicto del protocolo del arnés
  es un análisis posterior que no condiciona el avance de la simulación.
- `junior/weight-search.ts`: sus patrones de linaje y registro; el genoma de ediciones estáticas no sustituye la
  regla de plasticidad ni su ES numérica.
- `learn/evolve/engine.ts`: una rama de investigación puede abrir esta búsqueda como trabajo de su mundo; no se
  reemplaza el mecanismo de delegación existente.
- `junior/method-program.ts`: se conserva el rechazo de programas arbitrarios en perfiles GPU sin aislamiento probado.
  El worker ejecuta kernels del host y genomas validados, no código obtenido de la web.

Distribución prevista:

- Paquete instalable y ejecutable `lib/python/symbiont_runtime/`, con manifiestos, runner, ES GPU, verificadores,
  referencia, kernels, buffers de traza, almacenamiento y CLI; empaquetado desde `lib/python/pyproject.toml`.
- `lib/src/plasticity/{schema,client,import}.ts` y `lib/src/worlds/plasticity/lab.ts`: adaptador, sin otro motor ES.
- Schemas JSON y fixtures canónicos compartidos, pruebas de identidad entre ambos lenguajes y perfiles de ejemplo.

CLI nativo: `python -m symbiont_runtime profile|search|report|resume ...`, utilizable sin instalar/arrancar Node.
El CLI `lab plasticity ...` es un cliente adicional; `lab start plasticity` inicia la investigación asistida.
PyTorch/Triton pertenecen al paquete del runtime; el bundle de navegador no los importa. Las rutas son trabajo por
implementar. La integración con el arnés y Qwenputer se entrega después del motor funcional, no como prerrequisito.

## 13. Presupuesto, registro y reconstrucción

Se exigen límites positivos de evaluaciones, tiempo de pared, GPU-ms, tokens y bytes conservados. Selección,
confirmación y controles reservan su parte antes de evolucionar. Los perfiles de dos GPU distinguen tiempo de pared
de la suma de ocupación de dispositivos. La base, profiling, trazas y repeticiones forman parte del coste.

OOM y caída del worker producen evidencia incompleta de infraestructura; no se transforman en derrota de un genoma.
NaN de una regla, timeout del candidato y respuesta inválida sí quedan ligados a su ejecución, con motivo. Ante OOM
no se reduce silenciosamente secuencia, precisión, comunicación o capacidad de memoria para aparentar éxito.
Cancelar confirma liberación del worker antes de soltar reservas. Gasto no reconciliable queda incierto.

Se preserva cada evaluación y edición; no es necesario materializar todos los pesos transitorios en cada token para
que sean reconstruibles. `trace-reconstructible@1` guarda:

- Huésped/binding/genoma/protocolo/kernels exactos y tokens, máscaras, fases, semillas y orden de ticks.
- Por tick y módulo, los vectores de activaciones locales que necesita la regla: x/y en sinapsis; x/h/y en factores;
  estadísticas y factores de limitación efectivamente aplicados.
- Estado inicial, checkpoints completos `(c,s,delta)` cada 128 ticks y al terminar, snapshots de c en fronteras de
  soporte, planes de reset/copia, ramas, huellas numéricas de dispositivo por tick y contadores de saturación de
  c/delta. Códigos, operadores, memoria y mensajes intermedios se reconstruyen ejecutando G y U sobre observaciones
  preservadas, sin volver a ejecutar el LLM. Una ablación forma parte de ese intérprete/plan de reconstrucción.
- Resultados por caso, fallos, coste, razones del investigador y transiciones de población/selección.

El binding contiene los pesos/factores necesarios para reconstruir cada sitio. Un código final permite regenerar
sus operadores y empezar otra rama declarada; no reconstruye retrospectivamente toda la experiencia que lo produjo.
En fixtures, `trace-full` guarda además cada estado, operador y mensaje para
comprobar que la reconstrucción coincide. Ambas modalidades son declaradas y su coste se informa.
Las huellas por tick sirven para localizar divergencias; no sustituyen los hashes SHA-256 de blobs y checkpoints
durables ni prueban ausencia de colisiones. No se exige SHA-256 CPU por cada estado transitorio.

El registro tampoco atraviesa el arnés por token. Las observaciones y checkpoints se escriben en buffers binarios
preasignados en GPU. Se drenan por ventanas a memoria host fijada usando copias asíncronas y un escritor independiente;
la serialización, SHA-256 y el diario se resuelven por lotes. Los estados para comprobación se preservan en GPU o en
checkpoints; no se descarga un estado para calcular en CPU su hash antes de permitir el siguiente tick.

Hay dos buffers o un anillo con propiedad explícita: un buffer no se recicla hasta terminar su copia. Si se llena,
se aplica contrapresión en una frontera de ventana y se registra su coste; nunca se pierden trazas para mantener una
cifra de throughput. Se preestima el espacio de una época. Sin capacidad suficiente no se admite, y se informa el
coste de drenaje y persistencia en la velocidad sostenida. Evidencia privada nunca se sirve por `trace`.

El recibo durable de época agrupa candidatos, observaciones y checkpoint del optimizador. Es la autoridad de lo que
terminó el runtime. El diario del arnés referencia ese recibo, no recalcula una segunda historia de selección. Hasta
que se persistan los blobs referidos, la época no figura como confirmada. Tras un crash se conserva gasto incierto
y se reanuda desde el último checkpoint durable; no se asume que RAM/VRAM superviviente sea un commit de resultados.

Se distinguen: **replay del run** desde recibos, sin inferencia; **replay del enjambre** desde activaciones y regla,
sin huésped; **reejecución del huésped**, con nuevo cómputo. La identidad bit a bit requiere el mismo perfil numérico;
en otro dispositivo se contrasta con tolerancias y checkpoints preservados. La referencia permite explicar qué
se escribió y qué vecino influyó, sin afirmar que esa traza ya demuestre una interpretación cognitiva.

## 14. Integración con Qwenputer

Esta integración es un cliente/host adicional del runtime. La implementación del motor y el piloto 0.5B/32B no
dependen de tener Qwenputer listo. Sus operaciones de circuito y verificador se clasifican según `external_eval@1`
cuando salgan de GPU; no se anuncia una prueba completa `gpu_closed` sólo porque sus proyecciones sí usen kernels.

Se define `junior-package@2`, con los campos actuales y `plasticity: null | BlobId`. El descriptor referencia regla,
topología, protocolo y runtime. `@1` sigue leyéndose y conservando su hash; no se reescriben paquetes previos. Un `@2`
tiene identidad propia y cierre de blobs. CLI, exportación, servidor y replay admiten explícitamente ambos formatos.

El binding sólo instrumenta capas neuronales elegibles después de `chip_layers`, sobre sus pesos efectivos tras
ediciones estáticas. Cada composición cambia la identidad. No se tocan parámetros del circuito, firmware ni el
contrato de la memoria neural/twin. La suite de validez sigue bloqueando promoción aunque mejore el resto.

El driver expone fases inequívocas `prompt`, `text`, `circuit`. El enjambre actúa online durante prompt y texto. En
circuito se desactivan correcciones y escrituras, se conserva su estado sin avanzar ticks y el verificador recibe
la secuencia efectiva que debe comprobar. Al volver a texto se retoma el estado local anterior; el resultado de una
herramienta puede afectar al enjambre cuando el huésped lo procesa como texto observable, no por acceso al oráculo.

No se identifican fases por heurísticas sobre texto. Si el driver no ofrece estas fronteras, devuelve `unsupported`
y se implementa su API antes de declarar disponible el backend. Se prueba que la instrumentación no interfiere en
la ejecución compilada ni en el lock. La caché sigue la semántica histórica del driver con cambios de fase registrados.

`run_qwenputer` aloja `S=(c,s,delta)` dentro de la llamada y lo libera en `finally`; `_resident` conserva sólo huésped,
binding y genoma. `MemoryState.after` continúa conteniendo neural/twin, nunca el enjambre. La traza referencia ambos
tipos de estado por separado. Una siguiente petición empieza con simbiontes vacíos, aunque conserve memoria documental.
La importación de códigos requiere un episodio de adaptación explícito con el mismo contrato de reset/aislamiento
del piloto; no se activa como herencia entre llamadas ordinarias ni para atravesar identidades de usuario.

La competencia se mide con el mismo manifiesto y pruebas que el Qwenputer de referencia, incluidas investigaciones
completas. Mejorar el piloto sintético no promociona automáticamente el paquete para investigar.

## 15. Entregas y criterios de aceptación

### Contratos numéricos y de ejecución para PL1–PL5

Estos ocho contratos concretan las ecuaciones y los perfiles anteriores. Las pruebas pequeñas de PL1 usan el mismo
orden, precisión y fronteras de actualización que el backend de PL4.

1. **Sitios y percepción.** El binding enumera módulos por índice ascendente de capa. En cada módulo almacena primero
   B por filas, índice local `k*d_in+i`, y después A, índice `r*d_in+j*r+k`. El mismo orden rige el código exportado,
   las máscaras y el replay. Para cada fila y token, normalizar cada vector x, h e y por separado mediante
   `max(sqrt(mean(v²)),1e-6)` con reducción FP32. Los sitios B usan x/h y sigma calculada sobre todos los valores de
   B0. Los sitios A usan h/y y sigma sobre A0. Aplicar el mismo suelo a ambas sigmas. Las tres sumas de mensajes en
   x, h e y se acumulan en FP32, con árbol de reducción fijado por el perfil reproducible. En h sumar ambos roles,
   excluir el mensaje propio y dividir por grado menos uno. En grado uno devolver cero. Un fixture rectangular con
   mensajes distintos por rol detecta intercambios de índices, contaminación entre filas y exclusiones incorrectas.

2. **Gram e invalidez en GPU.** Definir `P=dAᵀdA, X=dAᵀA0, C=A0ᵀA0, R=dB dBᵀ, Y=dB B0ᵀ, H=B0 B0ᵀ`.
   Precalcular C y H desde los blobs efectivos. En FP32 calcular `||Q||²=tr(P R)` y
   `||L||²=tr(P H)+2*tr(X Y)+tr(C R)`. En el término cruzado se suma `X[i,j]*Y[j,i]`.
   H conserva el redondeo del binding. Comparar contra materialización densa con factores asimétricos y con
   cancelación, aplicando la tolerancia de §4.3. Cada fila tiene una bandera persistente `row_invalid` de 32 bits
   con OR atómico o reducción equivalente. Comprobar finitud de entradas activas, logits, propuestas crudas y Gram
   antes de acotar o muestrear. Los tiles sustituyen contribuciones inválidas por cero para aislar el fallo. Una
   frontera entre kernels reúne las banderas antes del commit por fila. La fila afectada termina inválida, se
   enmascara en pasos posteriores y el evaluador propaga el fallo al candidato según §9.2. Probar un NaN en el
   último tile de una fila junto a una fila válida, dentro del grafo capturado.

3. **Kernel sm_86.** Para la aritmética FP32 de paridad, usar FMA FP32 o `tl.dot(input_precision="ieee")` y la
   precisión equivalente en la referencia. El perfil del huésped conserva su precisión declarada. Asignar cada
   programa a una fila/candidato y un tile de sitios. Evaluar G y después U reutilizando registros. Medir tiles
   de 64 y 128 sitios como puntos de partida, con tamaños menores si hay spills. Si el intrínseco requiere padding,
   preparar pesos derivados por candidato, con ceros en las extensiones y bias en su índice lógico original. Medir
   registros, spills, tráfico y tiempo con códigos distintos por sitio. La elección final la decide el perfil de
   la máquina. El blob canónico sigue siendo el de §8. [Precisión de Triton](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)

4. **Forward capturable.** PL2 expone un paso de un token contrastado contra el forward de referencia del checkpoint
   con plasticidad apagada. Reutilizar el forward existente si admite captura completa y paridad. Si requiere
   sincronizaciones o reasignaciones, implementar el paso con KV estática y comprobar logits, RoPE, GQA y máscaras
   antes de introducir plasticidad. En 0.5B la forma lógica de KV es `[24,2,B,2,T,64]` con T suficiente para prompt
   más continuación. Posición y longitud válida viven en GPU **por fila**. La captura incluye proyecciones con el
   estado vigente, propuestas desde el snapshot, commit, argmax, EOS y avance de filas activas. Padding y EOS
   preservan KV, posiciones y estado según §5. Comparar eager/captura con prefijos de distinta longitud, EOS
   escalonados y reset de code-carry. Medir latencia tras calentamiento. [Configuración del huésped](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json)

5. **Binding INT4 y reparto.** Obtener A0 aplicando la proyección efectiva sin bias a las r filas B0 en la precisión
   de cómputo del backend, transponer y convertir el resultado a FP32. Registrar dtype, escalas, backend y bytes
   obtenidos. La conversión final conserva el redondeo previo. Validar orientación y error con un fixture cuantizado
   pequeño frente a la proyección descuantizada de referencia, y perfilar el workspace del kernel real. En 32B probar
   inicialmente capas 0–35 en GPU 0 y 36–63 en GPU 1, con las cuatro proyecciones instrumentadas y lm_head en GPU 1.
   Medir embedding, KV, logits, estados, trazas, workspace y transferencias entre dispositivos durante cada paso.
   Ajustar el corte por memoria y tiempo con el margen de §6.2 antes de cerrar el manifiesto.

6. **Señal inicial de ES.** En `profile`, con ocho episodios fijos de entrenamiento, evaluar el centro y ocho pares
   antitéticos bajo el rollout real. Registrar por candidato la fracción de sus 32 respuestas generadas distintas
   del centro, los fitness distintos, los ocho diferenciales de rango y la norma del estimador. Un 5 % de respuestas
   cambiadas es una alerta descriptiva. Para decidir si la generación proporciona dirección manda el estimador ES.
   Si es cero, repetir sobre un segundo lote de entrenamiento prefijado. Si ambos carecen de señal, ensayar en orden
   (bias del gate, sigma) = (-2.5,.1), (-2.5,.2), con idénticos lotes y ruido base. Elegir la primera configuración
   numéricamente válida con dirección en alguno de los dos lotes. Registrar y cobrar toda la calibración, congelar
   configuración antes de las búsquedas y usar sus semillas independientes. Si ninguna produce señal, entregar
   diagnóstico de meseta antes del gasto de PL5. NLL conserva su identidad de objetivo alternativo. Durante la
   búsqueda se registran generaciones con empates y norma de actualización, incluidos los pasos debidos al momento Adam.

7. **Parser y parada.** En el perfil Qwen2.5-0.5B-Instruct congelar `stop_token_ids={151645,151643}` en generación
   y verificación. Verificar los IDs contra la revisión de cada destino. Sólo un stop **generado en una fila activa**
   termina la respuesta. El padding comparte el ID 151643 y se distingue mediante máscara/longitud. Consumir los bytes
   anteriores al primer stop según `ASCII_WS* [+-]? [0-9]+ ASCII_WS*`, con espacios 09–0D y 20 hex, mediante tabla
   de bytes real del tokenizer. Rechazar cualquier otro token especial, contenido extra, signo suelto o entrada vacía.
   CPU y GPU aplican el mismo límite int64. Para cubrir también −2⁶³, acumular en negativo, con límite inferior
   −2⁶³ para signo menos y −(2⁶³−1) para signo más. Antes de multiplicar por diez exigir
   `acc >= ceil(limite/10)` en aritmética entera y antes de restar d exigir `10*acc >= limite+d`.
   Probar extremos y vecinos fuera de rango, espacios entre tokens, padding, ambos stops y terminación por longitud.
   [Configuración de generación](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/generation_config.json)

8. **QR del binding.** Preparar una sola vez en CPU una matriz normal FP64 de forma `[d_in,r]` mediante
   NumPy Generator(PCG64), con semilla de módulo en el manifiesto. Usar QR reducida FP64 y multiplicar cada columna
   Q por −1 si su diagonal R es negativa y por +1 en otro caso. Rechazar rango deficiente o valores no finitos.
   Convertir la transpuesta a B0 FP32 contigua y comprobar `max(abs(B0 B0ᵀ-I)) < 1e-5`. Registrar semilla, versiones
   de NumPy/LAPACK y guardar B0 y A0 como blobs. Los workers y el replay consumen esos bytes. Esta preparación
   ocurre antes de la época de simulación GPU.

| Entrega | Incluye | Cierre |
| --- | --- | --- |
| PL1 · Semántica del enjambre | Grafos, c/s/delta, mensajes, generador y U de 2.288 parámetros, límites, schemas de regla/código | Fixtures de operadores generados, aprendizaje local, causalidad y replay correctos |
| PL2 · Inferencia viva | Worker Qwen, plasticidad en prompt/respuesta, soporte/consultas code-carry, reset y aislamiento | Off equivalente; un código exportado reproduce su rama en proceso limpio |
| PL3 · Motor autónomo y evolución | CLI Python, episodios/verificador GPU, rollout, ES GPU, controles, planes y checkpoints | Ejecuta sin Node/arnés; reanuda sin doble ejecución; cada candidato aprende sus propios códigos |
| PL4 · Bucle GPU y backend fusionado | Generación/consumo on-chip, aprendizaje de c fusionado, captura, trazas, paridad y perfil 3090 | `gpu_closed` comprobado; sin operadores individuales globales; memoria/tráfico/throughput medidos |
| PL5 · Piloto completo y transferencia | Tres búsquedas 0.5B y sus controles entrenados, pruebas de aprendizaje/organización, destino 32B, costes | Resultados separados de utilidad, código transportable, cooperación y transferencia; 1.5B no cierra PL5 |
| PL6 · Adaptadores | Mundo `plasticity@1`, importación de recibos, paquete Qwenputer @2 y fases del driver | Paridad con CLI nativo y aislamiento; circuito y competencia mantienen sus garantías |
| PL7 · Escala sobre huéspedes grandes | Planes `large-shadow`, reparto de cohortes y reunión de fitness, mismo motor | Caso distribuido reproducible; entrenamiento en destino etiquetado y separado de zero-shot |

Las entregas permiten avanzar de forma comprobable; no hacen opcionales el aprendizaje de c, sus operadores generados,
el estado, los mensajes, la plasticidad durante generación, el backend fusionado ni el destino grande.
Se distingue código terminado de hipótesis confirmada.
La implementación puede estar correcta y producir un resultado negativo de aprendizaje; también puede tener pendiente
una entrega por recursos, y debe decirlo.

Pruebas obligatorias:

1. Una misma regla instanciada en grafos pequeños de distinto tamaño. Relabeling consistente de nodos, pesos, estados
   y activaciones produce el mismo resultado permutado; no se exige invariancia a permutar un Transformer arbitrariamente.
2. Vecindad por extremos: mensajes excluyen al propio sitio, incluyen ambas mitades del factor cuando corresponda y
   usan estados anteriores. Un cambio de orden de tiles no cambia la semántica.
3. Controlador: dos historias con activación actual idéntica pueden producir acciones distintas por s y por c.
   Con s/delta/observaciones iguales y c diferente, un fixture no degenerado cambia sus operadores y acciones.
   Otro fixture actualiza c y conserva phi/psi bit a bit, sin autograd ni ES en el episodio. Detecta c ignorado.
4. `factor-graph` frente a su materialización densa `A_t B_t-A0 B0` en módulos rectangulares; límites y corrección
   coinciden dentro de tolerancia. No se exige equivalencia con otro enjambre colocado en sinapsis diferentes.
5. Estado vacío exactamente sin corrección, pesos base intactos; referencia FP32 con `atol=1e-5`, `rtol=1e-4` en
   fixtures de escala unitaria. Paridad de kernels con esas tolerancias de fixtures y reporte de divergencia por tick.
6. Un token futuro no altera estados/logits anteriores. Primer logit de respuesta y continuación forzada coinciden
   entre score y generate. Actualizar tras el último prompt no cambia retrospectivamente ese primer logit.
7. Misma petición aislada y en batch, A/B/A en worker residente, padding, cancelación y timeout sin contaminación.
   Score no deja su prefijo correcto en el estado que usa generate.
8. ES sobre función de óptimo conocido: signo de ascenso, empates, inválidos, momentos, proyección y restauración de
   generación parcial; evidencia privada inaccesible a búsqueda y trazas públicas.
9. Replay de enjambre sin LLM: c, operadores, mensajes y acciones recuperados, checkpoints contrastados;
   cambio de kernel/runtime distingue reejecución y no reutiliza silenciosamente otro resultado.
10. Recursos: ausencia de operadores globales por sitio y de D densa; contador de estado confirma 13 floats por sitio
    más buffers declarados. Spills, ocupación y tráfico se miden también con c distinto entre todos los individuos;
    estado destruido y reservas reconciliadas tras cada terminal.
11. Transferencia preserva `rule_id` y no ajusta semilla, rango, calendario o límites por sus resultados. La diferencia
    de cuantización se declara y tiene base pareada. Falta de recursos no se etiqueta como fracaso de la regla.
12. Qwenputer: fases explícitas, circuito sin plasticidad, memoria persistente separada, lock y suite de validez intactos.
13. Runtime autónomo: instalación/ejecución sin Node ni configuración de LLM del arnés; misma semilla/plan produce
    mismos candidatos y resultados al lanzarse desde el adaptador. Desconectar éste no interrumpe una época reservada.
14. Perfil GPU: ninguna lectura `.item()`/`.cpu()` ni callback host dependiente de un tick; verificador tensorial
    equivalente al de referencia; EOS, padding, RNG y reordenamiento de filas correctos. Generación ES resuelta en GPU.
15. Trazado: saturar anillos de transferencia fuerza contrapresión registrada sin perder datos; un buffer en copia
    no se reutiliza; crash antes del recibo durable no produce una época confirmada ni selección reconstruida falsa.
16. LoRA exportada: `UV` coincide con la intervención del tick declarado; aplicar el snapshot a una base limpia
    reproduce esa corrección y no se confunde con continuar la plasticidad dinámica.
17. Traza vieja: se puede inspeccionar/reproducir, pero no atribuir su fitness a un genoma diferente. El test usa un
    huésped pequeño donde cambiar la primera intervención cambia tokens posteriores y detecta el atajo inválido.
18. Generador: contracción factorizada y matrices M_l(c) explícitas coinciden, incluyendo biases, c cero y extremos;
    norma de cada modulación <=rho con vectores nulos y no nulos. U_psi coincide con su referencia y se rechaza NaN
    antes de aplicar clip.
19. Commit: acciones de t usan c_t; cambiar la propuesta c_(t+1) no modifica logits ni delta propuesto de ese tick.
    Los kernels in-place no leen códigos ni mensajes parcialmente actualizados. c/s permanecen en sus cotas.
20. Code-carry: borrar KV/s/delta/posiciones/estadísticas y cambiar orden de consultas no cambia una rama identificada; importar
    sólo el blob c en proceso limpio reproduce la consulta. Rechazar otro rule_id/binding/partición, valores fuera
    de rango y códigos de una consulta usados como si fueran de soporte. Cada import/reset queda en la traza.
21. Evaluador: promedio por episodio y por estrato, controles donantes, permutaciones por bloque y aislamiento de
    targets. Cambiar respuestas futuras no cambia c del soporte. Los controles no dejan estado en el finalista.
22. Contrafactuales: las máscaras de mensajes se aplican en toda rama declarada; el coste incluye reejecutar el huésped.
    Un fixture con influencia vecinal detecta una máscara ignorada, sin exigir mejora en un LLM real para pasar tests.
23. Control de memoria: s[12] y su carry de ocho canales respetan el mismo reset/aislamiento; su schema y coste no se
    confunden con el generador. Ninguna ruta del piloto sustituye silenciosamente la regla completa por este control.

El desarrollo no lanza automáticamente un piloto costoso. Los límites deben estar en su manifiesto. El informe final
entrega la regla, su linaje, recorridos del enjambre, controles, resultados y coste, aunque no haya mejora.

## 16. Consolidación y alcance

Hay dos artefactos aprendidos distintos: **la regla exterior** `(phi,psi)` y **los códigos adquiridos durante una
vida**. La primera permite instanciar individuos nuevos, incluso en otro huésped compatible. Los segundos conservan
adaptación contextual en sitios concretos; pueden exportarse y reutilizarse en episodios declarados del mismo binding.
El piloto demuestra o refuta esa reutilización mediante code-carry, sin ES sobre el código durante la vida.

Guardar c_final no equivale a convertirlo en phi/psi ni a actualizar el checkpoint. El siguiente episodio independiente
empieza desde cero. Un plan posterior que herede códigos debe declararlos como estado inicial, conservar su linaje
y evaluarlos sobre consultas nuevas; no vuelve a llamar zero-shot al conocimiento procedente de esos soportes.
La regla puede formar parte del catálogo de metapolíticas y evolucionarse desde semillas surgidas de investigación
externa. El arnés conserva sus garantías de evaluación y procedencia.

Los estados rápidos se conservan como evidencia, pero no se fusionan automáticamente en el huésped. Una fase de
consolidación en pesos base debe producir un candidato estático separado y evaluarlo. Promediar códigos no equivale
a combinar sus experiencias; promediar factores no equivale a promediar sus productos; sumar modificaciones útiles
en contextos distintos tampoco garantiza utilidad conjunta.

### 16.1. Evolución sobre instancias grandes y trayectorias a escala

El plan declara `placement: small-transfer | large-shadow`. El primero busca en pequeño y mide transferencia sin
cambiar theta. El segundo ejecuta la misma ES sobre un pool de huéspedes grandes: candidatos viven en episodios
aislados, comparten checkpoint inmutable y generan sus propias trayectorias. Ajustar phi/psi por resultados del destino
deja de ser zero-shot; aprender c mediante la regla transferida durante el episodio sigue siendo su inferencia
adaptativa. Se registran por separado ambas escalas de aprendizaje.

El pool agrupa cohortes por huésped, precisión, protocolo y verificador. Cada candidato se compara sobre los mismos
casos o una asignación balanceada fijada por el plan; no se premia a un genoma porque recibió preguntas más fáciles.
Cada lote produce recibos y fitness con su identidad. El optimizador agrega las medidas dentro de cohortes compatibles
y registra pesos si el objetivo mezcla familias. La selección no depende del orden de llegada de los workers.

Una petición real puede aportar un caso o evidencia documental para el siguiente plan. Para entrenar hace falta
una señal verificable y un estado inicial reproducible; recibir una traza de razonamiento o un «me gusta» no aporta
automáticamente un objetivo fiable. Los casos ingresados después del inicio pertenecen a una nueva versión del plan.
No se accede a tráfico externo por defecto: el operador proporciona las cohortes con las que está autorizado a trabajar.

Las épocas pueden abarcar múltiples instancias y dispositivos. Cada petición fija su `rule_id` al comenzar; una
actualización de población afecta a nuevas peticiones, no cambia el genoma a mitad de una trayectoria existente.
Lo que cambia durante ella son los códigos, sus operadores generados, fast weights, memoria e hiperparámetros locales,
conforme al procedimiento de aprendizaje fijado. Las fases de soporte y consulta están incluidas en su identidad.

Se entregan planes en sombra y exportación de reglas, códigos, estados y LoRA de contexto. Llevar una regla al
servicio de usuarios es una operación del sistema que lo sirve, con su validación; el motor evolutivo no se despliega
solo ni fusiona adaptaciones de usuarios en el checkpoint base. El servicio multiusuario completo y la consolidación
en pesos base son integraciones posteriores. Aprendizaje individual, conservación explícita de códigos dentro del
piloto, evaluación distribuida y el motor que las hace posibles sí quedan dentro de esta arquitectura.

## 17. Pendiente de rescate: reevaluación con aptitud suave y sustituto (03/12/2026)

Esta línea no fue refutada experimentalmente: se detuvo tras una única generación de integración (16 candidatos, 2
episodios con aptitud discreta empatada → gradiente ES nulo) y un piloto de relojes de 12 casos (`7/12` propio frente
a `7/12` intercambiado, `SPEC-ECOSISTEMA-PARASITOS §17.1`). Es el mismo bloqueo por empates de aptitud binaria que se
resolvió después en [SPEC-COLONIA-HUESPED](SPEC-COLONIA-HUESPED.md) (§29.4.3) con `midranks` y margen suave
`φ(m) = σ(m/τ) − σ(m₀/τ)`.

**Pendiente para evaluarla o cerrarla con rigor** (integrado como fase M4 en
[SPEC-BANCO-MEMORIA-SIMBIONTE](SPEC-BANCO-MEMORIA-SIMBIONTE.md)):
1. Sustituir la aptitud binaria 0/1 por margen suave `φ(m)` + `midranks` en el optimizador ES de `symbiont_runtime`.
2. Calibrar `eta_max` y los sesgos iniciales de compuerta en un recorte pequeño de sitios (1–2 capas) antes de escalar
   a 114 688 sitios.
3. Correr una campaña evolutiva real (≥ 30 generaciones) sobre `mem1` con el control donante de `code-carry@1` para
   decidir con datos reales si la plasticidad local aporta frente a los parásitos con canal/compuerta.
