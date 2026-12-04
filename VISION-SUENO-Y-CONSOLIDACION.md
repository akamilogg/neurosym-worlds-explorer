# VISIÓN · Colonias simbiontes y fase de sueño

Estado (04/12/2026): **visión del usuario, documentada para alinear la línea de parásitos y colonias.** No es una
spec: cada prueba que se propone en §6 necesita la suya antes de tocar código.

Continúa [SPEC-ECOSISTEMA-PARASITOS](SPEC-ECOSISTEMA-PARASITOS.md) §1,
[SPEC-COLONIA-HUESPED](SPEC-COLONIA-HUESPED.md) §1 y §30 y
[SPEC-PARASITOS-COMPOSICION](SPEC-PARASITOS-COMPOSICION.md) §13 y §16.

## 1. La visión desde la causa: colonias que controlan a su huésped

**El usuario (04/12/2026):**
- Las colonias evolucionan con sus propias conexiones y su propia economía.
- Crecen sobre el sustrato de los pesos de un LLM.
- Hacen simbiosis con él para "controlar", a través de su propia red, a ese huésped congelado y obtener más recompensa.
- Se adaptan a la tarea a la que se expone el huésped.
- Así optimizan de forma evolutiva una política de recompensa que ya está presente en los pesos del huésped.

**Lo que ya estaba escrito:**

| fecha | dónde | qué decía |
|---|---|---|
| 26/11 | ECOSISTEMA §1 | Población que vive dentro de un LLM congelado: perturba sus activaciones y su única energía es el veredicto del mundo. Las estructuras que sobreviven producen respuestas correctas "junto al conocimiento del modelo". El ciclo es vivir → congelar → trazar → **reentrenar el huésped** → volver |
| 30/11 | COLONIA-HUESPED §1 | Colonias interconectadas, con núcleos en parte especializados y capaces de interpretar señales. Mantienen conexiones cuando les sale a cuenta, porque para la tarea del huésped le aportan conexiones, refuerzan las que tiene o crean atajos |
| 01/12 | COLONIA-HUESPED §30 | Especialización hacia delante de un LLM congelado: genomas compactos, la señal viene de un verificador. Lo que se encontró fue sobre todo un calibrador del sesgo de posición de Qwen, es decir, capacidad que Qwen ya tenía y que no expresaba |

**Confirmación:** la visión de hoy coincide con la planteada. Precisa dos cosas que no estaban escritas así:
1. **"Controlar".** Antes se decía "aportar conexiones". Controlar subraya que la colonia es la que decide, con su propia
   red, cómo se expresa el huésped.
2. **"Una política ya presente en los pesos".** Antes estaba implícito ("junto al conocimiento del modelo", §30.9).
   Ahora es explícito: la colonia no enseña al huésped nada que no sepa, sino que selecciona qué parte de lo que sabe
   se expresa ante cada tarea.

Lo medido hasta hoy es compatible con esta lectura:
- C1 (§28.6) apunta a que se puede ayudar.
- El calibrador de §30.9 corrige un sesgo, no añade un saber.
- Las tablas de COMPOSICION se ganan en preguntas que Qwen tenía cerca del margen.

## 2. La visión desde el efecto: la fase de sueño

**El usuario (04/12/2026):**
- Durante el día el cerebro trabaja con sus sinapsis más o menos congeladas.
- Durante el sueño hay muchísima más actividad, presuntamente más caótica, sobre un repaso de lo vivido.
- Ese repaso ocurre en una simulación que aproxima al cerebro real. Quizá por eso no se recrean con precisión las
  caras y hay detalles ocluidos.
- Algunas de las conexiones nuevas que aparecen durante el sueño salen tan reforzadas que acaban siendo sinapsis.

Lo que hacemos tiene ese aspecto. Los parásitos son redes que, mientras se repasan tareas sobre una aproximación del
modelo real (el sustituto), crean conexiones nuevas. Las que la selección refuerza se congelan y pasan a formar parte del
huésped con el que se trabaja después.

Las dos visiones no compiten:
- §1 describe **el mecanismo**: evolución, economía y colonias.
- §2 describe **la función**: una fase fuera de línea, separada del uso, en la que se crean conexiones y se consolidan
  las que funcionan.
- La ecología es el cómo del sueño.

## 3. Correspondencias

| cerebro | aquí | estado |
|---|---|---|
| Día: sinapsis estables, el cerebro actúa | Qwen con sus poblaciones congeladas responde a tareas; nada cambia | hecho |
| Sueño: repaso de lo vivido, comprimido en el tiempo | Las poblaciones viven sobre el sustituto lineal repasando preguntas: 2.000 ticks en 2–4 minutos y 24 mundos a la vez (§16) | hecho |
| El sueño simula de forma imperfecta: caras imprecisas, detalles ocluidos | El sustituto ve el 75–82 % de los daños reales y se rompe con escrituras grandes: f = 2 da +37 en el sustituto y +9 en exacto (§16.9) | medido |
| Actividad abundante y caótica | Mutación, nacimientos y muertes, muchos mundos en paralelo | hecho |
| Sólo algunas conexiones se refuerzan y sobreviven | Crédito por influencia y selección: sólo persiste quien cambia veredictos a mejor | hecho |
| Lo reforzado se vuelve sinapsis | Una población seleccionada se congela y pasa a ser un desplazamiento fijo del huésped. La siguiente noche se sueña encima: el sustituto fijo más A congelada equivale al huésped trazado (§16.9) | hecho |
| Repasar lo antiguo junto a lo nuevo protege lo antiguo | Sin ensayo de las tareas de A, B cancela parte de su ganancia (§13: 11 de 39 en las tablas; ensayar le cuesta 0 a C) | medido |
| Renormalización homeostática durante el sueño | Proyección de la escritura a norma ≤ 1 por capa. La región de confianza del sustituto está en norma ~1–1,4 | en parte |
| Por la mañana se comprueba en el mundo real | El juez exacto, generación libre en 700 preguntas reservadas | hecho |

## 4. Lo que la neurociencia y el aprendizaje automático añaden

Las referencias están citadas de memoria y no se han comprobado contra la fuente.

1. **Repaso.** En el sueño NREM, el hipocampo repite, comprimidas en el tiempo, secuencias vividas durante el día
   (Wilson y McNaughton, 1994).
2. **Sistemas de aprendizaje complementarios** (McClelland, McNaughton y O'Reilly, 1995).
   - Un almacén rápido y aparte, el hipocampo, aprende lo nuevo sin interferir.
   - El córtex, lento, lo integra después mediante un repaso intercalado con lo antiguo.
   - Sin intercalar, aparece el olvido catastrófico.
   - Aquí, **las colonias son el almacén rápido y aparte**, los pesos de Qwen son el córtex lento, y el ensayo de §13 es
     el intercalado.
3. **Homeostasis sináptica** (Tononi y Cirelli). La vigilia potencia y el sueño rebaja globalmente. Lo fuerte sobrevive
   a la rebaja y lo débil se poda. Es la misma idea que el presupuesto de norma de las escrituras.
4. **Sinapsis nuevas tras el aprendizaje.** El sueño favorece que se formen espinas dendríticas específicas de lo
   aprendido (Yang et al., 2014). El sueño REM poda unas y mantiene otras (Li et al., 2017). Es, casi literalmente,
   "algunas conexiones salen reforzadas y se vuelven sinapsis".
5. **El cerebro sobreajustado** (Hoel, 2021). Los sueños serían simulaciones ruidosas y escasas cuya función es evitar
   el sobreajuste a lo vivido. Según esto, la imprecisión del sueño sería una virtud y no un defecto.
6. **Entrenar dentro del sueño** (Sutton, Dyna, 1990; Ha y Schmidhuber, *World Models*, 2018; Dreamer).
   - Es el problema que medimos en §16.9: un agente entrenado en un modelo aprendido explota sus errores.
   - Ha y Schmidhuber lo frenan haciendo el sueño más ruidoso (temperatura).
   - Los métodos basados en modelo lo frenan con repasos cortos y regiones de confianza.
   - Aquí la región de confianza es la norma de la escritura.
7. **Vigilia-sueño** (Hinton et al., 1995) y **repaso generativo** en aprendizaje continuo (Shin et al., 2017). En
   éste, el repaso no reproduce datos guardados: los genera el propio modelo.

## 5. Dónde no encaja

1. **Qué se repasa.** El cerebro repasa lo vivido, elegido por recompensa y novedad. Aquí se repasa una lista fija de
   preguntas, no las que el huésped vivió ese día ni las que falló.
2. **El sueño es generativo.** El cerebro fabrica el contenido del sueño. El sustituto sólo recalcula, de forma lineal,
   la respuesta a preguntas reales.
3. **La sinapsis nueva no es un peso.** Lo consolidado es una población congelada que escribe sobre Qwen, una prótesis
   externa. En el cerebro, lo consolidado termina en el córtex.
   - El ciclo original de ECOSISTEMA §1 tenía ese paso: reentrenar el huésped con las trazas de la población.
   - SPEC-EDICION-PESOS también lo permitiría.
   - Hoy la línea mejora a Qwen **sin tocar sus pesos**, así que consolidar en pesos sería una decisión aparte.
4. **El día no aprende nada.** En el cerebro, el hipocampo aprende rápido durante la vigilia. Aquí, de día todo está
   congelado.
5. **El sueño del cerebro usa el cerebro actual.** Su modelo siempre está al día. El sustituto fijo es el Qwen de la
   primera noche: vale mientras la norma acumulada siga dentro de la región de confianza. Al salir de ella toca
   relinealizar, es decir, trazar de nuevo.

## 6. Qué sugiere probar

Las pruebas van ordenadas por cercanía a lo que ya existe. Cada una necesita su spec.

1. **Noches sucesivas como protocolo de composición** ([SPEC-NOCHES-SUCESIVAS](SPEC-NOCHES-SUCESIVAS.md)).
   - Es el siguiente paso pendiente: una segunda familia de tareas con margen de mejora.
   - Cada noche:
     1. se repasan las tareas de ese día, intercaladas con las de días anteriores;
     2. se congela la población ganadora como un desplazamiento más;
     3. por la mañana pasa el juez exacto.
   - Se mide si cada día suma sin borrar los anteriores, y cuánto ensayo hace falta.
   - Todo corre sobre el sustituto fijo (§16.9).
2. **Rebaja homeostática al final de cada noche.** Cada población apilada añade norma: con dos, la norma ya es 1,41.
   - Se reescala la pila para mantenerla dentro de la región de confianza.
   - Se compara con no reescalar a lo largo de varias noches.
   - Predicción: sin rebaja, el sustituto y el juez divergen al apilar.
3. **Repaso priorizado.** Se repasan más las preguntas que el huésped falló o tuvo cerca del margen durante el día. Es
   barato, porque los veredictos sólo cambian cerca del margen.
4. **Sueño ruidoso.** Se añade ruido al margen o a G durante la noche (Hoel; Ha y Schmidhuber) y se comprueba si la
   ganancia exacta aguanta mejor con escrituras grandes. Es el arreglo directo del fallo de f = 2.
5. **Consolidación en pesos, más adelante y opcional.** Se destila la pila en Qwen (LoRA o SFT sobre las trazas) y se
   vacía el almacén rápido, como el hipocampo tras consolidar. Cambia el principio de "Qwen congelado", así que sólo
   procede si el usuario lo decide.

## 7. Referencias (de memoria, sin comprobar)

- Wilson, M. A. y McNaughton, B. L. (1994). Reactivation of hippocampal ensemble memories during sleep. *Science*.
- McClelland, J. L., McNaughton, B. L. y O'Reilly, R. C. (1995). Why there are complementary learning systems in the
  hippocampus and neocortex. *Psychological Review*.
- Tononi, G. y Cirelli, C. (2014). Sleep and the price of plasticity. *Neuron*.
- Yang, G. et al. (2014). Sleep promotes branch-specific formation of dendritic spines after learning. *Science*.
- Li, W. et al. (2017). REM sleep selectively prunes and maintains new synapses in development and learning.
  *Nature Neuroscience*.
- Hoel, E. (2021). The overfitted brain: dreams evolved to assist generalization. *Patterns*.
- Sutton, R. S. (1990). Integrated architectures for learning, planning, and reacting (Dyna).
- Hinton, G. E. et al. (1995). The wake-sleep algorithm for unsupervised neural networks. *Science*.
- Ha, D. y Schmidhuber, J. (2018). World Models.
- Shin, H. et al. (2017). Continual learning with deep generative replay. *NeurIPS*.
