# ConceptLM · Sustituciones en el mismo contexto

En 213 preguntas distintas de entrenamiento se sustituyó una expresión por cuatro alternativas, incluida la original. Se usaron 129 prefijos de GSM8K, 46 de ARC y 38 de CommonsenseQA. Se propusieron manualmente 12 cuartetos de supervisión débil. Por ejemplo, correct/right e incorrect/wrong. Las etiquetas representan proximidad esperada, sin garantía de intercambiabilidad en cada oración.

Se ejecutaron 852 prefijos intervenidos con el Qwen local y vLLM determinista. Para cada uno se leyó la distribución completa del siguiente token inmediatamente después de la expresión y después de forzar dos y seis tokens de la continuación original. Se verificó que el máximo de la distribución reconstruida en el último punto coincidiera con el token elegido por vLLM. Los tres emparejamientos posibles usan cada expresión una vez. Gana el de menor divergencia media Jensen–Shannon en bits entre miembros de cada par. Azar uniforme del 33,3 %.

| Tokens comunes posteriores | Acierto entre 213 | Igual longitud entre 119 | Divergencia en los pares previstos | Divergencia en los cruces |
|---|---:|---:|---:|---:|
| 0 | 68,1 % | 65,5 % | 0,2164 | 0,3378 |
| 2 | 77,9 % | 83,2 % | 0,0411 | 0,1950 |
| 6 | 82,2 % | 87,4 % | 0,0141 | 0,0874 |

El efecto absoluto se debilita mientras mejora la clasificación relativa. En higher/greater frente a lower/smaller se pasa de 3/20 a 16/20. En more than/over frente a less than/under solo se consigue 7/20 al sexto token. Aparecen usos como left over y over time. El sentido depende del contexto y algunas sustituciones rompen la gramática.

Como exploración posterior se eligió el emparejamiento más votado a seis tokens en diez ejemplos y se exigieron ocho votos de diez en cada mitad. De diez cuartetos con veinte contextos, se conservaron seis, todos alineados con los pares previstos. Son los grupos can, correct, includes, likely, necessary y therefore. Esta selección usa un umbral elegido tras ver los agregados. Requiere validación con cuartetos nuevos antes de modificar el vocabulario de forma automática.

La señal sirve como candidata para supervisar el tokenizador fuera de línea. La prueba conoce el sufijo original y mide compatibilidad local. Falta probar descubrimiento automático de candidatos, generalización y el efecto sobre el Transformer en generación autónoma. Los pesos y los codificadores existentes quedaron intactos.

Para reproducir sobre general01 usar PYTHONPATH=lib/python y ejecutar con python -B -m los módulos colony_world.tools.conceptlm_k_counter en WSL con vLLM y colony_world.tools.conceptlm_k_counter_eval en el entorno local, ambos con --name general01.

[Mediciones](runs/spiral-graph/state_traffic_01/predictor/general01/counter.json) · [Evaluación](runs/spiral-graph/state_traffic_01/predictor/general01/counter_eval.json) · [Código](lib/python/colony_world/tools/conceptlm_k_counter.py)
