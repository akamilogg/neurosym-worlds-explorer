# Determinismo de los estados internos con vLLM

**Resultado.** La instalación de WSL con vLLM 0.14.1, PyTorch 2.9.1+cu128 y RTX 4060 Laptop (8.9) pasa el piloto de invariancia con Qwen2ForCausalLM local BF16. Se mantuvieron las versiones del entorno. La [documentación de invariancia de lotes](https://docs.vllm.ai/en/stable/features/batch_invariance/) identifica la opción como beta. Las [garantías de reproducibilidad](https://docs.vllm.ai/en/stable/usage/reproducibility/) se limitan a la misma versión y hardware.

Se comparó cada solicitud contra su propia ejecución dentro de un lote de 16. Para el control se desactivó solo la invariancia. En ambos procesos se usaron FlashAttention, modo eager, un único proceso, temperatura cero, semilla 103, caché de prefijos desactivada y procesamiento en bloques habilitado con suficiente presupuesto para un único prefill. Se verificó el orden de tokens consumidos. Los textos se representaron con los identificadores de entrada de scale02, sin retokenizar.

| Prueba | Tokens iguales sin invariancia | Estados iguales sin invariancia | Tokens iguales con invariancia | Estados iguales con invariancia |
|---|---:|---:|---:|---:|
| Repetir 16 | 16/16 | 16/16 | 16/16 | 16/16 |
| Invertir 16 | 16/16 | 16/16 | 16/16 | 16/16 |
| Dividir en lotes de 4 | 12/16 | 0/16 | 16/16 | 16/16 |
| Procesar individualmente las cuatro primeras | 3/4 | 0/4 | 4/4 | 4/4 |

Cada ejecución produjo 97 tokens greedy forzando longitud fija. Se capturó el estado tras el enunciado y tras los primeros 96 tokens. Se reconstruyeron los residuales de entrada a la capa 26 y de salida antes de normalizar sumando los dos términos del residual de Qwen. Se capturaron K y V de cada posición justo a la entrada de la atención, con K después de RoPE. Total de 17.408 coordenadas por posición. La comparación de estados se hace sobre los bits BF16 hasta el último prefijo idéntico. Se cuentan comparaciones repetidas de 16 preguntas, no 52 preguntas distintas.

Una primera prueba con prefill en bloques desactivado dio los mismos tokens y estados en un proceso aparte. Se mantuvo la opción habilitada en el script final por la advertencia de compatibilidad de vLLM. El piloto no cubre servidor concurrente, prefill realmente fragmentado, CUDA Graphs, otras GPU, versiones ni secuencias más largas.

## Consecuencia para los datos anteriores

Solo 8 de 16 prefijos de 96 tokens coincidieron con el motor PyTorch de capacity01. En esos ocho casos los ocho últimos estados presentaron errores relativos conjuntos del 1,00 % en capa 26, 1,62 % en el residual de salida y 0,15 % en KV respecto al motor anterior. Esta comparación cambia motor y tamaño de lote conjuntamente. No permite asignar el origen de cada diferencia. La prueba anterior con ocho continuaciones a temperatura 0,75 variaba las semillas deliberadamente. Su varianza no mide ruido numérico.

Mantener separado el tráfico por motor, versión, hardware y parámetros. Usar un proceso dedicado para el capturador porque el modo invariante modifica operaciones de PyTorch. Validar de nuevo al cambiar el entorno. Los datos antiguos y los pesos de la GRU se conservaron. No se ha migrado la captura masiva ni repetido el entrenamiento.

## Reproducción

En WSL, entorno del proyecto, desde la raíz. Usar nombres nuevos. Cada invocación inicia su propio proceso.

```bash
export PYTHONPATH=lib/python OMP_NUM_THREADS=3
python -B -m colony_world.tools.vector_vllm_audit --name audit_a --mode invariant
python -B -m colony_world.tools.vector_vllm_audit --name audit_b --mode invariant
python -B -m colony_world.tools.vector_vllm_audit --name audit_b --mode default
python -B -m colony_world.tools.vector_vllm_check --name audit_b --previous audit_a
```

[Captura y auditoría](lib/python/colony_world/tools/vector_vllm_audit.py) · [Comparador](lib/python/colony_world/tools/vector_vllm_check.py) · [Resultados locales](runs/spiral-graph/state_traffic_01/predictor/determinism02/comparison.json)
