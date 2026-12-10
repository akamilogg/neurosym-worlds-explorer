## Accuracy per configuration: HF reference vs vLLM + plugin (same tokens, same routes)

| config | engine | linear_cot (n=150) | arc_challenge (n=150) | gsm8k (n=150) | C (n=250) | AVG | time s |
|---|---|---|---|---|---|---|---|
| base | HF | 78.67 | 74.67 | 38.00 | 100.00 | 72.83 | 32.3 |
| base | vLLM | 79.33 | 74.67 | 41.33 | 100.00 | 73.83 | 7.8 |
| shared_stack | HF | 85.33 | 72.00 | 38.67 | 100.00 | 74.00 | 121.4 |
| shared_stack | vLLM | 85.33 | 74.67 | 40.00 | 100.00 | 75.00 | 50.0 |
| oracle | HF | 86.00 | 74.67 | 41.33 | 100.00 | 75.50 | 84.6 |
| oracle | vLLM | 86.00 | 74.00 | 38.67 | 100.00 | 74.67 | 59.6 |
| router_a | HF | 86.00 | 74.67 | 42.00 | 100.00 | 75.67 | 93.7 |
| router_a | vLLM | 85.33 | 74.00 | 39.33 | 100.00 | 74.67 | 60.3 |
| router_b | HF | 86.00 | 76.00 | 41.33 | 100.00 | 75.83 | 110.2 |
| router_b | vLLM | 86.00 | 76.00 | 40.00 | 100.00 | 75.50 | 61.1 |

## HF vs vLLM, paired (McNemar exact; +only HF / -only vLLM; identical text %)

| config | linear_cot | arc_challenge | gsm8k | C | all |
|---|---|---|---|---|---|
| base | +1/-2 p=1 · 93% | +1/-1 p=1 · 92% | +1/-6 p=0.12 · 75% | +0/-0 p=1 · 100% | +3/-9 p=0.15 · 91% |
| shared_stack | +2/-2 p=1 · 92% | +0/-4 p=0.12 · 93% | +4/-6 p=0.75 · 60% | +0/-0 p=1 · 100% | +6/-12 p=0.24 · 88% |
| oracle | +2/-2 p=1 · 89% | +1/-0 p=1 · 94% | +5/-1 p=0.22 · 60% | +0/-0 p=1 · 100% | +8/-3 p=0.23 · 88% |
| router_a | +3/-2 p=1 · 89% | +1/-0 p=1 · 95% | +5/-1 p=0.22 · 59% | +0/-0 p=1 · 100% | +9/-3 p=0.15 · 88% |
| router_b | +3/-3 p=1 · 91% | +0/-0 p=1 · 94% | +4/-2 p=0.69 · 63% | +0/-0 p=1 · 100% | +7/-5 p=0.77 · 89% |

## Each configuration vs base, both inside vLLM (McNemar exact; +only config / -only base)

| config | linear_cot | arc_challenge | gsm8k | C | all |
|---|---|---|---|---|---|
| shared_stack | 85.33 vs 79.33 (+10/-1, p=0.012) | 74.67 vs 74.67 (+2/-2, p=1) | 40.00 vs 41.33 (+7/-9, p=0.8) | 100.00 vs 100.00 (+0/-0, p=1) | 78.57 vs 77.57 (+19/-12, p=0.28) |
| oracle | 86.00 vs 79.33 (+10/-0, p=0.002) | 74.00 vs 74.67 (+0/-1, p=1) | 38.67 vs 41.33 (+6/-10, p=0.45) | 100.00 vs 100.00 (+0/-0, p=1) | 78.29 vs 77.57 (+16/-11, p=0.44) |
| router_a | 85.33 vs 79.33 (+10/-1, p=0.012) | 74.00 vs 74.67 (+0/-1, p=1) | 39.33 vs 41.33 (+6/-9, p=0.61) | 100.00 vs 100.00 (+0/-0, p=1) | 78.29 vs 77.57 (+16/-11, p=0.44) |
| router_b | 86.00 vs 79.33 (+11/-1, p=0.0063) | 76.00 vs 74.67 (+3/-1, p=0.62) | 40.00 vs 41.33 (+7/-9, p=0.8) | 100.00 vs 100.00 (+0/-0, p=1) | 79.00 vs 77.57 (+21/-11, p=0.11) |

## Routing (decided once in the HF phase; replayed in vLLM)

- **router_a**: route_acc 99.0% · p50 0.88 ms · p95 1.31 ms · confusion {"linear_cot": {"linear_cot_q15": 150}, "arc_challenge": {"__clean_host__": 150}, "gsm8k": {"gsm8k_q15": 143, "__clean_host__": 7}, "C": {"__clean_host__": 250}}
- **router_b**: route_acc 70.9% · p50 25.75 ms · p95 52.48 ms · confusion {"linear_cot": {"linear_cot_q15": 150}, "arc_challenge": {"__clean_host__": 97, "gsm8k_q15": 51, "linear_cot_q15": 2}, "gsm8k": {"gsm8k_q15": 150}, "C": {"__clean_host__": 99, "linear_cot_q15": 51, "gsm8k_q15": 100}}

## Zero harm without a colony: vanilla vLLM vs vLLM + plugin (base config)

- identical text 93.3% · accuracy 77.00 vs 77.57 (+4/-8, p=0.39) · throughput 1902.9 vs 1890.8 tok/s

## Throughput in vLLM (all requests of a configuration in flight, concurrency window)

- base: 1890.8 tok/s (7.8 s)
- shared_stack: 307.0 tok/s (50.0 s)
- oracle: 267.4 tok/s (59.6 s)
- router_a: 265.2 tok/s (60.3 s)
- router_b: 263.0 tok/s (61.1 s)
