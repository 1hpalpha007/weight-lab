# One local math comparison

Problem: solve `3x + 7 = 22`. Reference: `x = 5`.

| Model | Final answer | Correct | Generated tokens | Observed generation time |
|---|---|---|---:|---:|
| Original Qwen3.5-0.8B | 5 | Yes | 1,494 | 237.3 s |
| Published edited Qwen3.5-0.8B | 5 | Yes | 926 | 124.6 s |

The edited model used 38.0% fewer tokens. Both finished normally.
There is no accuracy difference on this one problem. Token counts include thinking;
wall times are from a single sequential Mac run and are not a general latency benchmark.

Settings: thinking on, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5,
seed 0, maximum 4,096 tokens per arm. The reference was not part of the model prompt.
Weights match the authors' published edit hashes. MLX inference differs from their
vLLM/CUDA runtime. Raw traces: `original-replication-20261107-185026/traces.jsonl`.
