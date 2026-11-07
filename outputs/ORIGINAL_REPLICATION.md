# Replication of the released Experiment 8 edit

We switched from exploratory Qwen3-0.6B edits to reconstructing the authors'
actual Qwen3.5-0.8B edit. These are separate experiments.

## Verified

- Authors' repository: https://github.com/RikiyaT/lm_understand-logs
- Logs commit: `4d09ba6d6a7e891dd8063974dfe81b3d78e3494f`.
- Base: `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`.
- Published p50c sparse edit was rebuilt with the authors' unchanged apply_edit.py.
- Both original and reconstructed tensor hashes match the authors' manifest.
- Both reconstructed tensors are also hash-verified after loading into MLX.
- Downloaded model and authors' text-only chat templates are byte-identical.

| Tensor | Reconstructed BF16 SHA-256 |
|---|---|
| Layer 15 MLP down_proj | `82e2d733ea64feaeb4af93a1e065641d3df98b494a8b7576ef2f52e90fe2ee53` |
| Layer 19 MLP down_proj | `8ef3c61bc36af113ad58e89dbb0a4a14dcba5a45cb750c15ab515c82ddd12eb2` |

The patch touches 131,072 positions; **130,188 values actually differ after BF16
rounding**. It is the published patch, not a new edit discovered by our editor.

## Run locally

Use a separate Python 3.11 environment so the earlier experiments remain intact:

```sh
python3.11 -m venv work/replication-venv
work/replication-venv/bin/pip install -r outputs/replication-requirements-lock.txt
work/replication-venv/bin/python outputs/setup_original_replication.py
work/replication-venv/bin/python outputs/reproduce_original.py --limit 1 --samples 1 --max-tokens 32768
```

The smoke test uses the first released GSM8K practice question, fixed in advance,
with thinking on, the original boxed-answer prompt, temperature 0.6, top-p 0.95,
top-k 20, presence penalty 1.5 and seed 0. Presence penalty covers generated
tokens, not prompt tokens, over the full output history. Sampling applies
temperature before top-k/top-p truncation. The edited arm runs first; each arm
starts from the same seed. Original disk weights remain untouched.

Grading retains the authors' extraction and math-verify 0.9.0 functions. An
unavailable import for unrelated mcqa loop statistics is omitted by the adapter;
the grading function bodies are unchanged. The smoke is a practice comparison,
not a public benchmark accuracy score. A 32-token plumbing check completed and
was intentionally too short to assess correctness.

## Exactness boundary

**Exact:** source commit, base revision, patch values, reconstructed edited-tensor
hashes, chat template, prompt, intended sampling parameters and grading logic.

**Different:** inference runs with MLX on this Mac rather than vLLM/CUDA. Kernel
arithmetic, RNG and engine implementation can produce different samples. The
small local smoke uses one practice problem/sample; the original evaluated
MATH-500 with four samples per problem and GSM8K test with two, plus six other
benchmarks. We have not reproduced those scores locally.

**Not performed:** rediscovering the patch with the original 50-pass editor
search. The released search used gpt-6-astra at max effort, a persistent CPU
Python kernel and restricted forward tools, up to 300 code runs, and batched
feedback. It took 20.3 hours in the authors' logs. Replaying its released edit
does not demonstrate that a new editor independently discovered the same fix.

The original evaluation and prompt are retained under work/original-replication
for a CUDA/vLLM replication. Their evaluate.py has imports/paths from the
authors' private weightenv package; it is reference source, not a drop-in script
in this repository. A full CUDA evaluation remains outstanding.

## Prepared CUDA evaluation

The standalone adapter uses the same prompt and original grading functions,
with four samples per MATH-500 problem and two per GSM8K test problem. It records
the dataset revision, prompts hash, dependency versions and full generations.
It has been syntax/CLI checked here, but CUDA execution has not been tested.

On a Linux/NVIDIA host with this repository:

```sh
python3.11 -m venv work/cuda-venv
work/cuda-venv/bin/pip install -r outputs/replication-cuda-requirements.txt
work/cuda-venv/bin/python outputs/setup_original_replication.py
work/cuda-venv/bin/python outputs/build_original_checkpoint.py
work/cuda-venv/bin/python outputs/benchmark_original_vllm.py --dataset math500 --out outputs/math500-replication
work/cuda-venv/bin/python outputs/benchmark_original_vllm.py --dataset gsm8k --out outputs/gsm8k-replication
```

The base and edited checkpoints run sequentially in separate processes. An
optional `--limit` creates an explicitly labeled smoke subset. Omit it for the
full benchmark. The GPU runner uses the full public model's text path, as in
the released checkpoint's independent reproduction; the authors used a text-only
export with matching language tensors. Matching a published score exactly is
not guaranteed even with matched settings.

## Attribution

Takehi, Teoh, Zhang and Khattab (2026),
https://rikiyat.github.io/blog/weight-space-programming/ .
Authors' scripts are MIT; logs and released edit data are CC BY 4.0. Third-party
datasets retain their own licenses. Qwen model weights are Apache 2.0.

## Local comparison completed

The first released GSM8K practice question was answered correctly by both arms:
base 3,199 tokens, edited 1,850 tokens (42.2% fewer). Neither hit the 32,768 cap.
This demonstrates completion efficiency on one question, not an accuracy gain.

The next local smoke uses the first three released MATH training questions,
chosen in advance, one sample each. Each question runs edited then base with
the published 32,768-token cap. The run has a three-hour wall-time budget and
saves partial output without grading it as complete if the budget expires.
No Hugging Face paid job is being submitted.

```sh
work/replication-venv/bin/python outputs/reproduce_original.py --dataset math --limit 3 --samples 1 --max-tokens 32768 --wall-minutes 180
```
