# Qwen Weight Lab

A hackathon investigation of direct, gradient-free weight editing with Qwen3-0.6B on Apple Silicon.

**Status: baseline experiments. No successful weight edit has been demonstrated.**
This adapts [Weight-Space Programming, Experiment 8](https://rikiyat.github.io/blog/weight-space-programming/), which uses a different model, Qwen3.5-0.8B. Its patch cannot be copied directly to this checkpoint.

## Results so far

| Experiment | Result |
|---|---|
| First 12 GSM8K training questions, thinking on, seed 42, 2,048-token cap | 9/12 correct; two cap hits |
| Exact repetition detector | No consecutive identical 32-token triples |
| Apple-native runtime | Approximately 56–65 generated tokens/second |

These are small practice diagnostics, **not GSM8K test accuracy**. One completed wrong answer dropped a factor of two. An overtime-pay answer reconsidered the same issue repeatedly; a longer run eventually finished incorrectly at 3,344 tokens. Persistent looping and a causal weight defect are not established. The longer confirmation run is ongoing and is intentionally excluded from this snapshot.

The initial synthetic pilot exposed a scorer issue: correct answers echoed a literal placeholder or used boxed notation. The current scorer accepts both explicit formats and excludes unfinished thinking from final answers.

## Reproduce on Apple Silicon

Requires Python 3.11 and network access for packages and the checkpoint. The lock file targets this Mac experiment, not cross-platform deployment.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r outputs/requirements-lock.txt
python outputs/download_model.py
python outputs/prepare_data.py
python outputs/baseline_mlx.py --dataset gsm8k --limit 12 --max-tokens 2048
```

To investigate the overtime case with a longer token budget:

```sh
python outputs/baseline_mlx.py --dataset gsm8k --offset 9 --limit 1 --max-tokens 8192
```

For the small, selected harder algebra practice set:

```sh
python outputs/baseline_mlx.py --dataset math --limit 7 --max-tokens 4096
```

The algebra subset selects integer-answer Level 4/5 questions without diagrams from the first 30 algebra training rows. This biased selection is a diagnostic, not the MATH benchmark.

Downloads and caches live in ignored `work/`. Runs save metadata, dataset hashes, answer traces, and an incrementally updated summary under `outputs/mlx-*`. Baseline checkpoint weights are never overwritten.

## Model identity

- `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- 596,049,920 parameters; 311 BF16 tensors.
- Safetensors SHA-256: `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`.
- MLX loads the original unquantized checkpoint. No fine-tuning or gradient computation.
- CPU/PyTorch and MLX samples are not identical; compare candidate edits and their controls in the same runtime.

## Next experiments

1. Confirm repeatable failures with longer budgets and multiple seeds.
2. Inspect relevant components and document a falsifiable edit hypothesis.
3. Test reversible edits against unchanged weights, matched random edits, and inference-setting controls.
4. Evaluate on held-out questions unavailable during edit selection.

## Sources

- [Original research write-up](https://rikiyat.github.io/blog/weight-space-programming/)
- [Qwen model and license](https://huggingface.co/Qwen/Qwen3-0.6B)
- [GSM8K data](https://github.com/openai/grade-school-math)
- [MATH dataset mirror](https://huggingface.co/datasets/EleutherAI/hendrycks_math)
- [MLX LM](https://github.com/ml-explore/mlx-lm)
- [REA](https://github.com/morluto/rea): used separately through its CLI to inspect checkpoint declarations and verify the full-file hash. Inference uses MLX/PyTorch, not REA.

Model weights and training datasets are downloaded from their sources; they are not bundled. Consult their respective licenses. A live demo and presentation are planned deliverables and are not implemented in this snapshot.
