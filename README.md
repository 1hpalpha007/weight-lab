## Working local demo

Start `./outputs/demo-app/start.command`, then open http://127.0.0.1:8765.
Recorded comparisons, real local inference, streaming token counts, cancellation
and JSON export are implemented. See [demo guide](outputs/demo-app/README.md).
The original checkpoint is never overwritten.

> **Current direction:** reproduce the authors' released Qwen3.5-0.8B patch.
> Our earlier Qwen3-0.6B search remains below as a separate, unsuccessful adaptation.
> Both reconstructed edited tensor hashes match the original release. The edited
> model solved the first fixed practice question in 1,850 tokens; the paired
> base model also answered correctly in 3,199 tokens. This is not a benchmark accuracy claim.
> See [original replication](outputs/ORIGINAL_REPLICATION.md).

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

These are small practice diagnostics, **not GSM8K test accuracy**. One completed wrong answer dropped a factor of two. An overtime-pay answer reconsidered the same issue repeatedly; a longer run eventually finished incorrectly at 3,344 tokens. Persistent looping and a causal weight defect are not established. The longer confirmation run is complete and included: one of the three diagnostic answers still hit the 8,192-token cap.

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

Model weights and training datasets are downloaded from their sources; they are not bundled. Consult their respective licenses. A streaming terminal comparison demo is implemented. A presentation is maintained separately in the live document viewer.

## First edit experiment — rejected

A direction derived from reconsideration-token readout vectors was removed from
64 selected down-projection columns in each of layers 19 and 20 (zero-based).
127,916 BF16 values changed, about 0.02146% of model parameters. Unselected columns
were verified unchanged; the original checkpoint stays untouched. This direction
was an unvalidated hypothesis, not an identified causal loop feature.

| Three diagnostic practice questions, seed 42, 2,048-token cap | Correct | Cap hits |
|---|---:|---:|
| Untouched | 1/3 | 2/3 |
| Reflection-direction edit | 0/3 | 3/3 |
| Random-direction control | 0/3 | 2/3 |

Both edits are rejected. Random edits use the same selected columns and match
the proposed edit norm per layer before BF16 rounding. No held-out improvement
has been demonstrated. Patch metadata is included; binary patch weights are
regenerated by the scripts rather than bundled.

Run the real streaming demo (an unsuccessful edit may be shown):

```sh
python outputs/demo.py --case 11 --max-tokens 2048
```

The demo was verified end to end on training row 0: both models answered correctly.
That plumbing check is not evidence of improvement. Diagnostic row 11 remains
a documented failure case.

Reproduce the exploratory edit and its random control:

```sh
python outputs/baseline_mlx.py --dataset gsm8k --offset 9 --limit 3 --max-tokens 2048 --edit projection
python outputs/baseline_mlx.py --dataset gsm8k --offset 9 --limit 3 --max-tokens 2048 --edit random
```

The non-thinking inference-setting control on the same three questions scored
1/3 with zero cap hits and 224–389 tokens per answer. It solved the shoe question
but failed the other two. This uses the respective recommended sampling settings
(mode and sampling recipe change together), and is not a general improvement claim.

## General LLM as the editor

The new controller uses an authenticated Codex CLI to search actual model code,
inspect real sampled weights and failure traces, and author its own Python
weight transformations. This is a bounded repeated search, not a predefined
sequence of projection edits. The target model stays local.

```sh
python outputs/test_agent_harness.py
python outputs/agent_loop.py --iterations 3
```

See [controller protocol](outputs/AGENT_LOOP.md). Seven local invariant tests
pass. The first independent LLM-authored candidate attenuates eight MLP neurons
by 5%; its accuracy is under evaluation, not an established gain. Failed or tied
candidates are discarded; higher discovery accuracy is followed by a separate
validation check. No permanent scheduling or background service is installed.

Runtime correction: the execution host reports an Apple M3 with **8 GB** RAM,
not the 16 GB initially supplied. The evaluator now materializes weight arrays
lazily and GPU jobs run sequentially. `activation_probe.py` adds observational
MLP evidence for the next LLM search round; it does not establish causality.

### First completed general-LLM search

Codex searched the actual source and analyzed raw sampled weights with NumPy.
It proposed three transformations independently. Results on the same 12 practice
questions: **5/12**, **8/12**, and **8/11 completed with a maximum possible 9/12**.
The third was pruned because even a correct final answer could not beat the
original **9/12**. All proposals were rejected; no validation data was used.
Stored proposal source and evaluation traces are in
`outputs/agent-search-20261107-173421/`. The partially evaluated third candidate
is explicitly marked as such. Baseline is still the best candidate.

Local follow-up: three fixed MATH practice questions, one sample per arm, paired
per question, up to 32,768 tokens and a three-hour wall-time budget. This is not
a full benchmark replication. Cloud GPU submission is deferred at the user's request.
