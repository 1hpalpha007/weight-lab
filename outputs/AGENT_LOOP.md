# LLM-guided weight editing

Codex is the general-purpose editor. Qwen3-0.6B is the local target. The editor
reads model source, real weight samples and practice failures, and writes a
Python weight transformation. This is not a list of preselected layer edits.

```sh
work/venv/bin/python outputs/agent_loop.py --iterations 3
```

The Codex CLI must be signed in (`codex login status`). It uses the configured
model unless `--editor-model` is supplied. No API key is required when an
authorized ChatGPT CLI session is already available. CLI usage consumes the
account's applicable usage allowance. Source: https://learn.chatgpt.com/docs/non-interactive-mode

Each round:

1. The editor searches a copy of the actual MLX Qwen model implementation. It
   sees discovery traces, previous results, layer statistics and paired gate,
   up and down weights for 64 sampled neurons per layer.
2. It returns a hypothesis, code references, expected effect and a Python
   `propose(weights)` function. There are no predefined patch choices.
3. A fresh process loads the original checkpoint and the accepted patch chain.
   The proposal receives read-only float32 copies of internal tensors, and
   returns replacement arrays. Embeddings/readout are excluded for this first
   version. The arrays are converted back to the checkpoint's dtype.
4. The evaluator rejects missing/invalid tensors, nonfinite values, zero edits
   or more than 596,049 changed scalar values per step (at most 0.1%). It uses
   the same questions, prompt, seed, sampling settings and token cap.
5. A candidate is retained for further discovery only if it answers more
   practice questions correctly than the current champion. Ties and faster
   answers alone do not qualify. Failed edits are not added to the chain.
6. After the bounded search, a selected champion gets one comparison against
   the original on a separate block of training questions, with an additional random perturbation
   control matched to its net changed coordinates and perturbation norm before
   dtype rounding. Those traces are
   not returned to the editor. A small validation gain is provisional, not
   proof of general benchmark improvement.

The disk checkpoint never changes. Applying the retained patch chain recreates
the candidate's weights. Logs record source/data hashes, the proposal, actual
changes after dtype rounding, measured scores, promotion decisions and errors.

Discovery uses the first 12 GSM8K training questions by default. The final check
uses training rows 100 onward. No test set is used. The editor is instructed not
to inspect evaluation questions; this is a workflow boundary, not a filesystem
confidentiality guarantee. Repeated searches against the same validation block
would turn it into development data; use a fresh final set before a public claim.

The editor runs with read-only shell access, so it cannot rewrite the grader
through its tools. The separate evaluator executes generated Python as trusted
experiment code. AST checks prevent accidental imports and file I/O but are not
a security sandbox. No gradient training, optimizer or architecture change is
part of the proposal contract. No scheduled service is installed.

Meaningful local checks:

```sh
work/venv/bin/python outputs/test_agent_harness.py
```

They verify sparse update preservation, budget rejection without mutation,
read-only inputs, nonfinite rejection, rejection of direct file I/O, source-reference
parsing, and preservation of support/norm in the random control.

Resume an unfinished search using the same discovery settings:

```sh
work/venv/bin/python outputs/agent_loop.py --resume outputs/agent-search-TIMESTAMP --iterations 3
```

Do not run two controllers against the same directory. Completed validation is
not reused for another adaptive search. Every candidate can be recreated from
the original checkpoint and the retained proposal chain.

## Activation evidence

`activation_probe.py` replays an existing failed practice answer and a successful
non-thinking reference to the same question. It records MLP activation statistics
and ranks changes between early and late windows. Different token distributions
and modes confound this comparison; it is screening evidence, not a causal circuit.
Pass a completed probe directory with `--activation-evidence` when resuming search.

The execution host reports Apple M3 and 8 GB memory (`hw.memsize=8589934592`),
rather than the initially reported 16 GB. GPU jobs run sequentially. Weight views
materialize only accessed tensors and retain at most four cached arrays; they do
not duplicate all internal weights in float32.

Partial evaluations can resume with the same data, patch hashes and sampling
settings; completed answers are retained and skipped.
