# Weight Lab — working local demo

Open **http://127.0.0.1:8765** while the server is running.

To start it again from the project directory:

```sh
./outputs/demo-app/start.command
```

Leave that Terminal window open. Ctrl+C stops the server. It binds only to
127.0.0.1; this is a local Mac app, not a cloud deployment.

## Present it

1. **Recorded result** opens the actual measured equation comparison: both
   models return 5; original uses 1,494 tokens and edited uses 926. Recorded
   results are labeled and do not pretend to be live generation.
2. Choose **Live local run**. Enter a problem and, optionally, a reference answer.
   The answer is used only for grading; it is not sent in the model prompt.
3. Choose the per-model token budget and run. The edited model runs first, then
   the original, keeping GPU memory use low. Token counts and elapsed time update
   live. Model output is expandable. Mac runs can take minutes per model.
4. **Stop run** cancels after the next token. Partial output is not graded as a
   completed answer. **Download comparison** exports the displayed data as JSON.

The worker loads the model once, verifies the two edited tensors against the
authors' published hashes, and swaps only those two tensors between arms. The
original checkpoint on disk is untouched. Only one live comparison runs at a time.
Results are saved under `outputs/web-demo-*`.

## On a fresh Mac checkout

Python 3.11 is required; the model and source artifacts must be downloaded once:

```sh
python3.11 -m venv work/replication-venv
work/replication-venv/bin/pip install -r outputs/replication-requirements-lock.txt
work/replication-venv/bin/python outputs/setup_original_replication.py
./outputs/demo-app/start.command
```

The recorded fixtures are included in the repository. The app has no external
frontend dependencies and makes no inference API calls. Research links are
ordinary links; no page is opened automatically.

## Verification

```sh
work/replication-venv/bin/python outputs/demo-app/test_server.py
node outputs/demo-app/test_client.cjs
work/replication-venv/bin/python outputs/demo-app/test_live.py --run
```

The HTTP-handler tests use in-memory streams. Client tests use a fake DOM and
mock fetch, with no browser/network. The real worker integration test verifies
the published hashes, actual generation from both arms with a 32-token limit,
and cancellation without grading partial text. Its tiny token budgets test
plumbing, not accuracy. Integration artifacts stay under `work/`.

Browser permission to open localhost was declined in this session, so visual
browser QA was not performed. Open the link manually to review the page.

## Interpretation

This demo replays the authors' released Qwen3.5-0.8B patch. It is not an edit
discovered by this application. Mac inference uses MLX; their benchmark used
CUDA/vLLM. The measured reduction on one equation is 38% fewer tokens, with no
accuracy difference. Do not present one or two examples as general accuracy.

Sources: [research](https://rikiyat.github.io/blog/weight-space-programming/),
[released logs and edit](https://github.com/RikiyaT/lm_understand-logs), and
[our replication notes](../ORIGINAL_REPLICATION.md).
