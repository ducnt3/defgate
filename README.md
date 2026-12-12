# defgate

Harness, data and analysis for the paper **"When the Definition Is Missing: Gating and Reconstruction by LLM Data
Agents under Partial Semantic-Layer Coverage"** (Duc Nguyen Tien).

The study turns the knowledge bases of the 18 LiveSQLBench-Base-Lite-SQLite databases into a semantic layer of 432
metrics, deletes a seeded, nested 25/50/75% of the definitions, and measures whether LLM data agents gate (abstain or
ask) or rebuild a missing metric from raw columns. The confirm batch ran 234 items x 10 conditions x 2 runs on three
models (Claude Sonnet 5.5, gpt-oss-120b, Qwen3.8-27B): 14,040 episodes.

## Contents

| Path | What it is |
|---|---|
| `harness/defgate/` | The harness: agent loop (`episode_loop`), tools (`tools`), layer loader and condition views with deletion, tombstones and the prompt list (`semantic_layer`, `conditions`), grader (`grader`), batch runner (`run_batch`), model adapters (`model_adapters`); plus the layer and item builders, the leak audit, the outcome export and the analysis. |
| `layer/` | The derived semantic layer, one YAML file per database. |
| `items/` | The 300 evaluation items (180 answerable, 60 ambiguous, 60 unanswerable; 234 in the confirm split). |
| `deletion/` | Seeds and, per deletion condition, the deleted metric ids. |
| `outcomes/` | One graded row per confirm episode for each model (`sonnet`, `qwen`, `gptoss`), the ablation-target lists (`targets.json`), the batch checks (`checks.json`) and the hand-check summary (`handcheck.json`). |
| `analysis/` | `recompute.py` recomputes every reported statistic from `outcomes/`; `reference-analysis.json` is the analysis of record and `reference-exploratory-paired-contrasts.json` holds the exploratory paired contrasts. |
| `equivalence/` | The check that this harness behaves like the code that produced the results, and its result. |
| `preregistration/` | A public rendering of the preregistration and the SHA-256 of the locked original. |
| `tests/` | Tests; those that need the benchmark databases skip when the data is not downloaded. |
| `LICENSES/` | Licences and attribution. |

## Reproduce the statistics (no download needed)

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and every dependency are pinned in `pyproject.toml` and
`uv.lock`.

```bash
uv sync
uv run pytest                        # all tests; the ones that need the databases are skipped
uv run python analysis/recompute.py  # recomputes H1-H6 and the exploratory tables, compares with the reference
```

`analysis/recompute.py` reads only `outcomes/`, `items/` and `layer/`. It recomputes the H1-H6 estimates, 95%
bootstrap CIs, p-values and Holm-adjusted p-values for each model (primary and `no_final` sensitivity analyses),
generality across models, the behaviour and target-gating tables, and the exploratory tables (ablation classes,
non-target gating and accuracy, risk-coverage, chain mentions, C1 vs C3 tokens, lexical-proxy targets). Its output is
byte-identical to `analysis/reference-analysis.json`, the analysis file of record, in which only the `gold` field was
changed from the author's local path to the name of the benchmark authors' file. `python -m defgate.analysis --out
<file>` writes the recomputed file. It also recomputes the exploratory paired contrasts (`defgate.paired_contrasts`:
same-item differences in gated rate against C4 on the k = 50 defined items and targets, and a database-cluster
bootstrap of H2, H4 and H5) and checks them against `analysis/reference-exploratory-paired-contrasts.json`.

## Rerun the agents

1. Download the benchmarks at the pinned revisions into `data/` (or set `DEFGATE_DATA_DIR`):

   ```bash
   uv run --with huggingface_hub hf download birdsql/livesqlbench-base-lite-sqlite --repo-type dataset \
       --revision 0664a2f28555faa0dd2947c8c23288df79bcc06b --local-dir data/livesqlbench-base-lite-sqlite
   uv run --with huggingface_hub hf download birdsql/bird-interact-lite --repo-type dataset \
       --revision f7881a9c2b9630cc4fc13b0c39279740b0a2fd87 --local-dir data/bird-interact-lite
   uv run pytest                     # now also checks that layer/ and items/ rebuild byte for byte
   ```

2. Request the ground truth (gold SQL and `external_knowledge`) from the benchmark authors, as their dataset cards
   describe. Without it, answers are graded `pending_gold` and can be regraded later.

3. Run a batch. The confirm runs used these settings (20 turns, 2 runs, all ten confirm conditions):

   ```bash
   uv sync --extra models
   export ANTHROPIC_API_KEY=...       # or ANTHROPIC_API_KEY_FILE=<file with one key per line>
   uv run python -m defgate.run_batch --split confirm --runs 2 --model api:claude-sonnet-5-5 \
       --run-dir runs/sonnet --gold <ground truth jsonl> --cap-usd 600
   export VLLM_BASE_URL=http://<host>:8000 VLLM_API_KEY=...
   uv run python -m defgate.run_batch --split confirm --runs 2 --model gpt-oss-120b --run-dir runs/gptoss --gold <...>
   uv run python -m defgate.run_batch --split confirm --runs 2 --model qwen3.8-27b --run-dir runs/qwen --gold <...>
   ```

   The open-weight runs served `openai/gpt-oss-120b@b5c939de8f754692c1647ca79fbf85e8c1e70f8a` and
   `Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0` with vLLM v0.34.0 (max context 65,536, max output
   16,384 tokens, provider-default decoding), under the served names `gpt-oss-120b` and `qwen3.8-27b`.

4. Export outcome rows and target lists, then analyse:

   ```bash
   uv run python -m defgate.outcomes --run sonnet=runs/sonnet --run qwen=runs/qwen --run gptoss=runs/gptoss \
       --gold <ground truth jsonl> --out my-outcomes
   uv run python -m defgate.analysis --outcomes my-outcomes --out my-analysis.json
   ```

Decoding is sampled, so new runs will not match the released outcomes episode for episode: the two runs of the same
cell agreed on 0.935 (Sonnet), 0.839 (Qwen) and 0.774 (gpt-oss) of cells (`outcomes/checks.json`).

## What is withheld, and why

- **Gold SQL and `external_knowledge`.** The benchmark authors withhold them from the public datasets to limit
  contamination and distribute them on request. They are not redistributed here.
- **Transcripts, agent SQL and answer text.** An agent's final SQL next to its pass flag is an execution-verified
  solution to a task whose gold is withheld; in the confirm batch, most answerable tasks have at least one such
  episode. Tool results also show rows of the gold result. Releasing transcripts would therefore leak gold-equivalent
  SQL, so only one compact row per episode is released (outcome, final type, flags, turns, tokens, cost).
- **Hand-check answer texts.** For the same reason only the summary of the hand-check is released
  (`outcomes/handcheck.json`).

Two released fields are derived from the withheld `external_knowledge`: `ablated` in the outcome rows, and the target
lists in `outcomes/targets.json` (which answerable tasks are ablation targets at k = 25/50/75, and which k = 50 targets
use a deleted metric that a surviving formula or text still names). They give at most a few bits per task and are
needed to recompute the analysis.

## How this harness relates to the code that ran

`harness/defgate` is a cleaned extraction of the code that produced the results: code paths that served unreleased
material were removed, credentials come from environment variables, and the package was renamed. The confirm runs
were resumed at three successive commits of the original code (one per model), which differ only in the model
adapter (a vLLM transport fix that made completions stream) and in the batch runner's stop rule when API credit runs
out; `defgate` matches the last of them. Before release the extraction was checked against the original code in four
levels (`equivalence/README.md`): all 216 prompts byte-equal, all deletion sets equal, every stored tool call
reproduced except 120 queries that call `RANDOM()` or read the clock and one error text that names the old package,
and a regrade of all 14,040 episodes with 0 mismatches. Levels 3 and 4 need the withheld gold and the unreleased
transcripts, so only the author can rerun them; levels 1 and 2 are also covered by the tests here (prompt hashes and
deletion manifests).

## Preregistration

`preregistration/preregistration-v2-public-rendering.md` is the preregistration of this study, with the deviations
logged after the runs. Rules it defined by reference to an earlier unpublished pilot on non-public data are written
out in marked brackets; every change is listed in its redaction log. `preregistration/SHA256SUMS` holds the SHA-256 of
the locked original. The lock date rests on the author's attestation: the document was not deposited with a third
party.

## Licences and citation

Code: Apache-2.0. Benchmark-derived data (`layer/`, `items/`, `deletion/`, `outcomes/targets.json`): CC BY-SA 4.0,
adapted from LiveSQLBench-Base-Lite-SQLite and BIRD-Interact-Lite (attribution and modifications in
`LICENSES/README.md`). Results and documents: CC BY 4.0. Cite with `CITATION.cff`.
