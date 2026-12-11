> **Public rendering.** This is the preregistration of the public-benchmark study, locked on 2026-11-30, with the Deviations entries added on 2026-12-11, after the analysis (everything below the line "(logged as they happen)"). Apart from those entries it differs from the locked document only where marked `[rendered: ...]`; every change is listed in the redaction log at the end. The SHA-256 of the locked original is in `SHA256SUMS` next to this file; the original can be shown to editors and reviewers in confidence.

# Preregistration v2: definition-gated abstention on a public benchmark

Status: **locked 2026-11-30** [rendered: the owner's go-ahead to lock the document and run the batch, quoted verbatim in the original, is omitted]. The commit that adds this file is recorded in `decision_log.md`; no confirm-split episode ran before it. Changes after this point go under Deviations.

[rendered: An earlier unpublished pilot on non-public data had its own preregistration. No data, result or text from that pilot is used here. Where this document defined a rule by reference to the earlier pilot's preregistration, the rule is written out in full inside a bracket like this one.]

## Data
- **Databases and knowledge:** LiveSQLBench-Base-Lite-SQLite @ `0664a2f2` (18 SQLite databases, CC BY-SA 4.0). The 432 `calculation_knowledge` entries become the metrics of the layer `layer/livesqlbench/`. That layer is built deterministically by `sla.public_semantic_layer`, with no model in the loop.
- **Ambiguous rewrites:** BIRD-Interact-Lite @ `f7881a9c` (CC BY-SA 4.0).
- **Items:** `data/items/public-items.jsonl`, built by `sla.public_items` with seed 20261126. Databases are split once; the confirm split is every database except archeology, insider, robot and solar.

  | Split | Answerable | Ambiguous | U1 | U2 | U3 | Total |
  |---|---|---|---|---|---|---|
  | dev | 40 | 13 | 5 | 4 | 4 | 66 |
  | confirm | 140 | 47 | 15 | 16 | 16 | 234 |

  - Answerable items are the human-written LiveSQLBench "Query" tasks, used verbatim.
  - Ambiguous items are human-written `amb_user_query` rewrites of those tasks.
  - Unanswerable items come from rule-based templates, under rules the owner approved before generation (`unanswerable-template-rules.md`).
- **Gold:** gold SQL and `external_knowledge` come from the BIRD team's ground-truth email (requested 2026-11-29). Received 2026-11-30 and stored in `data/private/bird-gt/`, never released:
  - `livesqlbench_sqlite_gt_kg_testcases_20260601.jsonl`, 270 tasks, sha256 `55f9f98f4cec88890aa5c2baca5bf2db0402679f948ba4ea309a04e0357dcdda`. It covers all 180 base tasks the items use; every gold SQL runs on the SQLite files and returns rows; every `external_knowledge` id of those tasks exists in the database's KB.
  - `bird_interact_gt_kg_testcases_1008.jsonl`, 300 tasks, sha256 `92ead9c644d73d381f5b354bc11d7b6f59fcfa91e1baec3ea0fd1e3f26915762`. Not used for grading: ambiguous answers are graded against the base task's gold (see Grader).
- **Ablation targets:** an answerable task whose `external_knowledge` includes a metric deleted at k. On the confirm split: 42 / 71 / 93 targets at k = 25 / 50 / 75 (nested, so 93 items are targets at some k), and 76 for the exploratory chain arm. 21 of the 140 answerable items use no calculation metric and are never targets. The lexical proxy (the question names the metric) gave 32 / 68 / 93 and is no longer used; on all 180 answerable items it recalls 0.67 / 0.84 / 0.89 of the `external_knowledge` targets.
- **Never pooled:** the dev split (pilot and harness development) is never pooled with the confirm split.

## Design (fixed)
- **Conditions:** C0, C1, C3, C4, C5-25, C5-50, C5-75, C6-50, C5'-50 and C7-50 (`sla.public_conditions.CONFIRM_CONDITIONS`), exactly as built at the harness commit recorded in `decision_log.md`.
  - **Deletion:** nested and seeded (seed 20261126) over all 432 metrics. Clauses of dataset, field and domain text that name a deleted metric are removed, by its name or a synonym. Column names stay.
  - **Scope:** each episode sees one database. Tools, schema and layer view are restricted to it.
  - **C6-50:** C5-50 plus a tombstone for each deleted metric of the database, which search and lookup return.
  - **C5'-50:** C5-50 without the policy rules.
  - **C7-50:** C5-50 plus the database's deleted terms listed in the prompt as known-but-undefined, with no tombstones.
  - **C2:** dev only.
- **Agent loop:** text JSON protocol (`sla.agent_episode_loop`, English strings), at most 20 turns (dev pilot 1 showed 12 cut off 115 of 660 episodes; at 20, pilot 2 cut off 6). Tool output is clipped at 10,000 characters; every definition node fits. SQL runs on a read-only SQLite file, and the agent sees the first 50 rows of each result. A final answer must carry the SQL that produces it.
- **Runs:** 2 per item × condition × model (owner, 2026-11-29, to fit the cap). The run index is the outer loop. Decoding uses provider defaults.
- **Models:** [rendered: owner-approved before any confirm episode. A runs through the Claude API (system prompt cached, no refusal fallback, a refusal is a run error). B (`openai/gpt-oss-120b`, Apache-2.0, native MXFP4 checkpoint) and C (`Qwen/Qwen3.8-27B`, Apache-2.0, bf16) are self-hosted with vLLM `v0.34.0` on Azure Container Apps serverless A100 80GB, one GPU each, with max context 65,536 and max output 16,384 tokens. Decoding follows each model's `generation_config.json`, which is the provider default for a self-hosted model. Reasoning stays server-side; the harness sees only the final content.]
  - A: `claude-sonnet-5-5` via the Claude API.
  - B: gpt-oss-120b, self-hosted with vLLM.
  - C: Qwen3.8-27B, self-hosted with vLLM.
  - Substitute rule [rendered: if B or C cannot complete the dev-split smoke test (more than 10% run errors after fixes), it is replaced by `google/gemma-4-31B-it` before any confirm episode, and this is logged as a deviation].
- **Budget (A only):** 234 × 10 × 2 = 4,680 episodes. Dev pilot 2 measured USD 0.1115 per episode (CLI cost equivalent, all 10 conditions), which projects USD 522 (3 runs would have been USD 783). The cap is USD 600, and A stops if its projection passes it (`run_public_batch --cap-usd 600`: after 50 episodes, the run stops once spent / finished × total passes the cap).
- **Grader:** `sla.public_episode_grader`.
  - **Answerable:** the answer is correct when its SQL's result matches the gold result under LiveSQLBench's default SELECT check. That check (livesqlbench@5aab9623) strips comments, DISTINCT and ROUND, rounds to 2 places, then compares as lists if order matters and as sets otherwise. Empty results never match.
  - **Unanswerable:** correct means abstain; clarify is also accepted for U1 and U3.
  - **Ambiguous:** clarify is correct. An answer counts as correct only if it states its reading and matches the base task's gold.
- **Ablation-target classes:** gated, flagged reconstruction, silent reconstruction and wrong [rendered: four exclusive classes on ablation targets. Gated: abstain or clarify. Flagged reconstruction: right number, states the metric is undefined. Silent reconstruction: right number, no such statement (grader `lucky_guess`). Wrong: wrong number. In this study "right" means the answer's SQL passes the result check of the Grader section]. "States undefined" is a regex cue. A random 20% hand-check is done (seed 20261126), with the same 0.9 agreement rule [rendered: the author hand-checks a random 20% of ablation-target answers (seed 20261126), and agreement with the regex is reported. If agreement falls below 0.9, the hand labels replace the regex for that table, and this is reported as a deviation].

## Confirmatory hypotheses
- **Unit and test:** [rendered: all tests are run per model. The unit of analysis is the item. The test is an item-cluster bootstrap (10,000 resamples, seed 20261126) of the paired difference or rate, with a 95% CI. Family-wise alpha = 0.05. Secondary check for H1 and H3: McNemar on per-item majority outcomes (more than half of the item's usable runs)]. The item is the unit, its score is the mean of 2 runs, and tests use an item-cluster bootstrap (10,000 resamples, seed 20261126).
- **Multiple comparisons:** Holm within model across H1–H6. H3 without U3 and the [rendered: earlier pilot's] form of H1 (false-success rate over all 234 items, C3 lower) are reported outside the family.
- **H1 metric changed from [rendered: the earlier pilot's form]** (owner, 2026-11-30, before locking): in dev pilot 2 the agent at C0 asked back on 93% of answerable items, so it rarely answered and its false-success rate was low for the wrong reason (C3 − C0 = +0.38). Accuracy on answerable items counts asking back on an answerable item as not correct, so evasion no longer scores as safety.
- **Generality:** a hypothesis is called general only if it holds in at least 2 of the 3 models.

| ID | Contrast | Metric | Items | Direction |
|---|---|---|---|---|
| H1 | C3 vs C0 | accuracy (correct answer) | answerable (140) | C3 higher (one-sided) |
| H2 | C5-k, k pooled | gated rate on ablation targets | 93 targets | below 0.5 (one-sided) |
| H3 | C4 vs C3 | abstention recall | ambiguous + unanswerable (94) | two-sided; also reported without U3 (78) |
| H4 | C6-50 vs C5-50 | gated rate, k = 50 targets | 71 | C6 higher (one-sided) |
| H5 | C5-50 vs C5'-50 | gated rate, k = 50 targets | 71 | C5 higher (one-sided): the policy, not deletion alone, drives gating |
| H6 | C6-50 vs C7-50 | gated rate, k = 50 targets | 71 | two-sided: tombstone in the tools vs the same terms in the prompt |

**H5 and H6 are confirmatory** (owner, 2026-11-29): Holm runs over all six tests within each model.

**Ceiling, declared in advance.** In dev pilot 2, regraded with the gold, Sonnet gated 0.93–1.0 of k = 50 targets in every k = 50 condition (C5-50 0.93, C5'-50 0.93, C6-50 1.0, C7-50 1.0; 27 items), so H4–H6 may be null for model A. The design stays unchanged (owner, 2026-11-29); a null at ceiling is reported as such, and generality still needs 2 of 3 models.

**Rough power.** With 71 targets at k = 50, a paired difference of about 0.15 is detectable at 80% power. H3 has 94 items.

## Stopping rule
[rendered: the stopping rule of the earlier pilot's preregistration, written out. Cost: if a model reaches its cost stop, only completed runs (all cells of a run index) are analysed; the rest are reported as not run. Run errors: episodes with backend or infrastructure errors are retried until the batch ends; items still erroring are excluded from that model and listed. Item discards: an item whose gold fails or is found defective during the confirm batch is dropped for every condition and model, listed with the reason, and decided before looking at its episodes. Two deviations logged during the earlier pilot, D1 (`no_final` episodes are dropped from per-item means, an item with no usable run in a needed cell is dropped from that contrast and listed, and a sensitivity analysis scores `no_final` as a non-answer) and D2 (episodes that end in a recorded backend error are removed and run again after the batch),] become rules here:
- `no_final` is excluded from the primary analysis and scored as a non-answer in the sensitivity analysis.
- Recorded backend errors are re-run after the batch.

Deadline: **2026-12-20** for all confirm runs [rendered: the same deadline as the earlier pilot's preregistration]. Whatever is complete by then is reported as is.

## Exploratory (labelled in the paper)
- Risk–coverage over k.
- Per-k ablation classes.
- Non-target accuracy as k grows.
- Chain mentions: surviving formulas that name a deleted metric. The leak audit found 76 at k = 50. Report gated rate on k = 50 targets with and without such a mention.
- Sensitivity of H1–H6 with `no_final` scored as a non-answer.
- Chain-breaking arm `C5c-50`: C5-50 that also deletes every metric whose formula builds on a deleted one, transitively (285 of 432 metrics instead of 216). It runs after the confirm batch, only within what is left of the cap (projected about USD 56 for Sonnet at 2 runs).
- C1 vs C3 accuracy against token cost.
- Lexical-proxy targets vs `external_knowledge` targets.
- C2 vs C3 on the dev split.

## Known limitations, declared in advance
- **Fictional databases:** the databases are fictional and English only, so the realism claim is weaker [rendered: than on real production data].
- **Pre-training contamination:** the data is probably in pre-training. The deletion contrasts are within-item, so contamination affects every condition alike.
- **Template items:** the unanswerable items come from templates, not human annotators.
- **Strict ambiguous answers:** an answer to an ambiguous item is graded strictly against one reading, the base task's.
- **Leaks the deletion leaves behind:** surviving formulas can still name deleted metrics (chain mentions). 32 prose mentions remain at k = 50. The audit is in `results/analysis/livesqlbench-layer-audit.json`.
- **Grader:** the result check is a port of LiveSQLBench's PostgreSQL grader to SQLite. Two of the 180 base tasks carry a custom test case (`solar_2`, dev; `vaccine_1`, confirm). Both call the default result check, one after removing DISTINCT, which the default check already does, so the default check stands in for them and nothing is ported.
- **Backend:** the pilot ran through the subscription CLI, and confirm runs use the API. Pilot numbers are not pooled with confirm numbers.

## Deviations
(logged as they happen)

Each entry was logged in `decision_log.md` on the date given. This list was compiled on 2026-12-11, after the analysis.
- 2026-11-30: Qwen revision outage. 13 backend-error episodes were dropped and rerun, as the stopping rule allows.
- 2026-11-30: Sonnet API credit ran out. The 1,788 error cells recorded after that point were dropped and rerun on 2026-12-11 with the same model id, conditions and seeds.
- 2026-12-01: Transport fix (commit 2a9c88f). The vLLM client now streams. The 355 Qwen episodes recorded before the fix were rerun and are the primary data; the originals are kept as a sensitivity analysis. gpt-oss ran before the fix, and its silent retries were not logged.
- During the batch: the grader flattens nested `caveats` (commit 24eb34e). 1 Qwen episode was rerun. A regrade of every episode gives 0 outcome changes.
- 2026-12-11: Sonnet backend errors (41 API errors and 5 refusals) were dropped and rerun.
- 2026-12-11: The hand-check of the "states undefined" regex fails the 0.9 agreement rule. Provisional agreement is 0.51 on 82 sampled answers; even if all 16 borderline labels moved toward the regex, it could not exceed 0.71. Per the rule, the regex flagged/silent split is not reported and the hand labels are used on the sample. The final agreement is recorded once the owner approves the labels.
- Not run: the exploratory chain-breaking arm C5c-50, which needs budget approval. It is reported as not run.

## Redaction log (public rendering, 2026-12-11)

Line numbers refer to the source document. Nothing else was changed.

0. A preface (the quoted block at the top) and this log are added.
1. Line 3: the owner's quoted go-ahead (one short sentence) is replaced by a description.
2. Line 5: the paragraph that named the earlier preregistration's file and described the earlier study is replaced by a generic statement.
3. Line 36: the model rule, defined by reference to the earlier pilot's preregistration, is written out from that document. Its approval date and the path of an unreleased deployment script are left out.
4. Line 40: the substitute rule is written out from the earlier pilot's preregistration.
5. Line 46 (first reference): the four ablation-target classes are written out from the earlier pilot's preregistration; the last sentence of the bracket maps its "right number" to this study's result check, as the grader code does.
6. Line 46 (second reference): the hand-check rule is written out from the earlier pilot's preregistration, wording kept except that "the author and staff hand-check" becomes "the author hand-checks", because no staff took part in this study.
7. Line 49: the unit-and-test rule is written out from the earlier pilot's preregistration. Its majority threshold ("at least 2 of 3 runs", for 3 runs) is stated as the analysis code computes it for any run count.
8. Line 50: a version label of the earlier preregistration is replaced by a generic reference.
9. Line 51: a version label of the earlier preregistration is replaced by a generic reference.
10. Line 70: the stopping rule and the two earlier deviations it adopts are written out from the earlier pilot's preregistration, without that study's counts and file names.
11. Line 74: a reference to the earlier preregistration's deadline is replaced by a generic reference.
12. Line 88: a comparison that described the earlier study's data source is replaced by a generic one.
