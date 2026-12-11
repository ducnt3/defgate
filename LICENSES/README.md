# Licences

This repository mixes code, data derived from two public benchmarks, and results. Each part has its own licence.

| Part | Licence | Full text |
|---|---|---|
| Code: `harness/`, `analysis/*.py`, `equivalence/*.py`, `tests/`, `pyproject.toml`, `uv.lock` | Apache License 2.0 | `LICENSES/Apache-2.0.txt` |
| Benchmark-derived data: `layer/`, `items/`, `deletion/`, `outcomes/targets.json` | CC BY-SA 4.0 | https://creativecommons.org/licenses/by-sa/4.0/legalcode |
| Results: `outcomes/*-outcomes.jsonl`, `outcomes/checks.json`, `outcomes/handcheck.json`, `analysis/reference-analysis.json`, `equivalence/result.json`, `equivalence/prompt-sha256.json` | CC BY 4.0 | https://creativecommons.org/licenses/by/4.0/legalcode |
| Documents: `README.md`, `equivalence/README.md`, `preregistration/` | CC BY 4.0 | https://creativecommons.org/licenses/by/4.0/legalcode |

Code: Copyright 2026 Duc Nguyen Tien. Licensed under the Apache License, Version 2.0 (the "License"); you may not use
these files except in compliance with the License. Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
express or implied. See the License for the specific language governing permissions and limitations under the License.

Results and documents: Copyright 2026 Duc Nguyen Tien, licensed under CC BY 4.0.

## Attribution of the benchmark-derived data (CC BY-SA 4.0)

The files under `layer/`, `items/` and `deletion/`, and `outcomes/targets.json`, are adapted from:

- **LiveSQLBench-Base-Lite-SQLite**, by the BIRD Team (The University of Hong Kong) and Google Cloud,
  https://huggingface.co/datasets/birdsql/livesqlbench-base-lite-sqlite, revision
  `0664a2f28555faa0dd2947c8c23288df79bcc06b`, licensed under CC BY-SA 4.0.
- **BIRD-Interact-Lite**, by the BIRD Team, https://huggingface.co/datasets/birdsql/bird-interact-lite, revision
  `f7881a9c2b9630cc4fc13b0c39279740b0a2fd87`, licensed under CC BY-SA 4.0.

The adapted material is licensed under CC BY-SA 4.0 by Duc Nguyen Tien. No endorsement by the benchmark authors is
implied.

### Modifications

- `layer/<db>.yaml`: each database's knowledge base and column descriptions converted to one semantic-layer document.
  Calculation entries become metrics (name derived from the entry name, expression and description kept verbatim,
  the full name and abbreviation as synonyms); domain-knowledge entries become concept lines; value illustrations
  become value notes; each table becomes a dataset whose fields carry the column descriptions. The conversion is
  deterministic: `python -m defgate.layer_build`.
- `items/public-items.jsonl`: the 180 LiveSQLBench "Query" task texts and their `conditions` field verbatim; 60
  BIRD-Interact-Lite `amb_user_query` rewrites verbatim; 60 new unanswerable questions generated from templates over
  the databases' table, column and metric names; a dev/confirm split by database. Built by `python -m defgate.items`.
- `deletion/`: lists of metric ids (names derived from the knowledge bases) removed in each deletion condition.
- `outcomes/targets.json`: ids of answerable tasks whose `external_knowledge` (distributed by the benchmark authors
  with their ground truth) includes a deleted metric. Only these ids are given, not the knowledge references.
