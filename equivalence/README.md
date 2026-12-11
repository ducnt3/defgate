# Equivalence of the released harness with the code that produced the results

`harness/defgate` is a cleaned extraction of the code that ran the confirm batch: code paths that served unreleased
material were removed, credentials come from environment variables, and the package was renamed. This folder holds
the check that the extraction behaves like the original, and its result.

- `check_equivalence.py`: the check. It imports both the original code (path given as an argument) and `defgate`.
- `result.json`: its output on the confirm batch, run on 2026-12-11. Counts and pass/fail only.
- `prompt-sha256.json`: SHA-256 of every system prompt the original code builds (12 conditions x 18 databases).
  `tests/test_equivalence_artifacts.py` rebuilds every prompt with `defgate` and compares, so anyone can rerun level 1
  against these hashes. The deletion manifests in `deletion/` play the same role for level 2.

Levels 3 and 4 need the episode transcripts and the gold SQL of the benchmark authors. Neither is released (see the
top-level README), so only the author can rerun them; the check takes every path as an argument and writes no
transcript content to `result.json`.

## Result

| Level | What is compared | Result |
|---|---|---|
| 1. Prompts | System prompt, byte for byte, and the database-scoped layer view the tools read, for 12 conditions x 18 databases | 216 of 216 prompts byte-equal; 216 of 216 views equal |
| 2. Deletion sets | Deleted metric ids per condition, original vs `defgate` vs the released manifests | 12 of 12 conditions equal |
| 3. Tool replay | Every stored tool call of the 14,040 confirm episodes replayed with `defgate`'s tools; observation compared with the stored one (also the loop's own error strings) | 138,766 steps: 138,645 equal (1 of them after a serial retry), 0 extraction defects, 121 explained exceptions (below) |
| 4. Regrade | Every stored episode regraded with `defgate`'s grader and gold loader | 14,040 episodes: 0 outcome mismatches, 0 mismatches in any grade field |
|  | Outcome rows re-exported from the stored episodes vs `outcomes/*-outcomes.jsonl` | byte-identical for all three models |
|  | Analysis recomputed from `outcomes/` vs the analysis file of record | byte-identical |

## Exceptions in level 3, explained

The 138,766 replayed steps are 118,049 tool calls (32,136 `search_definitions`, 30,567 `describe_table`, 24,663
`get_definition`, 16,110 `run_sql`, 14,502 `list_tables`, 71 calls of unknown tools) and 20,717 turns answered by the
loop itself (13,811 final actions, 6,906 replies that were not one JSON object).

- **120 `run_sql` calls whose SQL cannot repeat its result** (Sonnet 27, Qwen 85, gpt-oss 8). Each query calls
  `RANDOM()` (e.g. `ORDER BY RANDOM() LIMIT 10`) or reads the clock (`julianday('now')`), so its rows differ on every
  execution, with the original code as much as with `defgate`.
- **1 `run_sql` call with a different module path in an error text** (Qwen). The agent passed a string where an
  object was expected, and Python's `TypeError` text names the function with its module:
  `sla.agent_tools.AgentTools.run_sql() argument after ** must be a mapping` in the run, and
  `defgate.tools.AgentTools.run_sql() ...` now. Only the package name differs; it changes nothing else.
- **1 `run_sql` call equal only after a serial retry** (Sonnet). A heavy query timed out at the 30-second limit while
  this check ran six replays in parallel; replayed again on its own, it returned the stored observation.

Every other tool call returned the stored observation byte for byte, and every loop message equals the stored one.

## What differs from the code that ran, and why it does not change behaviour

- **Removed code paths.** Only code that served unreleased material was removed: a second-language string table in
  the agent loop (the confirm runs passed the English table explicitly), a schema-file reader and SQL client for
  another database engine (overridden by the SQLite tools in every confirm episode), a layer loader for an unreleased
  layer and a status filter on an extension key that no public layer file contains, a non-English tombstone note
  (replaced by the English note before any agent saw it), and a non-English branch of the "states undefined" cue in
  the grader. Level 4 compares every grade field, `states_undefined` included, so the last change is covered.
- **Names.** Modules were renamed (`defgate.*`). The tool classes keep their names, `AgentTools` and
  `PublicAgentTools`, and the same split of methods between them, because Python prints the defining class in the
  `TypeError` text an agent receives when it calls a tool with bad arguments.
- **Credentials and endpoints.** The model adapters read API keys, the vLLM base URL and its key from environment
  variables instead of local files and fixed hosts. Requests are unchanged.
- **Three harness commits ran.** The confirm runs were resumed at three successive commits of the original code, one
  per model. They differ only in the vLLM adapter (completions stream since a transport fix; gpt-oss ran before it,
  Qwen's affected episodes were rerun after it) and in the batch runner's stop rule when API credit runs out.
  `defgate` matches the last commit. At the three recorded commits the prompt, tool, layer, deletion and grading code
  is identical; in any case levels 3 and 4 check the stored episodes themselves, whichever commit produced them.
