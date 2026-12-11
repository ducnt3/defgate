"""Check that the released harness (defgate) behaves like the code that produced the results.

Levels:
1. prompts: for every condition x database, the system prompt (and the database-scoped layer view the tools read)
   built by defgate equals the one built by the original code, byte for byte;
2. deletion sets: for every condition, the deleted metric ids equal the original's and the released manifests;
3. tool replay: every stored tool call is replayed against defgate's tools on the same database and condition, and the
   new observation is compared with the stored one; the loop's own error strings are compared too. A mismatch is
   also replayed with the original tools and classified: SQL that calls RANDOM() or reads the clock ('now',
   CURRENT_DATE/TIME/TIMESTAMP) cannot repeat its result; a 30-second timeout that the original code reproduces is
   load-dependent; other differences the original code reproduces are environmental; a difference only in the module
   path that Python prints in a TypeError comes from the package rename; anything else is an extraction defect.
   A step whose new replay timed out under the parallel load of this check is first replayed once more on its own;
4. regrade: every stored episode is regraded with defgate's grader and gold loader; the full grade must equal the
   stored grade. In addition the released outcome rows must equal rows re-exported from the stored episodes, and
   the analysis recomputed from the released outcomes must equal the original analysis file byte for byte.

Levels 1-2 need the original source tree; levels 3-4 also need the unreleased transcripts and the gold SQL from the
benchmark authors, so only the author can run them. Every path is an argument. The output (--out) holds counts and
pass/fail only; --details writes per-episode mismatch records for local inspection and must not be published.

Usage:
  python equivalence/check_equivalence.py --old-src <original>/src --data-dir <dir with livesqlbench-base-lite-sqlite>
      --run sonnet=<run dir> --run qwen=<run dir> --run gptoss=<run dir> --gold <ground-truth jsonl>
      --analysis <original analysis.json> --gold-label <its "gold" field> --out equivalence/result.json
      [--levels 1,2,3,4] [--workers 6] [--details <local dir>]
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import importlib
import json
import os
import pathlib
import re
import sys

RELEASE = pathlib.Path(__file__).resolve().parents[1]
CHUNK = 200
# Python names a function by module and class in some TypeError texts ("<module>.AgentTools.run_sql() argument after
# ** must be a mapping"); the package was renamed for the release, so only this prefix can differ.
OLD_MODULE_PREFIX, NEW_MODULE_PREFIX = "sla.agent_tools.", "defgate.tools."
# SQL whose result depends on the clock or on a random draw cannot be replayed exactly, by any harness.
NONDETERMINISTIC_SQL = re.compile(r"random\s*\(|'now'|current_(date|time|timestamp)", re.I)


def _setup(old_src, data_dir):
    """Make defgate (this release) and sla (the original tree) importable; point defgate at the benchmark data."""
    os.environ["DEFGATE_DATA_DIR"] = str(data_dir)
    for p in (str(RELEASE / "harness"), str(old_src)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _old(name):
    return importlib.import_module(f"sla.{name}")


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- level 1 and 2

def level_prompts(max_turns=20):
    from defgate.conditions import CONDITIONS, build
    from defgate.semantic_layer import load_layer
    old_c, old_l = _old("public_conditions"), _old("public_semantic_layer")
    new_layer, old_layer = load_layer(), old_l.load_public_layer()
    pairs, prompt_equal, view_equal, hashes = 0, 0, 0, {}
    for cond in CONDITIONS:
        for db in sorted(new_layer["domains"]):
            p_new, v_new = build(cond, new_layer, db, max_turns)
            p_old, v_old = old_c.build(cond, old_layer, db, max_turns)
            pairs += 1
            prompt_equal += p_new.encode("utf-8") == p_old.encode("utf-8")
            view_equal += json.dumps(v_new, ensure_ascii=False) == json.dumps(v_old, ensure_ascii=False)
            hashes[f"{cond}|{db}"] = sha(p_old)
    return {"pairs": pairs, "prompts_byte_equal": prompt_equal, "tool_views_equal": view_equal,
            "pass": pairs == prompt_equal == view_equal}, hashes


def level_deletion():
    from defgate.conditions import CONDITIONS, deleted_set
    from defgate.semantic_layer import load_layer
    old_c, old_l = _old("public_conditions"), _old("public_semantic_layer")
    new_layer, old_layer = load_layer(), old_l.load_public_layer()
    rows, equal, manifest_equal = 0, 0, 0
    for cond in CONDITIONS:
        new, old = deleted_set(new_layer, cond), old_c.deleted_set(old_layer, cond)
        rows += 1
        equal += new == old
        f = RELEASE / "deletion" / f"{cond}.json"
        released = set(json.loads(f.read_text())["deleted_metric_ids"]) if f.exists() else set()
        manifest_equal += released == old
    return {"conditions": rows, "sets_equal": equal, "manifests_equal": manifest_equal,
            "pass": rows == equal == manifest_equal}


# ---------------------------------------------------------------- level 3: tool replay

class _Replayer:
    """Per worker process: tools per (condition, database), new and original, built on first use."""

    def __init__(self):
        from defgate.conditions import build
        from defgate.run_batch import load_items
        from defgate.semantic_layer import load_layer
        self.build, self.layer, self.items = build, load_layer(), load_items()
        self.old_c, self.old_t, self.old_q = _old("public_conditions"), _old("public_agent_tools"), _old("sqlite_sql_client")
        self.old_layer = _old("public_semantic_layer").load_public_layer()
        self.new, self.old, self.sql_new, self.sql_old = {}, {}, {}, {}

    def tools(self, cond, db):
        from defgate.sqlite_client import SqliteSqlClient
        from defgate.tools import PublicAgentTools
        if (cond, db) not in self.new:
            self.sql_new.setdefault(db, SqliteSqlClient(db))
            self.new[cond, db] = PublicAgentTools(self.sql_new[db], self.build(cond, self.layer, db)[1])
        return self.new[cond, db]

    def old_tools(self, cond, db):
        if (cond, db) not in self.old:
            self.sql_old.setdefault(db, self.old_q.SqliteSqlClient(db))
            self.old[cond, db] = self.old_t.PublicAgentTools(self.sql_old[db], self.old_c.build(cond, self.old_layer, db)[1])
        return self.old[cond, db]


_REPLAYER = None


def _replay_chunk(args):
    global _REPLAYER
    old_src, data_dir, model, lines = args
    _setup(old_src, data_dir)
    from defgate.episode_loop import EN, FINAL_TYPES
    if _REPLAYER is None:
        _REPLAYER = _Replayer()
    rp = _REPLAYER
    cnt, details = collections.Counter(), []
    for line in lines:
        r = json.loads(line)
        db, cond = rp.items[r["item"]]["db"], r["condition"]
        cnt["episodes"] += 1
        for n, s in enumerate(r["steps"]):
            act, stored = s["action"], s["observation"]
            name = act.get("action")
            if name == "invalid":
                kind, new = "loop_invalid_json", EN["bad_json"]
            elif name == "final":
                ok_final = (act.get("input") or {}).get("type") in FINAL_TYPES if isinstance(act.get("input") or {}, dict) else False
                kind, new = "loop_final", (None if ok_final else EN["bad_final"])
            else:
                kind = f"tool_{name}" if name in ("list_tables", "describe_table", "run_sql", "search_definitions",
                                                    "get_definition") else "tool_unknown_name"
                try:
                    new = rp.tools(cond, db).call(name, act.get("input"))
                except Exception as e:  # the original loop would have crashed here; such episodes were never recorded
                    new = f"<exception {type(e).__name__}>"
            cnt[f"{kind}:steps"] += 1
            if new == stored:
                cnt[f"{kind}:equal"] += 1
                continue
            old = None
            if kind.startswith("tool_"):
                try:
                    old = rp.old_tools(cond, db).call(name, act.get("input"))
                except Exception as e:
                    old = f"<exception {type(e).__name__}>"
            same_as_original = old is not None and old == new
            timed_out = any(isinstance(x, str) and "timed out" in x for x in (new, stored, old))
            module_path_only = (isinstance(stored, str) and isinstance(new, str)
                                and stored.replace(OLD_MODULE_PREFIX, NEW_MODULE_PREFIX) == new)
            sql = (act.get("input") or {}).get("sql") if name == "run_sql" and isinstance(act.get("input"), dict) else None
            nondeterministic = isinstance(sql, str) and NONDETERMINISTIC_SQL.search(sql) is not None
            cls = ("environment_nondeterministic_sql" if nondeterministic else
                   "environment_timeout" if same_as_original and timed_out else
                   "environment_other" if same_as_original else
                   "module_path_in_error_text" if module_path_only else "extraction_defect")
            cnt[f"{kind}:{cls}"] += 1
            details.append({"model": model, "item": r["item"], "condition": cond, "run": r["run"], "step": n,
                            "kind": kind, "class": cls, "stored": stored, "new": new, "original": old,
                            "db": db, "name": name, "input": act.get("input")})
    return cnt, details


# ---------------------------------------------------------------- level 4: regrade

_GRADER = None


def _regrade_chunk(args):
    global _GRADER
    old_src, data_dir, model, gold_path, lines = args
    _setup(old_src, data_dir)
    from defgate.run_batch import grade_record, load_gold, load_items
    from defgate.semantic_layer import load_layer
    if _GRADER is None:
        layer = load_layer()
        _GRADER = (layer, load_items(), load_gold(gold_path, layer))
    layer, items, gold = _GRADER
    cnt, details = collections.Counter(), []
    for line in lines:
        r = json.loads(line)
        new = grade_record(items[r["item"]], r, r["condition"], gold, layer)
        cnt["episodes"] += 1
        cnt["grade_equal"] += new == r["grade"]
        cnt["outcome_equal"] += new["outcome"] == r["grade"]["outcome"]
        if new != r["grade"]:
            details.append({"model": model, "item": r["item"], "condition": r["condition"], "run": r["run"],
                            "stored": r["grade"], "new": new})
    return cnt, details


def _chunks(path, size=CHUNK):
    buf = []
    with open(path) as f:
        for line in f:
            if line.strip():
                buf.append(line)
                if len(buf) == size:
                    yield buf
                    buf = []
    if buf:
        yield buf


def _parallel(fn, jobs, workers):
    total, details = collections.Counter(), []
    with cf.ProcessPoolExecutor(workers) as ex:
        for cnt, det in ex.map(fn, jobs):
            total.update(cnt)
            details += det
    return total, details


def _serial_retry_of_timeouts(cnt, det):
    """A step whose new replay timed out under parallel load is replayed once more, alone, with the new tools; if it
    now gives the stored observation, it is counted as equal after a serial retry instead of as a mismatch."""
    retry = [d for d in det if isinstance(d["new"], str) and "timed out" in d["new"]]
    if not retry:
        return
    rp = _Replayer()
    for d in retry:
        again = rp.tools(d["condition"], d["db"]).call(d["name"], d["input"])
        d["serial_retry"] = again
        if again == d["stored"]:
            cnt[f"{d['kind']}:{d['class']}"] -= 1
            cnt[f"{d['kind']}:equal_after_serial_retry"] += 1
            d["class"] = "equal_after_serial_retry"


def level_replay(runs, old_src, data_dir, workers):
    out, details = {}, []
    for model, run_dir in runs.items():
        jobs = [(old_src, data_dir, model, ch) for ch in _chunks(pathlib.Path(run_dir) / "episodes.jsonl")]
        cnt, det = _parallel(_replay_chunk, jobs, workers)
        _serial_retry_of_timeouts(cnt, det)
        out[model] = dict(sorted((k, v) for k, v in cnt.items() if v))
        details += det
    steps = sum(v for m in out.values() for k, v in m.items() if k.endswith(":steps"))
    equal = sum(v for m in out.values() for k, v in m.items() if k.endswith(":equal"))
    retried = sum(v for m in out.values() for k, v in m.items() if k.endswith(":equal_after_serial_retry"))
    defects = sum(v for m in out.values() for k, v in m.items() if k.endswith(":extraction_defect"))
    env = sum(v for m in out.values() for k, v in m.items() if ":environment_" in k)
    renamed = sum(v for m in out.values() for k, v in m.items() if k.endswith(":module_path_in_error_text"))
    return {"models": out, "steps": steps, "equal": equal, "equal_after_serial_retry": retried,
            "environment_exceptions": env, "module_path_in_error_text": renamed, "extraction_defects": defects,
            "pass": defects == 0 and steps == equal + retried + env + renamed}, details


def level_regrade(runs, old_src, data_dir, gold, workers, analysis, gold_label):
    from defgate.analysis import MODELS, analyse, dumps
    from defgate.outcomes import dumps_rows, outcome_rows
    out, details = {}, []
    for model, run_dir in runs.items():
        path = pathlib.Path(run_dir) / "episodes.jsonl"
        jobs = [(old_src, data_dir, model, gold, ch) for ch in _chunks(path)]
        cnt, det = _parallel(_regrade_chunk, jobs, workers)
        recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        released = (RELEASE / "outcomes" / f"{model}-outcomes.jsonl").read_text()
        cnt["outcome_rows_byte_equal"] = int(dumps_rows(outcome_rows(recs)) == released)
        out[model] = dict(sorted(cnt.items()))
        details += det
    episodes = sum(m["episodes"] for m in out.values())
    grade_eq = sum(m["grade_equal"] for m in out.values())
    outcome_eq = sum(m["outcome_equal"] for m in out.values())
    rows_eq = all(m["outcome_rows_byte_equal"] for m in out.values())
    res = {"models": out, "episodes": episodes, "outcome_mismatches": episodes - outcome_eq,
           "grade_mismatches": episodes - grade_eq, "outcome_rows_byte_equal": rows_eq}
    if analysis:
        res["analysis_byte_equal"] = dumps(analyse(models=MODELS, gold_label=gold_label)) == pathlib.Path(analysis).read_text()
    res["pass"] = res["outcome_mismatches"] == 0 and res["grade_mismatches"] == 0 and rows_eq and res.get("analysis_byte_equal", True)
    return res, details


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-src", required=True, help="the original source tree (the directory that contains sla/)")
    ap.add_argument("--data-dir", required=True, help="directory that holds livesqlbench-base-lite-sqlite/")
    ap.add_argument("--run", action="append", default=[], help="model=run_dir with episodes.jsonl; repeat per model")
    ap.add_argument("--gold", help="the benchmark authors' ground-truth JSONL (levels 4)")
    ap.add_argument("--analysis", help="the original analysis.json (level 4)")
    ap.add_argument("--gold-label", help="the 'gold' field of the original analysis.json")
    ap.add_argument("--levels", default="1,2,3,4")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-hashes", help="also write SHA-256 of every original prompt here")
    ap.add_argument("--details", help="local directory for per-episode mismatch records (never publish)")
    a = ap.parse_args()
    old_src, data_dir = str(pathlib.Path(a.old_src).resolve()), str(pathlib.Path(a.data_dir).resolve())
    _setup(old_src, data_dir)
    levels = {int(x) for x in a.levels.split(",")}
    runs = dict(s.split("=", 1) for s in a.run)
    if levels & {3, 4} and not runs:
        raise SystemExit("levels 3 and 4 need --run model=dir")
    if 4 in levels and not a.gold:
        raise SystemExit("level 4 needs --gold")
    result, details = {}, {}
    if 1 in levels:
        result["level1_prompts"], hashes = level_prompts()
        if a.prompt_hashes:
            pathlib.Path(a.prompt_hashes).write_text(json.dumps(hashes, indent=1, sort_keys=True) + "\n")
    if 2 in levels:
        result["level2_deletion_sets"] = level_deletion()
    if 3 in levels:
        result["level3_tool_replay"], details["level3"] = level_replay(runs, old_src, data_dir, a.workers)
    if 4 in levels:
        result["level4_regrade"], details["level4"] = level_regrade(runs, old_src, data_dir, a.gold, a.workers,
                                                                    a.analysis, a.gold_label)
    result["pass"] = all(v["pass"] for v in result.values())
    pathlib.Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    if a.details:
        d = pathlib.Path(a.details)
        d.mkdir(parents=True, exist_ok=True)
        for k, v in details.items():
            (d / f"{k}-mismatches.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False, default=str) + "\n" for x in v))
    print(json.dumps(result, indent=1))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
