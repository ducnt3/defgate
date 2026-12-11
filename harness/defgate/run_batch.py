"""Run items x conditions x repeats; append episodes + grades to one JSONL per run directory (resumable).

Usage:
  python -m defgate.run_batch --split confirm --conditions C0,C4 --runs 2 --model api:claude-sonnet-5-5 \
      --run-dir runs/<name> [--labels unanswerable] [--limit N] [--gold <file>] [--cap-usd 600]
  python -m defgate.run_batch --regrade --run-dir runs/<name> --gold <file>

--gold: JSONL with the benchmark authors' ground truth (obtained from them; not redistributed here): one object per task
with instance_id, sol_sql and external_knowledge (KB ids). Without it, answers to answerable/ambiguous items and
abstentions on answerable items are graded pending_gold and regraded later with --regrade.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import json
import pathlib
import re
import subprocess
import threading

from defgate.conditions import CONFIRM_CONDITIONS, CONDITIONS, build, deleted_set
from defgate.episode_loop import EN, run_episode
from defgate.grader import grade
from defgate.model_adapters import make_backend
from defgate.paths import ITEMS_FILE, ROOT
from defgate.semantic_layer import DATASET_REVISION, load_layer
from defgate.sqlite_client import SqliteSqlClient
from defgate.tools import PublicAgentTools


class KeysExhausted(RuntimeError):
    """Every Claude API key of the pool is out of credit."""


def load_items(path=ITEMS_FILE):
    return {it["id"]: it for it in map(json.loads, open(path))}


def load_gold(path, layer):
    """{task id: (gold statements, metric ids the task builds on)} from the ground-truth file."""
    if not path:
        return {}
    kb_metric = {(m["domain"], m["x_sla"]["kb_id"]): i for i, m in layer["metrics"].items()}
    gold = {}
    for r in map(json.loads, open(path)):
        sol = r.get("sol_sql") or []
        db = r.get("selected_database") or re.sub(r"(_M)?_\d+$", "", r["instance_id"])  # "<db>_<n>" or "<db>_M_<n>"
        refs = [kb_metric[db, k] for k in r.get("external_knowledge") or [] if (db, k) in kb_metric]
        gold[r["instance_id"]] = ([sol] if isinstance(sol, str) else sol, refs)
    return gold


def grade_record(item, ep, cond, gold, layer):
    base = item.get("base_task", item["id"])
    sol, refs = gold.get(base, (None, None))
    return grade(item, ep, sol or None, deleted_set(layer, cond), refs)


def episode_cost(rec):
    return sum(u.get("cost_usd_equiv") or 0 for u in rec.get("usage") or [])


def over_cap(spent, finished, total, cap, min_episodes=50):
    """True once enough episodes have finished for the projection spent/finished*total to pass the cap."""
    return bool(cap) and finished >= min_episodes and spent / finished * total > cap


def regrade(run_dir, gold_path):
    if not gold_path:
        raise SystemExit("--regrade needs --gold")
    out = pathlib.Path(run_dir) / "episodes.jsonl"
    layer, items = load_layer(), load_items()
    gold = load_gold(gold_path, layer)
    recs = [json.loads(line) for line in open(out)]
    for r in recs:
        r["grade"] = grade_record(items[r["item"]], r, r["condition"], gold, layer)
    out.write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in recs))
    print(f"regraded {len(recs)} episodes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--labels", help="comma-separated item labels to keep (answerable, ambiguous, unanswerable)")
    ap.add_argument("--items", help="comma-separated item ids; restricts the split")
    ap.add_argument("--conditions", default=",".join(CONFIRM_CONDITIONS))
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--model", default="cli:claude-sonnet-5-5")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--gold")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--regrade", action="store_true")
    ap.add_argument("--cap-usd", type=float, help="stop once the projected cost of the whole run passes this cap")
    a = ap.parse_args()
    if a.regrade:
        return regrade(a.run_dir, a.gold)

    conds = a.conditions.split(",")
    unknown = [c for c in conds if c not in CONDITIONS]
    if unknown:
        raise SystemExit(f"unknown conditions {unknown}; expected some of {CONDITIONS}")
    run_dir = pathlib.Path(a.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out = run_dir / "episodes.jsonl"
    done = {(r["item"], r["condition"], r["run"]) for r in map(json.loads, open(out))} if out.exists() else set()
    items, layer = load_items(), load_layer()
    gold = load_gold(a.gold, layer)
    ids = [i for i, it in items.items() if it["split"] == a.split
           and (not a.labels or it["label"] in a.labels.split(","))
           and (not a.items or i in a.items.split(","))][: a.limit]
    harness_commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (run_dir / "run-config.json").write_text(json.dumps({
        "split": a.split, "labels": a.labels, "conditions": conds, "runs": a.runs, "model": a.model,
        "gold": a.gold, "dataset_revision": DATASET_REVISION, "harness_commit": harness_commit, "items": len(ids),
        "started": dt.datetime.now().isoformat(timespec="seconds")}, indent=1))

    backend = make_backend(a.model)
    built = {(c, db): build(c, layer, db, a.max_turns) for c in conds for db in {items[i]["db"] for i in ids}}
    lock = threading.Lock()

    def job(item_id, cond, run):
        item = items[item_id]
        prompt, lv = built[cond, item["db"]]
        sql = SqliteSqlClient(item["db"])
        try:
            ep = run_episode(item["query"], prompt, PublicAgentTools(sql, lv), backend, a.max_turns, EN)
        finally:
            sql.close()
        if "API keys exhausted" in str(ep.get("failure") or ""):
            raise KeysExhausted(ep["failure"])  # not the model's outcome: leave the episode unrecorded and stop
        g = grade_record(item, ep, cond, gold, layer)
        rec = {"item": item_id, "condition": cond, "run": run, "model": a.model, "grade": g, **ep,
               "ts": dt.datetime.now().isoformat(timespec="seconds")}
        with lock, open(out, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return g["outcome"], episode_cost(rec)

    todo = [(i, c, r) for r in range(a.runs) for c in conds for i in ids if (i, c, r) not in done]
    print(f"{len(todo)} episodes to run ({len(done)} already done)", flush=True)
    spent = sum(map(episode_cost, map(json.loads, open(out)))) if out.exists() else 0.0
    finished, total = len(done), len(done) + len(todo)
    ex = cf.ThreadPoolExecutor(a.workers)
    try:
        for n, fut in enumerate(cf.as_completed([ex.submit(job, *t) for t in todo]), 1):
            try:
                o, usd = fut.result()
                spent, finished = spent + usd, finished + 1
            except KeysExhausted as e:
                print(f"STOP: {str(e)[:160]}", flush=True)
                ex.shutdown(wait=True, cancel_futures=True)
                return 3
            except Exception as e:  # keep the batch going; the episode is simply retried on resume
                o = f"error {e}"[:120]
            if n % 10 == 0 or n == len(todo):
                print(f"{n}/{len(todo)} last={o} spent={spent:.2f}", flush=True)
            if over_cap(spent, finished, total, a.cap_usd):
                print(f"STOP: projected {spent / finished * total:.2f} USD passes the cap of {a.cap_usd} USD", flush=True)
                ex.shutdown(wait=True, cancel_futures=True)
                return 2
    finally:
        ex.shutdown(wait=True)


if __name__ == "__main__":
    raise SystemExit(main())
