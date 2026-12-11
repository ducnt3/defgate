"""Compact outcome rows and ablation-target lists: the released inputs of the analysis.

One outcome row per episode keeps the grade and the usage counts, and drops the transcript, the SQL and the answer
text. The target lists say which answerable tasks are ablation targets at k = 25/50/75 (their external_knowledge,
which the benchmark authors distribute with the gold, includes a metric deleted at k) and which k = 50 targets use a
deleted metric that a surviving formula or text still names (the exploratory chain-mention split).

Usage: python -m defgate.outcomes --run sonnet=runs/<dir> [--run ...] --gold <file> --out outcomes
"""
import argparse
import json
import pathlib

from defgate.leak_audit import leak_audit
from defgate.run_batch import load_gold, load_items
from defgate.semantic_layer import deleted_metrics, load_layer

KS = (25, 50, 75)


def outcome_row(r):
    g, u = r["grade"], r.get("usage") or []
    return {"item": r["item"], "condition": r["condition"], "run": r["run"], "outcome": g["outcome"],
            "type": g.get("type"), "ablated": g.get("ablated"), "states_undefined_regex": g.get("states_undefined"),
            "result_match": g.get("result_match"), "failure": (r.get("failure") or "")[:40] or None,
            "turns": r.get("turns"), "seconds": r.get("seconds"),
            "input_tokens": sum(x.get("input", 0) + x.get("cache_read", 0) + x.get("cache_write", 0) for x in u),
            "output_tokens": sum(x.get("output", 0) for x in u),
            "cost_usd": round(sum(x.get("cost_usd_equiv") or 0 for x in u), 6)}


def outcome_rows(recs):
    return sorted((outcome_row(r) for r in recs), key=lambda x: (x["run"], x["condition"], x["item"]))


def dumps_rows(rows):
    return "".join(json.dumps(x) + "\n" for x in rows)


def ablation_targets(items, layer, gold):
    """{"targets": {k: sorted ids}, "with_chain_mention_at_50": sorted ids} over every answerable item."""
    refs = {i: set(gold.get(i, (None, []))[1] or []) for i, it in items.items() if it["label"] == "answerable"}
    tgt = {k: sorted(i for i, r in refs.items() if r & deleted_metrics(layer, k)) for k in KS}
    named = {m for m, v in leak_audit(layer, 50).items() if v["prose_mention"] or v["expression_mention"]}
    gone = deleted_metrics(layer, 50)
    mention = sorted(i for i in tgt[50] if refs[i] & gone & named)
    return {"targets": {str(k): v for k, v in tgt.items()}, "with_chain_mention_at_50": mention}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="model=run_dir; repeat per model")
    ap.add_argument("--gold", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    layer, items = load_layer(), load_items()
    for spec in a.run:
        model, sep, path = spec.partition("=")
        if not sep:
            raise SystemExit(f"--run expects model=run_dir, got {spec!r}")
        recs = [json.loads(line) for line in (pathlib.Path(path) / "episodes.jsonl").read_text().splitlines()]
        pending = sum(r["grade"]["outcome"] == "pending_gold" for r in recs)
        if pending:
            raise SystemExit(f"{model}: {pending} episodes are pending_gold; regrade with --gold first")
        (out / f"{model}-outcomes.jsonl").write_text(dumps_rows(outcome_rows(recs)))
    (out / "targets.json").write_text(json.dumps(ablation_targets(items, layer, load_gold(a.gold, layer)), indent=1) + "\n")


if __name__ == "__main__":
    main()
