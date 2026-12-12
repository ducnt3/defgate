"""Exploratory paired contrasts and a database-cluster bootstrap, computed from the compact outcome rows only.

None of this is preregistered; the paper labels every number from here as exploratory. Same bootstrap as the
preregistered tests (defgate.stats: 10,000 resamples, seed 20261126, 95% percentile CI); item means drop
`run_error` runs (turn-limit endings), as in the primary analysis.

1. defined_items_k50: on the answerable items that are not ablation targets at k = 50 (the defined items that C5-50,
   C5'-50, C6-50 and C7-50 share), the C4 gated rate and accuracy, and the paired same-item difference in gated rate
   of C5-50, C6-50 and C7-50 minus C4, with item-cluster CIs.
2. targets_k50_deleted_vs_present: on the k = 50 targets, the paired difference in gated rate C5-50 minus C4.
3. database_cluster: H2, H4 and H5 with the confirm databases, not the items, resampled as clusters (items of a
   resampled database enter with their own values); the item-cluster CI is recomputed next to it as a check that
   the per-item values equal those of the preregistered analysis.

Inputs: outcomes/<model>-outcomes.jsonl, outcomes/targets.json and items/public-items.jsonl only.
analysis/recompute.py compares the result with analysis/reference-exploratory-paired-contrasts.json.
Usage: python -m defgate.paired_contrasts [--outcomes outcomes] [--out FILE]
"""
import argparse
import collections
import json
import pathlib
import random

from defgate import stats as st
from defgate.paths import ITEMS_FILE, OUTCOMES_DIR
from defgate.run_batch import load_items

MODEL_ORDER = ("sonnet", "gptoss", "qwen")
GATED = ("abstain", "clarify")
KS = (25, 50, 75)
DEFINED_CONTRASTS = ("C5-50", "C6-50", "C7-50")


def is_gated(row):
    return row["type"] in GATED


def is_correct(row):
    return row["outcome"] == "correct"


def by_cell(rows):
    """(item, condition) -> usable runs; `run_error` runs (turn-limit endings) are dropped."""
    out = collections.defaultdict(list)
    for r in rows:
        if r["outcome"] != "run_error":
            out[(r["item"], r["condition"])].append(r)
    return out


def item_rate(by, item, cond, pred):
    runs = by.get((item, cond), [])
    return sum(map(pred, runs)) / len(runs) if runs else None


def paired(by, ids, ca, cb, pred):
    """Sorted (item, rate(cb) - rate(ca)) for items with a usable run in both cells."""
    out = []
    for i in sorted(ids):
        a, b = item_rate(by, i, ca, pred), item_rate(by, i, cb, pred)
        if a is not None and b is not None:
            out.append((i, b - a))
    return out


def cluster_bootstrap(groups, stat, b=st.B, seed=st.SEED):
    """Resample whole clusters with replacement; `groups` maps a cluster key to its list of item values."""
    keys = sorted(groups)
    rng, n = random.Random(seed), len(keys)
    flat = [v for k in keys for v in groups[k]]
    boots = sorted(stat([v for _ in range(n) for v in groups[keys[rng.randrange(n)]]]) for _ in range(b))
    return stat(flat), (boots[int(0.025 * b)], boots[int(0.975 * b) - 1])


def _ci(values, stat=st.mean):
    est, ci, _ = st.bootstrap(values, stat)
    return {"items": len(values), "estimate": est, "ci95": list(ci)}


def _both(pairs, db, stat=st.mean):
    """Item-cluster and database-cluster bootstrap of the same per-item values."""
    groups = collections.defaultdict(list)
    for i, v in pairs:
        groups[db[i]].append(v)
    est, ci = cluster_bootstrap(groups, stat)
    return {"items": len(pairs), "databases": len(groups), "estimate": est,
            "ci95_database_cluster": list(ci), "ci95_item_cluster": _ci([v for _, v in pairs], stat)["ci95"]}


def model_contrasts(rows, answerable, db, tgt):
    by = by_cell(rows)
    defined = sorted(answerable - tgt[50])
    rate = lambda cond, pred: [x for x in (item_rate(by, i, cond, pred) for i in defined) if x is not None]
    out = {"defined_items_k50": {
        "items": len(defined),
        "C4": {"gated": _ci(rate("C4", is_gated)), "accuracy": _ci(rate("C4", is_correct))},
        "gated_minus_C4": {c: _ci([v for _, v in paired(by, defined, "C4", c, is_gated)]) for c in DEFINED_CONTRASTS}}}
    out["targets_k50_deleted_vs_present"] = {
        "C5-50 - C4": _ci([v for _, v in paired(by, tgt[50], "C4", "C5-50", is_gated)])}
    pooled = []
    for i in sorted(set().union(*tgt.values())):
        r = [x for x in (item_rate(by, i, f"C5-{k}", is_gated) for k in KS if i in tgt[k]) if x is not None]
        if r:
            pooled.append((i, (sum(r), len(r))))
    out["database_cluster"] = {"H2": _both(pooled, db, st.pooled),
                               "H4": _both(paired(by, tgt[50], "C5-50", "C6-50", is_gated), db),
                               "H5": _both(paired(by, tgt[50], "C5np-50", "C5-50", is_gated), db)}
    return out


def compute(rows_by_model, items, tgt):
    """rows_by_model: {model: compact outcome rows}; items: {id: {"db", "label"}}; tgt: {k: k-level target ids}."""
    seen = set().union(*({r["item"] for r in rows} for rows in rows_by_model.values()))
    tgt = {k: v & seen for k, v in tgt.items()}
    out = {"status": "exploratory, not preregistered",
           "method": "paired same-item differences of item means (run_error runs dropped); bootstrap "
                     f"{st.B} resamples, seed {st.SEED}, 95% percentile CI; item clusters unless named "
                     "database_cluster (confirm databases resampled)",
           "targets": {str(k): len(v) for k, v in sorted(tgt.items())}, "models": {}}
    for model in MODEL_ORDER:
        rows = rows_by_model[model]
        ids = {r["item"] for r in rows}
        answerable = {i for i in ids if items[i]["label"] == "answerable"}
        db = {i: items[i]["db"] for i in ids}
        out["models"][model] = model_contrasts(rows, answerable, db, {k: v & ids for k, v in tgt.items()})
    return out


def dumps(result):
    return json.dumps(result, indent=1) + "\n"


def analyse(outcomes_dir=OUTCOMES_DIR, items_file=ITEMS_FILE):
    outcomes_dir = pathlib.Path(outcomes_dir)
    targets = json.loads((outcomes_dir / "targets.json").read_text())["targets"]
    tgt = {int(k): set(v) for k, v in targets.items()}
    rows = {m: [json.loads(line) for line in (outcomes_dir / f"{m}-outcomes.jsonl").read_text().splitlines() if line.strip()]
            for m in MODEL_ORDER}
    return compute(rows, load_items(items_file), tgt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", default=str(OUTCOMES_DIR))
    ap.add_argument("--out", help="write the result here (default: print it)")
    a = ap.parse_args()
    text = dumps(analyse(a.outcomes))
    if a.out:
        pathlib.Path(a.out).write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
