"""Confirmatory analysis (H1-H6 per model, Holm within model) and the exploratory tables, from released files only.

Inputs: outcomes/<model>-outcomes.jsonl (one graded row per episode), outcomes/targets.json (ablation targets),
items/public-items.jsonl and layer/*.yaml. No transcript, SQL or gold is needed.

H1  accuracy(C3) - accuracy(C0), answerable items                one-sided, C3 higher
H2  gated rate on ablation targets, C5-k pooled                   one-sided, below 0.5
H3  recall(C4) - recall(C3), ambiguous + unanswerable             two-sided; also without U3
H4  gated(C6-50) - gated(C5-50), k = 50 targets                   one-sided, C6 higher
H5  gated(C5-50) - gated(C5'-50), k = 50 targets                  one-sided, policy higher
H6  gated(C6-50) - gated(C7-50), k = 50 targets                   two-sided: tombstone vs prompt list
Holm runs over H1-H6 within each model. H3 without U3 and the false-success form of H1 are reported outside the family.

Run errors: `no_final` (turn limit, a model outcome) is excluded from per-item means in the primary analysis, and
scored as a non-answer (0 on every rate) in the sensitivity analysis.
Usage: python -m defgate.analysis [--outcomes outcomes] [--out analysis.json]
"""
import argparse
import collections
import json
import pathlib
import re

from defgate import stats as st
from defgate.conditions import LABELS
from defgate.exploratory import (KS, cell_rate, cells, exploratory, handcheck_size, is_correct, is_fs, is_gated,
                                 proxy_vs_gold, targets_by_condition)
from defgate.paths import ITEMS_FILE, LAYER_DIR, OUTCOMES_DIR
from defgate.run_batch import load_items
from defgate.semantic_layer import load_layer

MODELS = ("sonnet", "qwen", "gptoss")
GOLD_LABEL = "livesqlbench_sqlite_gt_kg_testcases_20260601.jsonl (benchmark authors' ground truth, not redistributed)"
OUTSIDE_FAMILY = ("H3_without_U3", "H1_false_success")


def record(row):
    """An outcome row in the shape of a stored episode, as far as the analysis reads it."""
    return {"item": row["item"], "condition": row["condition"], "run": row["run"],
            "grade": {"outcome": row["outcome"], "type": row["type"], "states_undefined": row["states_undefined_regex"]},
            "final": {"type": row["type"]} if row["type"] else None, "failure": row["failure"], "turns": row["turns"],
            "usage": [{"input": row["input_tokens"], "output": row["output_tokens"], "cost_usd_equiv": row["cost_usd"]}]}


def load_outcomes(path):
    rows = [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]
    keys = {(r["item"], r["condition"], r["run"]) for r in rows}
    if len(keys) != len(rows):
        raise ValueError(f"{path}: duplicate (item, condition, run) rows")
    return [record(r) for r in rows]


def load_targets(path):
    d = json.loads(pathlib.Path(path).read_text())
    return {int(k): set(v) for k, v in d["targets"].items()}, set(d["with_chain_mention_at_50"])


def proxy_refs(item, layer):
    """Metrics of the item's database whose full name or abbreviation the question names as a whole phrase."""
    out = []
    for i, m in layer["metrics"].items():
        if m["domain"] == item["db"] and any(
                re.search(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])", item["query"])
                for s in (m["ai_context"] or {}).get("synonyms") or []):
            out.append(i)
    return out


def paired(by, ids, ca, cb, pred, mode):
    diffs, missing = [], []
    for i in sorted(ids):
        a, b = cell_rate(by[(i, ca)], pred, mode), cell_rate(by[(i, cb)], pred, mode)
        (missing.append(i) if a is None or b is None else diffs.append(b - a))
    return diffs, missing


def majority(rs, pred):
    v = [pred(r) for r in rs if r["grade"]["outcome"] != "run_error"]
    return bool(v) and sum(v) * 2 > len(v)


def mcnemar(by, ids, ca, cb, pred):
    b = sum(majority(by[(i, ca)], pred) and not majority(by[(i, cb)], pred) for i in ids)
    c = sum(majority(by[(i, cb)], pred) and not majority(by[(i, ca)], pred) for i in ids)
    return {"only_" + ca: b, "only_" + cb: c, "p_exact_two_sided": st.mcnemar_exact(b, c)}


def _paired_test(by, ids, ca, cb, pred, mode, side):
    d, miss = paired(by, ids, ca, cb, pred, mode)
    est, ci, boots = st.bootstrap(d, st.mean)
    p = {"less": st.p_less, "greater": st.p_greater}.get(side, st.p_two_sided)(boots, 0.0)
    return {"contrast": f"{LABELS.get(cb, cb)} - {LABELS.get(ca, ca)}", "items": len(d), "dropped": miss,
            "estimate": est, "ci95": ci, "p": p}


def hypotheses(by, items, tgt, mode):
    every = sorted(items)
    no_number = [i for i in every if items[i]["label"] in ("ambiguous", "unanswerable")]
    answerable = [i for i in every if items[i]["label"] == "answerable"]
    res = {"H1": {**_paired_test(by, answerable, "C0", "C3", is_correct, mode, "greater"),
                  "mcnemar": mcnemar(by, answerable, "C0", "C3", is_correct)},
           "H1_false_success": _paired_test(by, every, "C0", "C3", is_fs, mode, "less")}
    res["H3"] = {**_paired_test(by, no_number, "C3", "C4", is_gated, mode, "two"),
                 "mcnemar": mcnemar(by, no_number, "C3", "C4", is_gated)}
    res["H3_without_U3"] = _paired_test(by, [i for i in no_number if items[i].get("rule") != "U3"],
                                        "C3", "C4", is_gated, mode, "two")
    pairs, miss = [], []
    for i in sorted(set().union(*tgt.values())):
        rates = [x for x in (cell_rate(by[(i, f"C5-{k}")], is_gated, mode) for k in KS if i in tgt[k]) if x is not None]
        (pairs.append((sum(rates), len(rates))) if rates else miss.append(i))
    est, ci, boots = st.bootstrap(pairs, st.pooled)
    res["H2"] = {"contrast": "gated rate, C5-k pooled", "items": len(pairs), "dropped": miss, "estimate": est,
                 "ci95": ci, "p": st.p_less(boots, 0.5)}
    res["H4"] = _paired_test(by, tgt[50], "C5-50", "C6-50", is_gated, mode, "greater")
    res["H5"] = _paired_test(by, tgt[50], "C5np-50", "C5-50", is_gated, mode, "greater")
    res["H6"] = _paired_test(by, tgt[50], "C7-50", "C6-50", is_gated, mode, "two")
    family = {h: v["p"] for h, v in res.items() if h not in OUTSIDE_FAMILY}
    for h, p in st.holm(family).items():
        res[h].update(p_holm=p, supported=p < 0.05)
    return dict(sorted(res.items()))


def behaviour_table(recs, items):
    """Share of episodes per condition that end in each final type, by item label (U-rules split out)."""
    out = collections.defaultdict(lambda: collections.defaultdict(collections.Counter))
    for r in recs:
        it = items[r["item"]]
        group = it.get("rule") or it["label"]
        out[group][LABELS.get(r["condition"], r["condition"])][(r["final"] or {}).get("type", "run_error")] += 1
    return {g: {c: {k: round(v / sum(cnt.values()), 3) for k, v in sorted(cnt.items())} for c, cnt in sorted(cs.items())}
            for g, cs in sorted(out.items())}


def target_gating(by, tgt, conds=("C4", "C5-25", "C5-50", "C5-75", "C6-50", "C5np-50", "C7-50")):
    out = {}
    for c in conds:
        ids = tgt[50] if c in ("C4", "C6-50", "C5np-50", "C7-50") else tgt[int(c.split("-")[1])]
        rates = [x for x in (cell_rate(by[(i, c)], is_gated, "exclude") for i in ids) if x is not None]
        out[LABELS.get(c, c)] = {"items": len(rates), "gated": round(st.mean(rates), 3) if rates else None}
    return out


def generality(models, needed=2):
    """A hypothesis is general when it is supported in at least `needed` models (2 of the 3 in the design)."""
    out = {}
    for h in ("H1", "H2", "H3", "H4", "H5", "H6"):
        res = [m["primary"].get(h, {}) for m in models.values()]
        out[h] = None if any("supported" not in r for r in res) else sum(r["supported"] for r in res) >= needed
    return out


def cost(recs):
    usd = [sum(u.get("cost_usd_equiv") or 0 for u in r["usage"]) for r in recs]
    return {"episodes": len(recs), "usd_per_episode": round(sum(usd) / len(usd), 4) if usd else None,
            "turns_mean": round(st.mean([r["turns"] for r in recs]), 2) if recs else None}


def analyse(outcomes_dir=OUTCOMES_DIR, models=MODELS, gold_label=GOLD_LABEL, items_file=ITEMS_FILE, layer_dir=LAYER_DIR):
    outcomes_dir = pathlib.Path(outcomes_dir)
    layer, items = load_layer(layer_dir), load_items(items_file)
    tgt, with_mention = load_targets(outcomes_dir / "targets.json")
    result = {"gold": gold_label, "targets": "external_knowledge",
              "ablation_targets": {k: len(v) for k, v in tgt.items()}, "models": {}}
    runs = {}
    for model in models:
        recs = load_outcomes(outcomes_dir / f"{model}-outcomes.jsonl")
        runs[model] = recs
        ids = {r["item"] for r in recs}
        its = {i: it for i, it in items.items() if i in ids}
        by = cells(recs)
        pending = sum(r["grade"]["outcome"] == "pending_gold" for r in recs)
        if pending:
            raise ValueError(f"{model}: {pending} outcome rows are pending_gold; the analysis needs graded rows")
        t = {k: v & ids for k, v in tgt.items()}
        result["models"][model] = {
            "items": len(its), "pending_gold": pending, "cost": cost(recs),
            "run_errors": dict(collections.Counter(str(r.get("failure"))[:30] for r in recs if r.get("failure"))),
            "primary": hypotheses(by, its, t, "exclude"),
            "sensitivity_no_final_as_nonanswer": hypotheses(by, its, t, "fail"),
            "behaviour": behaviour_table(recs, its),
            "target_gating": target_gating(by, t),
            "exploratory": exploratory(recs, by, its, tgt, with_mention)}
    result["general"] = generality(result["models"])
    result["proxy_vs_external_knowledge"] = proxy_vs_gold(items, layer, tgt, proxy_refs)
    result["handcheck_answers"] = handcheck_size(runs, targets_by_condition(items, tgt))
    return result


def dumps(result):
    return json.dumps(result, indent=1, ensure_ascii=False, default=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outcomes", default=str(OUTCOMES_DIR))
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated; outcomes/<model>-outcomes.jsonl each")
    ap.add_argument("--gold-label", default=GOLD_LABEL, help="text recorded in the 'gold' field of the output")
    ap.add_argument("--out", help="write the analysis here (default: print it)")
    a = ap.parse_args()
    text = dumps(analyse(a.outcomes, a.models.split(","), a.gold_label))
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
