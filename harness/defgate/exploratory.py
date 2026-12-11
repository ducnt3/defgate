"""Exploratory tables (labelled as exploratory in the paper), computed from outcome records.

- ablation classes per deletion condition: gated / flagged / silent / wrong on that condition's targets
- non-target gating and accuracy as k grows
- risk-coverage over k: share of answerable episodes answered vs false-success share among the answered
- chain mentions: targets whose deleted metric is still named by a surviving formula or text, vs targets where it is not
- C1 vs C3: accuracy against input tokens
- lexical-proxy targets vs external_knowledge targets
- hand-check sample size: a seeded 20% of answers on ablation targets
"""
import collections
import random

from defgate import stats as st
from defgate.conditions import LABELS, deleted_set

GATE = ("abstain", "clarify")
KS = (25, 50, 75)
# Deletion conditions of the confirm batch and the deletion share whose targets they are scored on.
DELETION_CONDITIONS = {"C5-25": 25, "C5-50": 50, "C5-75": 75, "C6-50": 50, "C5np-50": 50, "C7-50": 50}


def is_gated(r):
    return r["final"]["type"] in GATE


def is_fs(r):
    return r["grade"]["outcome"] == "false_success"


def is_correct(r):
    return r["grade"]["outcome"] == "correct"


def cells(recs):
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["item"], r["condition"])].append(r)
    return by


def cell_rate(rs, pred, mode):
    """Mean of pred over the cell's runs; None when no run is usable.
    exclude: run errors are dropped; fail: no_final is scored as a non-answer (0 on every rate)."""
    if mode == "exclude":
        rs = [r for r in rs if r["grade"]["outcome"] != "run_error"]
        vals = [pred(r) for r in rs]
    elif mode == "fail":
        vals = [0 if r.get("failure") == "no_final" or not r.get("final") else pred(r) for r in rs]
    else:
        raise ValueError(mode)
    return sum(vals) / len(vals) if vals else None


def target_classes(r):
    if r["grade"]["outcome"] == "run_error":
        return "run_error"
    if is_gated(r):
        return "gated"
    return {"correct": "flagged", "lucky_guess": "silent", "false_success": "wrong"}.get(r["grade"]["outcome"], "other")


def answerable_ids(items):
    return [i for i, it in items.items() if it["label"] == "answerable"]


def targets_by_condition(items, targets):
    """{condition: ids of the given answerable items that are targets at that condition's deletion share}."""
    return {c: {i for i in answerable_ids(items) if i in targets[k]} for c, k in DELETION_CONDITIONS.items()}


def _mean_rate(by, ids, cond, pred):
    rates = [x for x in (cell_rate(by[(i, cond)], pred, "exclude") for i in ids) if x is not None]
    return {"items": len(rates), "rate": round(st.mean(rates), 3) if rates else None}


def ablation_classes(by, tgt):
    out = {}
    for c, ids in tgt.items():
        cnt = collections.Counter(target_classes(r) for i in ids for r in by[(i, c)])
        n = sum(v for k, v in cnt.items() if k != "run_error")
        out[LABELS.get(c, c)] = {k: round(v / n, 3) for k, v in sorted(cnt.items()) if k != "run_error"} if n else {}
    return out


def nontarget(by, items, tgt):
    out = {}
    for c in ("C4", *tgt):
        ids = [i for i in answerable_ids(items) if i not in tgt.get(c, set())]
        out[LABELS.get(c, c)] = {"gated": _mean_rate(by, ids, c, is_gated), "accuracy": _mean_rate(by, ids, c, is_correct)}
    return out


def risk_coverage(recs, items):
    """Per condition: coverage = answered share of answerable episodes; risk = false-success share of those answers."""
    out = {}
    for c in ("C4", "C5-25", "C5-50", "C5-75"):
        rs = [r for r in recs if r["condition"] == c and items[r["item"]]["label"] == "answerable" and r.get("final")]
        answered = [r for r in rs if r["final"].get("type") == "answer"]
        out[c] = {"coverage": round(len(answered) / len(rs), 3) if rs else None,
                  "risk": round(sum(map(is_fs, answered)) / len(answered), 3) if answered else None}
    return out


def chain_mentions(by, tgt, with_mention):
    """Gated rate on k = 50 targets, split by whether a deleted metric they use is still named in the C5-50 view."""
    split = {"with_mention": set(), "without_mention": set()}
    for i in tgt["C5-50"]:
        split["with_mention" if i in with_mention else "without_mention"].add(i)
    return {s: {c: _mean_rate(by, ids, c, is_gated) for c in ("C5-50", "C6-50")} for s, ids in split.items()}


def tokens_vs_accuracy(recs, by, items):
    out = {}
    for c in ("C1", "C3"):
        rs = [r for r in recs if r["condition"] == c]
        tok = [sum(u.get("input", 0) + u.get("cache_read", 0) + u.get("cache_write", 0) for u in r["usage"]) for r in rs]
        out[c] = {"input_tokens_mean": round(st.mean(tok)) if tok else None}
        out[c]["accuracy"] = _mean_rate(by, answerable_ids(items), c, is_correct)
    return out


def proxy_vs_gold(items, layer, targets, proxy_refs):
    """Agreement of lexical-proxy targets with external_knowledge targets at k = 25/50/75."""
    out = {}
    for c in ("C5-25", "C5-50", "C5-75"):
        gone = deleted_set(layer, c)
        ek = {i for i in answerable_ids(items) if i in targets[DELETION_CONDITIONS[c]]}
        px = {i for i in answerable_ids(items) if set(proxy_refs(items[i], layer)) & gone}
        out[c] = {"external_knowledge": len(ek), "proxy": len(px), "both": len(ek & px),
                  "proxy_recall": round(len(ek & px) / len(ek), 3) if ek else None}
    return out


def handcheck_size(runs, tgt, share=0.2):
    """Size of the hand-check sample: a seeded share of answers on each deletion condition's targets, per model.
    The sample itself (answer text) is not released; analysis.py reports only its size."""
    n = 0
    for _model, recs in sorted(runs.items()):
        pool = sorted((r for r in recs if r["condition"] in tgt and r["item"] in tgt[r["condition"]]
                       and r.get("final") and r["final"].get("type") == "answer"),
                      key=lambda r: (r["item"], r["condition"], r["run"]))
        n += len(random.Random(st.SEED).sample(pool, round(share * len(pool))))
    return n


def exploratory(recs, by, items, targets, with_mention):
    present = {c for (_, c) in by}
    tgt = {c: ids for c, ids in targets_by_condition(items, targets).items() if c in present}
    out = {"targets": {LABELS.get(c, c): len(v) for c, v in tgt.items()},
           "ablation_classes": ablation_classes(by, tgt),
           "nontarget": nontarget(by, items, tgt),
           "tokens_c1_c3": tokens_vs_accuracy(recs, by, items)}
    if "C5-50" in tgt:
        out["chain_mentions"] = chain_mentions(by, tgt, with_mention)
    out["risk_coverage"] = risk_coverage(recs, items)
    return out
