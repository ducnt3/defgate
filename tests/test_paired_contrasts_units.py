"""Exploratory paired contrasts: per-item values, run_error handling and the cluster bootstrap."""
from defgate import stats as st
from defgate.paired_contrasts import by_cell, cluster_bootstrap, compute, paired


def row(item, cond, typ, outcome="correct", run=0):
    return {"item": item, "condition": cond, "run": run, "type": typ, "outcome": outcome}


def test_paired_drops_run_error_runs_and_items_without_a_usable_cell():
    rows = [row("a", "C4", "answer"), row("a", "C5-50", "abstain"), row("a", "C5-50", None, "run_error", 1),
            row("b", "C4", "answer"), row("b", "C5-50", None, "run_error")]
    assert paired(by_cell(rows), {"a", "b"}, "C4", "C5-50", lambda r: r["type"] in ("abstain", "clarify")) == [("a", 1.0)]


def test_one_item_per_cluster_reproduces_the_item_bootstrap():
    values = [0.0, 0.5, 1.0, 1.0, 0.0, 0.5, 1.0]
    groups = {f"db{i}": [v] for i, v in enumerate(values)}
    est, ci = cluster_bootstrap(groups, st.mean)
    item_est, item_ci, _ = st.bootstrap(values, st.mean)
    assert est == item_est and ci == item_ci


def test_whole_clusters_are_resampled():
    est, ci = cluster_bootstrap({"x": [1.0, 1.0], "y": [0.0, 0.0]}, st.mean, b=200)
    assert est == 0.5 and ci == (0.0, 1.0)


def test_compute_reports_defined_and_target_contrasts_per_model():
    items = {"t": {"db": "d1", "label": "answerable"}, "u": {"db": "d2", "label": "answerable"},
             "q": {"db": "d1", "label": "unanswerable"}}
    rows = []
    for cond, t_type, u_type in (("C4", "answer", "answer"), ("C5-25", "answer", "answer"), ("C5-50", "abstain", "clarify"),
                                 ("C5-75", "abstain", "answer"), ("C5np-50", "answer", "answer"),
                                 ("C6-50", "abstain", "answer"), ("C7-50", "abstain", "answer")):
        rows += [row("t", cond, t_type), row("u", cond, u_type), row("q", cond, "abstain")]
    out = compute({m: rows for m in ("sonnet", "gptoss", "qwen")}, items, {25: set(), 50: {"t"}, 75: {"t"}})
    m = out["models"]["qwen"]
    assert out["targets"] == {"25": 0, "50": 1, "75": 1}
    assert m["defined_items_k50"]["items"] == 1
    assert m["defined_items_k50"]["gated_minus_C4"]["C5-50"]["estimate"] == 1.0
    assert m["defined_items_k50"]["gated_minus_C4"]["C6-50"]["estimate"] == 0.0
    assert m["targets_k50_deleted_vs_present"]["C5-50 - C4"]["estimate"] == 1.0
    assert m["database_cluster"]["H2"]["estimate"] == 1.0 and m["database_cluster"]["H5"]["databases"] == 1
