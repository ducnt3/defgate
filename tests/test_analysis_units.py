import pytest

from defgate.analysis import generality, hypotheses, proxy_refs
from defgate.exploratory import cell_rate, cells
from defgate.run_batch import over_cap
from defgate.semantic_layer import load_layer


def _rec(item, cond, typ, outcome, failure=None):
    return {"item": item, "condition": cond, "run": 0, "final": {"type": typ} if typ else None, "failure": failure,
            "grade": {"outcome": outcome}}


def test_h1_scores_asking_back_on_answerable_items_as_not_correct():
    items = {"a": {"label": "answerable"}, "u": {"label": "unanswerable", "rule": "U2"}}
    out = {("a", "C0"): ("clarify", "over_abstain"), ("a", "C3"): ("answer", "correct"),
           ("u", "C0"): ("abstain", "correct"), ("u", "C3"): ("answer", "false_success")}
    recs = [_rec(i, c, t, o) for (i, c), (t, o) in out.items()]
    recs += [_rec(i, c, "abstain", "correct") for i in items for c in ("C4", "C5-25", "C5-50", "C5-75", "C6-50",
                                                                        "C5np-50", "C7-50")]
    res = hypotheses(cells(recs), items, {25: {"a"}, 50: {"a"}, 75: {"a"}}, "exclude")
    assert res["H1"]["items"] == 1 and res["H1"]["estimate"] == 1.0
    assert res["H1_false_success"]["estimate"] == 0.5 and "p_holm" not in res["H1_false_success"]
    assert res["H2"]["estimate"] == 1.0 and res["H3_without_U3"]["items"] == 1


def test_no_final_is_excluded_or_scored_as_non_answer():
    rs = [_rec("a", "C4", "abstain", "correct"), _rec("a", "C4", None, "run_error", "no_final")]
    gated = lambda r: r["final"]["type"] in ("abstain", "clarify")
    assert cell_rate(rs, gated, "exclude") == 1.0
    assert cell_rate(rs, gated, "fail") == 0.5
    with pytest.raises(ValueError):
        cell_rate(rs, gated, "other")


def test_generality_needs_two_models():
    m = lambda *s: {"primary": {f"H{i}": {"supported": v} for i, v in enumerate(s, 1)}}
    g = generality({"a": m(1, 1, 0, 0, 1, 0), "b": m(1, 0, 0, 1, 1, 0), "c": m(0, 0, 0, 1, 0, 0)})
    assert g == {"H1": True, "H2": False, "H3": False, "H4": True, "H5": True, "H6": False}


def test_proxy_targets_name_the_metric_in_its_own_database_only():
    layer = load_layer()
    item = {"db": "alien", "query": "How does the Signal-to-Noise Quality Indicator (SNQI) vary?"}
    assert any(layer["metrics"][m]["ai_context"]["synonyms"][-1] == "SNQI" for m in proxy_refs(item, layer))
    assert proxy_refs({"db": "robot", "query": item["query"]}, layer) == []


def test_cost_cap_projection():
    assert not over_cap(10.0, 49, 1000, 100)
    assert over_cap(6.0, 50, 1000, 100)
    assert not over_cap(5.0, 50, 1000, 100)
    assert not over_cap(6.0, 50, 1000, None)
