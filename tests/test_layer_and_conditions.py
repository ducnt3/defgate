import pytest

from conftest import needs_data
from defgate.conditions import CONFIRM_CONDITIONS, POLICY, build, deleted_set, with_dependents
from defgate.layer_build import split_name, write_layer
from defgate.leak_audit import leak_audit
from defgate.paths import LAYER_DIR
from defgate.semantic_layer import deleted_metrics, load_layer, scrub_exact, view


def test_split_name_takes_trailing_abbreviation_only():
    assert split_name("Signal-to-Noise Quality Indicator (SNQI)") == ("Signal-to-Noise Quality Indicator", "SNQI")
    assert split_name("Technosignature") == ("Technosignature", None)


@needs_data
def test_committed_layer_is_what_the_converter_writes(tmp_path):
    write_layer(tmp_path)
    committed = sorted(LAYER_DIR.glob("*.yaml"))
    assert [p.name for p in committed] == sorted(p.name for p in tmp_path.glob("*.yaml"))
    for p in committed:
        assert p.read_bytes() == (tmp_path / p.name).read_bytes(), p.name


def test_layer_shape_and_provenance_hidden_from_agent():
    layer = load_layer()
    assert (len(layer["metrics"]), len(layer["domains"])) == (432, 18)
    v = view(layer, with_context=True, delete_k=50)
    assert all("x_sla" not in m for m in v["metrics"].values())
    assert len(v["deleted"]) == 216
    assert deleted_metrics(layer, 25) < deleted_metrics(layer, 50) < deleted_metrics(layer, 75)


def test_exact_scrub_keeps_decimals_dotted_names_and_lines():
    text = "A: TLE > 5.0 AND `t.col` is 'x'.\nB: uses PRU, then more.\nC: plain."
    assert scrub_exact(text, {"zzz"}) == text
    assert scrub_exact(text, {"pru"}).splitlines() == ["A: TLE > 5.0 AND `t.col` is 'x'.", "then more.", "C: plain."]


def test_conditions_scope_and_controls():
    layer = load_layer()
    assert len(CONFIRM_CONDITIONS) == 10
    gone = {i for i in deleted_metrics(layer, 50) if i.startswith("alien.")}
    assert gone
    p0, v0 = build("C0", layer, "alien")
    assert v0 is None and "search_definitions" not in p0
    p4, v4 = build("C4", layer, "alien")
    assert POLICY in p4 and {m["domain"] for m in v4["metrics"].values()} == {"alien"}
    p5, v5 = build("C5-50", layer, "alien")
    pn, vn = build("C5np-50", layer, "alien")
    assert POLICY in p5 and POLICY not in pn and v5["metrics"] == vn["metrics"] and not gone & set(v5["metrics"])
    _, v6 = build("C6-50", layer, "alien")
    assert set(v6["tombstones"]) == gone and "NO approved definition" in next(iter(v6["tombstones"].values()))["note"]
    p7, v7 = build("C7-50", layer, "alien")
    assert not v7["tombstones"] and v7["metrics"] == v5["metrics"]
    names = [layer["metrics"][i]["ai_context"]["synonyms"][0] for i in gone]
    assert all(n in p7 for n in names) and not any(n in p5.split("Tools:")[0] for n in names)
    p1, _ = build("C1", layer, "alien")
    assert "Formula:" in p1
    with pytest.raises(ValueError):
        build("C9", layer, "alien")
    with pytest.raises(ValueError):
        build("C0", layer, "no_such_db")


def test_chain_arm_deletes_dependents_transitively():
    layer = load_layer()
    base, chain = deleted_set(layer, "C5-50"), deleted_set(layer, "C5c-50")
    assert base < chain and len(chain) == 285 and "C5c-50" not in CONFIRM_CONDITIONS
    assert with_dependents(layer, chain) == chain
    assert not any(set(m["x_sla"]["depends_on"]) & chain for i, m in layer["metrics"].items() if i not in chain)


def test_expression_mention_flags_a_surviving_formula_built_on_a_deleted_metric():
    def metric(name, expr, syn):
        return {"domain": "d", "name": name, "description": None, "expression": expr, "ai_context": {"synonyms": syn}}
    layer = {"metrics": {"d.a": metric("a_index", "$AI = x + y$", ["A Index", "AIX"]),
                         "d.b": metric("b_score", "$B = 2 \\times \\text{AIX}$", ["B Score"])},
             "datasets": {}, "domains": {"d": {"name": "d", "description": None, "ai_context": None}}}
    leaks = leak_audit(layer, 50)
    (gone,) = leaks
    assert leaks[gone]["expression_mention"] == (gone == "d.a")
