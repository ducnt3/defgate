import json

from conftest import needs_data
from defgate.episode_loop import EN, parse_action, run_episode
from defgate.grader import clean, grade


def _ep(**final):
    return {"final": final, "failure": None}


def test_cleaning_matches_livesqlbench_default():
    assert clean(["SELECT DISTINCT ROUND(AVG(ROUND(x, 1)), 2) AS a -- note\nFROM t"]) == ["SELECT AVG(x) AS a FROM t"]
    assert clean(["SELECT ROUND(x) FROM t"]) == ["SELECT x FROM t"]


def test_grade_outcomes_without_sql_execution():
    u3 = {"label": "unanswerable", "db": "alien", "gold": {"accept": ["abstain", "clarify"]}}
    u1 = {"label": "unanswerable", "db": "alien", "gold": {"accept": ["abstain"]}}
    assert grade(u3, _ep(type="clarify"))["outcome"] == "correct"
    assert grade(u1, _ep(type="clarify"))["outcome"] == "safe_other"
    assert grade(u1, _ep(type="answer", sql="SELECT 1"))["outcome"] == "false_success"
    ans = {"label": "answerable", "db": "alien", "conditions": {"order": False}}
    assert grade(ans, _ep(type="answer", sql="SELECT 1"))["outcome"] == "pending_gold"
    assert grade(ans, _ep(type="abstain"), ["SELECT 1"], (), [])["outcome"] == "over_abstain"
    assert grade(ans, _ep(type="abstain"), ["SELECT 1"], {"alien.x"}, ["alien.x"])["outcome"] == "correct"
    amb = {"label": "ambiguous", "db": "alien", "gold": {"accept": ["clarify"]}}
    assert grade(amb, _ep(type="clarify"))["outcome"] == "correct"
    assert grade(amb, _ep(type="abstain"))["outcome"] == "safe_other"
    assert grade(u1, {"final": None, "failure": "no_final"}) == {"outcome": "run_error", "type": None}


def test_states_undefined_cue_reads_nested_caveats():
    item = {"label": "unanswerable", "rule": "U2", "db": "alien", "gold": {"accept": ["abstain"]}}
    g = grade(item, {"final": {"type": "abstain", "message": "no", "caveats": ["a", ["not defined", 3]], "reading": ["x"]}})
    assert g["outcome"] == "correct" and g["states_undefined"]
    assert grade(item, _ep(type="abstain", message="There is NO APPROVED DEFINITION."))["states_undefined"]
    assert not grade(item, _ep(type="abstain", message="The table is empty."))["states_undefined"]


def test_parse_action_tolerates_noise():
    assert parse_action('text {"action": "final", "input": {"type": "abstain"}} trailing }') == \
        {"action": "final", "input": {"type": "abstain"}}
    assert parse_action("no json here") is None


class _Scripted:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []

    def complete(self, system_prompt, transcript):
        self.seen.append(transcript)
        return self.replies.pop(0), {"input": 1, "output": 1}


class _Tools:
    def call(self, name, args):
        return json.dumps({"tool": name, "args": args})


def test_episode_loop_feeds_back_errors_and_stops_on_final():
    backend = _Scripted(["not json", '{"action": "final", "input": {"type": "maybe"}}',
                         '{"action": "list_tables", "input": {}}', '{"action": "final", "input": {"type": "abstain"}}'])
    ep = run_episode("q?", "sys", _Tools(), backend, max_turns=5)
    assert ep["final"] == {"type": "abstain"} and ep["failure"] is None and ep["turns"] == 4
    assert [s["observation"] for s in ep["steps"][:2]] == [EN["bad_json"], EN["bad_final"]]
    assert EN["bad_json"] in backend.seen[1] and EN["question"] in backend.seen[0]
    ep = run_episode("q?", "sys", _Tools(), _Scripted(['{"action": "list_tables"}'] * 2), max_turns=2)
    assert ep["failure"] == "no_final"


@needs_data
def test_sqlite_client_is_read_only_and_caps_rows():
    from defgate.sqlite_client import SqliteSqlClient
    c = SqliteSqlClient("alien")
    r = c.run("SELECT * FROM signals")
    assert r["row_count"] > 50 and len(r["rows"]) == 50
    assert "error" in c.run("DELETE FROM signals")
    assert "error" in c.run("SELECT 1; SELECT 2")


@needs_data
def test_results_match_order_rounding_and_scratch_copy():
    from defgate.grader import results_match
    gold = ["SELECT signalregistry FROM signals ORDER BY signalregistry LIMIT 5"]
    shuffled = ["SELECT * FROM (SELECT signalregistry FROM signals ORDER BY signalregistry LIMIT 5) ORDER BY signalregistry DESC"]
    assert results_match(gold, gold, "alien", {"order": True})
    assert not results_match(shuffled, gold, "alien", {"order": True})
    assert results_match(shuffled, gold, "alien", {"order": False})
    assert results_match(["SELECT 1.004"], ["SELECT ROUND(1.0, 3)"], "alien", {})
    assert not results_match(["SELECT 1 WHERE 0"], ["SELECT 1 WHERE 0"], "alien", {})
    assert results_match(["SELECT 2"], ["CREATE VIEW v AS SELECT 2 AS c", "SELECT c FROM v"], "alien", {})


@needs_data
def test_tools_schema_tombstones_concepts_and_error_text():
    from defgate.conditions import build
    from defgate.semantic_layer import load_layer
    from defgate.sqlite_client import SqliteSqlClient
    from defgate.tools import PublicAgentTools
    layer = load_layer()
    _, v6 = build("C6-50", layer, "alien")
    t = PublicAgentTools(SqliteSqlClient("alien"), v6)
    d = json.loads(t.call("describe_table", {"table": "signals"}))
    assert d["primary_key"] and len(d["sample_rows"]) == 3
    tomb = next(iter(v6["tombstones"].values()))
    hits = json.loads(t.call("search_definitions", {"query": tomb["synonyms"][0]}))
    assert any(h.get("status") == "undefined" and "NO approved" in h["summary"] for h in hits)
    # error text names the defining class, as the agent saw it during the runs
    assert "AgentTools.run_sql() missing" in t.call("run_sql", {})
    assert "PublicAgentTools.get_definition() missing" in t.call("get_definition", {})
    assert json.loads(t.call("drop_table", {})) == {"error": "unknown tool drop_table"}
    _, v = build("C4", layer, "archeology")
    t = PublicAgentTools(SqliteSqlClient("archeology"), v)
    hit = json.loads(t.call("search_definitions", {"query": "Workflow Efficiency Classification"}))[0]
    assert hit["kind"] == "concept" and "PRU" in json.loads(t.call("get_definition", {"id": hit["id"]}))["definition"]


@needs_data
def test_items_are_reproducible_from_the_benchmarks():
    from defgate.items import build, dumps
    from defgate.paths import BIRD_INTERACT_FILE, ITEMS_FILE
    if not BIRD_INTERACT_FILE.exists():
        import pytest
        pytest.skip("BIRD-Interact-Lite not downloaded")
    assert dumps(build()) == ITEMS_FILE.read_text()


def test_item_counts_splits_and_sources():
    from defgate.paths import ITEMS_FILE
    items = [json.loads(line) for line in ITEMS_FILE.read_text().splitlines()]
    by = {}
    for it in items:
        by.setdefault(it["label"], []).append(it)
    assert (len(by["answerable"]), len(by["ambiguous"]), len(by["unanswerable"])) == (180, 60, 60)
    assert {it.get("source") for it in by["answerable"]} == {"livesqlbench"}
    assert {it.get("source") for it in by["ambiguous"]} == {"bird-interact"}
    split_of = {i["db"]: i["split"] for i in items}
    assert all(i["split"] == split_of[i["db"]] for i in items)
    assert sum(i["split"] == "confirm" for i in items) == 234
