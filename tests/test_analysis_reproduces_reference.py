"""The released analysis must be recomputable, byte for byte, from the released outcome rows alone."""
import collections
import json

from defgate import paired_contrasts
from defgate.analysis import analyse, dumps, load_targets
from defgate.conditions import CONFIRM_CONDITIONS, deletion_k
from defgate.paths import ITEMS_FILE, OUTCOMES_DIR, ROOT

MODELS = ("sonnet", "qwen", "gptoss")
FORBIDDEN = {"sql", "message", "caveats", "reading", "final", "steps", "gold", "sol_sql", "query"}


def _rows(model):
    return [json.loads(line) for line in (OUTCOMES_DIR / f"{model}-outcomes.jsonl").read_text().splitlines()]


def test_recomputed_analysis_is_byte_identical_to_the_reference():
    assert dumps(analyse()) == (ROOT / "analysis" / "reference-analysis.json").read_text()


def test_recomputed_paired_contrasts_are_byte_identical_to_the_reference():
    text = paired_contrasts.dumps(paired_contrasts.analyse())
    assert text == (ROOT / "analysis" / "reference-exploratory-paired-contrasts.json").read_text()


def test_outcome_rows_are_complete_and_carry_no_text_or_sql():
    checks = json.loads((OUTCOMES_DIR / "checks.json").read_text())
    for model in MODELS:
        rows = _rows(model)
        keys = {(r["item"], r["condition"], r["run"]) for r in rows}
        assert len(rows) == len(keys) == checks[model]["episodes"] == 234 * len(CONFIRM_CONDITIONS) * 2
        assert {r["condition"] for r in rows} == set(CONFIRM_CONDITIONS)
        assert not FORBIDDEN & set().union(*rows)
        assert all(r["outcome"] != "pending_gold" for r in rows)


def test_target_lists_agree_with_the_ablated_flag_of_every_graded_row():
    targets, mention = load_targets(OUTCOMES_DIR / "targets.json")
    assert mention <= targets[50] and targets[25] <= targets[50] <= targets[75]
    label = {it["id"]: it["label"] for it in map(json.loads, ITEMS_FILE.read_text().splitlines())}
    seen = collections.Counter()
    for model in MODELS:
        for r in _rows(model):
            if r["outcome"] == "run_error" or label[r["item"]] != "answerable":
                continue
            k = deletion_k(r["condition"])
            assert r["ablated"] == bool(k and r["item"] in targets[k]), r
            seen[r["ablated"]] += 1
    assert seen[True] and seen[False]
