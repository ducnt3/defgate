"""Released checks of the extraction that need no private input: prompts and deletion sets."""
import hashlib
import json

from defgate.conditions import CONDITIONS, build, deleted_set
from defgate.deletion_manifest import DELETION_CONDITIONS, manifest, seeds
from defgate.paths import DELETION_DIR, ROOT
from defgate.semantic_layer import load_layer


def test_every_prompt_matches_the_hash_of_the_original_prompt():
    expected = json.loads((ROOT / "equivalence" / "prompt-sha256.json").read_text())
    layer = load_layer()
    got = {f"{c}|{db}": hashlib.sha256(build(c, layer, db)[0].encode("utf-8")).hexdigest()
           for c in CONDITIONS for db in layer["domains"]}
    assert len(got) == 216 and got == expected


def test_deletion_manifests_and_seeds_match_the_code():
    layer = load_layer()
    assert json.loads((DELETION_DIR / "seeds.json").read_text()) == seeds()
    for c in DELETION_CONDITIONS:
        released = json.loads((DELETION_DIR / f"{c}.json").read_text())
        assert released == manifest(layer, c)
        assert set(released["deleted_metric_ids"]) == deleted_set(layer, c)
    assert [json.loads((DELETION_DIR / f"C5-{k}.json").read_text())["deleted"] for k in (25, 50, 75)] == [108, 216, 324]


def test_equivalence_result_file_reports_a_pass():
    result = json.loads((ROOT / "equivalence" / "result.json").read_text())
    assert result["pass"] is True
    assert result["level1_prompts"]["prompts_byte_equal"] == 216
    assert result["level4_regrade"]["episodes"] == 14040 and result["level4_regrade"]["outcome_mismatches"] == 0
