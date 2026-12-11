"""Write the deletion seeds and one manifest per deletion condition (the metric ids it removes from the layer).

Run: python -m defgate.deletion_manifest [--out deletion]
"""
import argparse
import collections
import json
import pathlib

from defgate import stats
from defgate.conditions import CONDITIONS, deletion_k, deleted_set
from defgate.items import SEED as ITEM_SEED
from defgate.paths import DELETION_DIR
from defgate.semantic_layer import DATASET_REVISION, DELETION_SEED, load_layer

DELETION_CONDITIONS = [c for c in CONDITIONS if deletion_k(c)]


def seeds():
    return {"dataset_revision": DATASET_REVISION,
            "deletion_seed": DELETION_SEED,
            "deletion_rule": "sort all metric ids, shuffle once with random.Random(deletion_seed), delete the first "
                             "round(n * k / 100); k = 25, 50, 75 are therefore nested",
            "item_seed": ITEM_SEED,
            "bootstrap_seed": stats.SEED,
            "bootstrap_resamples": stats.B}


def manifest(layer, condition):
    gone = sorted(deleted_set(layer, condition))
    per_db = collections.Counter(layer["metrics"][i]["domain"] for i in gone)
    return {"condition": condition, "k": deletion_k(condition), "metrics_in_layer": len(layer["metrics"]),
            "deleted": len(gone), "deleted_by_database": dict(sorted(per_db.items())),
            "tombstones_in_tools": condition == "C6-50", "terms_listed_in_prompt": condition == "C7-50",
            "deleted_metric_ids": gone}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DELETION_DIR))
    out = pathlib.Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    layer = load_layer()
    (out / "seeds.json").write_text(json.dumps(seeds(), indent=1) + "\n")
    for c in DELETION_CONDITIONS:
        (out / f"{c}.json").write_text(json.dumps(manifest(layer, c), indent=1) + "\n")


if __name__ == "__main__":
    main()
