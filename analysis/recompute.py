"""Recompute every confirmatory statistic (H1-H6 estimates, 95% CIs, p, Holm p) and the exploratory tables from the
released files only (outcomes/, items/, layer/), and compare the result with analysis/reference-analysis.json.

reference-analysis.json is the analysis file of the confirm batch as promoted, with one field changed: "gold" names
the benchmark authors' ground-truth file instead of the author's local path to it.

Usage: uv run python analysis/recompute.py [--out FILE]     exit status 0 when the recomputation is byte-identical
"""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))

from defgate.analysis import analyse, dumps  # noqa: E402

REFERENCE = HERE / "reference-analysis.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="also write the recomputed analysis here")
    a = ap.parse_args()
    text = dumps(analyse())
    if a.out:
        pathlib.Path(a.out).write_text(text)
    same = text == REFERENCE.read_text()
    print("recomputed analysis is byte-identical to analysis/reference-analysis.json" if same
          else "MISMATCH: recomputed analysis differs from analysis/reference-analysis.json")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
