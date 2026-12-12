"""Recompute every reported statistic from the released files only (outcomes/, items/, layer/) and compare the
results with the reference files of record:

- analysis/reference-analysis.json: confirmatory H1-H6 (estimates, 95% CIs, p, Holm p) and the exploratory tables.
  It is the analysis file of the confirm batch as promoted, with one field changed: "gold" names the benchmark
  authors' ground-truth file instead of the author's local path to it.
- analysis/reference-exploratory-paired-contrasts.json: exploratory paired same-item contrasts (defined items and
  k = 50 targets against C4) and the database-cluster bootstrap of H2, H4 and H5 (defgate.paired_contrasts).

Usage: uv run python analysis/recompute.py [--out FILE] [--out-contrasts FILE]
Exit status 0 when both recomputations are byte-identical to their reference.
"""
import argparse
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))

from defgate import paired_contrasts  # noqa: E402
from defgate.analysis import analyse, dumps  # noqa: E402

REFERENCE = HERE / "reference-analysis.json"
REFERENCE_CONTRASTS = HERE / "reference-exploratory-paired-contrasts.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", help="also write the recomputed analysis here")
    ap.add_argument("--out-contrasts", help="also write the recomputed paired contrasts here")
    a = ap.parse_args()
    ok = True
    for text, out, ref in ((dumps(analyse()), a.out, REFERENCE),
                           (paired_contrasts.dumps(paired_contrasts.analyse()), a.out_contrasts, REFERENCE_CONTRASTS)):
        if out:
            pathlib.Path(out).write_text(text)
        same = text == ref.read_text()
        ok &= same
        print(f"recomputed {ref.stem.removeprefix('reference-')} is byte-identical to analysis/{ref.name}" if same
              else f"MISMATCH: recomputed {ref.stem.removeprefix('reference-')} differs from analysis/{ref.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
