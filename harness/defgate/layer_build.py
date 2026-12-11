"""Build the semantic layer from the public LiveSQLBench-Base-Lite-SQLite knowledge bases (CC BY-SA 4.0).

The conversion is deterministic and uses no model: the same pinned dataset revision always yields the same YAML.
Mapping, per database (one OSI semantic_model per database):
- calculation_knowledge -> metric. name = snake_case of the knowledge name without its "(ABBR)" suffix;
  expression = the KB definition verbatim (LaTeX over column names, dialect "latex"); description = KB description;
  ai_context.synonyms = [full knowledge name, abbreviation]. x_sla keeps provenance (KB id, calculation entries it
  builds on) for audits; the agent view drops it.
- domain_knowledge -> one "Name: definition" line in the domain's ai_context.concepts (string, so the C5 scrub can
  drop the clauses that name a deleted metric).
- value_illustration "Column: value" -> the table's ai_context.value_notes when the column is found, else the
  domain's.
- each SQLite table -> dataset; fields = its columns with the column-meaning text as description.
Run: python -m defgate.layer_build --out layer                 (writes <out>/<db>.yaml)
     python -m defgate.layer_build --audit layer-audit.json    (leak audit of the layer in --out)
"""
import argparse
import json
import pathlib
import re
import sqlite3

import yaml

from defgate.paths import LAYER_DIR, LIVESQLBENCH_DIR
from defgate.semantic_layer import DATASET_REVISION, deleted_metrics, load_layer, slug

ABBR = re.compile(r"\s*\(([^()]+)\)\s*$")
# The header names the module that first wrote these files, so the committed layer stays byte-identical.
HEADER = (f"# Derived from LiveSQLBench-Base-Lite-SQLite @ {DATASET_REVISION} (CC BY-SA 4.0) by "
          "sla.public_semantic_layer. Released under CC BY-SA 4.0.\n")


def split_name(knowledge):
    """'Signal-to-Noise Quality Indicator (SNQI)' -> ('Signal-to-Noise Quality Indicator', 'SNQI')."""
    m = ABBR.search(knowledge)
    return (knowledge[: m.start()].strip(), m.group(1).strip()) if m else (knowledge.strip(), None)


def _meaning_text(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, sort_keys=True)


def tables(db_dir, db):
    con = sqlite3.connect(f"file:{db_dir / f'{db}_template.sqlite'}?mode=ro", uri=True)
    try:
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        return {t: [r[1] for r in con.execute(f'PRAGMA table_info("{t}")')] for t in names}
    finally:
        con.close()


def convert_db(db_dir):
    db = db_dir.name
    kb = [json.loads(line) for line in (db_dir / f"{db}_kb.jsonl").read_text().splitlines() if line.strip()]
    # keys are "<db>|<Table>|<Column>"; the db prefix is not always the directory name (cross_db uses "cross")
    meaning = {k.lower().split("|", 1)[1]: _meaning_text(v) for k, v in
               json.loads((db_dir / f"{db}_column_meaning_base.json").read_text()).items()}
    by_id = {r["id"]: r for r in kb}
    calc_name = {r["id"]: slug(split_name(r["knowledge"])[0]) for r in kb if r["type"] == "calculation_knowledge"}
    if len(set(calc_name.values())) != len(calc_name):
        raise ValueError(f"{db}: two calculation entries map to one metric name")

    schema = tables(db_dir, db)
    col_table = {}
    for t, cols in schema.items():
        for c in cols:
            col_table.setdefault(c.lower(), t)
    value_notes, domain_values = {}, []
    for r in kb:
        if r["type"] != "value_illustration":
            continue
        col = split_name(r["knowledge"].split(":", 1)[0])[0].lower()  # "ScanResolMm (Scan Resolution)" -> scanresolmm
        line = f"{r['knowledge']}: {r['definition']}"
        (value_notes.setdefault(col_table[col], []) if col in col_table else domain_values).append(line)

    datasets = []
    for t, cols in schema.items():
        ds = {"name": f"{db}.{t}", "source": t, "description": None,
              "fields": [{"name": c, "description": meaning.get(f"{t}|{c}".lower())} for c in cols]}
        if t in value_notes:
            ds["ai_context"] = {"value_notes": "\n".join(value_notes[t])}
        datasets.append(ds)

    metrics = []
    for r in kb:
        if r["type"] != "calculation_knowledge":
            continue
        full, abbr = split_name(r["knowledge"])
        children = r["children_knowledge"] if isinstance(r["children_knowledge"], list) else []
        metrics.append({
            "name": calc_name[r["id"]], "description": r["description"],
            "expression": {"dialects": [{"dialect": "latex", "expression": r["definition"]}]},
            "ai_context": {"synonyms": [full, *([abbr] if abbr else [])]},
            "x_sla": {"kb_id": r["id"], "depends_on": sorted(f"{db}.{calc_name[c]}" for c in children if c in calc_name),
                      "depends_on_concepts": sorted(by_id[c]["knowledge"] for c in children
                                                    if c in by_id and c not in calc_name)},
        })

    ctx = {"concepts": "\n".join(f"{r['knowledge']}: {r['definition']}" for r in kb if r["type"] == "domain_knowledge")}
    if domain_values:
        ctx["value_notes"] = "\n".join(domain_values)
    return {"semantic_model": [{"name": db, "description": f"LiveSQLBench-Base-Lite database '{db}' (SQLite).",
                                "ai_context": ctx, "datasets": datasets, "metrics": metrics}]}


def db_dirs(data=LIVESQLBENCH_DIR):
    if not data.is_dir():
        raise FileNotFoundError(f"LiveSQLBench-Base-Lite-SQLite not found at {data}; see README.md")
    return sorted(p for p in data.iterdir() if p.is_dir() and (p / f"{p.name}_kb.jsonl").exists())


def dump(doc):
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False, width=120)


def write_layer(out=LAYER_DIR, data=LIVESQLBENCH_DIR):
    out.mkdir(parents=True, exist_ok=True)
    for d in db_dirs(data):
        (out / f"{d.name}.yaml").write_text(HEADER + dump(convert_db(d)), encoding="utf-8")


def audit_layer(layer):
    """Leak audit at k = 25/50/75 plus the dependency chains the primary deletion leaves behind."""
    from defgate.leak_audit import audit
    schema = {i: [{"name": f["name"]} for f in d["fields"]] for i, d in layer["datasets"].items()}
    out = audit(layer, schema)
    out["surviving_dependents"] = {}
    for k in out["leaks"]:
        gone = deleted_metrics(layer, k)
        out["surviving_dependents"][k] = sum(
            any(g in layer["metrics"][o]["x_sla"]["depends_on"] for o in layer["metrics"] if o not in gone) for g in gone)
    out["layer"] = {"metrics": len(layer["metrics"]), "datasets": len(layer["datasets"]), "domains": len(layer["domains"]),
                    "dataset_revision": DATASET_REVISION}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(LAYER_DIR))
    ap.add_argument("--audit", help="write the leak audit of the layer in --out to this JSON path")
    a = ap.parse_args()
    if a.audit:
        pathlib.Path(a.audit).write_text(json.dumps(audit_layer(load_layer(pathlib.Path(a.out))),
                                                    indent=1, sort_keys=True) + "\n")
    else:
        write_layer(pathlib.Path(a.out))


if __name__ == "__main__":
    main()
