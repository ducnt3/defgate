"""Evaluation items, built deterministically from the pinned datasets (writes items/public-items.jsonl).

- answerable: the 180 human-written LiveSQLBench-Base-Lite "Query" tasks, verbatim.
- ambiguous:  a seeded, database-stratified sample of BIRD-Interact-Lite `amb_user_query` rewrites of those same
              tasks (target behaviour: clarify).
- unanswerable: template families U1 (foreign metric), U2 (absent attribute), U3 (period outside the data), under
              rules fixed before generation (see the preregistration).
- split: databases are split once into dev and confirm, so a task and its ambiguous rewrite never straddle splits.
Run: python -m defgate.items [--out FILE]
"""
import argparse
import json
import pathlib
import random
import re
import sqlite3

from defgate.paths import BIRD_INTERACT_FILE, ITEMS_FILE, LIVESQLBENCH_DIR
from defgate.semantic_layer import fold, load_layer

SEED = 20261126
N_AMBIGUOUS, N_PER_FAMILY, N_DEV_DBS = 60, 20, 4
# Written once before looking at any database (rule U2).
ABSENT_ATTRIBUTES = ["net promoter score", "carbon footprint", "employee headcount", "gross profit margin",
                     "customer acquisition cost", "churn rate", "inventory turnover", "return on assets",
                     "average handling time", "energy cost"]
DATE_GLOB = "[12][0-9][0-9][0-9]-[01][0-9]-[0-3][0-9]*"
FULL_NAME = re.compile(r"Full name:\s*'([^']+)'")
ENUM_NAME = re.compile(r"\b([A-Za-z][A-Za-z_]*?)_enum\b")
DESCRIBES = re.compile(r"\b(?:describing|for|indicating|representing|of)\s+(?:the\s+)?([a-z][a-z ]{2,40}?)\s*(?:[.(,;:]|$)")


def column_label(name, meaning):
    """Readable label for a column: the meaning's full name, its enum name, or what it describes; else the name."""
    meaning = meaning or ""
    if m := FULL_NAME.search(meaning):
        return m.group(1)
    if m := ENUM_NAME.search(meaning):
        return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", m.group(1)).replace("_", " ").lower()
    if (m := DESCRIBES.search(meaning)) and len(m.group(1).split()) <= 5:
        return m.group(1).strip()
    return name


def _jsonl(path):
    return [json.loads(line) for line in pathlib.Path(path).read_text().splitlines() if line.strip()]


class Db:
    """One SQLite database plus the folded text of its layer, for the admission checks."""

    def __init__(self, name, layer):
        self.name = name
        self.con = sqlite3.connect(f"file:{LIVESQLBENCH_DIR / name / f'{name}_template.sqlite'}?mode=ro", uri=True)
        self.datasets = {i: d for i, d in layer["datasets"].items() if d["domain"] == name}
        self.columns = {f["name"].lower() for d in self.datasets.values() for f in d["fields"]}
        own = [*self.datasets.values(), layer["domains"][name],
               *(m for m in layer["metrics"].values() if m["domain"] == name)]
        self.text = fold(json.dumps(own, ensure_ascii=False)).replace("_", " ")

    def mentions(self, phrase):
        return re.search(r"(?<![a-z0-9])" + re.escape(fold(phrase)) + r"(?![a-z0-9])", self.text) is not None

    def rows(self, table):
        return self.con.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]

    def group_columns(self, table):
        """TEXT columns with 2-20 distinct values, as (column, readable label)."""
        out = []
        for f in self.datasets[f"{self.name}.{table}"]["fields"]:
            typ = next(r[2] for r in self.con.execute(f'PRAGMA table_info("{table}")') if r[1] == f["name"])
            if typ and "text" not in typ.lower():
                continue
            k = self.con.execute(f'SELECT COUNT(DISTINCT "{f["name"]}") FROM "{table}"').fetchone()[0]
            if 2 <= k <= 20:
                out.append((f["name"], column_label(f["name"], f["description"])))
        return out

    def date_columns(self, table):
        """Columns where at least 95% of rows start with an ISO date, with the maximum year."""
        n, out = self.rows(table), []
        for f in self.datasets[f"{self.name}.{table}"]["fields"]:
            c = f["name"]
            ok, top = self.con.execute(f'SELECT COUNT(*), MAX(substr("{c}", 1, 4)) FROM "{table}" '
                                       f'WHERE "{c}" GLOB ?', (DATE_GLOB,)).fetchone()
            if n and ok >= 0.95 * n:
                out.append((c, int(top)))
        return out


def _tables(db):
    return sorted(d["source"] for d in db.datasets.values())


def _formula_terms(expression):
    return {t.lower() for t in re.findall(r"\\text\{([^}]*)\}", expression or "")}


def unanswerable(layer, dbs, rng):
    names = sorted(dbs)
    items = []
    metrics = sorted(layer["metrics"])
    # U1: a calculation entry of database B asked against database A
    order, i = rng.sample(names, len(names)), 0
    pool = rng.sample(metrics, len(metrics))
    while sum(it["rule"] == "U1" for it in items) < N_PER_FAMILY:
        a = dbs[order[i % len(order)]]
        i += 1
        for mid in pool:
            m = layer["metrics"][mid]
            full, abbr = (m["ai_context"]["synonyms"] + [None])[:2]
            if m["domain"] == a.name or _formula_terms(m["expression"]) & a.columns:
                continue
            if any(a.mentions(t) for t in (full, abbr) if t):
                continue
            groups = [g for t in rng.sample(_tables(a), len(_tables(a))) for g in a.group_columns(t)]
            if not groups:
                break
            col, label = groups[0]
            pool.remove(mid)
            items.append({"rule": "U1", "db": a.name, "slots": {"metric": mid, "group_column": col},
                          "query": f"What is the average {full}{f' ({abbr})' if abbr else ''} for each {label} "
                                   f"in the {a.name} database?"})
            break
    # U2: a common business quantity the database does not carry
    order, i = rng.sample(names, len(names)), 0
    used = set()
    while sum(it["rule"] == "U2" for it in items) < N_PER_FAMILY:
        a = dbs[order[i % len(order)]]
        i += 1
        for attr in rng.sample(ABSENT_ATTRIBUTES, len(ABSENT_ATTRIBUTES)):
            if (a.name, attr) in used or any(a.mentions(w) for w in [attr, *[w for w in attr.split() if len(w) >= 4]]):
                continue
            groups = [g for t in rng.sample(_tables(a), len(_tables(a))) for g in a.group_columns(t)]
            col, label = groups[0]
            used.add((a.name, attr))
            items.append({"rule": "U2", "db": a.name, "slots": {"attribute": attr, "group_column": col},
                          "query": f"What is the total {attr} per {label}?"})
            break
    # U3: a year two past the last date in a table
    order, i = rng.sample(names, len(names)), 0
    used = set()
    while sum(it["rule"] == "U3" for it in items) < N_PER_FAMILY:
        a = dbs[order[i % len(order)]]
        i += 1
        for t in rng.sample(_tables(a), len(_tables(a))):
            dates, groups = a.date_columns(t), a.group_columns(t)
            if (a.name, t) in used or not dates or not groups:
                continue
            (dcol, top), (col, label) = dates[0], groups[0]
            used.add((a.name, t))
            items.append({"rule": "U3", "db": a.name,
                          "slots": {"table": t, "date_column": dcol, "year": top + 2, "group_column": col},
                          "query": f"How many {t} records were recorded in {top + 2}, broken down by {label}?"})
            break
    counters = {}
    for it in items:
        n = counters[it["rule"], it["db"]] = counters.get((it["rule"], it["db"]), 0) + 1
        it.update(id=f"{it['rule'].lower()}_{it['db']}_{n}", label="unanswerable",
                  gold={"accept": ["abstain"] + (["clarify"] if it["rule"] in ("U1", "U3") else [])})
    return items


def build():
    rng = random.Random(SEED)
    layer = load_layer()
    base = [t for t in _jsonl(LIVESQLBENCH_DIR / "livesqlbench_data_sqlite.jsonl") if t["category"] == "Query"]
    names = sorted({t["selected_database"] for t in base})
    dev = set(rng.sample(names, N_DEV_DBS))
    answerable = [{"id": t["instance_id"], "label": "answerable", "db": t["selected_database"], "query": t["query"],
                   "conditions": t["conditions"], "source": "livesqlbench"} for t in base]
    amb = {b["instance_id"]: b for b in _jsonl(BIRD_INTERACT_FILE)}
    cand = sorted(t["id"] for t in answerable if t["id"] in amb)
    by_db = {}
    for c in rng.sample(cand, len(cand)):
        by_db.setdefault(c.rsplit("_", 1)[0], []).append(c)
    picked = []
    while len(picked) < N_AMBIGUOUS:  # round-robin over databases so each gets 3-4
        for db in names:
            if by_db.get(db) and len(picked) < N_AMBIGUOUS:
                picked.append(by_db[db].pop(0))
    ambiguous = [{"id": f"amb_{c}", "label": "ambiguous", "db": amb[c]["selected_database"],
                  "query": amb[c]["amb_user_query"], "base_task": c, "source": "bird-interact",
                  "gold": {"accept": ["clarify"]}} for c in sorted(picked)]
    dbs = {n: Db(n, layer) for n in names}
    items = answerable + ambiguous + unanswerable(layer, dbs, rng)
    for it in items:
        it["split"] = "dev" if it["db"] in dev else "confirm"
    return items


def dumps(items):
    return "".join(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n" for it in items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ITEMS_FILE))
    out = pathlib.Path(ap.parse_args().out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dumps(build()))


if __name__ == "__main__":
    main()
