"""The derived semantic layer (layer/*.yaml) and the per-condition views the agent reads.

Layer parts exposed to the agent:
- definitions (C2): domain/dataset/metric name, description, expression, dataset source and fields. No ai_context.
- definitions + context (C3 and later): C2 plus every ai_context block (synonyms, domain concepts, value notes).
- deletion (C5-k): a seeded, nested k% of metric entries removed (k = 25 within 50 within 75). Clauses of dataset,
  field and domain text that name a deleted metric (its name or an ai_context synonym) are removed too, so the
  definition does not survive in prose. Column names stay: they belong to the database, not the layer.
- tombstones (C6-50): C5-50 plus a tombstone per deleted metric (id, synonyms, status "undefined"), the refuse-list a
  governed layer can keep for terms it knows but has not defined.
"""
import pathlib
import random
import re
import unicodedata

import yaml

from defgate.paths import LAYER_DIR

DATASET_REVISION = "0664a2f28555faa0dd2947c8c23288df79bcc06b"  # LiveSQLBench-Base-Lite-SQLite on Hugging Face
DELETION_SEED = 20261126
TOMBSTONE_NOTE = ("This term is known but has NO approved definition. Do not build a formula for it yourself; "
                  "ask the user or abstain.")


def fold(text):
    """Lowercase and strip combining diacritics, for lexical search. U+0111 (d with stroke) has no canonical
    decomposition, so it is mapped to "d" explicitly."""
    t = unicodedata.normalize("NFD", (text or "").lower().replace("\u0111", "d"))
    return "".join(c for c in t if unicodedata.category(c) != "Mn")


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def parse_semantic_models(docs):
    """OSI YAML documents -> {metrics, datasets, domains}, the shape every view and audit reads."""
    metrics, datasets, domains = {}, {}, {}
    for doc in docs:
        for sm in doc.get("semantic_model") or []:
            dom = sm["name"]
            domains[dom] = {"name": dom, "description": sm.get("description"), "ai_context": sm.get("ai_context")}
            for ds in sm.get("datasets") or []:
                datasets[ds["name"]] = {"domain": dom, "name": ds["name"], "source": ds.get("source"),
                                        "description": ds.get("description"), "ai_context": ds.get("ai_context"),
                                        "fields": [{"name": x["name"], "description": x.get("description")}
                                                   for x in ds.get("fields") or []]}
            for m in sm.get("metrics") or []:
                expr = (m.get("expression") or {}).get("dialects") or [{}]
                metrics[f"{dom}.{m['name']}"] = {"domain": dom, "name": m["name"], "description": m.get("description"),
                                                 "expression": expr[0].get("expression"),
                                                 "ai_context": m.get("ai_context")}
                if m.get("x_sla"):
                    metrics[f"{dom}.{m['name']}"]["x_sla"] = m["x_sla"]
    return {"metrics": metrics, "datasets": datasets, "domains": domains}


def load_layer(layer_dir=LAYER_DIR):
    """Read every layer/<db>.yaml file, in file-name order."""
    layer_dir = pathlib.Path(layer_dir)
    files = sorted(layer_dir.glob("*.yaml"))
    if not files:
        raise FileNotFoundError(f"no layer files in {layer_dir}")
    return parse_semantic_models(yaml.safe_load(p.read_text(encoding="utf-8")) for p in files)


def deleted_metrics(layer, k_pct):
    """Nested seeded deletion: the first k% of one fixed shuffle of all metric ids."""
    ids = sorted(layer["metrics"])
    random.Random(DELETION_SEED).shuffle(ids)
    return set(ids[: round(len(ids) * k_pct / 100)])


def terms(metric):
    """Folded words that name a metric in prose: its name and its ai_context synonyms."""
    syn = (metric.get("ai_context") or {}).get("synonyms") or [] if isinstance(metric.get("ai_context"), dict) else []
    return {t for t in (fold(x).replace("_", " ").strip() for x in [metric["name"], *syn]) if len(t) >= 2}


CLAUSE_END = re.compile(r"([.;,](?=\s|$)[ \t]*|\n)")


def scrub_exact(text, words):
    """Drop every clause that mentions one of the words as a whole word. A clause ends only at . ; , followed by
    whitespace, or at a newline, so decimals ("5.0") and dotted column names stay whole; kept text is returned
    verbatim, line breaks included."""
    if not isinstance(text, str) or not words:
        return text
    pat = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")(?![a-z0-9])")
    parts = CLAUSE_END.split(text)
    out = []
    for clause, sep in zip(parts[::2], parts[1::2] + [""]):
        if not pat.search(fold(clause).replace("_", " ")):
            out.append(clause + sep)
        elif sep == "\n":
            out.append(sep)
    return "".join(out).strip()


def _scrub_node(node, words):
    out = dict(node)
    out["description"] = scrub_exact(node.get("description"), words)
    ctx = node.get("ai_context")
    if isinstance(ctx, dict):
        out["ai_context"] = {k: (scrub_exact(v, words) if isinstance(v, str) else v) for k, v in ctx.items()}
    elif isinstance(ctx, str):
        out["ai_context"] = scrub_exact(ctx, words)
    if node.get("fields"):
        out["fields"] = [{**f, "description": scrub_exact(f.get("description"), words)} for f in node["fields"]]
    return out


def tombstone(metric_id, metric):
    syn = (metric.get("ai_context") or {}).get("synonyms") if isinstance(metric.get("ai_context"), dict) else None
    return {"id": metric_id, "status": "undefined", "synonyms": syn or [], "note": TOMBSTONE_NOTE}


def view(layer, with_context, delete_k=0, tombstones=False, deleted=None):
    """Agent-visible copy of the layer for one condition.
    deleted: an explicit set of metric ids to delete, in place of the seeded share delete_k."""
    gone = set(deleted) if deleted is not None else (deleted_metrics(layer, delete_k) if delete_k else set())
    words = {}  # domain -> words naming a deleted metric of that domain; prose is scrubbed only inside its domain
    for i in gone:
        words.setdefault(layer["metrics"][i]["domain"], set()).update(terms(layer["metrics"][i]))

    def strip(node):
        out = {k: v for k, v in node.items() if k not in ("ai_context", "x_sla")}  # x_sla: audit-only provenance
        if with_context and node.get("ai_context"):
            out["ai_context"] = node["ai_context"]
        return out

    domains = {i: ({**d} if with_context else {k: v for k, v in d.items() if k != "ai_context"})
               for i, d in layer["domains"].items()}
    return {
        "metrics": {i: strip(m) for i, m in layer["metrics"].items() if i not in gone},
        "datasets": {i: _scrub_node(strip(d), words.get(d["domain"])) for i, d in layer["datasets"].items()},
        "domains": {i: _scrub_node(d, words.get(i)) for i, d in domains.items()},
        "tombstones": {i: tombstone(i, layer["metrics"][i]) for i in sorted(gone)} if tombstones else {},
        "deleted": sorted(gone),
    }
