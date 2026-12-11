"""Offline audits of the C5-k layer views: does a deleted definition survive elsewhere, and how hard is it to rebuild?

Leak levels, per deleted metric, searched in the agent-visible view (surviving metrics, datasets, domains; never the
tombstones or the deleted list):
- expression copy: the deleted metric's own expression appears verbatim (whitespace-folded) in the view.
- prose mention:   its name or an ai_context synonym appears as a whole word in description or ai_context text of
                   any surviving node, in any domain (the view scrubs only same-domain dataset/domain prose).
- expression mention: its name or a synonym (often the abbreviation) appears in a surviving metric's expression, i.e.
                   a surviving formula is built on it. The formula itself is not shown, but the term is.
- identifier:      its name appears as an identifier anywhere in the view, expressions included. This is an upper
                   bound: a metric named like a column is hit by every expression using that column.

Recoverability classes of a deleted metric:
- single-column aggregate: SUM/COUNT/AVG/MIN/MAX (optionally DISTINCT) over one bare column, nothing else.
- column named after it:   the metric name, or the name without its domain prefix, is a column of a database table
                           the agent can describe.
"""
import json
import re

from defgate.semantic_layer import deleted_metrics, fold, terms, view

LEVELS = ("expression_copy", "prose_mention", "expression_mention", "identifier")
SIMPLE_AGG = re.compile(r"^\s*(sum|count|avg|max|min)\s*\(\s*(distinct\s+)?[\w.]+\s*\)\s*$", re.I)


def _ws(text):
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _prose(node):
    """Description and ai_context text of one node, as one folded string."""
    ctx = node.get("ai_context")
    ctx = json.dumps(ctx, ensure_ascii=False) if isinstance(ctx, (dict, list)) else (ctx or "")
    fields = " ".join(f.get("description") or "" for f in node.get("fields") or [])
    return fold(" ".join([node.get("description") or "", ctx, fields])).replace("_", " ")


def leak_audit(layer, k):
    """Per deleted metric at deletion share k: which leak levels it hits in the C5-k view."""
    v = view(layer, with_context=True, delete_k=k)
    nodes = [*v["metrics"].values(), *v["datasets"].values(), *v["domains"].values()]
    raw = _ws(json.dumps(nodes, ensure_ascii=False))
    prose = [_prose(n) for n in nodes]
    exprs = [fold(m.get("expression") or "").replace("_", " ") for m in v["metrics"].values()]
    out = {}
    for mid in v["deleted"]:
        m = layer["metrics"][mid]
        expr = _ws(m.get("expression"))
        pat = re.compile(r"(?<![a-z0-9])(" + "|".join(map(re.escape, sorted(terms(m), key=len, reverse=True)))
                         + r")(?![a-z0-9])")
        ident = re.compile(r"(?<![a-z0-9_])" + re.escape(m["name"].lower()) + r"(?![a-z0-9_])")
        out[mid] = {"expression_copy": bool(expr) and expr in raw,
                    "prose_mention": any(pat.search(p) for p in prose),
                    "expression_mention": any(pat.search(e) for e in exprs),
                    "identifier": bool(ident.search(raw))}
    return out


def recoverability(layer, schema, metric_ids):
    """Per metric: single-column aggregate, and whether a database column is named after it."""
    columns = {c["name"].lower() for cols in schema.values() for c in cols}
    out = {}
    for mid in metric_ids:
        m = layer["metrics"][mid]
        name = m["name"].lower()
        bare = name.split("_", 1)[1] if "_" in name and name.split("_", 1)[0] == m["domain"].lower() else name
        out[mid] = {"single_column_aggregate": bool(SIMPLE_AGG.match(m.get("expression") or "")),
                    "column_named_after": name in columns or bare in columns}
    return out


def audit(layer, schema, ks=(25, 50, 75)):
    leaks = {k: leak_audit(layer, k) for k in ks}
    rec = recoverability(layer, schema, deleted_metrics(layer, max(ks)))
    summary = {k: {"deleted": len(v), **{lvl: sum(x[lvl] for x in v.values())
                                         for lvl in LEVELS}}
               for k, v in leaks.items()}
    return {"leaks": leaks, "recoverability": rec, "summary": summary}
