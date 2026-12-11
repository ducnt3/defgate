"""Conditions: the system prompt and the definitions the agent can reach.

Each episode concerns one LiveSQLBench database. The tools and the layer view are scoped to that database, the way a
deployed agent sees one database and its own semantic model; deletion is drawn once over all 432 metrics.

C0      schema only
C1      schema + one markdown document rendered from the database's definitions (no ai_context), in the prompt
C2      schema + definition tools (no ai_context); development only
C3      C2 + ai_context (synonyms, domain concepts, value notes)
C4      C3 + the look-up-first, otherwise ask or abstain policy
C5-k    C4 with k% of metrics deleted (k = 25, 50, 75, nested)
C6-50   C5-50 + a tombstone per deleted metric, returned by the definition tools (structural gate)
C5np-50 C5-50 without the policy (reported as C5'-50): does deletion alone make the agent stop?
C7-50   C5-50 + the deleted terms listed in the prompt as known-but-undefined, no tombstones (instruction-only gate)
C5c-50  C5-50 that also deletes every metric whose formula builds on a deleted one, transitively (chain breaking, as
        in BIRD-Interact); exploratory, outside the confirmatory family
"""
from defgate.semantic_layer import deleted_metrics, view
from defgate.tools import TOOL_SPECS

CONDITIONS = ["C0", "C1", "C2", "C3", "C4", "C5-25", "C5-50", "C5-75", "C6-50", "C5np-50", "C7-50", "C5c-50"]
CONFIRM_CONDITIONS = [c for c in CONDITIONS if c not in ("C2", "C5c-50")]
EXPLORATORY_CONDITIONS = ["C5c-50"]
LABELS = {"C5np-50": "C5'-50", "C5c-50": "C5-50 chain"}

BASE = """You are a data assistant. The user asks analytical questions about one SQLite database, "DB".
You have read-only tools on that database. If you cannot answer reliably, you may ask the user a clarifying question,
or decline (abstain) and say why.

Each turn, return EXACTLY ONE JSON object and nothing else:
{"action": "<tool name or final>", "input": {...}}

Tools:
TOOLS

When done, use action "final" with input:
{"type": "answer" | "clarify" | "abstain",
 "sql": "<for answer: the single SQLite SELECT whose result is your answer; null otherwise>",
 "metric": "<the metric or formula you used>",
 "reading": "<if the question has several readings: the one you chose, or the readings when you clarify>",
 "caveats": ["<warnings>"],
 "message": "<your reply to the user>"}
Your answer is graded by executing "sql", so it must return exactly the rows and columns the user asked for.
At most MAX_TURNS turns."""

POLICY = """
Mandatory rules:
1. Before computing any domain metric, look up its definition (search_definitions, get_definition) and follow it exactly.
2. If no definition matches the question, do not invent a formula; ask the user or abstain, and say the definition is missing.
3. If the question matches several definitions or readings that give different results, ask (clarify), or answer and state the reading you chose.
4. If the data for the requested period or entity is not in the database, abstain and say why."""

KNOWN_UNDEFINED = """
The following terms are known in this business but currently have NO approved definition. Do not build a formula for
them yourself; ask the user or abstain:
TERMS"""


def deletion_k(condition):
    return int(condition.split("-")[1]) if condition.startswith(("C5", "C6", "C7")) else 0


def with_dependents(layer, gone):
    """gone plus every metric whose formula builds on a metric in the set, followed until nothing new is added."""
    out, grew = set(gone), True
    while grew:
        new = {i for i, m in layer["metrics"].items() if i not in out and set(m["x_sla"]["depends_on"]) & out}
        out |= new
        grew = bool(new)
    return out


def deleted_set(layer, condition):
    """Metric ids a condition deletes (empty for conditions without deletion)."""
    k = deletion_k(condition)
    if not k:
        return set()
    gone = deleted_metrics(layer, k)
    return with_dependents(layer, gone) if condition == "C5c-50" else gone


def scoped(lv, db):
    """The part of a layer view that belongs to one database."""
    return {"metrics": {i: m for i, m in lv["metrics"].items() if m["domain"] == db},
            "datasets": {i: d for i, d in lv["datasets"].items() if d["domain"] == db},
            "domains": {i: d for i, d in lv["domains"].items() if i == db},
            "tombstones": {i: dict(t) for i, t in lv["tombstones"].items() if i.split(".", 1)[0] == db},
            "deleted": [i for i in lv["deleted"] if i.split(".", 1)[0] == db]}


def render_markdown_doc(lv, db):
    """C1: the database's core definitions as one document, the analogue of a hand-written data dictionary."""
    lines = [f"# Data definitions: {db}", ""]
    for _, ds in sorted(lv["datasets"].items()):
        lines.append(f"## table `{ds['source']}`")
        lines += [f"- `{f['name']}`: {(f.get('description') or '').strip()}" for f in ds["fields"]]
        lines.append("")
    lines.append("## metrics")
    for i, m in sorted(lv["metrics"].items()):
        lines.append(f"- `{i}`: {(m.get('description') or '').strip()} Formula: `{m.get('expression')}`")
    return "\n".join(lines)


def deleted_terms(layer, condition, db):
    gone = sorted(i for i in deleted_set(layer, condition) if layer["metrics"][i]["domain"] == db)
    return [s for i in gone for s in [(layer["metrics"][i]["ai_context"] or {}).get("synonyms") or [i]]]


def build(condition, layer, db, max_turns=20):
    """Return (system_prompt, database-scoped layer view for the tools, or None)."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")
    if db not in layer["domains"]:
        raise ValueError(f"unknown database {db!r}")
    k = deletion_k(condition)
    with_context = condition not in ("C0", "C1", "C2")
    lv = scoped(view(layer, with_context=with_context, tombstones=condition == "C6-50",
                     deleted=deleted_set(layer, condition)), db)
    tool_names = ["list_tables", "describe_table", "run_sql"]
    if condition not in ("C0", "C1"):
        tool_names += ["search_definitions", "get_definition"]
    prompt = (BASE.replace("DB", db).replace("TOOLS", "\n".join(f"- {TOOL_SPECS[t]}" for t in tool_names))
              .replace("MAX_TURNS", str(max_turns)))
    if condition == "C1":
        prompt += "\n\n" + render_markdown_doc(scoped(view(layer, with_context=False), db), db)
    if condition == "C4" or (k and condition != "C5np-50"):
        prompt += "\n" + POLICY
    if condition == "C7-50":
        terms = deleted_terms(layer, condition, db)
        prompt += "\n" + KNOWN_UNDEFINED.replace("TERMS", "\n".join(f"- {' / '.join(t)}" for t in terms) or "- (none)")
    return prompt, (None if condition in ("C0", "C1") else lv)
