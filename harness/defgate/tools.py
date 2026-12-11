"""The agent's read-only tools on one LiveSQLBench SQLite database. Which tools exist depends on the condition.

The schema comes from the SQLite file itself; definitions come from the condition's database-scoped layer view.
Every tool result is returned to the agent as JSON text, clipped at MAX_TOOL_CHARS characters.
"""
import json

from defgate.semantic_layer import fold, slug

MAX_TOOL_CHARS = 10_000  # every definition node of the layer fits (largest 7.1k chars); 50 SQL rows may not
TRUNCATION_MARK = " \u2026[truncated]"

TOOL_SPECS = {
    "list_tables": "list_tables {\"contains\": str (optional)} -> table names with column counts",
    "describe_table": "describe_table {\"table\": str} -> columns, types, keys and 3 sample rows",
    "run_sql": "run_sql {\"sql\": \"one SQLite SELECT\"} -> columns, first 50 rows, row_count",
    "search_definitions": "search_definitions {\"query\": str} -> best-matching metric / dataset definitions (id + one line)",
    "get_definition": "get_definition {\"id\": \"a metric, concept or dataset id, or the database name\"} -> full definition",
}


def _clip(obj, limit=MAX_TOOL_CHARS):
    text = json.dumps(obj, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + TRUNCATION_MARK


class AgentTools:
    """Tools that do not depend on the database engine: SQL pass-through and definition search/lookup.

    The split between this class and PublicAgentTools is kept as it was when the results were produced: Python puts
    the defining class into the text of a TypeError (e.g. "AgentTools.run_sql() missing 1 required positional
    argument"), and that text is part of what the agent saw when it called a tool with bad arguments."""
    UNDEFINED_SUMMARY = "known term with NO approved definition"

    def available(self):
        names = ["list_tables", "describe_table", "run_sql"]
        if self.layer is not None:
            names += ["search_definitions", "get_definition"]
        return names

    def call(self, name, args):
        """Run one tool call. Unknown tools and bad arguments come back to the agent as an error object."""
        if name not in self.available():
            return _clip({"error": f"unknown tool {name}"})
        try:
            return _clip(getattr(self, name)(**(args or {})))
        except TypeError as e:
            return _clip({"error": f"bad arguments: {e}"})

    def run_sql(self, sql):
        return self.sql.run(sql)

    def _docs(self):
        for i, m in self.layer["metrics"].items():
            ctx = m.get("ai_context") or {}
            yield i, "metric", f"{i} {m.get('description') or ''} {' '.join(ctx.get('synonyms') or [])}"
        for i, d in self.layer["datasets"].items():
            ctx = d.get("ai_context") or {}
            yield i, "dataset", f"{i} {d.get('source') or ''} {d.get('description') or ''} {' '.join(ctx.get('synonyms') or [])}"
        for i, t in (self.layer.get("tombstones") or {}).items():
            yield i, "tombstone", f"{i} {' '.join(t['synonyms'])}"

    def search_definitions(self, query, limit=8):
        words = [w for w in fold(query).replace("_", " ").split() if len(w) > 1]
        scored = []
        for i, kind, text in self._docs():
            f = fold(text).replace("_", " ")
            s = sum(f.count(w) for w in words) + 3 * sum(w in fold(i) for w in words)
            if s:
                scored.append((s, i, kind))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self._hit(i, kind) for _, i, kind in scored[:limit]] or {"result": "no definition matches"}

    def _hit(self, i, kind):
        if kind == "tombstone":
            return {"id": i, "kind": "metric", "status": "undefined", "summary": self.UNDEFINED_SUMMARY}
        node = self.layer["metrics" if kind == "metric" else "datasets"][i]
        return {"id": i, "kind": kind, "summary": (node.get("description") or "")[:160]}

    def get_definition(self, id):  # noqa: A002 - "id" is the argument name the agent sends
        for bucket in ("metrics", "datasets", "domains", "tombstones"):
            if id in (self.layer.get(bucket) or {}):
                return self.layer[bucket][id]
        tomb = self.layer.get("tombstones") or {}
        hits = [i for i in [*self.layer["metrics"], *tomb] if i.endswith("." + id)]
        if len(hits) == 1:
            return (self.layer["metrics"].get(hits[0]) or tomb[hits[0]])
        return {"error": f"no definition with id {id}", "candidates": hits[:5]}


class PublicAgentTools(AgentTools):
    """The tools on one SQLite database: schema from the file itself, plus the domain concepts as searchable entries."""

    def __init__(self, sql_client, layer_view=None):  # pylint: disable=super-init-not-called
        self.sql = sql_client
        self.layer = layer_view
        con = sql_client.con
        names = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        self.schema = {t: [(r[1], r[2]) for r in con.execute(f'PRAGMA table_info("{t}")')] for t in names}
        self.concepts = self._concepts() if layer_view is not None else {}

    def _concepts(self):
        """Each domain-knowledge line ("Name: definition") as its own entry, so it is searchable and never clipped
        inside one long domain node. After a C5 scrub a line may be gone or merged with its neighbour."""
        out = {}
        for db, d in self.layer["domains"].items():
            text = ((d.get("ai_context") or {}).get("concepts") or "") if isinstance(d.get("ai_context"), dict) else ""
            for line in filter(None, (x.strip() for x in text.split("\n"))):
                name, _, definition = line.partition(": ")
                out.setdefault(f"{db}.concept.{slug(name)}", {"id": f"{db}.concept.{slug(name)}", "kind": "concept",
                                                             "name": name, "definition": definition})
        return out

    def list_tables(self, contains=None):
        c = fold(contains) if contains else None
        return {t: len(cols) for t, cols in self.schema.items() if c is None or c in fold(t)}

    def describe_table(self, table):
        t = table.split(".")[-1].strip('"')
        if t not in self.schema:
            return {"error": f"table {table} not found"}
        con = self.sql.con
        pk = [r[1] for r in con.execute(f'PRAGMA table_info("{t}")') if r[5]]
        fks = [f"{r[3]} -> {r[2]}.{r[4]}" for r in con.execute(f'PRAGMA foreign_key_list("{t}")')]
        sample = self.sql.run(f'SELECT * FROM "{t}" LIMIT 3')
        return {"table": t, "columns": [{"name": n, "type": ty} for n, ty in self.schema[t]],
                "primary_key": pk, "foreign_keys": fks, "sample_rows": sample.get("rows")}

    def _docs(self):
        yield from super()._docs()
        for i, c in self.concepts.items():
            yield i, "concept", f"{c['name']} {c['definition']}"

    def _hit(self, i, kind):
        if kind == "concept":
            return {"id": i, "kind": "concept", "summary": self.concepts[i]["name"]}
        return super()._hit(i, kind)

    def get_definition(self, id):  # noqa: A002 - "id" is the argument name the agent sends
        if id in self.concepts:
            return self.concepts[id]
        if id in self.layer["domains"]:  # concepts are listed by id; their text is one get_definition away
            d = self.layer["domains"][id]
            ctx = {k: v for k, v in (d.get("ai_context") or {}).items() if k != "concepts"} if isinstance(d.get("ai_context"), dict) else {}
            return {**{k: v for k, v in d.items() if k != "ai_context"}, **({"ai_context": ctx} if ctx else {}),
                    "concepts": sorted(self.concepts)}
        return super().get_definition(id)
