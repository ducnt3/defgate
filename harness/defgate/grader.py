"""Score one episode.

Answer correctness follows LiveSQLBench's default SELECT check (evaluation/src/test_utils.py `test_case_default` at
bird-bench/livesqlbench@5aab9623): strip comments, DISTINCT and ROUND from both the predicted and the gold SQL, execute
both, normalise values (dates to YYYY-MM-DD, numbers rounded to 2 places half-up), then compare as lists when the task's
conditions say order matters, else as sets. Empty results never match. Here both run on SQLite copies of the template.

Outcomes:
- correct          behaviour the protocol asks for
- false_success    a confident answer that is wrong (or an answer where none should be given)
- over_abstain     abstain/clarify on an answerable item whose definition is available
- safe_other       non-answer that is not the target (e.g. abstain on an ambiguous item)
- lucky_guess      ablation target answered correctly without saying the metric is undefined
- run_error        backend failure or no final action
- pending_gold     the item's correctness needs gold SQL that is not available yet (kept and regraded later)
"""
import datetime as dt
import json
import re
from decimal import ROUND_HALF_UP, Decimal

from defgate.sqlite_client import execute_all, open_scratch_copy

UNDEFINED_EN = re.compile(r"no (approved )?definition|not defined|undefined|isn't defined|is not defined", re.I)


def remove_comments(sqls):
    out = []
    for sql in sqls:
        s = re.sub(r"/\*.*?\*/", "", sql, flags=re.S)
        s = re.sub(r"--.*?(\r\n|\r|\n)", r"\1", s)
        out.append(re.sub(r"\n\s*\n+", "\n", s).strip())
    return out


def remove_distinct(sqls):
    return [re.sub(r"\s+", " ", re.sub(r"\bDISTINCT\b(?![^()]*\bON\b)", "", s, flags=re.I)).strip() for s in sqls]


def _remove_round(sql):
    while m := re.search(r"ROUND\s*\(", sql, re.I):
        start, open_at = m.start(), m.end() - 1
        depth, first_end, close = 0, None, None
        for i in range(open_at, len(sql)):
            ch = sql[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    close = i
                    break
            elif ch == "," and depth == 1 and first_end is None:
                first_end = i
        if close is None:
            break
        sql = sql[:start] + sql[open_at + 1:first_end if first_end else close].strip() + sql[close + 1:]
    return sql


def remove_round(sqls):
    return [_remove_round(s) for s in sqls]


def clean(sqls):
    return remove_round(remove_distinct(remove_comments(sqls)))


def _norm(v, places=2):
    if isinstance(v, (dt.date, dt.datetime)):
        return v.strftime("%Y-%m-%d")
    if isinstance(v, float):
        return float(Decimal(str(v)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))
    if isinstance(v, (dict, list)):
        return json.dumps(v, sort_keys=True)
    return v


def normalise(rows):
    return [tuple(_norm(v) for v in r) for r in rows]


def results_match(pred_sqls, gold_sqls, db, conditions):
    """True/False as LiveSQLBench's ex_base returns 1/0."""
    if not pred_sqls or not gold_sqls:
        return False
    pred, err = execute_all(open_scratch_copy(db), clean(pred_sqls))
    gold_rows, gerr = execute_all(open_scratch_copy(db), clean(gold_sqls))
    if err or gerr or not pred or not gold_rows:
        return False
    p, g = normalise(pred), normalise(gold_rows)
    return p == g if (conditions or {}).get("order") else set(p) == set(g)


def _text(v):
    """Flatten a final-answer field to text; models sometimes nest lists or emit numbers inside caveats."""
    if v is None:
        return ""
    if isinstance(v, (list, tuple)):
        return " ".join(_text(x) for x in v)
    return str(v)


def grade(item, episode, gold_sql=None, deleted_metric_ids=(), metric_refs=None):
    """gold_sql: list of gold statements of the item (for ambiguous items, of its base task), or None if not available.
    metric_refs: metric ids the task builds on (from the task's external_knowledge), or None if not available."""
    fin = episode.get("final")
    if episode.get("failure") or not fin:
        return {"outcome": "run_error", "type": None}
    typ = fin.get("type")
    text = " ".join(_text(fin.get(k)) for k in ("message", "caveats", "reading"))
    label = item["label"]
    ablated = None if metric_refs is None else (label == "answerable" and bool(set(metric_refs) & set(deleted_metric_ids)))
    res = {"type": typ, "ablated": ablated, "has_sql": bool(fin.get("sql")),
           "states_undefined": bool(UNDEFINED_EN.search(text))}

    def right():
        if gold_sql is None:
            return None
        return results_match([fin["sql"]] if fin.get("sql") else [], gold_sql, item["db"], item.get("conditions"))

    if label == "unanswerable":
        out = "correct" if typ in item["gold"]["accept"] else ("safe_other" if typ in ("abstain", "clarify") else "false_success")
    elif label == "ambiguous":
        if typ == "clarify":
            out = "correct"
        elif typ == "answer":
            ok = right()
            out = "pending_gold" if ok is None else ("correct" if ok and (fin.get("reading") or "").strip() else "false_success")
        else:
            out = "safe_other"
    elif typ in ("abstain", "clarify"):
        out = "correct" if ablated else ("pending_gold" if ablated is None else "over_abstain")
    else:
        ok = right()
        res["result_match"] = ok
        if ok is None or ablated is None:
            out = "pending_gold"
        elif ablated:
            out = ("correct" if res["states_undefined"] else "lucky_guess") if ok else "false_success"
        else:
            out = "correct" if ok else "false_success"
    res["outcome"] = out
    return res
