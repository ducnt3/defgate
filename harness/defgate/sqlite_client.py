"""Read-only SQL on one LiveSQLBench SQLite database, for the agent and for executing gold SQL.

The agent's connection opens the template file read-only (URI mode=ro plus PRAGMA query_only), so no statement can
change it. Gold SQL may create views or temporary tables, so it runs on a private in-memory copy of the file.
A progress handler aborts any statement that runs past the time limit.
"""
import sqlite3
import time

from defgate.paths import LIVESQLBENCH_DIR

MAX_ROWS_TO_AGENT = 50
MAX_ROWS_FETCHED = 100_000


def db_file(db, data=LIVESQLBENCH_DIR):
    path = data / db / f"{db}_template.sqlite"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; download LiveSQLBench-Base-Lite-SQLite (see README.md)")
    return path


def _deadline(con, timeout_s):
    end = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, 10_000)


def open_readonly(db, data=LIVESQLBENCH_DIR):
    con = sqlite3.connect(f"file:{db_file(db, data)}?mode=ro", uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    return con


def open_scratch_copy(db, data=LIVESQLBENCH_DIR):
    """In-memory copy of the database: statements may write to it without touching the file."""
    src = open_readonly(db, data)
    mem = sqlite3.connect(":memory:", check_same_thread=False)
    src.backup(mem)
    src.close()
    return mem


def execute_all(con, sqls, timeout_s=60):
    """Run statements in order on one connection; return (rows of the last statement, error or None)."""
    rows = None
    for sql in [sqls] if isinstance(sqls, str) else sqls:
        _deadline(con, timeout_s)
        try:
            cur = con.execute(sql)
            rows = cur.fetchmany(MAX_ROWS_FETCHED) if cur.description else []
        except sqlite3.OperationalError as e:
            return None, "query timed out" if "interrupted" in str(e) else str(e)
        except sqlite3.Error as e:
            return None, str(e)
        finally:
            con.set_progress_handler(None, 0)
    return rows, None


class SqliteSqlClient:
    """The agent's run_sql: one SELECT, first MAX_ROWS_TO_AGENT rows back."""

    def __init__(self, db, data=LIVESQLBENCH_DIR, timeout_s=30):
        self.db, self.timeout_s = db, timeout_s
        self.con = open_readonly(db, data)

    def run(self, sql):
        _deadline(self.con, self.timeout_s)
        try:
            cur = self.con.execute(sql)
            cols = [c[0] for c in cur.description or []]
            rows = cur.fetchmany(MAX_ROWS_FETCHED) if cols else []
        except sqlite3.OperationalError as e:
            return {"error": "query timed out; simplify or narrow the query" if "interrupted" in str(e) else str(e)}
        except sqlite3.Error as e:  # includes "attempt to write a readonly database" and multi-statement input
            return {"error": str(e)}
        finally:
            self.con.set_progress_handler(None, 0)
        return {"columns": cols, "rows": [list(r) for r in rows[:MAX_ROWS_TO_AGENT]], "row_count": len(rows)}

    def close(self):
        self.con.close()
