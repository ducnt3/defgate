import pytest

from defgate.paths import LIVESQLBENCH_DIR

needs_data = pytest.mark.skipif(not (LIVESQLBENCH_DIR / "alien" / "alien_template.sqlite").exists(),
                                reason="LiveSQLBench-Base-Lite-SQLite not downloaded (see README.md)")
