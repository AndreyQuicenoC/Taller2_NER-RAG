# -*- coding: utf-8 -*-
"""Espera a que un terminal Cursor termine y escribe results/pipeline_done.flag."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAG = ROOT / "results" / "pipeline_done.flag"


def main() -> int:
    term = Path(sys.argv[1])
    for _ in range(600):
        if not term.exists():
            time.sleep(30)
            continue
        text = term.read_text(encoding="utf-8", errors="replace")
        if "status: succeeded" in text and "exit_code: 0" in text:
            FLAG.write_text("ok\n", encoding="utf-8")
            return 0
        if "status: failed" in text or "\nexit_code: 1\n" in text:
            FLAG.write_text("fail\n", encoding="utf-8")
            return 1
        time.sleep(60)
    FLAG.write_text("timeout\n", encoding="utf-8")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())