# -*- coding: utf-8 -*-
"""Preflight → RAG → capturas → notebooks → sync base → validación → informe/zip."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"


def run(cmd: list[str], label: str) -> None:
    print("\n###", label, flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def main() -> int:
    run([str(PY), "scripts/phase2_preflight.py"], "preflight")
    run([str(PY), "rag_app/run_experiments.py"], "rag experiments")
    run([str(PY), "scripts/capture_screenshots.py"], "streamlit capturas")
    run([str(PY), "scripts/make_notebooks.py"], "regenerar notebooks base")
    run([str(PY), "scripts/execute_notebooks.py"], "ejecutar notebooks")
    run([str(PY), "scripts/sync_base_from_execute.py"], "sync base sin outputs")
    r = subprocess.run([str(PY), "scripts/validate_notebook_pairs.py"], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("Validación de parejas de notebooks falló")
    run([str(PY), "scripts/build_report.py"], "informe pdf")
    run([str(PY), "scripts/package_delivery.py"], "zip entrega")
    return 0


if __name__ == "__main__":
    sys.exit(main())