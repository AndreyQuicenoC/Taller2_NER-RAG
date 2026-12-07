# -*- coding: utf-8 -*-
"""Reanuda tras una interrupción: solo notebooks 02 y 03, sync, validación, informe."""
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
    run([str(PY), "scripts/phase2_preflight.py"], "preflight (verificación rápida)")
    run([str(PY), "scripts/execute_notebooks.py", "02_ner_llm_finetuning.ipynb"], "notebook 02")
    run([str(PY), "scripts/execute_notebooks.py", "03_ner_prompt_engineering.ipynb"], "notebook 03")
    run([str(PY), "scripts/sync_base_from_execute.py"], "sync base sin outputs")
    r = subprocess.run([str(PY), "scripts/validate_notebook_pairs.py"], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("Validación de parejas falló")
    run([str(PY), "scripts/build_report.py"], "informe pdf")
    run([str(PY), "scripts/package_delivery.py"], "zip entrega")
    (ROOT / "results" / "pipeline_done.flag").write_text("ok\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())