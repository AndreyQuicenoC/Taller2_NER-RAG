# -*- coding: utf-8 -*-
"""Cierra el plan: XLM si falta, notebook 03, sync, validación, informe, zip."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = ROOT / ".venv" / "Scripts" / "python.exe"
JSON02 = ROOT / "results" / "02_ner_llm_finetuning.json"


def run(cmd: list[str], label: str) -> None:
    print("\n###", label, flush=True)
    subprocess.check_call(cmd, cwd=ROOT)


def xlm_ok() -> bool:
    if not JSON02.exists():
        return False
    d = json.loads(JSON02.read_text(encoding="utf-8"))
    xlm = [c for c in d.get("corridas", []) if c.get("nombre") == "XLM-RoBERTa-Large" and "f1" in c]
    return len(xlm) == 3 and bool(d.get("conclusiones"))


def main() -> int:
    run([str(PY), "scripts/phase2_preflight.py"], "preflight")
    if not xlm_ok():
        run([str(PY), "scripts/rerun_02_xlm.py"], "re-entrenar XLM (02)")
    run([str(PY), "scripts/execute_notebooks.py", "03_ner_prompt_engineering.ipynb"], "notebook 03")
    run([str(PY), "scripts/sync_base_from_execute.py"], "sync base sin outputs")
    r = subprocess.run([str(PY), "scripts/validate_notebook_pairs.py"], cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("validate_notebook_pairs falló")
    run([str(PY), "scripts/build_report.py"], "informe")
    run([str(PY), "scripts/package_delivery.py"], "zip")
    (ROOT / "results" / "pipeline_done.flag").write_text("ok\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())