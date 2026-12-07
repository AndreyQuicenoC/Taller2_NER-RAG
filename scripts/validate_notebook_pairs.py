# -*- coding: utf-8 -*-
"""Valida que base y _execute compartan código y que _execute no tenga errores de celda."""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

NAMES = (
    "01_ner_bilstm.ipynb",
    "02_ner_llm_finetuning.ipynb",
    "03_ner_prompt_engineering.ipynb",
)


def main() -> int:
    ok = True
    for name in NAMES:
        base = nbformat.read(NB / name, as_version=4)
        ex = nbformat.read(NB / name.replace(".ipynb", "_execute.ipynb"), as_version=4)
        if len(base.cells) != len(ex.cells):
            print("FAIL", name, "n_celdas", len(base.cells), "!=", len(ex.cells))
            ok = False
            continue
        for i, (b, e) in enumerate(zip(base.cells, ex.cells)):
            if (b.source or "").strip() != (e.source or "").strip():
                print("FAIL", name, f"celda {i} código distinto")
                ok = False
                break
        if any(c.outputs for c in base.cells if c.cell_type == "code"):
            print("WARN", name, "base aún tiene outputs (debería estar limpio)")
        errs = []
        for j, c in enumerate(ex.cells):
            if c.cell_type != "code":
                continue
            for o in c.outputs:
                if o.output_type == "error":
                    errs.append((j, o.get("ename"), o.get("evalue", "")[:80]))
        if errs:
            print("FAIL", name, "errores en _execute:", errs)
            ok = False
        else:
            print("OK", name, "pareja consistente, _execute sin tracebacks")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())