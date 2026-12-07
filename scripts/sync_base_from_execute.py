# -*- coding: utf-8 -*-
"""Copia el código de *_execute.ipynb a los .ipynb base sin salidas ni execution_count."""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

PAIRS = (
    "01_ner_bilstm.ipynb",
    "02_ner_llm_finetuning.ipynb",
    "03_ner_prompt_engineering.ipynb",
)


def sync_one(base_name: str) -> None:
    base_path = NB / base_name
    exec_path = NB / base_name.replace(".ipynb", "_execute.ipynb")
    if not exec_path.exists():
        raise SystemExit(f"Falta {exec_path}")
    ex = nbformat.read(exec_path, as_version=4)
    base = nbformat.read(base_path, as_version=4) if base_path.exists() else nbformat.v4.new_notebook()
    if len(base.cells) != len(ex.cells):
        base.cells = ex.cells
    else:
        for i, ec in enumerate(ex.cells):
            base.cells[i].source = ec.source
            base.cells[i].cell_type = ec.cell_type
    for cell in base.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    base.metadata = ex.metadata
    nbformat.write(base, base_path)
    print("sync_base", base_path.name, "celdas", len(base.cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="*", default=list(PAIRS))
    args = ap.parse_args()
    for name in args.notebooks:
        sync_one(name)


if __name__ == "__main__":
    main()