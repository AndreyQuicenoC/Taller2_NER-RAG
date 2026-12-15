# -*- coding: utf-8 -*-
"""Ejecuta notebooks/*.ipynb y guarda copias *_execute.ipynb con todas las salidas."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def strip_widget_outputs(nb) -> None:
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        kept = []
        for o in cell.outputs:
            data = o.get("data") or {}
            if any("widget" in k for k in data):
                continue
            kept.append(o)
        cell.outputs = kept
    nb.metadata.pop("widgets", None)


def _resolver_kernel() -> str:
    try:
        from jupyter_client.kernelspec import KernelSpecManager
        specs = KernelSpecManager().find_kernel_specs()
        if "taller2" in specs:
            return "taller2"
        if "python3" in specs:
            return "python3"
        if specs:
            return next(iter(specs.keys()))
    except Exception:
        pass
    return "python3"


def run_one(src: Path, timeout: int, kernel_name: str | None = None) -> Path:
    nb = nbformat.read(src, as_version=4)
    kname = kernel_name or _resolver_kernel()
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name=kname,
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    try:
        client.execute()
    except CellExecutionError as e:
        dest = NB / src.name.replace(".ipynb", "_execute.ipynb")
        strip_widget_outputs(nb)
        nbformat.write(nb, dest)
        raise SystemExit(f"Fallo en {src.name}: {e}") from e
    strip_widget_outputs(nb)
    dest = NB / src.name.replace(".ipynb", "_execute.ipynb")
    nbformat.write(nb, dest)
    # Conservar también las salidas ejecutadas en el notebook principal
    nbformat.write(nb, src)
    return dest


def main():
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "notebooks",
        nargs="*",
        default=[
            "01_ner_bilstm.ipynb",
            "02_ner_llm_finetuning.ipynb",
            "03_ner_prompt_engineering.ipynb",
        ],
    )
    ap.add_argument("--timeout", type=int, default=14_400, help="segundos por notebook")
    args = ap.parse_args()
    for name in args.notebooks:
        src = NB / name
        if not src.exists():
            raise SystemExit(f"No existe {src}")
        print("EJECUTANDO", src.name, flush=True)
        dest = run_one(src, args.timeout)
        print("OK", dest, flush=True)


if __name__ == "__main__":
    main()