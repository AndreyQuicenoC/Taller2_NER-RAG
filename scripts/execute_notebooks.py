# -*- coding: utf-8 -*-
"""Ejecuta notebooks/*.ipynb y guarda copias *_execute.ipynb con todas las salidas."""
from __future__ import annotations

import argparse, sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def run_one(src: Path, timeout: int) -> Path:
    nb = nbformat.read(src, as_version=4)
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="taller2",
        resources={"metadata": {"path": str(ROOT)}},
        allow_errors=False,
    )
    try:
        client.execute()
    except CellExecutionError as e:
        # Conservar salida parcial para depurar
        dest = NB / src.name.replace(".ipynb", "_execute.ipynb")
        nbformat.write(nb, dest)
        raise SystemExit(f"Fallo en {src.name}: {e}") from e
    dest = NB / src.name.replace(".ipynb", "_execute.ipynb")
    nbformat.write(nb, dest)
    return dest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="*", default=[
        "01_ner_bilstm.ipynb",
        "02_ner_llm_finetuning.ipynb",
        "03_ner_prompt_engineering.ipynb",
    ])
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