# -*- coding: utf-8 -*-
"""Genera los tres notebooks sin salidas. Las copias _execute se crean al correrlos."""
from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
OUT.mkdir(exist_ok=True)


def build(name, cells):
    nb = new_notebook(cells=[
        new_markdown_cell(src) if kind == "md" else new_code_cell(src)
        for kind, src in cells
    ])
    nb.metadata["kernelspec"] = {
        "display_name": "Python Taller2",
        "language": "python",
        "name": "taller2",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}
    path = OUT / name
    nbformat.write(nb, path)
    print(path, "celdas", len(nb.cells))


PIP = """%pip install -q "transformers==4.46.3" "datasets==3.6.0" "accelerate==1.2.1" "peft==0.13.2" seqeval nltk matplotlib python-dotenv scikit-learn
"""

ENV = r'''import os, gc, json, time, random, warnings, gzip, shutil
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.set_float32_matmul_precision("high")

def project_root():
    here = Path.cwd().resolve()
    for p in [here, *here.parents]:
        if (p / "rag_app").exists() and (p / "requirements.txt").exists():
            return p
    return here

ROOT = project_root()
os.chdir(ROOT)
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "checkpoints").mkdir(exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Dispositivo activo:", device)
if device.type == "cuda":
    print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), "GB")
'''

# El resto de celdas vive en archivos hermanos para poder revisarlas.
def load(name):
    return (Path(__file__).parent / "nb_src" / name).read_text(encoding="utf-8")


def main():
    src = Path(__file__).parent / "nb_src"
    # Formato de cada archivo: bloques separados por una línea que es exactamente '---'
    # La primera línea de cada bloque es 'md' o 'code'.
    for nb_name, fname in [
        ("01_ner_bilstm.ipynb", "01.txt"),
        ("02_ner_llm_finetuning.ipynb", "02.txt"),
        ("03_ner_prompt_engineering.ipynb", "03.txt"),
    ]:
        raw = (src / fname).read_text(encoding="utf-8")
        cells = []
        for block in raw.split("\n---\n"):
            kind, _, body = block.lstrip().partition("\n")
            kind = kind.strip()
            if kind not in {"md", "code"}:
                raise SystemExit(f"bloque inválido en {fname}: {kind!r}")
            cells.append((kind, body.strip("\n") + "\n"))
        build(nb_name, cells)


if __name__ == "__main__":
    main()
