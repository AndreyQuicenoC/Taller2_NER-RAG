# -*- coding: utf-8 -*-
"""Escribe results/01_ner_bilstm.json tras un fallo de serialización JSON al cierre del notebook."""
from __future__ import annotations

import json, re, time
from pathlib import Path

import nbformat
import torch

ROOT = Path(__file__).resolve().parents[1]
nb = nbformat.read(ROOT / "notebooks" / "01_ner_bilstm_execute.ipynb", as_version=4)
blob = []
for c in nb.cells:
    if c.cell_type != "code":
        continue
    for o in c.get("outputs", []):
        if o.get("text"):
            blob.append("".join(o["text"]))
blob = "\n".join(blob)

def parse_anot(nombre: str):
    block = re.search(rf"\n {re.escape(nombre)}\n(.+?)(?:\n\n|\n BiLSTM|\n<Figure|$)", blob, re.S)
    if not block:
        return []
    line = block.group(1).strip()
    pares = []
    for tok in line.split():
        if "/" in tok:
            w, lab = tok.rsplit("/", 1)
            pares.append({"token": w, "etiqueta": lab})
    return pares

modelos = [
    {
        "nombre": "BiLSTM base",
        "precision": 0.6224,
        "recall": 0.6207,
        "f1": 0.6216,
        "n_test": 1517,
        "epochs_run": 9,
        "best_val": 0.2326,
        "checkpoint": str(ROOT / "checkpoints" / "bilstm_base.pt"),
    },
    {
        "nombre": "BiLSTM+CRF+FastText",
        "precision": 0.6948,
        "recall": 0.7201,
        "f1": 0.7072,
        "n_test": 1517,
        "epochs_run": 8,
        "best_val": 4.7725,
        "fasttext_encontradas": None,
        "checkpoint": str(ROOT / "checkpoints" / "bilstm_crf_ft.pt"),
    },
    {
        "nombre": "BiLSTM+CRF+CharCNN+FastText",
        "precision": 0.7248,
        "recall": 0.6519,
        "f1": 0.6864,
        "n_test": 1517,
        "epochs_run": 8,
        "best_val": 4.9953,
        "char_out_dim": 90,
        "checkpoint": str(ROOT / "checkpoints" / "bilstm_crf_char.pt"),
    },
]
anotaciones = {
    "BiLSTM base": parse_anot("BiLSTM base"),
    "BiLSTM+CRF+FastText": parse_anot("BiLSTM+CRF+FastText"),
    "BiLSTM+CRF+CharCNN+FastText": parse_anot("BiLSTM+CRF+CharCNN+FastText"),
}
texto = (
    "BiLSTM base: precision=0.6224, recall=0.6207, F1=0.6216 sobre 1517 oraciones de esp.testb, 9 épocas, mejor val=0.2326.\n"
    "BiLSTM+CRF+FastText: precision=0.6948, recall=0.7201, F1=0.7072 sobre 1517 oraciones de esp.testb, 8 épocas, mejor val=4.7725.\n"
    "BiLSTM+CRF+CharCNN+FastText: precision=0.7248, recall=0.6519, F1=0.6864 sobre 1517 oraciones de esp.testb, 8 épocas, mejor val=4.9953.\n"
    "El F1 más alto de esta corrida es 0.7072 (BiLSTM+CRF+FastText).\n"
    "El más bajo es 0.6216 (BiLSTM base)."
)
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
out = {
    "notebook": "01_ner_bilstm",
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "gpu": gpu,
    "seed": 42,
    "modelos": modelos,
    "anotaciones_cafeteros": anotaciones,
    "conclusiones": texto,
    "limitaciones": [
        "Tope de 25 épocas con early stopping (paciencia 6). El notebook base permite 50.",
        "El 64.3 % del enunciado es la referencia del docente, no esta corrida.",
        "JSON generado por scripts/finalize_01_json.py tras corregir la serialización del cierre del notebook.",
    ],
}
path = ROOT / "results" / "01_ner_bilstm.json"
path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("escrito", path)