# -*- coding: utf-8 -*-
"""Arma entrega/Taller2_NER-RAG.zip y revisa que no lleve secretos."""
from __future__ import annotations

import re, zipfile
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
ENTREGA = ROOT / "entrega"
ZIP_PATH = ENTREGA / "Taller2_NER-RAG.zip"
PDF = ENTREGA / "informe.pdf"
CAP = ENTREGA / "capturas"
PY = ROOT / "rag_app" / "rag_basico_ejercicio.py"

PATRONES = [
    re.compile(r"sk-or-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"OPENROUTER_API_KEY\s*=\s*\S+"),
    re.compile(r"QDRANT_API_KEY\s*=\s*\S+"),
]


def main():
    if not PDF.exists():
        raise SystemExit(f"No está {PDF}")
    pngs = sorted(CAP.glob("*.png"))
    if len(pngs) < 4:
        raise SystemExit(f"Se esperaban >=4 capturas en {CAP}, hay {len(pngs)}")
    reader = PdfReader(str(PDF))
    n_pag = len(reader.pages)
    texto = "\n".join((p.extract_text() or "") for p in reader.pages)
    blob = texto + "\n" + PY.read_text(encoding="utf-8")
    for patron in PATRONES:
        if patron.search(blob):
            raise SystemExit(f"Posible secreto en la entrega: {patron.pattern}")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(PDF, "informe.pdf")
        z.write(PY, "rag_basico_ejercicio.py")
        for png in pngs:
            z.write(png, f"capturas/{png.name}")
    with zipfile.ZipFile(ZIP_PATH) as z:
        nombres = z.namelist()
    print(f"zip={ZIP_PATH}")
    print(f"bytes={ZIP_PATH.stat().st_size}")
    print(f"paginas_pdf={n_pag}")
    print("contenido:")
    for n in nombres:
        print(" -", n)
    if n_pag < 3:
        raise SystemExit("El PDF tiene menos de 3 páginas")
    if "informe.pdf" not in nombres or "rag_basico_ejercicio.py" not in nombres:
        raise SystemExit("Faltan piezas obligatorias en el zip")
    if sum(1 for n in nombres if n.startswith("capturas/") and n.endswith(".png")) < 4:
        raise SystemExit("El zip no tiene 4 capturas")


if __name__ == "__main__":
    main()
