# -*- coding: utf-8 -*-
"""Arma entrega/Taller2_NER-RAG.zip con todos los entregables y verifica ausencia de secretos/basura."""
from __future__ import annotations

import json, re, zipfile
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
ENTREGA = ROOT / "entrega"
ZIP_PATH = ENTREGA / "Taller2_NER-RAG.zip"
PDF = ENTREGA / "informe.pdf"
CAP = ENTREGA / "capturas"

ARCHIVOS_OBLIGATORIOS = [
    "entrega/informe.pdf",
    "rag_app/rag_basico_ejercicio.py",
    "rag_app/run_experiments.py",
    "results/rag_experiments.csv",
    "notebooks/01_ner_bilstm.ipynb",
    "notebooks/02_ner_llm_finetuning.ipynb",
    "notebooks/03_ner_prompt_engineering.ipynb",
    "requirements.txt",
    ".env.example",
    "README.md",
]

ARCHIVOS_SOPORTE = [
    "rag_app/data/preguntas_testeo.json",
    "results/gold_verificado.json",
    "results/rag_summary.json",
    "results/preflight.json",
    "results/01_ner_bilstm.json",
    "results/02_ner_llm_finetuning.json",
    "results/03_ner_prompt_engineering.json",
    "docs/diseno_experimental.md",
]

PATRONES_SECRETO = [
    re.compile(r"sk-or-[A-Za-z0-9_\-]{8,}"),
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"eyJhbGciOi[A-Za-z0-9_\-\.]{20,}"),
    re.compile(r"(?:OPENROUTER_API_KEY|QDRANT_API_KEY|HF_TOKEN)[ \t]*=[ \t]*[\"']?[A-Za-z0-9_\-]{18,}[\"']?"),
]

PROHIBIDOS_SUBSTR = (
    ".venv/",
    "__pycache__/",
    "checkpoints/",
    "corpus_cache.jsonl",
    "cc.es.300.vec",
    "rag_app/pdfs/",
)


def _escanear_texto(texto: str, origen: str):
    for patron in PATRONES_SECRETO:
        if patron.search(texto):
            raise SystemExit(f"Posible secreto detectado en {origen}: {patron.pattern}")


def _validar_notebook(path: Path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    n_out = sum(len(c.get("outputs") or []) for c in nb.get("cells") or [] if c.get("cell_type") == "code")
    if n_out == 0:
        raise SystemExit(f"El notebook {path.name} no tiene salidas ejecutadas visibles.")
    return n_out


def main():
    if not PDF.exists():
        raise SystemExit(f"No está {PDF}")

    capturas = sorted(p for p in CAP.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}) if CAP.exists() else []
    if len(capturas) < 4:
        raise SystemExit(f"Se esperaban >=4 capturas válidas en {CAP}, hay {len(capturas)}")

    # Verificar páginas y ausencia de secretos en el informe PDF
    reader = PdfReader(str(PDF))
    n_pag = len(reader.pages)
    if n_pag < 3:
        raise SystemExit(f"El PDF tiene menos de 3 páginas ({n_pag})")
    texto_pdf = "\n".join((p.extract_text() or "") for p in reader.pages)
    _escanear_texto(texto_pdf, "entrega/informe.pdf")

    # Recolectar archivos a empaquetar (preservando rutas relativas limpias)
    a_empaquetar: list[tuple[Path, str]] = []
    vistos: set[str] = set()

    for rel in ARCHIVOS_OBLIGATORIOS:
        p = ROOT / rel
        if not p.exists():
            raise SystemExit(f"Falta archivo obligatorio: {rel}")
        a_empaquetar.append((p, rel))
        vistos.add(rel)

    for cap in capturas:
        rel = f"entrega/capturas/{cap.name}"
        if rel not in vistos:
            a_empaquetar.append((cap, rel))
            vistos.add(rel)

    for rel in ARCHIVOS_SOPORTE:
        p = ROOT / rel
        if p.exists() and rel not in vistos:
            a_empaquetar.append((p, rel))
            vistos.add(rel)

    # Validar notebooks, prohibidos y ausencia de secretos en todos los archivos de texto
    nb_salidas = {}
    for src, arcname in a_empaquetar:
        arc_norm = arcname.replace("\\", "/")
        if arc_norm == ".env" or arc_norm.endswith("/.env"):
            raise SystemExit(f"Archivo prohibido en la entrega: {arc_norm}")
        if any(bad in arc_norm for bad in PROHIBIDOS_SUBSTR):
            raise SystemExit(f"Ruta prohibida en la entrega: {arc_norm}")
        if src.suffix.lower() == ".ipynb":
            nb_salidas[arc_norm] = _validar_notebook(src)
        if src.suffix.lower() in {".py", ".csv", ".json", ".ipynb", ".md", ".txt", ".example"}:
            _escanear_texto(src.read_text(encoding="utf-8", errors="replace"), arc_norm)

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for src, arcname in a_empaquetar:
            z.write(src, arcname.replace("\\", "/"))

    with zipfile.ZipFile(ZIP_PATH) as z:
        infos = z.infolist()
        nombres = [i.filename for i in infos]

    # Verificaciones finales sobre el ZIP escrito
    for req in ARCHIVOS_OBLIGATORIOS:
        if req not in nombres:
            raise SystemExit(f"Falta {req} dentro del ZIP")
    n_caps_zip = sum(1 for n in nombres if n.startswith("entrega/capturas/") and n.lower().endswith((".png", ".jpg", ".jpeg")))
    if n_caps_zip < 4:
        raise SystemExit(f"El ZIP tiene menos de 4 capturas ({n_caps_zip})")
    if any(n == ".env" or n.endswith("/.env") for n in nombres):
        raise SystemExit("ERROR CRÍTICO: se filtró .env al ZIP")

    size_bytes = ZIP_PATH.stat().st_size
    print(f"zip={ZIP_PATH}")
    print(f"bytes={size_bytes} ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"paginas_pdf={n_pag}")
    print(f"capturas_zip={n_caps_zip}")
    print(f"salidas_notebooks={json.dumps(nb_salidas, ensure_ascii=False)}")
    print("contenido:")
    for info in infos:
        print(f" - {info.filename} ({info.file_size} B -> {info.compress_size} B)")


if __name__ == "__main__":
    main()
