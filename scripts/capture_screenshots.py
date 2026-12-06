# -*- coding: utf-8 -*-
"""Capturas de la app Streamlit real. Cuatro configuraciones distintas."""
from __future__ import annotations

import os, socket, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "entrega" / "capturas"
APP = ROOT / "rag_app" / "rag_basico_ejercicio.py"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
PREGUNTA = "¿Cuál es la tasa de graduación del programa?"

CONFIGS = [
    {
        "nombre": "01_tfidf_400_faiss",
        "RAG_CHUNK": "400",
        "RAG_OVERLAP": "0",
        "RAG_EMBEDDER": "TF-IDF (sparse → dense PCA)",
        "RAG_MOTOR": "FAISS (IndexFlatIP)",
        "RAG_TOPK": "3",
    },
    {
        "nombre": "02_minilm_400_overlap_faiss",
        "RAG_CHUNK": "400",
        "RAG_OVERLAP": "200",
        "RAG_EMBEDDER": "Sentence-BERT (all-MiniLM-L6-v2)",
        "RAG_MOTOR": "FAISS (IndexFlatIP)",
        "RAG_TOPK": "3",
    },
    {
        "nombre": "03_e5base_800_chroma",
        "RAG_CHUNK": "800",
        "RAG_OVERLAP": "0",
        "RAG_EMBEDDER": "intfloat/multilingual-e5-base",
        "RAG_MOTOR": "ChromaDB (cosine, en memoria)",
        "RAG_TOPK": "3",
    },
    {
        "nombre": "04_mpnet_1200_qdrant",
        "RAG_CHUNK": "1200",
        "RAG_OVERLAP": "600",
        "RAG_EMBEDDER": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "RAG_MOTOR": "Qdrant (local, memoria)",
        "RAG_TOPK": "3",
    },
]


def puerto_libre(inicio=8765) -> int:
    p = inicio
    while p < inicio + 20:
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                p += 1
    raise RuntimeError("sin puerto libre")


def esperar_contenido(page, fragmentos: list[str], timeout_ms: int):
    """Espera hasta que todos los fragmentos aparezcan en el body (tolerante a emojis)."""
    fin = time.time() + timeout_ms / 1000
    while time.time() < fin:
        texto = page.inner_text("body")
        if all(f in texto for f in fragmentos):
            return
        page.wait_for_timeout(3000)
    raise TimeoutError(f"Timeout esperando {fragmentos}. Fragmento del body: {texto[:500]}")


def capturar(cfg: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    port = puerto_libre()
    env = os.environ.copy()
    env.update({
        "RAG_SNAPSHOT": "1",
        "RAG_QUERY": PREGUNTA,
        "RAG_LLM": "☁️ Qwen3.5-9B     (OpenRouter)",
        **{k: v for k, v in cfg.items() if k != "nombre"},
    })
    proc = subprocess.Popen(
        [str(PY), "-m", "streamlit", "run", str(APP),
         "--server.port", str(port),
         "--server.headless", "true",
         "--server.address", "127.0.0.1",
         "--browser.gatherUsageStats", "false"],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = f"http://127.0.0.1:{port}"
    destino = OUT / f"{cfg['nombre']}.png"
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1100})
            page.goto(url, wait_until="domcontentloaded", timeout=120_000)
            page.wait_for_selector('[data-testid="stApp"]', timeout=120_000)
            # El índice sobre los PDF puede tardar varios minutos.
            esperar_contenido(page, ["ndice construido"], 600_000)
            esperar_contenido(page, ["Chunks recuperados"], 180_000)
            esperar_contenido(page, ["Respuesta generada"], 300_000)
            page.wait_for_timeout(2000)
            texto = page.inner_text("body")
            # La pregunta suele estar en el valor del input, no siempre en inner_text del body.
            faltan = [s for s in ("Chunks recuperados", "Respuesta generada") if s not in texto]
            if faltan:
                raise RuntimeError(f"faltan en la página: {faltan}")
            page.screenshot(path=str(destino), full_page=True)
            browser.close()
        if destino.stat().st_size < 20_000:
            raise RuntimeError(f"captura demasiado pequeña: {destino.stat().st_size}")
        print(f"OK {destino} bytes={destino.stat().st_size}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def main():
    solo = sys.argv[1:] 
    elegidas = CONFIGS
    if solo:
        elegidas = [c for c in CONFIGS if c["nombre"] in solo]
    for cfg in elegidas:
        print("CAPTURANDO", cfg["nombre"], flush=True)
        capturar(cfg)


if __name__ == "__main__":
    main()
