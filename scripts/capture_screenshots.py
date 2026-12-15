# -*- coding: utf-8 -*-
"""Capturas completas (sin recorte) de la app Streamlit real. Cuatro configuraciones distintas."""
from __future__ import annotations

import os, socket, subprocess, sys, time
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
OUT = ROOT / "entrega" / "capturas"
APP = ROOT / "rag_app" / "rag_basico_ejercicio.py"
_VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
PY = _VENV_PY if _VENV_PY.exists() else Path(sys.executable)
PREGUNTA = "¿Cuál es la tasa de graduación del programa?"

_QDRANT_CLOUD_OK = bool((os.getenv("QDRANT_URL") or "").strip() and (os.getenv("QDRANT_API_KEY") or "").strip())

CONFIGS = [
    {
        "nombre": "01_tfidf_400_faiss",
        "RAG_CHUNK": "400",
        "RAG_OVERLAP": "0",
        "RAG_EMBEDDER": "TF-IDF (sparse → dense PCA)",
        "RAG_MOTOR": "FAISS (IndexFlatIP)",
        "RAG_TOPK": "5",
        "RAG_MAXTOK": "1100",
    },
    {
        "nombre": "02_e5base_400_overlap_chroma",
        "RAG_CHUNK": "400",
        "RAG_OVERLAP": "200",
        "RAG_EMBEDDER": "intfloat/multilingual-e5-base",
        "RAG_MOTOR": "ChromaDB (cosine, en memoria)",
        "RAG_TOPK": "5",
        "RAG_MAXTOK": "1100",
    },
    {
        "nombre": "03_bgem3_800_qdrant_local",
        "RAG_CHUNK": "800",
        "RAG_OVERLAP": "0",
        "RAG_EMBEDDER": "BGE-M3 (multilingüe, ~570 MB)",
        "RAG_MOTOR": "Qdrant (local, memoria)",
        "RAG_TOPK": "5",
        "RAG_MAXTOK": "1100",
    },
    {
        "nombre": "04_e5large_1200_overlap_qdrant",
        "RAG_CHUNK": "1200",
        "RAG_OVERLAP": "600",
        "RAG_EMBEDDER": "intfloat/multilingual-e5-large",
        "RAG_MOTOR": "Qdrant (Cloud)" if _QDRANT_CLOUD_OK else "Qdrant (local, memoria)",
        "RAG_TOPK": "5",
        "RAG_MAXTOK": "1100",
    },
]

_CSS_UNCLIP = """
html, body, #root,
[data-testid="stApp"],
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
section.main,
[data-testid="stSidebar"],
[data-testid="stSidebarContent"],
[data-testid="stSidebarUserContent"] {
    height: auto !important;
    min-height: 0 !important;
    max-height: none !important;
    overflow: visible !important;
    overflow-y: visible !important;
}
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    position: relative !important;
}
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    display: none !important;
}
"""


def puerto_libre(inicio=8765) -> int:
    p = inicio
    while p < inicio + 40:
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                p += 1
    raise RuntimeError("sin puerto libre")


def _launch_browser(p):
    """Usa Chromium de Playwright o cae limpiamente a Chrome/Edge instalados en Windows."""
    last_err = None
    for kwargs in (
        {"headless": True},
        {"headless": True, "channel": "chrome"},
        {"headless": True, "channel": "msedge"},
    ):
        try:
            return p.chromium.launch(**kwargs)
        except Exception as e:
            last_err = e
    raise RuntimeError(f"No se pudo lanzar navegador headless: {last_err}")


def esperar_contenido(page, fragmentos: list[str], timeout_ms: int):
    """Espera hasta que todos los fragmentos aparezcan en el body (tolerante a emojis)."""
    fin = time.time() + timeout_ms / 1000
    texto = ""
    while time.time() < fin:
        texto = page.inner_text("body")
        if all(f in texto for f in fragmentos):
            return
        page.wait_for_timeout(2000)
    raise TimeoutError(f"Timeout esperando {fragmentos}. Fragmento del body: {texto[:600]}")


def _medir_altura_completa(page) -> int:
    """Mide la altura real total tras expandir contenedores desplazables de Streamlit."""
    h = page.evaluate(
        """() => {
            const sels = [
                'html', 'body', '#root',
                '[data-testid="stApp"]',
                '[data-testid="stAppViewContainer"]',
                '[data-testid="stMain"]',
                '[data-testid="stMainBlockContainer"]',
                'section.main',
                '[data-testid="stSidebar"]'
            ];
            let maxH = 1200;
            for (const s of sels) {
                for (const el of document.querySelectorAll(s)) {
                    const rect = el.getBoundingClientRect();
                    maxH = Math.max(maxH, el.scrollHeight || 0, Math.ceil(rect.bottom || 0));
                }
            }
            const blocks = document.querySelectorAll('[data-testid="stMain"] *');
            for (const el of blocks) {
                const r = el.getBoundingClientRect();
                if (r.height > 0 && r.bottom > maxH) {
                    maxH = Math.ceil(r.bottom);
                }
            }
            return Math.ceil(maxH);
        }"""
    )
    return int(h)


def esperar_puerto(host: str, port: int, timeout_s: float = 45.0):
    """Espera hasta que Streamlit esté escuchando en el puerto local."""
    fin = time.time() + timeout_s
    while time.time() < fin:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.4)
    raise TimeoutError(f"Streamlit no abrió el puerto {host}:{port} en {timeout_s}s")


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
        [
            str(PY), "-m", "streamlit", "run", str(APP),
            "--server.port", str(port),
            "--server.headless", "true",
            "--server.address", "127.0.0.1",
            "--browser.gatherUsageStats", "false",
        ],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    url = f"http://127.0.0.1:{port}"
    destino = OUT / f"{cfg['nombre']}.png"
    try:
        esperar_puerto("127.0.0.1", port, timeout_s=45.0)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = _launch_browser(p)
            page = browser.new_page(viewport={"width": 1440, "height": 1400}, device_scale_factor=1)
            page.goto(url, wait_until="domcontentloaded", timeout=120_000)
            page.wait_for_selector('[data-testid="stApp"]', timeout=120_000)
            esperar_contenido(page, ["ndice construido"], 600_000)
            esperar_contenido(page, ["Pregunta consultada:", "Chunks recuperados"], 180_000)
            esperar_contenido(page, ["Respuesta generada", "Latencia LLM"], 300_000)
            page.wait_for_timeout(1500)

            texto = page.inner_text("body")
            faltan = [
                s for s in ("Pregunta consultada:", "Chunks recuperados", "Respuesta generada", "Latencia LLM")
                if s not in texto
            ]
            if faltan:
                raise RuntimeError(f"Faltan secciones en la página: {faltan}")

            # Desplegar contenedores desplazables de Streamlit para capturar todo sin cortes
            page.add_style_tag(content=_CSS_UNCLIP)
            page.wait_for_timeout(600)
            full_h = _medir_altura_completa(page)
            target_h = min(max(full_h + 120, 1400), 6500)
            page.set_viewport_size({"width": 1440, "height": target_h})
            page.wait_for_timeout(600)
            # Re-medir tras relayout por si la altura creció ligeramente
            full_h2 = _medir_altura_completa(page)
            if full_h2 + 80 > target_h and full_h2 + 80 <= 7000:
                target_h = full_h2 + 100
                page.set_viewport_size({"width": 1440, "height": target_h})
                page.wait_for_timeout(400)

            page.screenshot(path=str(destino), full_page=True)
            browser.close()

        from PIL import Image
        with Image.open(destino) as im:
            w, h = im.size
        size_b = destino.stat().st_size
        if size_b < 20_000 or h < 1200:
            raise RuntimeError(f"Captura inválida ({w}x{h}, {size_b} bytes)")
        print(f"OK {destino.name} {w}x{h}px bytes={size_b}", flush=True)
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
    else:
        # Limpiar capturas previas obsoletas al regenerar el lote completo
        OUT.mkdir(parents=True, exist_ok=True)
        for old in OUT.glob("*.png"):
            old.unlink()
    for cfg in elegidas:
        print("CAPTURANDO", cfg["nombre"], flush=True)
        capturar(cfg)


if __name__ == "__main__":
    main()
