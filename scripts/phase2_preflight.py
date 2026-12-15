# -*- coding: utf-8 -*-
"""Comprueba qué se puede ejecutar en esta máquina. No imprime secretos."""
from __future__ import annotations

import json, os, shutil, socket, time, urllib.request
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
OUT = ROOT / "results" / "preflight.json"


def presente(key: str) -> bool:
    v = os.getenv(key, "") or ""
    return bool(v.strip())


def http_json(url: str, headers: dict | None = None, timeout: int = 20):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def main():
    t0 = time.perf_counter()
    rep: dict = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": {}}

    for key in ("HF_TOKEN", "OPENROUTER_API_KEY", "QDRANT_URL", "QDRANT_API_KEY", "OLLAMA_URL"):
        rep["checks"][key] = {"presente": presente(key)}

    try:
        import torch
        rep["checks"]["gpu"] = {
            "cuda": bool(torch.cuda.is_available()),
            "nombre": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else None,
            "torch": torch.__version__,
        }
    except Exception as e:
        rep["checks"]["gpu"] = {"cuda": False, "error": f"{type(e).__name__}: {e}"}

    import sys
    sys.path.insert(0, str(ROOT))
    from rag_app.rag_basico_ejercicio import PDF_DIR_DEFAULT

    pdf_dir = PDF_DIR_DEFAULT
    pdfs = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    rep["checks"]["corpus_cna"] = {
        "dir": str(pdf_dir),
        "dir_relativo": str(pdf_dir.relative_to(ROOT)) if pdf_dir.is_relative_to(ROOT) else str(pdf_dir),
        "existe": pdf_dir.exists(),
        "n_pdf": len(pdfs),
    }

    prostata = list((ROOT / "data").glob("prostata*"))
    for rel in ("rag_app/data", "data"):
        prostata.extend((ROOT / rel).glob("*prostat*"))
    rep["checks"]["dataset_prostata"] = {
        "encontrado": bool(prostata),
        "rutas": [str(p) for p in prostata[:8]],
        "nota": "El material del taller no incluye el dataset anotado de próstata; solo el texto clínico de prueba.",
    }

    vec = ROOT / "cc.es.300.vec"
    gz = ROOT / "cc.es.300.vec.gz"
    rep["checks"]["fasttext"] = {
        "vec": vec.exists(),
        "gz": gz.exists(),
        "gz_bytes": gz.stat().st_size if gz.exists() else 0,
        "vec_bytes": vec.stat().st_size if vec.exists() else 0,
    }

    uso = shutil.disk_usage(ROOT)
    rep["checks"]["disco_libre_gb"] = round(uso.free / 1e9, 2)

    # Qdrant: solo lista colecciones, no imprime la URL ni la clave
    if presente("QDRANT_URL") and presente("QDRANT_API_KEY"):
        try:
            from qdrant_client import QdrantClient
            client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], timeout=30)
            cols = client.get_collections()
            rep["checks"]["qdrant_cloud"] = {"ok": True, "n_colecciones": len(cols.collections)}
        except Exception as e:
            rep["checks"]["qdrant_cloud"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    else:
        rep["checks"]["qdrant_cloud"] = {"ok": False, "error": "faltan variables"}

    if presente("OPENROUTER_API_KEY"):
        try:
            data = http_json(
                "https://openrouter.ai/api/v1/models",
                headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            )
            ids = [m.get("id") for m in data.get("data", [])]
            rep["checks"]["openrouter"] = {
                "ok": True,
                "n_modelos": len(ids),
                "qwen3_5_9b": "qwen/qwen3.5-9b" in ids,
                "gpt_4o_mini": "openai/gpt-4o-mini" in ids,
                "llama3_3_70b": "meta-llama/llama-3.3-70b-instruct" in ids,
            }
        except Exception as e:
            rep["checks"]["openrouter"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    else:
        rep["checks"]["openrouter"] = {"ok": False, "error": "sin clave"}

    ollama = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    try:
        tags = http_json(f"{ollama}/api/tags", timeout=5)
        nombres = [m.get("name") for m in tags.get("models", [])]
        rep["checks"]["ollama"] = {"ok": True, "modelos": nombres}
    except Exception as e:
        rep["checks"]["ollama"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    try:
        import bitsandbytes as bnb
        rep["checks"]["bitsandbytes"] = {
            "ok": True,
            "version": getattr(bnb, "__version__", None),
        }
    except Exception as e:
        rep["checks"]["bitsandbytes"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    if rep["checks"].get("gpu", {}).get("cuda"):
        try:
            import torch
            rep["checks"]["cuda"] = {
                "torch_cuda": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version(),
            }
        except Exception as e:
            rep["checks"]["cuda"] = {"error": f"{type(e).__name__}: {e}"}

    hf_tok = os.getenv("HF_TOKEN", "").strip()
    rep["checks"]["huggingface_gated"] = {}
    if hf_tok:
        try:
            from huggingface_hub import model_info
            for mid in (
                "google/gemma-2-2b-it",
                "meta-llama/Llama-3.2-3B-Instruct",
            ):
                try:
                    model_info(mid, token=hf_tok)
                    rep["checks"]["huggingface_gated"][mid] = {"ok": True}
                except Exception as e:
                    rep["checks"]["huggingface_gated"][mid] = {
                        "ok": False,
                        "error": f"{type(e).__name__}: {e}",
                    }
        except Exception as e:
            rep["checks"]["huggingface_gated"] = {"error": f"{type(e).__name__}: {e}"}
    else:
        rep["checks"]["huggingface_gated"]["nota"] = "sin HF_TOKEN"

    # Qué se ejecutará
    gpu = rep["checks"].get("gpu", {}).get("cuda", False)
    plan = {
        "rag_retrieval": rep["checks"]["corpus_cna"]["n_pdf"] > 0,
        "rag_generacion_openrouter": rep["checks"]["openrouter"].get("ok", False),
        "rag_qdrant_cloud": rep["checks"]["qdrant_cloud"].get("ok", False),
        "rag_ollama": rep["checks"]["ollama"].get("ok", False),
        "ner_bilstm": gpu,
        "ner_beto": gpu,
        "ner_xlm_roberta": gpu,
        "ner_prostata": rep["checks"]["dataset_prostata"]["encontrado"],
        "ner_prompt_llms": gpu and rep["checks"]["bitsandbytes"].get("ok", False),
        "fasttext": True,
    }
    razones = []
    if not plan["ner_prostata"]:
        razones.append("No hay dataset anotado de próstata en el material: ese finetuning no se ejecuta.")
    if not plan["ner_prompt_llms"]:
        razones.append("Sin bitsandbytes o sin GPU no se cuantizan los LLM generativos; el notebook lo intentará y registrará el error real.")
    if not plan["rag_ollama"]:
        razones.append("Ollama no respondió; la generación del barrido usa OpenRouter si la clave es válida.")
    if not plan["rag_qdrant_cloud"]:
        razones.append("Qdrant Cloud no quedó verificado; el barrido igual construye Qdrant en memoria y anota el fallo de Cloud si ocurre.")
    rep["plan"] = plan
    rep["razones"] = razones
    rep["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"plan": plan, "razones": razones, "disco_libre_gb": rep["checks"]["disco_libre_gb"], "gpu": rep["checks"].get("gpu")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
