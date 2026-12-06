# -*- coding: utf-8 -*-
"""Barrido RAG headless. Reutiliza las funciones de rag_basico_ejercicio.py.

Diseño factorial reducido (justificado en docs/diseno_experimental.md):
el producto chunk × overlap × 6 embedders × 4 motores × ~40 preguntas
implica cientos de índices y, con BGE-M3 / e5-large, horas de GPU.
Se cubren por bloques las preguntas del taller y siempre hay más de
4 configuraciones completas (segmentar + indexar + recuperar + generar).
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rag_basico_ejercicio as rag

SEED = 42
np.random.seed(SEED)

PREGUNTA_FIJA = "¿Cuál es la tasa de graduación del programa?"
OUT_CSV = ROOT / "results" / "rag_experiments.csv"
OUT_SUM = ROOT / "results" / "rag_summary.json"
GOLD_OUT = ROOT / "results" / "gold_verificado.json"

# Anclas candidatas: solo entran al gold si aparecen literalmente en el corpus.
CANDIDATOS = {
    PREGUNTA_FIJA: ["tasa de graduación"],
    "What is the graduation rate of the Systems Engineering program at Universidad del Valle?": ["tasa de graduación"],
    "¿Qué programas de pregrado ofrece la Escuela de Ingeniería de Sistemas y Computación además del programa de Ingeniería de Sistemas?": ["Tecnología en Desarrollo de Software"],
    "¿Cuáles son los 12 factores de calidad evaluados por el Consejo Nacional de Acreditación (CNA) para la acreditación de alta calidad de programas de pregrado?": ["Consejo Nacional de Acreditación"],
    "¿Qué establece el Decreto 1330 de 2019 respecto a las condiciones mínimas de calidad para el otorgamiento del registro calificado?": ["Decreto 1330"],
    "¿Cuántos profesores de tiempo completo (nombrados) conforman actualmente la planta docente del programa de Ingeniería de Sistemas de la EISC?": ["tiempo completo"],
    "¿Cuáles son los grupos de investigación adscritos a la Escuela de Ingeniería de Sistemas y Computación (EISC)?": ["Grupo de Univalle en Inteligencia Artificial"],
    "¿Qué significan las siglas PAIS y cuál es el objetivo general de este programa académico según su Proyecto Educativo?": ["Programa Académico de Ingeniería de Sistemas"],
    "¿Qué profesores de la EISC están adscritos específicamente al grupo de investigación GUIA (Grupo de Univalle en Inteligencia Artificial)?": ["Grupo de Univalle en Inteligencia Artificial"],
    "¿A qué se atribuye que la tasa de deserción del programa se haya mantenido por debajo del promedio institucional en los últimos periodos?": ["tasa de deserción"],
    "¿Por qué se realizó la reforma curricular del programa de Ingeniería de Sistemas y qué referentes internacionales (ej. ACM/IEEE CC2020) la sustentan?": ["CC2020"],
    "¿Qué mecanismos y herramientas (ej. Semáforo de Alertas, ASES) utiliza el programa para el seguimiento y la caracterización de estudiantes en riesgo de deserción?": ["Semáforo de Alertas"],
    "¿Cuáles son los factores de autoevaluación aplicados al programa de Tecnología en Desarrollo de Software (TEDESOFT), adscrito a la misma escuela?": ["Tecnología en Desarrollo de Software"],
    "¿Qué diferencias sustanciales existen entre el Registro Calificado (obligatorio, Decreto 1330 de 2019) y la Acreditación de Alta Calidad (voluntaria, CNA)?": ["Registro Calificado"],
    "¿Cómo contribuye el bienestar universitario (Factor 9) al mejoramiento de la calidad, la permanencia y la graduación (Factor 6) del programa de Ingeniería de Sistemas?": ["Bienestar Universitario"],
}


def cargar_preguntas() -> list[dict]:
    data = json.loads((ROOT / "rag_app" / "data" / "preguntas_testeo.json").read_text(encoding="utf-8"))
    items = [{"id": "fija", "tipo": "fija", "pregunta": data["pregunta_fija"]}]
    items.append({"id": "en", "tipo": "ingles", "pregunta": data["pregunta_ingles"]})
    propia = data["pregunta_propia"]
    items.append({"id": propia["id"], "tipo": "iniciativa", "pregunta": propia["pregunta"]})
    items.extend(data["preguntas"])
    return items


def verificar_gold(docs: list[dict]) -> dict:
    corpus = "\n".join(d["text"] for d in docs)
    low = corpus.lower()
    gold = {}
    for pregunta, anclas in CANDIDATOS.items():
        ok = [a for a in anclas if a.lower() in low]
        evidencia = ""
        if ok:
            i = low.find(ok[0].lower())
            evidencia = corpus[max(0, i - 120) : i + 240].replace("\n", " ")
        gold[pregunta] = {
            "anclas": ok,
            "anclas_no_encontradas": [a for a in anclas if a.lower() not in low],
            "evidencia": evidencia,
            "metodo": "coincidencia literal de la ancla en el texto extraído de los PDF; la evidencia es un recorte del corpus",
        }
    GOLD_OUT.parent.mkdir(parents=True, exist_ok=True)
    GOLD_OUT.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
    return gold


def fila_base(cfg, pregunta, hits, tiempos, respuesta, lat_gen, anclas, error=""):
    mets = rag.hit_mrr(hits, anclas)
    return {
        "config_id": cfg["config_id"],
        "bloque": cfg["bloque"],
        "chunk_size": cfg["chunk_size"],
        "overlap": cfg["overlap"],
        "chunk_mode": cfg["chunk_mode"],
        "embedder": cfg["embedder"],
        "motor": cfg["motor"],
        "top_k": cfg["top_k"],
        "n_chunks": cfg.get("n_chunks"),
        "dim": cfg.get("dim"),
        "question_id": pregunta["id"],
        "tipo": pregunta["tipo"],
        "question": pregunta["pregunta"],
        "anclas": "|".join(anclas),
        "hit@1": mets["hit@1"],
        "hit@3": mets["hit@3"],
        "hit@5": mets["hit@5"],
        "mrr": mets["mrr"],
        "rank": mets["rank"],
        "cobertura@5": rag.cobertura_anclas(hits, anclas, 5),
        "top1_score": hits[0]["score"] if hits else None,
        "top1_id": hits[0]["id"] if hits else None,
        "top1_source": hits[0].get("source") if hits else None,
        "retrieved_ids": "|".join(str(h["id"]) for h in hits),
        "retrieved_scores": "|".join(f"{h['score']:.4f}" for h in hits),
        "retrieved_sources": "|".join(str(h.get("source", "")) for h in hits),
        "top1_preview": (hits[0]["text"][:400] if hits else ""),
        "t_embed": tiempos.get("t_embed"),
        "t_index": tiempos.get("t_index"),
        "t_retrieve": tiempos.get("t_retrieve"),
        "t_generate": lat_gen,
        "answer": respuesta,
        "calificacion_auto": rag.calificar_por_anclas(respuesta, anclas) if respuesta else None,
        "calificacion_juez": None,
        "metodo_calificacion": "anclas literales verificadas en el corpus: 3=todas, 2=alguna, 1=ninguna o error; calificacion_manual queda vacía para edición",
        "calificacion_manual": "",
        "error": error,
        "generacion": cfg.get("generar", False),
        "faiss_backend": rag.FAISS_BACKEND,
    }


def construir_configs(cloud_ok: bool) -> list[dict]:
    mini = rag.EMBEDDERS[1]
    bge = rag.EMBEDDERS[2]
    e5l = rag.EMBEDDERS[3]
    e5b = rag.EMBEDDERS[4]
    mpnet = rag.EMBEDDERS[5]
    tfidf = rag.EMBEDDERS[0]
    faiss = rag.MOTORES[0]
    chroma = rag.MOTORES[1]
    qloc = rag.MOTORES[2]
    qcloud = rag.MOTORES[3]
    configs = []

    # Bloque A — segmentación (MiniLM + FAISS). Generación en 4 combinaciones.
    gen_a = {(50, 0), (400, 200), (800, 0), (1200, 600)}
    for ch in (50, 400, 800, 1200):
        for ov in (0, ch // 2):
            configs.append(dict(
                bloque="A_segmentacion", chunk_size=ch, overlap=ov, chunk_mode="palabras",
                embedder=mini, motor=faiss, top_k=5,
                generar=(ch, ov) in gen_a,
                preguntas="bloque_a",
            ))
    # Bloque B — embedders, chunk 400 overlap 200, FAISS. Generación de la pregunta fija.
    for emb in (tfidf, mini, bge, e5l, e5b, mpnet):
        configs.append(dict(
            bloque="B_embedders", chunk_size=400, overlap=200, chunk_mode="palabras",
            embedder=emb, motor=faiss, top_k=5, generar=True, preguntas="bloque_b",
        ))
    # Bloque C — motores. e5-base ya se embebe en B con otro overlap; aquí overlap 0.
    for mot in (faiss, chroma, qloc, qcloud if cloud_ok else None):
        if mot is None:
            continue
        configs.append(dict(
            bloque="C_motores", chunk_size=400, overlap=0, chunk_mode="palabras",
            embedder=e5b, motor=mot, top_k=5, generar=True, preguntas="bloque_c",
        ))
    # Bloque D — iniciativa: párrafos vs ventana, misma pregunta fija.
    configs.append(dict(
        bloque="D_parrafos", chunk_size=400, overlap=0, chunk_mode="parrafos",
        embedder=mini, motor=faiss, top_k=5, generar=True, preguntas="bloque_d",
    ))
    for i, c in enumerate(configs):
        c["config_id"] = f"{c['bloque'][:1]}{i:02d}"
    return configs


def preguntas_de(cfg, todas: list[dict]) -> list[dict]:
    by_id = {p["id"]: p for p in todas}
    fija = [by_id["fija"]]
    if cfg["preguntas"] == "bloque_a":
        # Recuperación de todas; la generación se filtra después.
        return todas
    if cfg["preguntas"] == "bloque_b":
        ids = ["fija", "en", "propia-1", "f1", "f4", "f2", "c2", "l2"]
        return [by_id[i] for i in ids if i in by_id]
    if cfg["preguntas"] == "bloque_c":
        ids = ["fija", "f4", "f2", "l7", "propia-1"]
        return [by_id[i] for i in ids if i in by_id]
    return fija + [by_id[i] for i in ("f4", "l2") if i in by_id]


def generar_esta(cfg, pregunta) -> bool:
    if not cfg.get("generar"):
        return False
    if cfg["bloque"].startswith("A"):
        return pregunta["id"] in {"fija", "f4", "f2", "l2"}
    if cfg["bloque"].startswith("B"):
        if pregunta["id"] == "fija":
            return True
        if pregunta["id"] == "en" and (
            cfg["embedder"].startswith("BGE") or "e5-large" in cfg["embedder"] or cfg["embedder"].startswith("Sentence-BERT")
        ):
            return True
        if pregunta["id"] == "propia-1" and cfg["embedder"].startswith("Sentence-BERT"):
            return True
        return False
    if cfg["bloque"].startswith("C"):
        return pregunta["id"] == "fija"
    return pregunta["id"] == "fija"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="3 textos sintéticos, sin PDF ni LLM")
    ap.add_argument("--max-configs", type=int, default=0)
    args = ap.parse_args()
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    if args.smoke:
        docs = [
            {"source": "a.txt", "text": "La tasa de graduación del programa de Ingeniería de Sistemas supera el 60 por ciento en cohortes recientes de la Universidad del Valle."},
            {"source": "b.txt", "text": "Los grupos de investigación de la EISC incluyen GUIA, AVISPA y Camaleón. GUIA trabaja en inteligencia artificial."},
            {"source": "c.txt", "text": "El Decreto 1330 de 2019 reglamenta el registro calificado. La acreditación de alta calidad la otorga el CNA y es voluntaria."},
        ]
        chunks = rag.segmentar_documentos(docs, 30, 0)
        bundle = rag.indexar(chunks, rag.EMBEDDERS[0], rag.MOTORES[0], seed=SEED)
        hits, dt = rag.recuperar("¿Cuál es la tasa de graduación del programa?", bundle, chunks, 2)
        print(json.dumps({
            "n_chunks": len(chunks),
            "dim": bundle["dim"],
            "t_retrieve": round(dt, 4),
            "top_score": None if not hits else round(hits[0]["score"], 4),
            "top_source": None if not hits else hits[0]["source"],
            "preview": None if not hits else hits[0]["text"][:180],
        }, ensure_ascii=False, indent=2))
        return

    t_run = time.perf_counter()
    pdf_dir = rag.PDF_DIR_DEFAULT
    print(f"Leyendo PDFs en {pdf_dir}")
    docs = rag.leer_pdfs(pdf_dir)
    if not docs:
        raise SystemExit(f"No hay PDFs en {pdf_dir}")
    n_words = sum(len(d["text"].split()) for d in docs)
    print(f"Documentos={len(docs)} palabras≈{n_words}")
    gold = verificar_gold(docs)
    n_gold = sum(1 for g in gold.values() if g["anclas"])
    print(f"Anclas verificadas en {n_gold}/{len(gold)} preguntas candidatas")

    cloud_ok = bool(rag.env("QDRANT_URL") and rag.env("QDRANT_API_KEY"))
    # qwen/qwen3-8b no está en el catálogo de esta cuenta OpenRouter (preflight).
    # qwen/qwen3.5-9b sí está y es el tamaño más cercano de la tabla del taller.
    llm_key = "☁️ Qwen3.5-9B     (OpenRouter)"
    if llm_key not in rag.LLM_OPCIONES:
        llm_key = [k for k in rag.LLM_OPCIONES if "OpenRouter" in k and "Qwen3.5" in k][0]
    if not rag.env("OPENROUTER_API_KEY"):
        llm_key = "🦙 Llama3.1:8b    (Ollama local)"
        print("Sin OpenRouter: la generación intentará Ollama y, si falla, quedará el error literal.")

    configs = construir_configs(cloud_ok)
    if args.max_configs:
        configs = configs[: args.max_configs]
    preguntas = cargar_preguntas()
    filas = []
    # Una sola matriz de embeddings en memoria. Si el siguiente config
    # repite segmentación y embedder (bloque C, varios motores), no se reembebe.
    emb_cache: dict = {}

    for cfg in configs:
        ekey = (cfg["chunk_mode"], cfg["chunk_size"], cfg["overlap"], cfg["embedder"])
        print(f"\n== {cfg['config_id']} {ekey} | {cfg['motor']}", flush=True)
        try:
            if ekey not in emb_cache:
                emb_cache.clear()
                t_seg0 = time.perf_counter()
                if cfg["chunk_mode"] == "parrafos":
                    chunks = rag.segmentar_parrafos(docs, max_words=cfg["chunk_size"])
                else:
                    chunks = rag.segmentar_documentos(docs, cfg["chunk_size"], cfg["overlap"])
                t_seg = time.perf_counter() - t_seg0
                t_e0 = time.perf_counter()
                matrix, modelo = rag.embed_corpus([c["text"] for c in chunks], cfg["embedder"], seed=SEED)
                t_embed = time.perf_counter() - t_e0
                emb_cache[ekey] = (chunks, matrix, modelo, t_embed, t_seg)
                print(f"   chunks={len(chunks)} dim={matrix.shape[1]} embed={t_embed:.1f}s seg={t_seg:.1f}s", flush=True)
            chunks, matrix, modelo, t_embed, t_seg = emb_cache[ekey]
            t_i0 = time.perf_counter()
            if cfg["motor"].startswith("FAISS"):
                index = rag.build_faiss(matrix)
            elif cfg["motor"].startswith("Chroma"):
                index = rag.build_chroma(chunks, matrix)
            else:
                index = rag.build_qdrant(chunks, matrix, cfg["motor"])
            bundle = {
                "index": index, "model": modelo, "matrix": matrix,
                "t_embed": t_embed, "t_index": time.perf_counter() - t_i0,
                "dim": int(matrix.shape[1]), "n_chunks": len(chunks),
                "motor": cfg["motor"], "embedder": cfg["embedder"],
            }
            print(f"   index={bundle['t_index']:.1f}s motor={cfg['motor']}", flush=True)
            cfg["n_chunks"] = len(chunks)
            cfg["dim"] = bundle["dim"]
            qs = preguntas_de(cfg, preguntas)
            for q in qs:
                hits, t_ret = rag.recuperar(q["pregunta"], bundle, chunks, cfg["top_k"])
                anclas = (gold.get(q["pregunta"]) or {}).get("anclas") or []
                respuesta, lat = "", None
                err = ""
                if generar_esta(cfg, q):
                    respuesta, lat = rag.generar(q["pregunta"], hits[:3], llm_key, max_tok=320)
                    if respuesta.startswith("ERROR") or respuesta.startswith("⚠️"):
                        err = respuesta[:300]
                fila = fila_base(
                    cfg, q, hits,
                    {"t_embed": bundle["t_embed"], "t_index": bundle["t_index"], "t_retrieve": t_ret, "t_segment": t_seg},
                    respuesta, lat, anclas, error=err,
                )
                fila["t_segment"] = t_seg
                fila["llm"] = llm_key if generar_esta(cfg, q) else ""
                filas.append(fila)
            pd.DataFrame(filas).to_csv(OUT_CSV, index=False, encoding="utf-8")
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            print("   FALLO", err, flush=True)
            filas.append({
                "config_id": cfg["config_id"], "bloque": cfg["bloque"], "chunk_size": cfg["chunk_size"],
                "overlap": cfg["overlap"], "chunk_mode": cfg["chunk_mode"], "embedder": cfg["embedder"],
                "motor": cfg["motor"], "top_k": cfg["top_k"], "question_id": "", "question": "",
                "error": err, "answer": "", "generacion": False,
            })
            pd.DataFrame(filas).to_csv(OUT_CSV, index=False, encoding="utf-8")

    df = pd.DataFrame(filas)
    # Solapamiento de ids entre motores del bloque C, misma pregunta
    if not df.empty and "retrieved_ids" in df.columns:
        sub = df[(df["bloque"] == "C_motores") & (df["question_id"] == "fija")]
        ref = sub[sub["motor"].astype(str).str.startswith("FAISS")]
        ref_ids = []
        if not ref.empty:
            ref_ids = str(ref.iloc[0].get("retrieved_ids") or "").split("|")
        jacc = []
        for _, r in df.iterrows():
            if r.get("bloque") == "C_motores" and r.get("question_id") == "fija" and ref_ids:
                ids = str(r.get("retrieved_ids") or "").split("|")
                jacc.append(rag.jaccard_ids(ref_ids, ids))
            else:
                jacc.append(None)
        df["jaccard_vs_faiss_fija"] = jacc
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    # Juez LLM solo sobre la pregunta fija de 4 configs completas distintas
    juzgar(df, llm_key)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")
    graficar(df)
    resumen = {
        "n_filas": int(len(df)),
        "n_configs": int(df["config_id"].nunique()) if "config_id" in df else 0,
        "n_generaciones": int((df.get("answer", pd.Series(dtype=str)).fillna("").astype(str).str.len() > 0).sum()) if "answer" in df else 0,
        "n_docs": len(docs),
        "n_words": n_words,
        "n_gold": n_gold,
        "llm": llm_key,
        "cloud_qdrant": cloud_ok,
        "elapsed_sec": round(time.perf_counter() - t_run, 2),
        "csv": str(OUT_CSV),
        "seed": SEED,
    }
    OUT_SUM.write_text(json.dumps(resumen, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


def juzgar(df: pd.DataFrame, llm_key: str):
    if df.empty or "answer" not in df.columns:
        return
    vistos = set()
    for idx, r in df.iterrows():
        if r.get("question_id") != "fija":
            continue
        if not r.get("generacion"):
            continue
        ans = str(r.get("answer") or "")
        if len(ans) < 40 or ans.startswith("ERROR") or ans.startswith("⚠️"):
            continue
        if r["config_id"] in vistos:
            continue
        if len(vistos) >= 4:
            break
        prompt = (
            "Califica la respuesta de 1 a 3. Responde SOLO el número.\n"
            "1 = incorrecta o fuera de contexto\n2 = parcialmente correcta\n3 = precisa y fundamentada en el contexto\n\n"
            f"PREGUNTA: {r['question']}\nRESPUESTA: {ans[:1200]}\nCALIFICACION:"
        )
        texto, _ = rag.call_llm(prompt, llm_key, max_tok=8)
        num = None
        for ch in texto:
            if ch in "123":
                num = int(ch)
                break
        df.at[idx, "calificacion_juez"] = num
        df.at[idx, "metodo_calificacion"] = (
            str(r.get("metodo_calificacion") or "")
            + f" | juez LLM ({llm_key}) sobre la pregunta fija, salida cruda recortada: {texto[:80]!r}"
        )
        vistos.add(r["config_id"])
        print(f"juez {r['config_id']} -> {num}", flush=True)


def graficar(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    a = df[(df["bloque"] == "A_segmentacion") & (df["question_id"] == "fija")].copy()
    if not a.empty and a["top1_score"].notna().any():
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for ov_flag, g in a.assign(con_ov=a["overlap"] > 0).groupby("con_ov"):
            g = g.sort_values("chunk_size")
            ax.plot(g["chunk_size"], g["top1_score"], marker="o", label="overlap = mitad" if ov_flag else "overlap = 0")
        ax.set_xlabel("Chunk (palabras)")
        ax.set_ylabel("Similitud del top-1")
        ax.set_title("Pregunta fija · MiniLM · FAISS")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "rag_scores_chunk.png", dpi=140)
        plt.close()

    b = df[(df["bloque"] == "B_embedders") & (df["question_id"] == "fija")].copy()
    if not b.empty and b["top1_score"].notna().any():
        fig, ax = plt.subplots(figsize=(8, 4.2))
        labels = [e.split("(")[0][:28] for e in b["embedder"]]
        ax.barh(labels, b["top1_score"])
        ax.set_xlabel("Similitud top-1")
        ax.set_title("Embedders · chunk 400 · overlap 200 · FAISS · pregunta fija")
        fig.tight_layout()
        fig.savefig(out / "rag_embedders.png", dpi=140)
        plt.close()

    if "t_retrieve" in df.columns and df["t_retrieve"].notna().any():
        g = df.groupby("motor", dropna=False)["t_retrieve"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.barh(g.index.astype(str), g.values)
        ax.set_xlabel("Latencia media de recuperación (s)")
        ax.set_title("Latencia de retrieval por motor")
        fig.tight_layout()
        fig.savefig(out / "rag_latencia_motor.png", dpi=140)
        plt.close()


if __name__ == "__main__":
    main()
