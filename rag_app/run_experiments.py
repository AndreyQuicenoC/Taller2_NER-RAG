# -*- coding: utf-8 -*-
"""Barrido RAG headless. Reutiliza las funciones de rag_basico_ejercicio.py.

Diseño factorial reducido (justificado en docs/diseno_experimental.md):
el producto chunk × overlap × 6 embedders × 4 motores × ~40 preguntas
implica cientos de índices y, con BGE-M3 / e5-large, horas de GPU.
Se cubren por bloques las preguntas del taller y siempre hay más de
4 configuraciones completas (segmentar + indexar + recuperar + generar).
"""
from __future__ import annotations

import argparse, json, os, re, sys, time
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

# Anclas factuales candidatas (cifras, nombres propios, tablas concretas; sin frases genéricas de índice)
CANDIDATOS = {
    PREGUNTA_FIJA: [
        "Tabla 6.1", "Tabla 6.2", "5.22", "5.21", "5.37", "5.16", "5.14",
        "104.4", "104.2", "107.4", "103.2", "102.8", "85.2",
    ],
    "What is the graduation rate of the Systems Engineering program at Universidad del Valle?": [
        "Tabla 6.1", "Tabla 6.2", "5.22", "5.21", "5.37", "5.16", "5.14",
        "104.4", "104.2", "107.4", "103.2", "102.8", "85.2",
    ],
    "¿Qué programas de pregrado ofrece la Escuela de Ingeniería de Sistemas y Computación además del programa de Ingeniería de Sistemas?": [
        "Tecnología en Desarrollo de Software", "TEDESOFT", "2724", "Tecnología en Sistemas de Información",
    ],
    "¿Cuáles son los 12 factores de calidad evaluados por el Consejo Nacional de Acreditación (CNA) para la acreditación de alta calidad de programas de pregrado?": [
        "Proyecto educativo", "Estudiantes", "Profesores", "Egresados", "Bienestar", "Permanencia y graduación",
    ],
    "¿Qué establece el Decreto 1330 de 2019 respecto a las condiciones mínimas de calidad para el otorgamiento del registro calificado?": [
        "Decreto 1330", "condiciones de calidad", "registro calificado", "resultados de aprendizaje",
    ],
    "¿Cuántos profesores de tiempo completo (nombrados) conforman actualmente la planta docente del programa de Ingeniería de Sistemas de la EISC?": [
        "tiempo completo", "nombrados", "doctorado", "maestría",
    ],
    "¿Cuáles son los grupos de investigación adscritos a la Escuela de Ingeniería de Sistemas y Computación (EISC)?": [
        "AVISPA", "GUIA", "CAMALEON", "GEDI", "GOTIC", "Bioinformática",
    ],
    "¿Qué significan las siglas PAIS y cuál es el objetivo general de este programa académico según su Proyecto Educativo?": [
        "Programa Académico de Ingeniería de Sistemas", "PAIS", "objetivo",
    ],
    "¿Qué profesores de la EISC están adscritos específicamente al grupo de investigación GUIA (Grupo de Univalle en Inteligencia Artificial)?": [
        "GUIA", "Inteligencia Artificial",
    ],
    "¿A qué se atribuye que la tasa de deserción del programa se haya mantenido por debajo del promedio institucional en los últimos periodos?": [
        "7.65%", "7.71%", "SPADIES", "DEXIA",
    ],
    "¿Por qué se realizó la reforma curricular del programa de Ingeniería de Sistemas y qué referentes internacionales (ej. ACM/IEEE CC2020) la sustentan?": [
        "CC2020", "ACM", "IEEE", "competencias",
    ],
    "¿Qué mecanismos y herramientas (ej. Semáforo de Alertas, ASES) utiliza el programa para el seguimiento y la caracterización de estudiantes en riesgo de deserción?": [
        "Semáforo de Alertas", "ASES", "cinco dimensiones", "socioeducativos",
    ],
    "¿Cuáles son los factores de autoevaluación aplicados al programa de Tecnología en Desarrollo de Software (TEDESOFT), adscrito a la misma escuela?": [
        "Tecnología en Desarrollo de Software", "TEDESOFT", "Factor 1", "Factor 6",
    ],
    "¿Qué diferencias sustanciales existen entre el Registro Calificado (obligatorio, Decreto 1330 de 2019) y la Acreditación de Alta Calidad (voluntaria, CNA)?": [
        "Decreto 1330", "registro calificado", "Alta Calidad", "CNA",
    ],
    "¿Cómo contribuye el bienestar universitario (Factor 9) al mejoramiento de la calidad, la permanencia y la graduación (Factor 6) del programa de Ingeniería de Sistemas?": [
        "Bienestar Universitario", "Factor 9", "Factor 6", "permanencia",
    ],
}

HECHOS_REFERENCIA = {
    PREGUNTA_FIJA: (
        "En 7RAAC_Ingenierias Sistemas UV-24042025.pdf (Ingeniería de Sistemas, pp. 185-186): "
        "Tabla 6.1 reporta admitidos a primer semestre, graduados en tiempo estipulado y años promedio de duración: "
        "2014->2019: 27/60 (45.0%, 5.22 años), 2015->2020: 28/57 (49.1%, 5.21 años), "
        "2016->2021: 24/76 (31.6%, 5.37 años), 2017->2022: 24/82 (29.3%, 5.16 años), "
        "2018->2023: 20/85 (23.5%, 5.14 años), 2019->2024: 15/85 (17.6%, 4.26* años). "
        "Tabla 6.2 (titulada tasa de graduación) reporta la Tasa de duración en el programa (% respecto a 5 años nominales): "
        "2014: 104.4%, 2015: 104.2%, 2016: 107.4%, 2017: 103.2%, 2018: 102.8%, 2019: 85.2%. "
        "No confundir con TEDESOFT (Tablas 57-58, Plan 2724)."
    ),
    "What is the graduation rate of the Systems Engineering program at Universidad del Valle?": (
        "In 7RAAC_Ingenierias Sistemas UV-24042025.pdf (pp. 185-186): Table 6.1 reports admitted vs graduated on time "
        "(2014: 27/60 = 45.0%, 2015: 28/57 = 49.1%, 2016: 24/76 = 31.6%, 2017: 24/82 = 29.3%, 2018: 20/85 = 23.5%, 2019: 15/85 = 17.6%, "
        "avg duration 5.22 to 4.26* years); Table 6.2 reports Program Duration Rate (% of 5 nominal years): "
        "104.4%, 104.2%, 107.4%, 103.2%, 102.8%, 85.2%."
    ),
    "¿Qué programas de pregrado ofrece la Escuela de Ingeniería de Sistemas y Computación además del programa de Ingeniería de Sistemas?": (
        "Además de Ingeniería de Sistemas (PAIS), la EISC ofrece Tecnología en Desarrollo de Software (TEDESOFT, Plan 2724), "
        "que reemplazó a Tecnología en Sistemas de Información (PATSI, Plan 2711)."
    ),
    "¿Cuáles son los grupos de investigación adscritos a la Escuela de Ingeniería de Sistemas y Computación (EISC)?": (
        "Grupos EISC: AVISPA, Bioinformática, CAMALEON, GEDI, GUIA (Grupo de Univalle en Inteligencia Artificial), "
        "Multimedia y Visión por Computador, y GOTIC."
    ),
    "¿A qué se atribuye que la tasa de deserción del programa se haya mantenido por debajo del promedio institucional en los últimos periodos?": (
        "La deserción SPADIES 2017-2022 del programa promedió 7.65% frente al 7.71% institucional de Univalle, "
        "apoyada por estrategias como DEXIA, consejería docente, ASES y seguimiento personalizado."
    ),
    "¿Qué mecanismos y herramientas (ej. Semáforo de Alertas, ASES) utiliza el programa para el seguimiento y la caracterización de estudiantes en riesgo de deserción?": (
        "Estrategia ASES y herramienta Semáforo de Alertas, que analiza riesgo en cinco dimensiones "
        "(individual, familiar, académica, económica y de vida universitaria) mediante monitores socioeducativos."
    ),
}

JUDGE_SYSTEM_MSG = (
    "Eres un evaluador estricto y objetivo de sistemas RAG académicos de la Universidad del Valle.\n"
    "Califica la RESPUESTA GENERADA del 1 al 3 comparándola contra la PREGUNTA, el CONTEXTO RECUPERADO y los HECHOS DE REFERENCIA (GOLD).\n"
    "Reglas obligatorias:\n"
    "- 1 = incorrecta, inventa cifras, está vacía, o se niega a responder ('no se encuentra', 'no contiene', 'no es posible') "
    "SIN entregar las cifras clave de los HECHOS DE REFERENCIA (p. ej. omite las cifras reales de Ingeniería de Sistemas cuando existen en el GOLD). "
    "NUNCA califiques con 3 una negativa sin cifras cuando el dato existe.\n"
    "- 2 = parcialmente correcta o incompleta: entrega solo una parte de las cifras reales de Ingeniería de Sistemas "
    "(p. ej. solo Tabla 6.2 sin los graduados/admitidos de Tabla 6.1, o solo algunos años), o mezcla datos de otro programa (TEDESOFT/TSI) sin priorizar Ingeniería de Sistemas.\n"
    "- 3 = precisa y completa en español: reporta las cifras exactas de Ingeniería de Sistemas (cohortes de Tabla 6.1 y/o Tabla 6.2 con sus valores reales y fuentes), "
    "distingue claramente tasa de graduación en tiempo estipulado frente a tasa de duración y no confunde programas.\n"
    "Responde ÚNICAMENTE con un solo dígito: 1, 2 o 3."
)


def cargar_preguntas() -> list[dict]:
    data = json.loads((ROOT / "rag_app" / "data" / "preguntas_testeo.json").read_text(encoding="utf-8"))
    items = [{"id": "fija", "tipo": "fija", "pregunta": data["pregunta_fija"]}]
    items.append({"id": "en", "tipo": "ingles", "pregunta": data["pregunta_ingles"]})
    propia = data["pregunta_propia"]
    items.append({"id": propia["id"], "tipo": "iniciativa", "pregunta": propia["pregunta"]})
    items.extend(data["preguntas"])
    return items


def verificar_gold(docs: list[dict]) -> dict:
    """
    Verifica qué anclas factuales existen realmente en páginas no-índice del corpus
    y guarda evidencia real (priorizando páginas con mayor coincidencia factual).
    """
    paginas_utiles = []
    for d in docs:
        src = d.get("archivo") or d.get("source", "")
        prog = d.get("programa") or rag.inferir_programa(src)
        if d.get("pages"):
            for pg in d["pages"]:
                txt = pg.get("text", "")
                if txt and not rag.es_chunk_indice(txt):
                    paginas_utiles.append((src, prog, pg.get("page", ""), txt))
        else:
            txt = d.get("text", "")
            if txt and not rag.es_chunk_indice(txt):
                paginas_utiles.append((src, prog, "", txt))

    gold = {}
    for pregunta, anclas in CANDIDATOS.items():
        encontradas: set[str] = set()
        mejor = None
        for src, prog, pno, txt in paginas_utiles:
            hits_pg = [a for a in anclas if rag._ancla_en_texto(a, txt)]
            if not hits_pg:
                continue
            encontradas.update(hits_pg)
            score = len(hits_pg)
            bonus = 0.5 if prog == "Ingeniería de Sistemas" and "tedesoft" not in pregunta.lower() else 0.0
            cand = (score + bonus, src, prog, pno, txt)
            if mejor is None or cand[0] > mejor[0]:
                mejor = cand
        ok = [a for a in anclas if a in encontradas]
        evidencia = ""
        fuente_ev = ""
        pagina_ev = ""
        if mejor is not None:
            _, fuente_ev, _, pno, txt = mejor
            pagina_ev = str(pno)
            evidencia = txt[:600].replace("\n", " ")
        gold[pregunta] = {
            "anclas": ok,
            "anclas_no_encontradas": [a for a in anclas if a not in ok],
            "hechos_referencia": HECHOS_REFERENCIA.get(pregunta, ""),
            "fuente_evidencia": fuente_ev,
            "pagina_evidencia": pagina_ev,
            "evidencia": evidencia,
            "metodo": (
                "anclas factuales verificadas en páginas no-índice extraídas con PyMuPDF (tablas Markdown + bloques); "
                "calificar_por_anclas penaliza negativas con nota 1 y hit_mrr ignora índices/TOC"
            ),
        }
    GOLD_OUT.parent.mkdir(parents=True, exist_ok=True)
    GOLD_OUT.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
    return gold


def fila_base(cfg, pregunta, hits, tiempos, respuesta, lat_gen, anclas, error=""):
    mets = rag.hit_mrr(hits, anclas)
    ctx_summary = " || ".join(
        f"[{h.get('archivo', h.get('source', ''))} | {h.get('programa', '')} | p.{h.get('pagina', '')}] "
        f"{h['text'][:240].replace(chr(10), ' ')}"
        for h in hits[:5]
    )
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
        "top1_pagina": hits[0].get("pagina") if hits else None,
        "top1_programa": hits[0].get("programa") if hits else None,
        "retrieved_ids": "|".join(str(h["id"]) for h in hits),
        "retrieved_scores": "|".join(f"{h['score']:.4f}" for h in hits),
        "retrieved_sources": "|".join(str(h.get("source", "")) for h in hits),
        "retrieved_pages": "|".join(str(h.get("pagina", "")) for h in hits),
        "retrieved_programas": "|".join(str(h.get("programa", "")) for h in hits),
        "top1_preview": (hits[0]["text"][:400] if hits else ""),
        "retrieved_context_preview": ctx_summary[:1800],
        "t_embed": tiempos.get("t_embed"),
        "t_index": tiempos.get("t_index"),
        "t_retrieve": tiempos.get("t_retrieve"),
        "t_generate": lat_gen,
        "answer": respuesta,
        "calificacion_auto": rag.calificar_por_anclas(respuesta, anclas) if respuesta else (1 if cfg.get("generar") and error else None),
        "calificacion_juez": None,
        "metodo_calificacion": (
            "anclas factuales (anti-índice y anti-negativas): negativa/error=1, parcial=2, factual completa=3; "
            "calificacion_manual queda vacía para edición"
        ),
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
            cfg["embedder"].startswith("BGE")
            or "e5-large" in cfg["embedder"]
            or "e5-base" in cfg["embedder"]
            or "mpnet" in cfg["embedder"]
            or cfg["embedder"].startswith("Sentence-BERT")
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
    ap.add_argument("--refresh-gen", action="store_true", help="Re-genera respuestas LLM y juez sobre el CSV existente sin re-embeber")
    ap.add_argument("--rejudge", action="store_true", help="Re-evalúa únicamente calificacion_juez (temperature=0.0) sobre el CSV existente")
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

    if args.rejudge:
        if not OUT_CSV.exists():
            raise SystemExit(f"No existe {OUT_CSV} para --rejudge")
        df = pd.read_csv(OUT_CSV)
        df["calificacion_juez"] = np.nan
        df["metodo_calificacion"] = (
            "anclas factuales (anti-índice y anti-negativas): negativa/error=1, parcial=2, factual completa=3; "
            "calificacion_manual queda vacía para edición"
        )
        juzgar(df, llm_key, gold)
        df.to_csv(OUT_CSV, index=False, encoding="utf-8")
        print("REJUDGE OK")
        return

    if args.refresh_gen:
        if not OUT_CSV.exists():
            raise SystemExit(f"No existe {OUT_CSV} para --refresh-gen")
        df = pd.read_csv(OUT_CSV)
        for col in ("answer", "llm", "error", "metodo_calificacion"):
            if col in df.columns:
                df[col] = df[col].astype(object)
        for col in ("t_generate", "calificacion_auto", "calificacion_juez"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        chunk_cache: dict = {}
        n_regen = 0
        for idx, r in df.iterrows():
            cfg_stub = {
                "bloque": str(r.get("bloque") or ""),
                "embedder": str(r.get("embedder") or ""),
                "generar": bool(r.get("generacion")),
            }
            q_stub = {"id": str(r.get("question_id") or ""), "pregunta": str(r.get("question") or "")}
            if not generar_esta(cfg_stub, q_stub):
                continue
            ckey = (str(r["chunk_mode"]), int(r["chunk_size"]), int(r["overlap"]))
            if ckey not in chunk_cache:
                if ckey[0] == "parrafos":
                    chs = rag.segmentar_parrafos(docs, max_words=ckey[1])
                else:
                    chs = rag.segmentar_documentos(docs, ckey[1], ckey[2])
                chunk_cache[ckey] = {str(c["id"]): c for c in chs}
            cmap = chunk_cache[ckey]
            r_ids = [x for x in str(r.get("retrieved_ids") or "").split("|") if x]
            r_scores = [float(x) for x in str(r.get("retrieved_scores") or "").split("|") if x]
            hits = []
            for cid, sc in zip(r_ids, r_scores):
                c = cmap.get(cid)
                if c:
                    hits.append({**c, "score": sc})
            if not hits:
                continue
            anclas = (gold.get(q_stub["pregunta"]) or {}).get("anclas") or []
            respuesta, lat = rag.generar(q_stub["pregunta"], hits, llm_key, max_tok=1100)
            err = ""
            if not respuesta or respuesta.startswith("ERROR") or respuesta.startswith("⚠️"):
                err = (respuesta or "ERROR: respuesta vacía")[:300]
            df.at[idx, "answer"] = respuesta
            df.at[idx, "t_generate"] = lat
            df.at[idx, "llm"] = llm_key
            df.at[idx, "error"] = err
            df.at[idx, "calificacion_auto"] = (
                rag.calificar_por_anclas(respuesta, anclas) if respuesta else (1 if err else None)
            )
            df.at[idx, "calificacion_juez"] = np.nan
            df.at[idx, "metodo_calificacion"] = (
                "anclas factuales (anti-índice y anti-negativas): negativa/error=1, parcial=2, factual completa=3; "
                "calificacion_manual queda vacía para edición"
            )
            n_regen += 1
            print(f"regen {r['config_id']}[{q_stub['id']}] auto={df.at[idx, 'calificacion_auto']} len={len(respuesta)}", flush=True)
        df.to_csv(OUT_CSV, index=False, encoding="utf-8")
        juzgar(df, llm_key, gold)
        df.to_csv(OUT_CSV, index=False, encoding="utf-8")
        graficar(df)
        prev_sum = json.loads(OUT_SUM.read_text(encoding="utf-8")) if OUT_SUM.exists() else {}
        prev_sum["n_generaciones"] = int((df.get("answer", pd.Series(dtype=str)).fillna("").astype(str).str.len() > 0).sum())
        prev_sum["llm"] = llm_key
        OUT_SUM.write_text(json.dumps(prev_sum, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"REFRESH OK: n_regen={n_regen}, n_generaciones={prev_sum['n_generaciones']}")
        return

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
                    respuesta, lat = rag.generar(q["pregunta"], hits, llm_key, max_tok=1100)
                    if not respuesta or respuesta.startswith("ERROR") or respuesta.startswith("⚠️"):
                        err = (respuesta or "ERROR: respuesta vacía")[:300]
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

    # Juez LLM dedicado sobre todas las respuestas generadas de la pregunta fija e inglés
    juzgar(df, llm_key, gold)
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


def juzgar(df: pd.DataFrame, llm_key: str, gold: dict | None = None):
    """Evalúa todas las configuraciones con respuesta generada en 'fija' y 'en' usando JUDGE_SYSTEM_MSG + contexto + gold."""
    if df.empty or "answer" not in df.columns:
        return
    gold = gold or rag.cargar_gold()
    vistos = set()
    for idx, r in df.iterrows():
        qid = str(r.get("question_id") or "")
        if qid not in {"fija", "en"}:
            continue
        if not r.get("generacion"):
            continue
        raw_ans = r.get("answer")
        if pd.isna(raw_ans):
            continue
        ans = str(raw_ans).strip()
        if not ans or ans.lower() == "nan" or ans.startswith("ERROR") or ans.startswith("⚠️"):
            continue
        clave = (r["config_id"], qid)
        if clave in vistos:
            continue
        q_txt = str(r["question"])
        g_info = gold.get(q_txt) or {}
        hechos = g_info.get("hechos_referencia") or g_info.get("evidencia") or ""
        anclas_txt = ", ".join(g_info.get("anclas") or [])
        ctx = str(r.get("retrieved_context_preview") or r.get("top1_preview") or "")[:1600]
        prompt = (
            "Evalúa la respuesta generada con un solo número (1, 2 o 3).\n"
            "Recuerda:\n"
            "- Califica con 1 si la respuesta se niega ('no se encuentra', 'no contiene', 'no es posible') SIN dar las cifras de Ingeniería de Sistemas del GOLD.\n"
            "- Califica con 2 si solo da cifras parciales (p. ej. solo Tabla 6.2 sin Tabla 6.1) o prioriza otro programa.\n"
            "- Califica con 3 si entrega con precisión las cifras reales de Ingeniería de Sistemas (Tabla 6.1 y/o Tabla 6.2 según corresponda) distinguiendo indicadores y citando fuentes.\n\n"
            f"PREGUNTA:\n{q_txt}\n\n"
            f"HECHOS DE REFERENCIA (GOLD):\n{hechos}\nAnclas factuales: {anclas_txt}\n\n"
            f"CONTEXTO RECUPERADO (RESUMEN):\n{ctx}\n\n"
            f"RESPUESTA GENERADA:\n{ans[:2200]}\n\n"
            "CALIFICACION (solo 1, 2 o 3):"
        )
        texto, _ = rag.call_llm(prompt, llm_key, max_tok=64, system_msg=JUDGE_SYSTEM_MSG, temperature=0.0)
        num = None
        if not texto.startswith("ERROR") and not texto.startswith("⚠️"):
            m = re.search(r"\b([123])\b", texto)
            if m:
                num = int(m.group(1))
        df.at[idx, "calificacion_juez"] = num
        df.at[idx, "metodo_calificacion"] = (
            str(r.get("metodo_calificacion") or "")
            + f" | juez LLM dedicado ({llm_key}) con contexto+gold, salida: {texto[:80]!r}"
        )
        vistos.add(clave)
        print(f"juez {r['config_id']}[{qid}] -> {num}", flush=True)


def _short_emb(name: str) -> str:
    s = str(name)
    if "TF-IDF" in s:
        return "TF-IDF (SVD-384)"
    if "MiniLM" in s:
        return "all-MiniLM-L6-v2"
    if "bge-m3" in s.lower() or "BGE-M3" in s:
        return "BAAI/bge-m3"
    if "e5-large" in s:
        return "multilingual-e5-large"
    if "e5-base" in s:
        return "multilingual-e5-base"
    if "mpnet" in s:
        return "mpnet-multilingual"
    return s[:28]


def _short_motor(name: str) -> str:
    s = str(name).replace("☁️", "").strip()
    return s


def graficar(df: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = ROOT / "results"
    out.mkdir(parents=True, exist_ok=True)
    a = df[(df["bloque"] == "A_segmentacion") & (df["question_id"] == "fija")].copy()
    if not a.empty and a["top1_score"].notna().any():
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        for ov_flag, g in a.assign(con_ov=a["overlap"] > 0).groupby("con_ov"):
            g = g.sort_values("chunk_size")
            lbl = "overlap = mitad" if ov_flag else "overlap = 0"
            ax.plot(g["chunk_size"], g["top1_score"], marker="o", linewidth=2, label=lbl)
            for _, r in g.iterrows():
                ax.annotate(f"{r['top1_score']:.3f}", (r["chunk_size"], r["top1_score"]),
                            textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        ax.set_xlabel("Tamaño de chunk (palabras)")
        ax.set_ylabel("Similitud coseno top-1")
        ax.set_title("Bloque A: Similitud top-1 vs tamaño de chunk (MiniLM + FAISS)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "rag_scores_chunk.png", dpi=150)
        plt.close()

    b = df[(df["bloque"] == "B_embedders") & (df["question_id"] == "fija")].copy()
    if not b.empty and b["top1_score"].notna().any():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
        labels = [_short_emb(e) for e in b["embedder"]]
        y = np.arange(len(labels))
        ax1.barh(y, b["top1_score"], color="#2b6cb0")
        ax1.set_yticks(y)
        ax1.set_yticklabels(labels)
        ax1.set_xlabel("Similitud top-1")
        ax1.set_title("Similitud coseno top-1")
        ax1.grid(axis="x", linestyle="--", alpha=0.4)
        for i, v in enumerate(b["top1_score"]):
            ax1.text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=8)
        ax1.set_xlim(0, min(1.12, float(b["top1_score"].max()) + 0.14))

        mrr_vals = b["mrr"].fillna(0.0).values
        colors_mrr = ["#2f855a" if v > 0 else "#c53030" for v in mrr_vals]
        ax2.barh(y, mrr_vals, color=colors_mrr)
        ax2.set_xlabel("MRR (pregunta fija)")
        ax2.set_title("MRR con anclas factuales")
        ax2.grid(axis="x", linestyle="--", alpha=0.4)
        for i, v in enumerate(mrr_vals):
            ax2.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=8)
        ax2.set_xlim(0, 1.15)

        fig.suptitle("Bloque B: Embedders (chunk=400, overlap=200, FAISS)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "rag_embedders.png", dpi=150)
        plt.close()

    c_df = df[df["bloque"] == "C_motores"].copy()
    sub_lat = c_df if (not c_df.empty and c_df["t_retrieve"].notna().any()) else df
    if "t_retrieve" in sub_lat.columns and sub_lat["t_retrieve"].notna().any():
        g = sub_lat.groupby("motor", dropna=False)["t_retrieve"].mean().sort_values()
        fig, ax = plt.subplots(figsize=(7.6, 3.9))
        labels = [_short_motor(m) for m in g.index]
        ax.barh(labels, g.values, color="#4a5568")
        ax.set_xlabel("Latencia media de recuperación (s)")
        ax.set_title("Bloque C: Latencia media de retrieval por motor vectorial")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        for i, v in enumerate(g.values):
            ax.text(v, i, f" {v:.4f}s", va="center", fontsize=8)
        ax.set_xlim(0, float(g.max()) * 1.25 if float(g.max()) > 0 else 0.1)
        fig.tight_layout()
        fig.savefig(out / "rag_latencia_motor.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()
