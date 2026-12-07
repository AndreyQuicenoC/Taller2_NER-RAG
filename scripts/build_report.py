# -*- coding: utf-8 -*-
"""Informe PDF a partir de results/. No inventa cifras: si un dato no está, lo dice."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, NextPageTemplate, PageBreak, Paragraph,
    Spacer, Table, TableStyle, Image, KeepTogether, ListFlowable, ListItem,
)

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "entrega" / "informe.pdf"

pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", r"C:\Windows\Fonts\arialbd.ttf"))


def esc(text) -> str:
    s = "" if text is None else str(text)
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def num(x, nd=3):
    try:
        if x is None or (isinstance(x, float) and pd.isna(x)):
            return None
        return round(float(x), nd)
    except (TypeError, ValueError):
        return None


def S():
    s = {}
    s["cover"] = ParagraphStyle("cover", fontName="Arial-Bold", fontSize=22, leading=28, alignment=TA_CENTER, textColor=colors.HexColor("#1a365d"))
    s["sub"] = ParagraphStyle("sub", fontName="Arial", fontSize=12, leading=16, alignment=TA_CENTER, textColor=colors.HexColor("#2d3748"))
    s["h1"] = ParagraphStyle("H1", fontName="Arial-Bold", fontSize=14, leading=18, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1a365d"))
    s["h2"] = ParagraphStyle("H2", fontName="Arial-Bold", fontSize=12, leading=15, spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#2c5282"))
    s["body"] = ParagraphStyle("body", fontName="Arial", fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)
    s["small"] = ParagraphStyle("small", fontName="Arial", fontSize=8, leading=10, textColor=colors.HexColor("#2d3748"))
    s["toc"] = ParagraphStyle("toc", fontName="Arial", fontSize=11, leading=16)
    return s


STY = S()


def P(text, style="body"):
    return Paragraph(esc(text), STY[style])


def tabla(headers, rows, col_widths=None):
    data = [[Paragraph(esc(h), STY["small"]) for h in headers]]
    for row in rows:
        data.append([Paragraph(esc(c), STY["small"]) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a365d")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Arial-Bold"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#f7fafc")),
        ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#a0aec0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def cargar():
    csv = RES / "rag_experiments.csv"
    df = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    extra = {}
    for name in ("preflight.json", "rag_summary.json", "gold_verificado.json",
                 "01_ner_bilstm.json", "02_ner_llm_finetuning.json", "03_ner_prompt_engineering.json"):
        p = RES / name
        extra[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
    return df, extra


def fija(df, bloque=None):
    if df.empty or "question_id" not in df.columns:
        return df.iloc[0:0]
    m = df["question_id"].astype(str) == "fija"
    if bloque:
        m = m & (df["bloque"].astype(str) == bloque)
    return df[m].copy()


def analisis(df, extra):
    """Diez respuestas. Cada número sale de df o de un JSON. Si falta, se declara."""
    out = []
    A = fija(df, "A_segmentacion")
    if A.empty:
        out.append(("1. Tamaño de chunk (pequeño vs grande)",
                    "No hay filas del bloque A para la pregunta fija en results/rag_experiments.csv. No se puede afirmar un punto óptimo."))
    else:
        lineas = []
        for _, r in A.sort_values(["chunk_size", "overlap"]).iterrows():
            lineas.append(
                f"chunk={int(r['chunk_size'])}, overlap={int(r['overlap'])}: "
                f"similitud top-1={num(r.get('top1_score'))}, "
                f"cobertura@5={num(r.get('cobertura@5'))}, hit@5={num(r.get('hit@5'), 0)}, "
                f"n_chunks={r.get('n_chunks')}."
            )
        sin_ov = A[A["overlap"] == 0]
        if not sin_ov.empty and sin_ov["top1_score"].notna().any():
            i = sin_ov["top1_score"].idxmax()
            best = sin_ov.loc[i]
            opt = (f"Entre los overlap 0, la similitud top-1 más alta fue {num(best['top1_score'])} "
                   f"con chunk={int(best['chunk_size'])}.")
        else:
            opt = "No hay similitudes top-1 numéricas con overlap 0."
        out.append(("1. Tamaño de chunk (pequeño vs grande)",
                    "Pregunta fija, MiniLM, FAISS, bloque A. " + " ".join(lineas) + " " + opt))

    if A.empty:
        out.append(("2. Solapamiento", "No hay pares overlap 0 y overlap mitad en el bloque A."))
    else:
        frases = []
        caso = None
        for ch, g in A.groupby("chunk_size"):
            g0 = g[g["overlap"] == 0]
            gh = g[g["overlap"] > 0]
            if g0.empty or gh.empty:
                continue
            a, b = g0.iloc[0], gh.iloc[0]
            ids0 = set(str(a.get("retrieved_ids") or "").split("|"))
            idsh = set(str(b.get("retrieved_ids") or "").split("|"))
            jac = len(ids0 & idsh) / max(1, len(ids0 | idsh))
            dscore = None
            if num(a.get("top1_score")) is not None and num(b.get("top1_score")) is not None:
                dscore = num(b["top1_score"]) - num(a["top1_score"])
            frase = (f"Con chunk={int(ch)}, overlap 0 recuperó ids {a.get('retrieved_ids')} "
                     f"(sim={num(a.get('top1_score'))}) y overlap={int(b['overlap'])} recuperó "
                     f"{b.get('retrieved_ids')} (sim={num(b.get('top1_score'))}). "
                     f"Jaccard de ids={num(jac)}. Delta de similitud top-1 (mitad menos cero)={dscore}.")
            frases.append(frase)
            if caso is None or (dscore is not None and abs(dscore) > abs(caso[0])):
                caso = (dscore or 0, frase)
        out.append(("2. Solapamiento",
                    " ".join(frases) if frases else "No se pudieron emparejar overlaps."
                    + (" El cambio de similitud más grande fue: " + caso[1] if caso else "")))

    D = fija(df, "D_parrafos")
    ventana = A[(A["chunk_size"] == 400) & (A["overlap"] == 0)] if not A.empty else A
    if D.empty:
        out.append(("3. Segmentar por párrafo",
                    "El bloque D (segmentación por párrafos) no está en el CSV. No se compara contra la ventana fija."))
    else:
        d = D.iloc[0]
        extra_v = ""
        if not ventana.empty:
            v = ventana.iloc[0]
            extra_v = (f" La ventana de 400 palabras y overlap 0 tuvo n_chunks={v.get('n_chunks')}, "
                       f"similitud top-1={num(v.get('top1_score'))}, hit@5={num(v.get('hit@5'), 0)}.")
        out.append(("3. Segmentar por párrafo",
                    f"La segmentación por párrafos (tope {int(d['chunk_size'])} palabras) produjo "
                    f"n_chunks={d.get('n_chunks')}, similitud top-1={num(d.get('top1_score'))}, "
                    f"hit@5={num(d.get('hit@5'), 0)}, fuente top-1={d.get('top1_source')}."
                    + extra_v +
                    " En este corpus los PDF de acreditación mezclan tablas, encabezados y párrafos partidos por la extracción. "
                    "La ventana fija no respeta esos cortes; el modo por párrafos sí parte en blancos dobles y, si un párrafo supera el tope, lo vuelve a cortar. "
                    "Con los dos resultados anteriores se ve si ese corte cambió el chunk ganador. No se afirma que sea mejor si la similitud o el hit no lo muestran."))

    B = fija(df, "B_embedders")
    if B.empty:
        out.append(("4. TF-IDF frente a los densos", "No hay bloque B en el CSV."))
        out.append(("5. Pregunta en inglés y BGE-M3", "No hay bloque B en el CSV."))
        out.append(("6. Mejor embedder y mejor respuesta", "No hay bloque B en el CSV."))
    else:
        bits = []
        for _, r in B.iterrows():
            bits.append(f"{r['embedder']}: sim={num(r.get('top1_score'))}, hit@5={num(r.get('hit@5'), 0)}, fuente={r.get('top1_source')}, id={r.get('top1_id')}.")
        # pregunta donde TF-IDF y un denso no comparten el top-1
        ejemplo = "No hubo otra pregunta del bloque B en la que el top-1 de TF-IDF y el de MiniLM fueran ids distintos."
        sub = df[(df["bloque"] == "B_embedders") & (df["question_id"].astype(str) != "fija")]
        if not sub.empty:
            tf = sub[sub["embedder"].astype(str).str.startswith("TF-IDF")]
            mini = sub[sub["embedder"].astype(str).str.startswith("Sentence-BERT")]
            for _, a in tf.iterrows():
                b = mini[mini["question_id"] == a["question_id"]]
                if b.empty:
                    continue
                b = b.iloc[0]
                if str(a.get("top1_id")) != str(b.get("top1_id")):
                    ejemplo = (f"En la pregunta {a.get('question_id')} ({a.get('question')}), "
                               f"TF-IDF eligió id {a.get('top1_id')} con sim={num(a.get('top1_score'))} "
                               f"y MiniLM eligió id {b.get('top1_id')} con sim={num(b.get('top1_score'))}.")
                    break
        out.append(("4. TF-IDF frente a los densos",
                    "Pregunta fija, chunk 400, overlap 200, FAISS. " + " ".join(bits) + " " + ejemplo))

        en = df[(df["bloque"] == "B_embedders") & (df["question_id"].astype(str) == "en")]
        if en.empty:
            ing = "No se recuperó la pregunta en inglés."
        else:
            ing = "Pregunta en inglés, mismas condiciones. " + " ".join(
                f"{r['embedder']}: sim={num(r.get('top1_score'))}, hit@5={num(r.get('hit@5'), 0)}, fuente={r.get('top1_source')}."
                for _, r in en.iterrows()
            )
            if en["top1_score"].notna().any():
                j = en["top1_score"].idxmax()
                ing += f" La similitud top-1 más alta en inglés fue {num(en.loc[j, 'top1_score'])} con {en.loc[j, 'embedder']}."
        out.append(("5. Pregunta en inglés y BGE-M3", ing +
                    " La ancla usada, si se verificó en el corpus, es la frase española «tasa de graduación»: un hit solo cuenta si el chunk la contiene, aunque la pregunta esté en inglés."))

        gen = B[B["generacion"] == True] if "generacion" in B.columns else B.iloc[0:0]
        if "answer" in B.columns:
            gen = B[B["answer"].fillna("").astype(str).str.len() > 40]
        if gen.empty:
            out.append(("6. Mejor embedder y mejor respuesta",
                        "Hay similitudes de recuperación en el bloque B, pero no hay respuestas generadas con texto suficiente para comparar calidad final y embedder."))
        else:
            gen = gen.copy()
            gen["cal"] = gen["calificacion_auto"] if "calificacion_auto" in gen.columns else None
            detalle = " ".join(
                f"{r['embedder']}: calificacion_auto={r.get('calificacion_auto')}, juez={r.get('calificacion_juez')}, sim={num(r.get('top1_score'))}."
                for _, r in gen.iterrows()
            )
            out.append(("6. Mejor embedder y mejor respuesta",
                        detalle + " La calificación automática mira si la respuesta contiene las anclas literales; no es un juicio humano. Si el embedder de mayor similitud no tiene la calificación más alta, la discrepancia queda en esos dos números, no en una interpretación añadida."))

    C = fija(df, "C_motores")
    if C.empty:
        out.append(("7. FAISS y ChromaDB", "No hay bloque C en el CSV."))
        out.append(("8. Qdrant", "No hay bloque C en el CSV."))
    else:
        trozos = []
        for _, r in C.iterrows():
            trozos.append(
                f"{r['motor']}: sim={num(r.get('top1_score'))}, ids={r.get('retrieved_ids')}, "
                f"t_retrieve={num(r.get('t_retrieve'), 4)} s, t_index={num(r.get('t_index'), 2)} s, "
                f"jaccard_vs_faiss={num(r.get('jaccard_vs_faiss_fija'))}, error={r.get('error') or 'ninguno'}."
            )
        out.append(("7. FAISS y ChromaDB",
                    "Chunk 400, overlap 0, e5-base, pregunta fija. " + " ".join(trozos) +
                    f" Backend del producto interno exacto: {C.iloc[0].get('faiss_backend')}. "
                    "FAISS IndexFlatIP compara contra todos los vectores; ChromaDB usa HNSW. "
                    "Si el Jaccard es 1, en este corpus y este k no se vio diferencia de conjuntos; la diferencia que sí queda medida es la latencia."))
        q = C[C["motor"].astype(str).str.contains("Qdrant")]
        if q.empty:
            out.append(("8. Qdrant", "El bloque C no incluye filas de Qdrant."))
        else:
            out.append(("8. Qdrant",
                        " ".join(
                            f"{r['motor']}: t_index={num(r.get('t_index'), 2)} s, t_retrieve={num(r.get('t_retrieve'), 4)} s, "
                            f"ids={r.get('retrieved_ids')}, error={r.get('error') or 'ninguno'}."
                            for _, r in q.iterrows()
                        ) +
                        " Qdrant guarda payload (texto, fuente, rol) y acepta el vector de la consulta en la API. "
                        "En Cloud, además, el script sube ese vector a la colección taller2_queries. "
                        "Eso no está en FAISS ni en la colección efímera de Chroma. Si la fila de Cloud tiene error, esa ventaja no se comprobó en esta corrida."))

    # 9 combinación ganadora entre filas con respuesta de la pregunta fija
    if df.empty or "answer" not in df.columns:
        out.append(("9. Combinación ganadora", "No hay respuestas en el CSV."))
    else:
        g = df[(df["question_id"].astype(str) == "fija") & (df["answer"].fillna("").astype(str).str.len() > 40)].copy()
        if g.empty:
            out.append(("9. Combinación ganadora",
                        "Ninguna configuración dejó una respuesta de la pregunta fija con más de 40 caracteres. No se elige ganadora."))
        else:
            g["score_cal"] = pd.to_numeric(g["calificacion_juez"], errors="coerce")
            g["score_cal"] = g["score_cal"].fillna(pd.to_numeric(g["calificacion_auto"], errors="coerce"))
            g = g.sort_values(["score_cal", "top1_score"], ascending=[False, False])
            w = g.iloc[0]
            out.append(("9. Combinación ganadora",
                        f"Entre las respuestas reales de la pregunta fija, la primera al ordenar por calificación del juez (si existe) "
                        f"o, si no, por la calificación automática, y después por similitud top-1, es config {w.get('config_id')}: "
                        f"chunk={w.get('chunk_size')}, overlap={w.get('overlap')}, modo={w.get('chunk_mode')}, "
                        f"embedder={w.get('embedder')}, motor={w.get('motor')}, top_k={w.get('top_k')}, "
                        f"sim={num(w.get('top1_score'))}, calificacion_auto={w.get('calificacion_auto')}, "
                        f"calificacion_juez={w.get('calificacion_juez')}, hit@5={num(w.get('hit@5'), 0)}. "
                        f"LLM: {w.get('llm')}. La respuesta empieza así: {str(w.get('answer'))[:500]}"))

    n_err = 0 if df.empty or "error" not in df.columns else int((df["error"].fillna("").astype(str).str.len() > 0).sum())
    pre = extra.get("preflight.json") or {}
    razones = pre.get("razones") or []
    ner_txt = []
    for clave, titulo in (
        ("01_ner_bilstm.json", "BiLSTM"),
        ("02_ner_llm_finetuning.json", "BETO/XLM-R"),
        ("03_ner_prompt_engineering.json", "prompt"),
    ):
        blob = extra.get(clave)
        if not blob:
            ner_txt.append(f"{titulo}: no hay {clave}.")
        else:
            ner_txt.append(f"{titulo}: archivo presente, limitaciones={blob.get('limitaciones')}.")
    out.append(("10. Limitaciones y lo que añadió el desarrollo",
                f"Filas del CSV={0 if df.empty else len(df)}. Filas con campo error no vacío={n_err}. "
                + " ".join(razones) + " "
                + " ".join(ner_txt) + " "
                "La iniciativa medida es hit@k y MRR contra anclas que sí aparecen en el texto de los PDF "
                "(results/gold_verificado.json), la latencia por etapa (t_segment, t_embed, t_index, t_retrieve, t_generate), "
                "la segmentación por párrafos y una pregunta propia. La columna calificacion_manual queda vacía a propósito para corrección humana."))
    return out


def _err_corta(m: dict, n: int = 100) -> str:
    err = (m.get("error") or "").strip()
    if not err:
        return ""
    return err if len(err) <= n else err[:n] + "…"


def _ner_meta(clave: str, blob: dict) -> str:
    if clave == "03_ner_prompt_engineering.json":
        return (
            f"Dispositivo: {blob.get('device')}. GPU: {blob.get('gpu')}. "
            f"bitsandbytes: {blob.get('bitsandbytes')}. "
            f"Categorías en el prompt: {len(blob.get('categorias') or [])}."
        )
    if clave == "02_ner_llm_finetuning.json":
        return (
            f"Dispositivo: {blob.get('device')}. Semilla: {blob.get('seed')}. "
            f"Épocas por corrida: {blob.get('epochs')}. GPU: {blob.get('gpu')}."
        )
    return (
        f"Dispositivo: {blob.get('device')}. Semilla: {blob.get('seed')}. "
        f"GPU: {blob.get('gpu')}."
    )


def _ner_tabla(clave: str, items: list) -> tuple[list[str], list, list[float]] | None:
    rows = []
    if clave == "03_ner_prompt_engineering.json":
        headers = ["modelo", "cuantización", "segundos", "n entidades JSON", "error"]
        widths = [4.8 * cm, 2.2 * cm, 2.2 * cm, 2.6 * cm, 3.2 * cm]
        for m in items:
            if not isinstance(m, dict):
                continue
            ne = m.get("n_entidades")
            rows.append([
                m.get("nombre") or m.get("model_id"),
                m.get("cuantizacion") or "—",
                num(m.get("segundos"), 1) if m.get("segundos") is not None else "—",
                ne if ne is not None else "null",
                _err_corta(m, 90) or "—",
            ])
    elif clave == "02_ner_llm_finetuning.json":
        headers = ["modelo", "batch", "modo", "F1", "P", "R", "seg", "hub / error"]
        widths = [3.6 * cm, 1.4 * cm, 1.6 * cm, 1.5 * cm, 1.5 * cm, 1.5 * cm, 1.6 * cm, 3.3 * cm]
        for m in items:
            if not isinstance(m, dict):
                continue
            extra = m.get("hub") or _err_corta(m, 60) or ("—" if "f1" in m else m.get("error", "—"))
            rows.append([
                m.get("nombre"),
                m.get("batch_size", "—"),
                m.get("modo", "—"),
                num(m.get("f1"), 4) if "f1" in m else "—",
                num(m.get("precision"), 4) if "f1" in m else "—",
                num(m.get("recall"), 4) if "f1" in m else "—",
                num(m.get("segundos"), 1) if m.get("segundos") is not None else "—",
                str(extra)[:70],
            ])
    else:
        headers = ["modelo", "F1", "P", "R", "n test", "épocas"]
        widths = [5.2 * cm, 2 * cm, 2 * cm, 2 * cm, 2 * cm, 2.8 * cm]
        for m in items:
            if not isinstance(m, dict):
                continue
            rows.append([
                m.get("nombre"),
                num(m.get("f1"), 4),
                num(m.get("precision"), 4),
                num(m.get("recall"), 4),
                m.get("n_test", "—"),
                m.get("epochs_run", "—"),
            ])
    if not rows:
        return None
    return headers, rows[:24], widths


def ner_flow(extra, story):
    story.append(P("4. Resultados de NER", "h1"))
    specs = [
        ("01_ner_bilstm.json", "Punto 1. BiLSTM"),
        ("02_ner_llm_finetuning.json", "Punto 2. BETO y XLM-RoBERTa"),
        ("03_ner_prompt_engineering.json", "Punto 3. Prompt engineering"),
    ]
    for clave, titulo in specs:
        story.append(P(titulo, "h2"))
        blob = extra.get(clave)
        if not blob:
            story.append(P(f"No existe results/{clave}. Esas métricas no se simularon."))
            continue
        story.append(P(_ner_meta(clave, blob)))
        limitaciones = blob.get("limitaciones") or []
        if limitaciones:
            story.append(P("Limitaciones registradas: " + " | ".join(map(str, limitaciones))))
        items = blob.get("modelos") or blob.get("corridas") or []
        tab = _ner_tabla(clave, items)
        if tab:
            headers, rows, widths = tab
            story.append(tabla(headers, rows, widths))
        else:
            story.append(P("El JSON no trae corridas o modelos con métricas."))
        concl = blob.get("conclusiones")
        if concl:
            story.append(P("Conclusiones de la corrida: " + str(concl).replace("\n", " ")))
        if clave == "03_ner_prompt_engineering.json":
            story.append(P(
                "n entidades JSON es el largo del arreglo parseado (no hay gold clínico). "
                "null indica que el modelo no devolvió un JSON válido con categoría y texto."
            ))
        for png in sorted(RES.glob(clave.replace(".json", "") + "*.png")):
            story.append(Spacer(1, 6))
            story.append(Image(str(png), width=16 * cm, height=8 * cm, kind="proportional"))


def main():
    df, extra = cargar()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(OUT), pagesize=A4,
        leftMargin=1.7*cm, rightMargin=1.7*cm, topMargin=1.6*cm, bottomMargin=1.6*cm,
        title="Taller 2 NER y RAG", author="EISC Universidad del Valle",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")

    def pie(canvas, doc_):
        canvas.saveState()
        canvas.setFont("Arial", 8)
        canvas.setFillColor(colors.HexColor("#4a5568"))
        canvas.drawString(1.7*cm, 0.8*cm, "Taller 2 · NER y RAG · EISC Universidad del Valle")
        canvas.drawRightString(A4[0] - 1.7*cm, 0.8*cm, str(doc_.page))
        canvas.restoreState()

    doc.addPageTemplates([
        PageTemplate(id="portada", frames=[frame], onPage=pie),
        PageTemplate(id="cuerpo", frames=[frame], onPage=pie),
    ])
    story = [NextPageTemplate("cuerpo")]
    story.append(Spacer(1, 4.2*cm))
    story.append(Paragraph("Taller de NER y RAG", STY["cover"]))
    story.append(Spacer(1, 0.4*cm))
    story.append(Paragraph("Reconocimiento de entidades y generación aumentada por recuperación", STY["sub"]))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Escuela de Ingeniería de Sistemas y Computación<br/>Universidad del Valle", STY["sub"]))
    story.append(Spacer(1, 0.3*cm))
    story.append(Paragraph("Informe de resultados · 6 de diciembre de 2026", STY["sub"]))
    story.append(Spacer(1, 1.2*cm))
    story.append(Paragraph("Las cifras de este informe se leen de results/. Donde un experimento no corrió, el texto lo dice y no rellena el hueco.", STY["sub"]))
    story.append(PageBreak())

    story.append(P("Contenido", "h1"))
    for item in [
        "1. Resumen",
        "2. Introducción",
        "3. Resultados del RAG",
        "4. Resultados de NER",
        "5. Respuestas a las 10 preguntas",
        "6. Conclusiones",
    ]:
        story.append(P(item, "toc"))
    story.append(PageBreak())

    summary = extra.get("rag_summary.json") or {}
    pre = extra.get("preflight.json") or {}
    story.append(P("1. Resumen", "h1"))
    story.append(P(
        "El trabajo recorre el taller en cuatro puntos: BiLSTM sobre CoNLL-2002, ajuste de BETO y XLM-RoBERTa, "
        "extracción con modelos generativos por prompt, y un RAG sobre los PDF de acreditación de la EISC. "
        f"El barrido RAG dejó {summary.get('n_filas', 'sin archivo de resumen')} filas en results/rag_experiments.csv, "
        f"{summary.get('n_configs', 's. d.')} configuraciones y {summary.get('n_generaciones', 's. d.')} generaciones. "
        f"Corpus: {summary.get('n_docs', 's. d.')} PDF, {summary.get('n_words', 's. d.')} palabras. "
        f"Tiempo medido del barrido: {summary.get('elapsed_sec', 's. d.')} s. Semilla {summary.get('seed', 42)}."
    ))
    if pre:
        gpu = (pre.get("checks") or {}).get("gpu") or {}
        story.append(P(f"Preflight: GPU={gpu.get('nombre')} cuda={gpu.get('cuda')} VRAM_GB={gpu.get('vram_gb')}. Disco libre al preflight={ (pre.get('checks') or {}).get('disco_libre_gb') } GB."))
    else:
        story.append(P("No está results/preflight.json."))

    story.append(P("2. Introducción", "h1"))
    story.append(P(
        "El reconocimiento de entidades del taller se apoya en el BiLSTM del notebook base, se le añade CRF y, "
        "en la tercera arquitectura, una CharCNN de filtros 3, 4 y 5 con 30 mapas, concatenada al embedding de FastText en español. "
        "El ajuste de BETO usa dccuchile/bert-base-spanish-wwm-cased, DataCollatorForTokenClassification, "
        "AutoModelForTokenClassification y Trainer, con tamaños de lote 8, 16 y 32. "
        "XLM-RoBERTa-Large sigue el mismo esquema; si el lote no cabe en la GPU, el notebook lo anota y prueba QLoRA, "
        "que es la variante del notebook base de ese modelo."
    ))
    story.append(P(
        "El RAG parte de rag_basico_ejercicio1.py. La aplicación deja variar el chunk entre 50 y 1200 palabras, "
        "el solapamiento, seis embedders (TF-IDF, all-MiniLM-L6-v2, BGE-M3, e5-large, e5-base y mpnet multilingüe; "
        "los e5 llevan prefijo query:/passage:), y los motores FAISS, ChromaDB y Qdrant local o Cloud. "
        "La generación usa OpenRouter u Ollama y, si no hay clave ni servicio, la interfaz sigue mostrando los chunks. "
        "El diseño factorial completo es demasiado grande para este corpus; el recorte está en docs/diseno_experimental.md "
        "y conserva más de cuatro configuraciones con recuperación y respuesta."
    ))

    story.append(P("3. Resultados del RAG", "h1"))
    if df.empty:
        story.append(P("results/rag_experiments.csv no existe o está vacío. No hay tabla de experimentos."))
    else:
        story.append(P(f"El CSV tiene {len(df)} filas y {df['config_id'].nunique() if 'config_id' in df else 0} config_id."))
        A = fija(df, "A_segmentacion")
        if not A.empty:
            rows = []
            for _, r in A.sort_values(["chunk_size", "overlap"]).iterrows():
                rows.append([int(r["chunk_size"]), int(r["overlap"]), num(r.get("top1_score")),
                             num(r.get("cobertura@5")), num(r.get("mrr")), r.get("n_chunks"), num(r.get("t_retrieve"), 4)])
            story.append(P("Pregunta fija · bloque A (MiniLM, FAISS)", "h2"))
            story.append(tabla(["chunk", "overlap", "sim top-1", "cob@5", "MRR", "n_chunks", "t_ret (s)"], rows,
                               [2*cm, 2*cm, 2.4*cm, 2.2*cm, 2*cm, 2.4*cm, 2.4*cm]))
        B = fija(df, "B_embedders")
        if not B.empty:
            rows = [[str(r["embedder"])[:42], num(r.get("top1_score")), num(r.get("hit@5"), 0), num(r.get("t_embed"), 1), r.get("calificacion_auto")] for _, r in B.iterrows()]
            story.append(P("Pregunta fija · bloque B (chunk 400, overlap 200, FAISS)", "h2"))
            story.append(tabla(["embedder", "sim top-1", "hit@5", "t_embed", "cal. auto"], rows, [7*cm, 2.5*cm, 2*cm, 2.2*cm, 2.3*cm]))
        C = fija(df, "C_motores")
        if not C.empty:
            rows = [[r["motor"], num(r.get("top1_score")), r.get("retrieved_ids"), num(r.get("t_retrieve"), 4), num(r.get("jaccard_vs_faiss_fija")), (str(r.get("error") or "")[:80])] for _, r in C.iterrows()]
            story.append(P("Pregunta fija · bloque C (e5-base, chunk 400, overlap 0)", "h2"))
            story.append(tabla(["motor", "sim", "ids", "t_ret", "J vs FAISS", "error"], rows, [3.8*cm, 1.6*cm, 3.2*cm, 1.8*cm, 2*cm, 3.6*cm]))
        for png in ("rag_scores_chunk.png", "rag_embedders.png", "rag_latencia_motor.png"):
            path = RES / png
            if path.exists():
                story.append(Spacer(1, 8))
                story.append(Image(str(path), width=16*cm, height=8.5*cm, kind="proportional"))
                story.append(P(png, "small"))

    ner_flow(extra, story)

    story.append(P("5. Respuestas a las 10 preguntas", "h1"))
    for titulo, texto in analisis(df, extra):
        story.append(P(titulo, "h2"))
        story.append(P(texto))

    story.append(P("6. Conclusiones", "h1"))
    story.append(P(
        "Lo que el barrido permite sostener está en las tablas de la sección 3 y en las diez respuestas, "
        "cada una atada a un bloque y a un número del CSV. Un chunk muy corto sube el número de fragmentos y "
        "puede partir el dato; uno muy largo mezcla temas y cambia la similitud. El solapamiento solo mejora "
        "la recuperación cuando el par medido cambia los ids o la similitud, y ese par quedó escrito en la pregunta 2. "
        "TF-IDF y los modelos densos no eligen siempre el mismo chunk: el caso concreto es el de la pregunta 4. "
        "FAISS (o su equivalente de producto interno exacto, si la DLL no cargó) y ChromaDB se comparan por Jaccard y por tiempo, no por una preferencia previa. "
        "Qdrant añade persistencia remota y payload; el costo medido es el de indexar y consultar en la fila correspondiente."
    ))
    story.append(P(
        "En un sistema real no dejaría el corpus entero en un solo índice en memoria recreado en cada cambio de parámetro. "
        "Separaría la extracción de los PDF, versionaría los chunks, evaluaría con un conjunto de respuestas revisadas por una persona "
        "(la columna manual del CSV está para eso) y mediría fidelidad de la generación además del hit de recuperación. "
        "Tampoco subiría un modelo a Hugging Face sin un token de escritura verificado, ni reportaría un F1 del dataset de próstata "
        "si ese archivo no está en el material."
    ))
    story.append(P(
        "Referencias: Lewis et al. (2020), Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. "
        "Chen et al. (2024), BGE M3-Embedding. Johnson, Douze y Jégou (2019), Billion-scale similarity search with GPUs. "
        "Gao et al. (2023), Retrieval-Augmented Generation for Large Language Models: A Survey."
    ))
    doc.build(story)
    print(f"escrito {OUT} bytes={OUT.stat().st_size}")


if __name__ == "__main__":
    main()
