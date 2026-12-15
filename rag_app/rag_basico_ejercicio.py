# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  RAG Básico — Ejercicio Pedagógico  PLN / Deep Learning                     ║
# ║  EISC — Universidad del Valle, Cali, Colombia                               ║
# ║                                                                              ║
# ║  El estudiante experimenta con:                                              ║
# ║    1. SEGMENTACIÓN  — tamaño de chunk y solapamiento                        ║
# ║    2. EMBEDDER      — TF-IDF, Sentence-BERT, BGE-M3 y modelos en español    ║
# ║    3. RETRIEVAL     — FAISS, ChromaDB o Qdrant (local y Cloud)              ║
# ║    4. LLM           — OpenRouter, Ollama local o HuggingFace (opcional)     ║
# ║                                                                              ║
# ║  Uso: streamlit run rag_app/rag_basico_ejercicio.py                         ║
# ║  Las funciones de segmentar / embeber / indexar / recuperar / generar       ║
# ║  no dependen de Streamlit: run_experiments.py las importa directamente.     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os, gc, time, re, json, uuid, hashlib, unicodedata, textwrap, importlib.util
from collections import Counter
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

def resolve_pdf_dir() -> Path:
    """Ruta del corpus PDF: relativa a ROOT o absoluta si PDF_DIR lo indica."""
    raw = (os.getenv("PDF_DIR") or "rag_app/pdfs").strip()
    p = Path(raw)
    return p.resolve() if p.is_absolute() else (ROOT / p).resolve()


PDF_DIR_DEFAULT = resolve_pdf_dir()
GOLD_PATH = ROOT / "results" / "gold_verificado.json"
PREGUNTAS_PATH = ROOT / "rag_app" / "data" / "preguntas_testeo.json"

OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://eisc.univalle.edu.co",
    "X-Title": "RAG Basico Ejercicio EISC",
}

# Modelos disponibles para generación (mismos ids del script base + los del taller;
# qwen/qwen3-8b se retiró porque no existe en el catálogo de OpenRouter)
LLM_OPCIONES = {
    "☁️ Llama-3.3-70B  (OpenRouter)": {"backend": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct"},
    "☁️ Qwen3.5-9B     (OpenRouter)": {"backend": "openrouter", "model": "qwen/qwen3.5-9b"},
    "☁️ Mistral-7B     (OpenRouter)": {"backend": "openrouter", "model": "mistralai/mistral-7b-instruct"},
    "🦙 Qwen3:14B      (Ollama local)": {"backend": "ollama", "model": "qwen3:14b"},
    "🦙 Llama3.1:8b    (Ollama local)": {"backend": "ollama", "model": "llama3.1:8b"},
    "🦙 Llama3.3:latest (Ollama local)": {"backend": "ollama", "model": "llama3.3:latest"},
    "🦙 Gemma4:e4b     (Ollama local)": {"backend": "ollama", "model": "gemma4:e4b"},
    "🦙 DeepSeek-R1:14b (Ollama local)": {"backend": "ollama", "model": "deepseek-r1:14b"},
    "🤗 LLaMA-3-8B     (HuggingFace)": {"backend": "hf", "model": "meta-llama/Meta-Llama-3-8B-Instruct"},
    "🤗 Mistral-7B     (HuggingFace)": {"backend": "hf", "model": "mistralai/Mistral-7B-Instruct-v0.3"},
    "🤗 Gemma-3-9B     (HuggingFace)": {"backend": "hf", "model": "google/gemma-3-9b-it"},
}

EMBEDDERS = [
    "TF-IDF (sparse → dense PCA)",
    "Sentence-BERT (all-MiniLM-L6-v2)",
    "BGE-M3 (multilingüe, ~570 MB)",
    "intfloat/multilingual-e5-large",
    "intfloat/multilingual-e5-base",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
]

MOTORES = [
    "FAISS (IndexFlatIP)",
    "ChromaDB (cosine, en memoria)",
    "Qdrant (local, memoria)",
    "Qdrant (Cloud)",
]

_ST_MODELS = {}
_HF_MODELS = {}
SYSTEM_MSG = (
    "Eres un asistente académico experto en acreditación de la EISC, Universidad del Valle. "
    "Responde SIEMPRE en español usando únicamente el contexto proporcionado y cita las fuentes exactas.\n"
    "Reglas obligatorias:\n"
    "1. Lee con atención las tablas Markdown (| col1 | col2 |) y reporta las cifras exactas que aparezcan.\n"
    "2. Distingue a qué programa pertenece cada cifra (Ingeniería de Sistemas, TEDESOFT, TSI o Institucional). "
    "Cuando la pregunta se refiera a 'el programa' sin especificar otro, prioriza Ingeniería de Sistemas (especialmente 7RAAC 2025).\n"
    "3. Cuando se pregunte por la tasa de graduación y el contexto incluya la Tabla 6.1 (admitidos, graduados en tiempo estipulado y años promedio) "
    "y/o la Tabla 6.2 (tasa de duración en el programa %), responde DIRECTAMENTE presentando las cifras exactas por cohorte de las tablas disponibles "
    "(incluyendo el porcentaje graduados/admitidos en tiempo estipulado si aparecen ambos valores), y aclara con precisión la diferencia entre "
    "graduación en tiempo estipulado (Tabla 6.1) y tasa de duración en el programa (Tabla 6.2). "
    "NO abras la respuesta diciendo que 'no es posible responder' o 'no se encuentra' cuando esas tablas SÍ están presentes en el contexto.\n"
    "4. Solo si el contexto realmente no contiene ninguna tabla ni cifra relevante sobre lo solicitado, indícalo claramente. No inventes cifras."
)

TEXTO_EJEMPLO = textwrap.dedent("""
    La acreditación de alta calidad es el reconocimiento que otorga el Estado colombiano
    a las instituciones de educación superior y a sus programas académicos que cumplen con
    altos estándares de calidad. El Consejo Nacional de Acreditación (CNA) es el organismo
    encargado de llevar a cabo los procesos de acreditación en Colombia.

    La EISC (Escuela de Ingeniería de Sistemas y Computación) de la Universidad del Valle
    es una unidad académica que ofrece programas de pregrado y posgrado en ingeniería de
    sistemas y computación. Sus grupos de investigación incluyen AVISPA, MONET y TICSW,
    entre otros, dedicados a temas como visión artificial, redes y trabajo cooperativo.

    El proceso de autoevaluación con fines de acreditación requiere que el programa recoja
    evidencias sobre factores definidos por el CNA.

    La Universidad del Valle fue fundada en 1945 y está ubicada en Cali, Colombia.
    Cuenta con acreditación institucional de alta calidad otorgada por el Ministerio
    de Educación Nacional. El programa de Ingeniería de Sistemas tiene una duración
    de diez semestres y requiere 170 créditos académicos para su graduación.

    El modelo pedagógico de la EISC se basa en el aprendizaje activo, la resolución
    de problemas reales y el desarrollo de proyectos integradores. Los estudiantes
    realizan prácticas profesionales en empresas del sector tecnológico regional y nacional.
    La tasa de graduación del programa supera el 60% en cohortes recientes.

    Los convenios de movilidad internacional permiten a los estudiantes realizar semestres
    de intercambio en universidades de España, Francia, México y Brasil, entre otros países.
""").strip()


def env(key: str, default: str = "") -> str:
    return os.getenv(key, default) or ""


def l2norm(mat: np.ndarray) -> np.ndarray:
    mat = np.ascontiguousarray(mat, dtype="float32")
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return mat / norms


# ─────────────────────────────────────────────────────────────────────────────
# PASO 1 — EXTRACCIÓN PDF LIMPIA, TABLAS MARKDOWN, DEDUPLICACIÓN Y SEGMENTACIÓN
# ─────────────────────────────────────────────────────────────────────────────
_RE_INVISIBLES = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_RE_PAGINA_SOLA = re.compile(
    r"^\s*(?:p[aá]gina\s*[:|.\-]?\s*\d+(?:\s*(?:de|/)\s*\d+)?|\d{1,4}\s*/\s*\d{1,4}|\d{1,4}\s*:?)\s*$",
    re.IGNORECASE,
)
_RE_GUION_SALTO = re.compile(r"([A-Za-záéíóúñüÁÉÍÓÚÑÜ])-\s*\n\s*([a-záéíóúñü])")
_RE_ENCABEZADO_BLOQUE = re.compile(
    r"^(?:factor\s+\d+|caracter[ií]stica\s+\d+|tabla\s+\d+|figura\s+\d+|cuadro\s+\d+|anexo\s+\d+|cap[ií]tulo\s+\d+|\d+\.\d+\.?\s+[A-ZÁÉÍÓÚÑ])",
    re.IGNORECASE,
)


def _norm_ascii_lower(texto: str) -> str:
    s = unicodedata.normalize("NFKD", texto or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return s.lower().strip()


def inferir_programa(nombre_archivo: str) -> str:
    """Infiere el programa académico o tipo de documento a partir del nombre del archivo."""
    norm = _norm_ascii_lower(Path(nombre_archivo).name)
    stem = _norm_ascii_lower(Path(nombre_archivo).stem)
    if re.search(r"tede[fs]soft", norm):
        return "TEDESOFT"
    if "tsi" in norm or "2711" in norm:
        return "TSI"
    if "institucional" in norm:
        return "Institucional"
    if any(k in norm for k in ("profesor", "publicaciones")):
        return "EISC / Profesores"
    if any(k in norm for k in ("7raac", "ing. sistemas", "ingenieria de sistemas", "ingenierias sistemas", "scpm", "escpm", "pais")):
        return "Ingeniería de Sistemas"
    if "informacion general" in norm:
        return "EISC / General"
    if re.fullmatch(r"[a-z]{3,16}", stem):
        return "Hoja de vida"
    return "General"


def _prioridad_documento(nombre_archivo: str) -> tuple[int, str]:
    """Ordena documentos canónicos/recientes primero para que la deduplicación los conserve."""
    norm = _norm_ascii_lower(nombre_archivo)
    if "7raac" in norm:
        return (0, norm)
    if "anexo 20" in norm:
        return (1, norm)
    if "anexo 23" in norm:
        return (2, norm)
    if "anexo 45" in norm:
        return (3, norm)
    if "tedefsoft-2026" in norm or "pep_23_abril_2024" in norm:
        return (4, norm)
    if "informe de autoevaluacion institucional" in norm:
        return (5, norm)
    if "modelo esquema scpm" in norm or "2020-11-17_pep-tedesoft" in norm:
        return (9, norm)
    return (6, norm)


def _limpiar_texto_bloque(texto: str, lineas_repetidas: set[str] | None = None) -> str:
    if not texto:
        return ""
    s = _RE_INVISIBLES.sub("", texto).replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    s = _RE_GUION_SALTO.sub(r"\1\2", s)
    lineas_out = []
    for raw_line in s.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        if _RE_PAGINA_SOLA.match(line):
            continue
        if lineas_repetidas and line.lower() in lineas_repetidas:
            continue
        lineas_out.append(line)
    if not lineas_out:
        return ""
    # Une líneas cortadas dentro del mismo bloque de párrafo sin aplastar listas ni títulos
    unidas = [lineas_out[0]]
    for ln in lineas_out[1:]:
        prev = unidas[-1]
        if (
            re.match(r"^(?:[●•\-*]|\d+[.)]|[a-z][.)])\s+", ln)
            or _RE_ENCABEZADO_BLOQUE.match(ln)
            or prev.endswith(":")
        ):
            unidas.append(ln)
        else:
            unidas[-1] = prev + " " + ln
    return "\n".join(unidas).strip()


def _limpiar_celda(val) -> str:
    if val is None:
        return ""
    s = _RE_INVISIBLES.sub("", str(val)).replace("\xa0", " ")
    s = _RE_GUION_SALTO.sub(r"\1\2", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.replace("|", "/")


def _tabla_a_markdown(raw_rows: list[list]) -> str | None:
    """Convierte filas de PyMuPDF find_tables() en una tabla Markdown limpia y alineada."""
    if not raw_rows or len(raw_rows) < 2:
        return None
    rows = [[_limpiar_celda(c) for c in r] for r in raw_rows if r]
    rows = [r for r in rows if any(c for c in r)]
    if len(rows) < 2:
        return None
    ncols = max(len(r) for r in rows)
    rows = [r + [""] * (ncols - len(r)) for r in rows]

    # 1. Eliminar columnas completamente vacías
    activas = [c for c in range(ncols) if any(r[c] for r in rows)]
    if len(activas) < 2:
        return None
    rows = [[r[c] for c in activas] for r in rows]

    # 2. Detectar filas de encabezado multi-línea (PyMuPDF suele dividir encabezados en 2-4 filas
    #    donde la columna 0 queda vacía tras la primera fila de encabezado).
    header_rows = [rows[0]]
    data_start = 1
    while data_start < len(rows) and data_start < 4:
        r = rows[data_start]
        non_empty = [c for c in r if c]
        # Si col 0 está vacía y la fila no parece numérica, fusionarla al encabezado
        has_digits = any(re.search(r"\d", c) for c in non_empty)
        if not r[0] and non_empty and not has_digits:
            header_rows.append(r)
            data_start += 1
        else:
            break
    data_rows = rows[data_start:]
    if not data_rows:
        return None

    # Fusionar filas de encabezado verticalmente por columna
    header = []
    for c in range(len(rows[0])):
        partes = [hr[c] for hr in header_rows if hr[c]]
        # Evitar duplicar exactamente una palabra/etiqueta si se repite
        header.append(" ".join(partes).strip())
    merged = [header] + data_rows

    # 3. Colapsar pares de columnas adyacentes complementarias causadas por celdas combinadas
    #    (una columna tiene texto solo en encabezado y la vecina solo en filas de datos)
    changed = True
    while changed and len(merged[0]) > 2:
        changed = False
        nc = len(merged[0])
        for c in range(nc - 1):
            h_left, h_right = bool(merged[0][c]), bool(merged[0][c + 1])
            d_left = any(bool(r[c]) for r in merged[1:])
            d_right = any(bool(r[c + 1]) for r in merged[1:])
            disjoint_all = all(not (r[c] and r[c + 1]) for r in merged)
            if disjoint_all and ((h_left and not d_left and not h_right and d_right) or (not h_left and d_left and h_right and not d_right)):
                for r in merged:
                    r[c] = (r[c] + " " + r[c + 1]).strip()
                    del r[c + 1]
                changed = True
                break

    # 4. Filtrar de nuevo columnas vacías y verificar que tenga al menos 2 columnas útiles
    activas2 = [c for c in range(len(merged[0])) if any(r[c] for r in merged)]
    if len(activas2) < 2:
        return None
    merged = [[r[c] for c in activas2] for r in merged]

    # Descartar "tablas" que son solo índices con puntos suspensivos
    blob = " ".join(" ".join(r) for r in merged)
    if len(re.findall(r"\.{4,}", blob)) >= 2:
        return None

    # Rellenar encabezados vacíos mínimos para Markdown válido
    hdr = [c if c else f"Col {i + 1}" for i, c in enumerate(merged[0])]
    sep = ["---"] * len(hdr)
    lines = ["| " + " | ".join(hdr) + " |", "| " + " | ".join(sep) + " |"]
    for r in merged[1:]:
        if any(r):
            lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines) if len(lines) >= 3 else None


def _solapa_bbox(block_rect, table_rects: list) -> bool:
    area = max(1e-6, block_rect.get_area())
    cx = (block_rect.x0 + block_rect.x1) * 0.5
    cy = (block_rect.y0 + block_rect.y1) * 0.5
    for tr in table_rects:
        inter = block_rect & tr
        if not inter.is_empty and (inter.get_area() / area) >= 0.30:
            return True
        if tr.x0 <= cx <= tr.x1 and tr.y0 <= cy <= tr.y1:
            return True
    return False


def _detectar_encabezados_repetidos(doc) -> set[str]:
    """Detecta encabezados/pies repetidos en un PDF (>=25% de páginas, mínimo 3)."""
    n_pages = len(doc)
    if n_pages < 4:
        return set()
    first_c: Counter[str] = Counter()
    last_c: Counter[str] = Counter()
    for page in doc:
        txt = _RE_INVISIBLES.sub("", page.get_text() or "").replace("\xa0", " ")
        lines = [re.sub(r"[ \t]+", " ", l).strip() for l in txt.splitlines() if l.strip()]
        if not lines:
            continue
        if len(lines[0]) <= 120:
            first_c[lines[0].lower()] += 1
        if len(lines[-1]) <= 120:
            last_c[lines[-1].lower()] += 1
    umbral = max(3, int(n_pages * 0.25))
    rep = set()
    for line, cnt in first_c.items():
        if cnt >= umbral and not line.startswith("tabla ") and not line.startswith("factor "):
            rep.add(line)
    for line, cnt in last_c.items():
        if cnt >= umbral and not line.startswith("tabla ") and not line.startswith("factor "):
            rep.add(line)
    return rep


CORPUS_CACHE_PATH = ROOT / "results" / "corpus_cache.jsonl"
_EXTRACTOR_VERSION = "v2_md_tables"


def _find_tables_rapido(page):
    """Llama page.find_tables() sin ONNX layout (25x más rápido en PyMuPDF 2.x) y compatible con 1.x."""
    try:
        nd = len(page.get_drawings())
        if nd < 4 or nd > 1500:
            return []
    except Exception:
        pass
    try:
        return page.find_tables(use_layout=False).tables
    except TypeError:
        return page.find_tables().tables


def _cargar_cache_corpus() -> dict[str, dict]:
    cache: dict[str, dict] = {}
    if not CORPUS_CACHE_PATH.exists():
        return cache
    try:
        for line in CORPUS_CACHE_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("_ver") == _EXTRACTOR_VERSION and item.get("archivo"):
                cache[item["archivo"]] = item
    except Exception:
        return {}
    return cache


def _guardar_cache_corpus(items: list[dict]) -> None:
    try:
        CORPUS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CORPUS_CACHE_PATH.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    except Exception:
        pass


def leer_pdfs(pdf_dir: str | Path, use_cache: bool = True) -> list[dict]:
    """
    Extrae texto y tablas Markdown página a página usando PyMuPDF.
    Cachea resultados por (archivo, tamaño, mtime) en results/corpus_cache.jsonl.
    Devuelve [{'source', 'archivo', 'programa', 'pages': [{'page', 'text', 'blocks'}], 'text'}].
    """
    import fitz  # PyMuPDF

    pdf_dir = Path(pdf_dir)
    archivos = sorted(pdf_dir.glob("*.pdf"), key=lambda p: _prioridad_documento(p.name)) if pdf_dir.exists() else []
    usar_cache_archivo = use_cache and pdf_dir.resolve() == PDF_DIR_DEFAULT.resolve()
    cache = _cargar_cache_corpus() if usar_cache_archivo else {}
    cache_dirty = False
    cache_out: list[dict] = []
    docs = []

    for p in archivos:
        st = p.stat()
        cached = cache.get(p.name)
        if cached and cached.get("_size") == st.st_size and cached.get("_mtime_ns") == st.st_mtime_ns:
            cache_out.append(cached)
            docs.append({
                "source": cached["source"],
                "archivo": cached["archivo"],
                "programa": cached["programa"],
                "pages": cached["pages"],
                "text": cached["text"],
            })
            continue

        cache_dirty = True
        programa = inferir_programa(p.name)
        doc = fitz.open(p)
        repetidas = _detectar_encabezados_repetidos(doc)
        pages_out = []
        for page_num, page in enumerate(doc, start=1):
            table_items = []
            table_rects = []
            try:
                for t in _find_tables_rapido(page):
                    md = _tabla_a_markdown(t.extract())
                    if md:
                        rect = fitz.Rect(t.bbox)
                        table_rects.append(rect)
                        table_items.append((rect.y0, rect.x0, "table", md))
            except Exception:
                pass

            text_items = []
            try:
                blocks = page.get_text("blocks", sort=True)
            except Exception:
                blocks = []
            for b in blocks:
                if len(b) < 7 or b[6] != 0:
                    continue
                rect = fitz.Rect(b[:4])
                if table_rects and _solapa_bbox(rect, table_rects):
                    continue
                limpio = _limpiar_texto_bloque(b[4], repetidas)
                if limpio:
                    text_items.append((rect.y0, rect.x0, "text", limpio))

            items = sorted(table_items + text_items, key=lambda x: (round(x[0], 1), round(x[1], 1)))
            if not items:
                continue
            page_blocks = [{"kind": kind, "text": txt} for _, _, kind, txt in items]
            page_text = "\n\n".join(b["text"] for b in page_blocks).strip()
            if page_text:
                pages_out.append({"page": page_num, "text": page_text, "blocks": page_blocks})
        doc.close()

        if pages_out:
            full_text = "\n\n".join(pg["text"] for pg in pages_out).strip()
            entry = {
                "source": p.name,
                "archivo": p.name,
                "programa": programa,
                "pages": pages_out,
                "text": full_text,
            }
            docs.append(entry)
            if usar_cache_archivo:
                cache_out.append({
                    **entry,
                    "_ver": _EXTRACTOR_VERSION,
                    "_size": st.st_size,
                    "_mtime_ns": st.st_mtime_ns,
                })

    if usar_cache_archivo and cache_dirty and cache_out:
        _guardar_cache_corpus(cache_out)
    return docs


def _contar_palabras_linea(linea: str) -> int:
    if linea.startswith("|"):
        celdas = [c.strip() for c in linea.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "") for c in celdas if c):
            return 0
        return sum(len(c.split()) for c in celdas)
    return len(linea.split())


def _unidades_de_texto(texto: str, page_num: int | None = None) -> list[dict]:
    """
    Convierte un texto con prosa y tablas Markdown en unidades atómicas.
    Las filas de tablas Markdown conservan su salto de línea y su encabezado de tabla
    para no colapsar nunca en una sola línea ni perder columnas si se parte una tabla.
    """
    unidades: list[dict] = []
    lines = texto.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if not ln:
            i += 1
            continue
        if ln.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            tbl_header = tbl_lines[:2] if len(tbl_lines) >= 2 and "---" in tbl_lines[1] else []
            for r_idx, tline in enumerate(tbl_lines):
                w = _contar_palabras_linea(tline)
                unidades.append({
                    "text": tline,
                    "n_words": w,
                    "is_table": True,
                    "table_header": tbl_header,
                    "is_header_row": bool(tbl_header and r_idx < 2),
                    "para_start": r_idx == 0,
                    "page": page_num,
                })
        else:
            words = ln.split()
            for w_idx, w in enumerate(words):
                unidades.append({
                    "text": w,
                    "n_words": 1,
                    "is_table": False,
                    "table_header": [],
                    "is_header_row": False,
                    "para_start": w_idx == 0,
                    "page": page_num,
                })
            i += 1
    return unidades


def _reconstruir_unidades(unidades: list[dict]) -> tuple[str, int, str]:
    """Reconstruye texto limpio preservando filas de tablas Markdown y rango de páginas."""
    if not unidades:
        return "", 0, ""
    out_parts: list[str] = []
    # Si el fragmento arranca a mitad de una tabla, anteponer el encabezado Markdown
    if unidades[0]["is_table"] and not unidades[0]["is_header_row"] and unidades[0]["table_header"]:
        out_parts.append("\n".join(unidades[0]["table_header"]))
        prev_table = True
    else:
        prev_table = False

    n_words = 0
    pages = []
    for u in unidades:
        n_words += u["n_words"]
        if u["page"] is not None:
            pages.append(u["page"])
        if u["is_table"]:
            if not out_parts:
                out_parts.append(u["text"])
            elif prev_table:
                out_parts.append("\n" + u["text"])
            else:
                out_parts.append("\n\n" + u["text"])
            prev_table = True
        else:
            if not out_parts:
                out_parts.append(u["text"])
            elif prev_table:
                out_parts.append("\n\n" + u["text"])
            elif u["para_start"]:
                out_parts.append("\n" + u["text"])
            else:
                out_parts.append(" " + u["text"])
            prev_table = False

    pag_str = ""
    if pages:
        pmin, pmax = min(pages), max(pages)
        pag_str = str(pmin) if pmin == pmax else f"{pmin}-{pmax}"
    return "".join(out_parts).strip(), n_words, pag_str


def _segmentar_unidades(
    unidades: list[dict],
    chunk_size: int,
    overlap: int,
    source: str = "",
    programa: str = "",
) -> list[dict]:
    chunk_size = max(1, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))
    paso_words = max(1, chunk_size - overlap)
    if not unidades:
        return []

    chunks = []
    start = 0
    idx = 0
    n_u = len(unidades)
    while start < n_u:
        acc_w = 0
        end = start
        while end < n_u:
            u_w = unidades[end]["n_words"]
            if acc_w > 0 and acc_w + u_w > chunk_size:
                break
            acc_w += u_w
            end += 1
        if end == start:
            end = start + 1
        frag_text, real_w, pag_str = _reconstruir_unidades(unidades[start:end])
        if frag_text:
            chunks.append({
                "id": idx,
                "text": frag_text,
                "source": source,
                "archivo": source,
                "pagina": pag_str,
                "programa": programa or inferir_programa(source),
                "n_words": real_w,
            })
            idx += 1
        if end >= n_u:
            break
        # Avanzar `paso_words` palabras para lograr el solapamiento solicitado
        adv_w = 0
        nxt = start
        while nxt < end and adv_w < paso_words:
            adv_w += unidades[nxt]["n_words"]
            nxt += 1
        start = max(start + 1, nxt)
    return chunks


def segmentar(
    texto: str,
    chunk_size: int,
    overlap: int,
    source: str = "",
    programa: str = "",
    pagina: str = "",
) -> list[dict]:
    """
    Divide el texto en chunks de `chunk_size` palabras con solapamiento,
    preservando filas de tablas Markdown intactas.
    """
    pno = int(pagina) if str(pagina).isdigit() else None
    unidades = _unidades_de_texto(texto, page_num=pno)
    chunks = _segmentar_unidades(unidades, chunk_size, overlap, source=source, programa=programa)
    if pagina and pno is None:
        for c in chunks:
            c["pagina"] = pagina
    return chunks


def _tokens_dedup(texto: str) -> list[str]:
    return re.findall(r"[a-z0-9áéíóúñü]+", texto.lower())


def deduplicar_chunks(chunks: list[dict], umbral_cross_doc: float = 0.78) -> list[dict]:
    """
    Elimina chunks duplicados exactos y casi idénticos entre documentos distintos
    (p. ej. SCPM vs ANEXO 23, dos versiones de PEP TEDESOFT), sin afectar el
    solapamiento legítimo entre chunks consecutivos del mismo PDF.
    """
    if len(chunks) <= 1:
        return chunks
    vistos_hash: set[str] = set()
    # Índice invertido de shingles de 6 palabras para encontrar candidatos en O(N)
    shingle_idx: dict[str, list[int]] = {}
    kept: list[dict] = []
    kept_sets: list[set[str]] = []

    for c in chunks:
        toks = _tokens_dedup(c.get("text", ""))
        if not toks:
            continue
        h = hashlib.sha1(" ".join(toks).encode("utf-8")).hexdigest()
        if h in vistos_hash:
            continue

        tset = set(toks)
        shingles = set()
        if len(toks) >= 6:
            step = max(1, (len(toks) - 6) // 8)
            for pos in range(0, len(toks) - 5, step):
                shingles.add(" ".join(toks[pos : pos + 6]))
                if len(shingles) >= 10:
                    break

        candidatos: set[int] = set()
        for sh in shingles:
            for ki in shingle_idx.get(sh, ()):
                candidatos.add(ki)

        es_dup = False
        src = c.get("archivo") or c.get("source") or ""
        for ki in candidatos:
            prev = kept[ki]
            prev_src = prev.get("archivo") or prev.get("source") or ""
            pset = kept_sets[ki]
            inter = len(tset & pset)
            union = max(1, len(tset | pset))
            jacc = inter / union
            contain = inter / max(1, min(len(tset), len(pset)))
            if src != prev_src:
                if jacc >= umbral_cross_doc or (contain >= 0.88 and len(toks) >= 25):
                    es_dup = True
                    break
            else:
                if jacc >= 0.96:
                    es_dup = True
                    break
        if es_dup:
            continue

        idx_new = len(kept)
        vistos_hash.add(h)
        kept.append(c)
        kept_sets.append(tset)
        for sh in shingles:
            shingle_idx.setdefault(sh, []).append(idx_new)

    for i, c in enumerate(kept):
        c["id"] = i
    return kept


def segmentar_documentos(docs: list[dict], chunk_size: int, overlap: int, deduplicar: bool = True) -> list[dict]:
    """Segmenta cada documento preservando páginas, programas y tablas Markdown, y deduplica."""
    todos = []
    for d in docs:
        source = d.get("archivo") or d.get("source", "")
        programa = d.get("programa") or inferir_programa(source)
        if d.get("pages"):
            unidades = []
            for pg in d["pages"]:
                unidades.extend(_unidades_de_texto(pg.get("text", ""), page_num=pg.get("page")))
            todos.extend(_segmentar_unidades(unidades, chunk_size, overlap, source=source, programa=programa))
        else:
            todos.extend(segmentar(d.get("text", ""), chunk_size, overlap, source=source, programa=programa))
    if deduplicar:
        todos = deduplicar_chunks(todos)
    else:
        for i, c in enumerate(todos):
            c["id"] = i
    return todos


def _dividir_bloque_largo(texto: str, max_words: int, page_num: int | None, source: str, programa: str) -> list[dict]:
    """Divide bloques extensos sin cortar tablas Markdown ni frases a mitad de palabra."""
    if len(texto.split()) <= max_words:
        pag = str(page_num) if page_num is not None else ""
        return [{
            "id": 0,
            "text": texto.strip(),
            "source": source,
            "archivo": source,
            "pagina": pag,
            "programa": programa,
            "n_words": len(texto.split()),
            "modo": "parrafo",
        }]
    if texto.lstrip().startswith("|"):
        chunks = segmentar(texto, max_words, 0, source=source, programa=programa, pagina=str(page_num or ""))
        for c in chunks:
            c["modo"] = "parrafo"
        return chunks
    # Dividir por párrafos / títulos / oraciones
    oraciones = re.split(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ0-9])|\n+", texto)
    out = []
    buf: list[str] = []
    buf_w = 0
    for s in oraciones:
        s = s.strip()
        if not s:
            continue
        sw = len(s.split())
        if buf and buf_w + sw > max_words:
            txt = " ".join(buf).strip()
            out.append({
                "id": 0, "text": txt, "source": source, "archivo": source,
                "pagina": str(page_num) if page_num is not None else "",
                "programa": programa, "n_words": len(txt.split()), "modo": "parrafo",
            })
            buf, buf_w = [s], sw
        elif sw > max_words:
            if buf:
                txt = " ".join(buf).strip()
                out.append({
                    "id": 0, "text": txt, "source": source, "archivo": source,
                    "pagina": str(page_num) if page_num is not None else "",
                    "programa": programa, "n_words": len(txt.split()), "modo": "parrafo",
                })
                buf, buf_w = [], 0
            for c in segmentar(s, max_words, 0, source=source, programa=programa, pagina=str(page_num or "")):
                c["modo"] = "parrafo"
                out.append(c)
        else:
            buf.append(s)
            buf_w += sw
    if buf:
        txt = " ".join(buf).strip()
        out.append({
            "id": 0, "text": txt, "source": source, "archivo": source,
            "pagina": str(page_num) if page_num is not None else "",
            "programa": programa, "n_words": len(txt.split()), "modo": "parrafo",
        })
    return out


def segmentar_parrafos(docs: list[dict], max_words: int = 1200, deduplicar: bool = True) -> list[dict]:
    """
    Segmentación por párrafos y bloques estructurales (PyMuPDF blocks + tablas Markdown),
    fusionando encabezados/títulos cortos (<35 palabras) con el bloque o tabla contigua
    y dividiendo por oraciones si un bloque supera max_words.
    """
    chunks = []
    for d in docs:
        source = d.get("archivo") or d.get("source", "")
        programa = d.get("programa") or inferir_programa(source)
        # Construir secuencia de bloques con número de página
        bloques: list[tuple[int | None, str, str]] = []
        if d.get("pages"):
            for pg in d["pages"]:
                pno = pg.get("page")
                for blk in pg.get("blocks") or []:
                    txt = (blk.get("text") or "").strip()
                    if txt:
                        bloques.append((pno, blk.get("kind", "text"), txt))
        else:
            raw = d.get("text", "")
            partes = re.split(r"\n\s*\n", raw)
            if len(partes) <= 1 and len(raw.split()) > max_words:
                partes = re.split(r"\n(?=(?:Factor|Caracter[ií]stica|Tabla|Figura|Cap[ií]tulo|\d+\.)\s)|(?<=[.!?])\n+", raw)
            for p_txt in partes:
                p_txt = p_txt.strip()
                if p_txt:
                    kind = "table" if p_txt.startswith("|") else "text"
                    bloques.append((None, kind, p_txt))

        # Agrupar títulos/bloques cortos con el bloque o tabla siguiente sin exceder max_words
        acc_texts: list[str] = []
        acc_pages: list[int] = []
        acc_words = 0

        def _flush():
            nonlocal acc_texts, acc_pages, acc_words
            if not acc_texts:
                return
            joined = "\n\n".join(acc_texts).strip()
            pmin = min(acc_pages) if acc_pages else None
            pmax = max(acc_pages) if acc_pages else None
            pag_str = "" if pmin is None else (str(pmin) if pmin == pmax else f"{pmin}-{pmax}")
            if len(joined.split()) >= 15 or "| ---" in joined:
                if len(joined.split()) <= max_words:
                    chunks.append({
                        "id": 0, "text": joined, "source": source, "archivo": source,
                        "pagina": pag_str, "programa": programa,
                        "n_words": len(joined.split()), "modo": "parrafo",
                    })
                else:
                    for sub in _dividir_bloque_largo(joined, max_words, pmin, source, programa):
                        if pag_str:
                            sub["pagina"] = pag_str
                        chunks.append(sub)
            acc_texts, acc_pages, acc_words = [], [], 0

        for pno, kind, txt in bloques:
            w = len(txt.split())
            es_titulo = kind == "text" and (w < 35 or bool(_RE_ENCABEZADO_BLOQUE.match(txt)))
            if acc_texts and (acc_words + w > max_words) and not (acc_words < 35 and kind == "table"):
                _flush()
            acc_texts.append(txt)
            if pno is not None:
                acc_pages.append(pno)
            acc_words += w
            # Si ya formamos un bloque sustancial (o una tabla completa) que no es un título suelto, cerrar
            if not es_titulo and acc_words >= min(120, max_words):
                _flush()
        _flush()

    if deduplicar:
        chunks = deduplicar_chunks(chunks)
    else:
        for i, c in enumerate(chunks):
            c["id"] = i
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# PASO 2 — EMBEDDER (subventanas sin truncamiento, VRAM controlada y TF-IDF ES)
# ─────────────────────────────────────────────────────────────────────────────
_STOPWORDS_ES_BASE = frozenset({
    "a", "acá", "ahí", "al", "algo", "alguna", "algunas", "alguno", "algunos", "algún",
    "allá", "allí", "ante", "antes", "aquel", "aquella", "aquellas", "aquello", "aquellos",
    "aquí", "así", "aun", "aunque", "aún", "bajo", "bastante", "bien", "cabe", "cada",
    "casi", "como", "con", "contra", "cual", "cuales", "cualquier", "cuando", "cuanto",
    "cuál", "cuáles", "cuándo", "cuánto", "cómo", "de", "del", "demasiado", "demás",
    "desde", "donde", "dos", "durante", "dónde", "e", "el", "ella", "ellas", "ello",
    "ellos", "en", "encima", "entonces", "entre", "era", "erais", "eran", "eras", "eres",
    "es", "esa", "esas", "ese", "eso", "esos", "esta", "estaba", "estaban", "estado",
    "estamos", "estan", "estar", "estas", "este", "esto", "estos", "estoy", "estuvo",
    "está", "están", "etc", "fue", "fueron", "fui", "fuimos", "ha", "había", "habían",
    "hacer", "hacia", "han", "has", "hasta", "hay", "haya", "he", "hemos", "hubo", "la",
    "las", "le", "les", "lo", "los", "luego", "mas", "me", "mediante", "menos", "mi",
    "mientras", "mis", "misma", "mismas", "mismo", "mismos", "mucha", "muchas", "mucho",
    "muchos", "muy", "más", "mí", "mía", "mío", "nada", "ni", "ninguna", "ninguno",
    "ningún", "no", "nos", "nosotras", "nosotros", "nuestra", "nuestras", "nuestro",
    "nuestros", "o", "os", "otra", "otras", "otro", "otros", "para", "pero", "poca",
    "pocas", "poco", "pocos", "podemos", "poder", "podrá", "podrían", "por", "porque",
    "puede", "pueden", "pues", "que", "quien", "quienes", "quién", "quiénes", "qué",
    "se", "sea", "sean", "según", "ser", "será", "si", "sido", "siempre", "siendo",
    "sin", "sino", "sobre", "sois", "solamente", "solo", "somos", "son", "soy", "su",
    "sus", "suya", "suyas", "suyo", "suyos", "sí", "sólo", "tal", "tales", "también",
    "tampoco", "tan", "tanta", "tantas", "tanto", "tantos", "te", "tendrá", "tenemos",
    "tener", "tengo", "ti", "tiempo", "tiene", "tienen", "toda", "todas", "todavía",
    "todo", "todos", "tras", "tu", "tus", "tuya", "tuyo", "tú", "u", "un", "una",
    "unas", "uno", "unos", "usted", "ustedes", "va", "vamos", "van", "varias", "varios",
    "veces", "vez", "vosotras", "vosotros", "vuestra", "vuestro", "y", "ya", "yo", "él",
    "ésta", "éstas", "éste", "éstos",
})


def _obtener_stopwords_es() -> list[str]:
    """Usa stopwords en español de NLTK si ya están descargadas; si no, lista local curada."""
    sw = set(_STOPWORDS_ES_BASE)
    try:
        from nltk.corpus import stopwords
        sw.update(stopwords.words("spanish"))
    except Exception:
        pass
    return sorted(sw)


def _es_e5(embedder_name: str) -> bool:
    return "e5" in embedder_name.lower()


def _prefijar(textos: list[str], embedder_name: str, kind: str) -> list[str]:
    if not _es_e5(embedder_name):
        return textos
    pref = "query: " if kind == "query" else "passage: "
    return [pref + t for t in textos]


def _model_id(embedder_name: str) -> str | None:
    if embedder_name.startswith("Sentence-BERT"):
        return "sentence-transformers/all-MiniLM-L6-v2"
    if embedder_name.startswith("BGE-M3"):
        return "BAAI/bge-m3"
    if embedder_name.startswith("intfloat/") or embedder_name.startswith("sentence-transformers/"):
        return embedder_name
    return None


def _liberar_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_st_model(model_id: str):
    """Carga el encoder denso manteniendo como máximo 1 modelo en VRAM/RAM."""
    if model_id not in _ST_MODELS:
        if _ST_MODELS:
            _ST_MODELS.clear()
            _liberar_gpu()
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _ST_MODELS[model_id] = SentenceTransformer(model_id, device=device)
    return _ST_MODELS[model_id]


def _model_max_tokens(model) -> int:
    raw = getattr(model, "max_seq_length", None)
    if not raw:
        tok = getattr(model, "tokenizer", None)
        raw = getattr(tok, "model_max_length", 512) if tok is not None else 512
    try:
        val = int(raw)
    except Exception:
        val = 512
    # Algunos tokenizers reportan 1e30 como valor sentinela; acotamos a 8192
    if val <= 0 or val > 8192:
        val = 8192
    return val


def _encode_sin_truncamiento(model, textos: list[str], embedder_name: str, batch_size: int) -> np.ndarray:
    """
    Embebe cada chunk sin truncarlo silenciosamente:
    si un chunk supera `max_seq_length` del modelo, se divide en subventanas solapadas
    (stride ~75% de max_seq_length, conservando prefijo 'passage: ' en E5), se embebe
    cada subventana y se promedia ponderando por longitud de tokens + normalización L2.
    """
    pref = "passage: " if _es_e5(embedder_name) else ""
    max_len = _model_max_tokens(model)
    # Reserva de tokens especiales ([CLS]/[SEP] o <s>/</s>) y prefijo E5
    win_tokens = max(32, max_len - 8)
    stride = max(16, int(win_tokens * 0.75))
    tok = getattr(model, "tokenizer", None)

    if tok is None or max_len >= 8192:
        mat = model.encode(
            [pref + t for t in textos],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch_size,
        )
        return np.ascontiguousarray(mat, dtype="float32")

    # Tokenizar sin truncamiento para detectar qué chunks exceden max_seq_length
    import logging
    prev_level = logging.getLogger("transformers.tokenization_utils_base").level
    logging.getLogger("transformers.tokenization_utils_base").setLevel(logging.ERROR)
    try:
        enc = tok(textos, add_special_tokens=False, truncation=False, verbose=False)
        all_ids = enc["input_ids"]
    except Exception:
        all_ids = None
    finally:
        logging.getLogger("transformers.tokenization_utils_base").setLevel(prev_level)

    if all_ids is None:
        mat = model.encode(
            [pref + t for t in textos],
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=batch_size,
        )
        return np.ascontiguousarray(mat, dtype="float32")

    win_texts: list[str] = []
    win_owner: list[int] = []
    win_weights: list[float] = []
    hubo_split = False

    for i, ids in enumerate(all_ids):
        n_tok = len(ids)
        if n_tok <= win_tokens:
            win_texts.append(pref + textos[i])
            win_owner.append(i)
            win_weights.append(float(max(1, n_tok)))
        else:
            hubo_split = True
            pos = 0
            while pos < n_tok:
                sub = ids[pos : pos + win_tokens]
                if not sub:
                    break
                sub_txt = tok.decode(sub, skip_special_tokens=True).strip()
                if sub_txt:
                    win_texts.append(pref + sub_txt)
                    win_owner.append(i)
                    win_weights.append(float(len(sub)))
                if pos + win_tokens >= n_tok:
                    break
                pos += stride

    win_vecs = model.encode(
        win_texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=batch_size,
    )
    win_vecs = np.ascontiguousarray(win_vecs, dtype="float32")
    if not hubo_split:
        return win_vecs

    dim = win_vecs.shape[1]
    out = np.zeros((len(textos), dim), dtype="float32")
    wsum = np.zeros((len(textos), 1), dtype="float32")
    for vec, owner, w in zip(win_vecs, win_owner, win_weights):
        out[owner] += vec * w
        wsum[owner, 0] += w
    wsum = np.clip(wsum, 1e-12, None)
    out /= wsum
    return l2norm(out)


class TfidfEmbedder:
    """TF-IDF para español (stopwords ES, sublinear_tf, bigramas) → TruncatedSVD disperso → L2."""

    def __init__(self, n_components: int = 384, seed: int = 42):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(
            max_features=12000,
            stop_words=_obtener_stopwords_es(),
            sublinear_tf=True,
            ngram_range=(1, 2),
        )
        self.n_components = n_components
        self.seed = seed
        self.svd = None

    def fit_transform(self, textos: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        mat = self.vec.fit_transform(textos)  # CSR dispersa (sin .toarray())
        max_n = min(self.n_components, mat.shape[0] - 1, mat.shape[1] - 1)
        if max_n < 2:
            self.svd = None
            return l2norm(mat.toarray().astype("float32"))
        self.svd = TruncatedSVD(n_components=max_n, random_state=self.seed)
        return l2norm(self.svd.fit_transform(mat).astype("float32"))

    def transform(self, textos: list[str]) -> np.ndarray:
        q = self.vec.transform(textos)
        if self.svd is None:
            return l2norm(q.toarray().astype("float32"))
        return l2norm(self.svd.transform(q).astype("float32"))


def embed_corpus(textos: list[str], embedder_name: str, seed: int = 42):
    """
    Genera la matriz de embeddings del corpus sin truncamiento silencioso.
    Devuelve (matrix_np, modelo).
    """
    if not textos:
        raise ValueError("No hay textos para embeber.")

    if embedder_name.startswith("TF-IDF"):
        modelo = TfidfEmbedder(seed=seed)
        mat = modelo.fit_transform(textos)
        return mat, modelo

    model_id = _model_id(embedder_name)
    if model_id is None:
        raise ValueError(f"Embedder no reconocido: {embedder_name}")
    model = get_st_model(model_id)
    batch = 16 if "bge-m3" in model_id.lower() or "e5-large" in model_id.lower() else 64
    mat = _encode_sin_truncamiento(model, textos, embedder_name, batch_size=batch)
    return mat, model


def embed_query(query: str, embedder_name: str, modelo) -> np.ndarray:
    """Embebe una consulta con el mismo embedder que el corpus."""
    if embedder_name.startswith("TF-IDF"):
        return modelo.transform([query])
    v = modelo.encode(
        _prefijar([query], embedder_name, "query"),
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.ascontiguousarray(v, dtype="float32")


# ─────────────────────────────────────────────────────────────────────────────
# PASO 3 — ÍNDICE: FAISS, ChromaDB o Qdrant
# ─────────────────────────────────────────────────────────────────────────────
FAISS_BACKEND = "faiss"


class _NumpyFlatIP:
    """Búsqueda exacta por producto interno. Misma matemática que IndexFlatIP."""

    def __init__(self, dim: int):
        self.dim = dim
        self.xb = np.zeros((0, dim), dtype="float32")

    def add(self, matrix: np.ndarray):
        self.xb = np.ascontiguousarray(matrix, dtype="float32")

    def search(self, q_vec: np.ndarray, top_k: int):
        sims = np.asarray(q_vec, dtype="float32") @ self.xb.T
        k = min(top_k, sims.shape[1])
        idx = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        row = np.arange(sims.shape[0])[:, None]
        order = np.argsort(-sims[row, idx], axis=1)
        idx = idx[row, order]
        scores = sims[row, idx]
        return scores.astype("float32"), idx.astype("int64")


def build_faiss(matrix: np.ndarray):
    """Índice de producto interno exacto (cosine si los vectores están normalizados)."""
    global FAISS_BACKEND
    matrix = np.ascontiguousarray(matrix, dtype="float32")
    try:
        import faiss
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        FAISS_BACKEND = "faiss"
        return index
    except Exception as e:
        # En este equipo Windows bloquea la DLL de faiss-cpu (Control de aplicaciones).
        FAISS_BACKEND = f"numpy:{type(e).__name__}"
        index = _NumpyFlatIP(matrix.shape[1])
        index.add(matrix)
        return index


def search_faiss(index, q_vec, top_k: int):
    scores, ids = index.search(q_vec, top_k)
    return scores[0], ids[0]


def build_chroma(chunks: list[dict], matrix: np.ndarray):
    """Colección ChromaDB en memoria con embeddings precalculados y metadatos enriquecidos."""
    import chromadb
    client = chromadb.Client()
    nombre = f"rag_{uuid.uuid4().hex[:10]}"
    col = client.create_collection(nombre, metadata={"hnsw:space": "cosine"})
    # Chroma exige ids únicos; se suben por lotes
    bs = 256
    for i in range(0, len(chunks), bs):
        sl = slice(i, i + bs)
        col.add(
            ids=[str(c["id"]) for c in chunks[sl]],
            embeddings=matrix[sl].tolist(),
            documents=[c["text"] for c in chunks[sl]],
            metadatas=[{
                "source": c.get("source", ""),
                "archivo": c.get("archivo", c.get("source", "")),
                "pagina": str(c.get("pagina", "")),
                "programa": c.get("programa", ""),
                "n_words": int(c.get("n_words", 0)),
            } for c in chunks[sl]],
        )
    return col


def search_chroma(col, q_vec, top_k: int):
    res = col.query(query_embeddings=q_vec.tolist(), n_results=min(top_k, col.count()))
    docs = res["documents"][0]
    dists = res["distances"][0]
    ids = res["ids"][0]
    metas = (res.get("metadatas") or [[]])[0]
    scores = [1 - d for d in dists]
    return scores, ids, docs, metas


def _qdrant_client(motor: str):
    from qdrant_client import QdrantClient
    if motor.startswith("Qdrant (Cloud)"):
        url, key = env("QDRANT_URL"), env("QDRANT_API_KEY")
        if not url or not key:
            raise RuntimeError("Qdrant Cloud: faltan QDRANT_URL o QDRANT_API_KEY en .env")
        return QdrantClient(url=url, api_key=key, timeout=90), "taller2_eisc"
    return QdrantClient(":memory:"), f"taller2_{uuid.uuid4().hex[:8]}"


def build_qdrant(chunks: list[dict], matrix: np.ndarray, motor: str):
    """
    Sube los vectores del corpus a Qdrant (memoria local o Cloud).
    El vector de la consulta se envía en la búsqueda y, además, se guarda
    en la colección taller2_queries_{dim} cuando el motor es Cloud.
    """
    from qdrant_client.models import Distance, VectorParams, PointStruct
    client, nombre = _qdrant_client(motor)
    dim = int(matrix.shape[1])
    if client.collection_exists(nombre):
        client.delete_collection(nombre)
    client.create_collection(
        collection_name=nombre,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )
    bs = 128
    for i in range(0, len(chunks), bs):
        pts = []
        for j, c in enumerate(chunks[i : i + bs]):
            pts.append(PointStruct(
                id=int(c["id"]),
                vector=matrix[i + j].tolist(),
                payload={
                    "text": c["text"],
                    "source": c.get("source", ""),
                    "archivo": c.get("archivo", c.get("source", "")),
                    "pagina": str(c.get("pagina", "")),
                    "programa": c.get("programa", ""),
                    "n_words": int(c.get("n_words", 0)),
                    "role": "passage",
                },
            ))
        client.upsert(collection_name=nombre, points=pts)
    return {"client": client, "name": nombre, "dim": dim, "motor": motor}


def search_qdrant(bundle, q_vec, top_k: int):
    """Busca en Qdrant enviando el vector de la consulta (colección de queries por dimensión)."""
    from qdrant_client.models import PointStruct
    client, nombre = bundle["client"], bundle["name"]
    q = q_vec[0].tolist()
    if bundle["motor"].startswith("Qdrant (Cloud)"):
        # Colección separada por dimensión para evitar errores al cambiar de embedder.
        qname = f"taller2_queries_{bundle['dim']}"
        if not client.collection_exists(qname):
            from qdrant_client.models import Distance, VectorParams
            client.create_collection(
                collection_name=qname,
                vectors_config=VectorParams(size=bundle["dim"], distance=Distance.COSINE),
            )
        client.upsert(collection_name=qname, points=[PointStruct(
            id=int(time.time() * 1000) % 2_000_000_000,
            vector=q,
            payload={"role": "query", "ts": time.time()},
        )])
    if hasattr(client, "query_points"):
        res = client.query_points(collection_name=nombre, query=q, limit=top_k, with_payload=True)
        points = res.points
    else:
        points = client.search(collection_name=nombre, query_vector=q, limit=top_k, with_payload=True)
    scores, ids, docs, metas = [], [], [], []
    for p in points:
        payload = p.payload or {}
        scores.append(float(p.score))
        ids.append(payload.get("chunk_id", p.id))
        docs.append(payload.get("text", ""))
        metas.append({
            "source": payload.get("source", ""),
            "archivo": payload.get("archivo", payload.get("source", "")),
            "pagina": str(payload.get("pagina", "")),
            "programa": payload.get("programa", ""),
            "n_words": payload.get("n_words", 0),
        })
    return scores, ids, docs, metas


def indexar(chunks: list[dict], embedder_name: str, motor: str, seed: int = 42) -> dict:
    """Embebe e indexa. Devuelve el paquete que luego usa `recuperar`."""
    t0 = time.perf_counter()
    textos = [c["text"] for c in chunks]
    matrix, modelo = embed_corpus(textos, embedder_name, seed=seed)
    t_embed = time.perf_counter() - t0
    t1 = time.perf_counter()
    if motor.startswith("FAISS"):
        index = build_faiss(matrix)
    elif motor.startswith("Chroma"):
        index = build_chroma(chunks, matrix)
    elif motor.startswith("Qdrant"):
        index = build_qdrant(chunks, matrix, motor)
    else:
        raise ValueError(f"Motor no reconocido: {motor}")
    t_index = time.perf_counter() - t1
    return {
        "index": index,
        "model": modelo,
        "matrix": matrix,
        "t_embed": t_embed,
        "t_index": t_index,
        "dim": int(matrix.shape[1]),
        "n_chunks": len(chunks),
        "motor": motor,
        "embedder": embedder_name,
    }


def recuperar(query: str, bundle: dict, chunks: list[dict], top_k: int) -> tuple[list[dict], float]:
    """Recupera top-k chunks con metadatos completos. Devuelve (hits, segundos)."""
    t0 = time.perf_counter()
    motor = bundle["motor"]
    q_vec = embed_query(query, bundle["embedder"], bundle["model"])
    top_k = max(1, min(int(top_k), len(chunks)))
    if motor.startswith("FAISS"):
        scores, ids = search_faiss(bundle["index"], q_vec, top_k)
        hits = []
        for s, i in zip(scores, ids):
            i = int(i)
            if i < 0 or i >= len(chunks):
                continue
            c = chunks[i]
            src = c.get("archivo") or c.get("source", "")
            hits.append({
                "id": c["id"],
                "text": c["text"],
                "score": float(s),
                "source": src,
                "archivo": src,
                "pagina": str(c.get("pagina", "")),
                "programa": c.get("programa") or inferir_programa(src),
                "n_words": c.get("n_words", 0),
            })
    else:
        if motor.startswith("Chroma"):
            scores, ids, docs, metas = search_chroma(bundle["index"], q_vec, top_k)
        else:
            scores, ids, docs, metas = search_qdrant(bundle["index"], q_vec, top_k)
        hits = []
        for s, i, doc, meta in zip(scores, ids, docs, metas):
            m = meta or {}
            src = m.get("archivo") or m.get("source", "")
            hits.append({
                "id": int(i) if str(i).isdigit() else i,
                "text": doc,
                "score": float(s),
                "source": src,
                "archivo": src,
                "pagina": str(m.get("pagina", "")),
                "programa": m.get("programa") or inferir_programa(src),
                "n_words": m.get("n_words", 0),
            })
    return hits, time.perf_counter() - t0


# ─────────────────────────────────────────────────────────────────────────────
# PASO 4 — GENERACIÓN
# ─────────────────────────────────────────────────────────────────────────────
def armar_prompt(query: str, hits: list[dict]) -> str:
    bloques = []
    for d in hits:
        archivo = d.get("archivo") or d.get("source") or "desconocido"
        programa = d.get("programa") or inferir_programa(archivo)
        pagina = d.get("pagina") or "s/p"
        bloques.append(
            f"[Fuente: {archivo} | Programa: {programa} | Pág. {pagina}] "
            f"(Chunk {d['id']} | sim={d['score']:.3f})\n{d['text']}"
        )
    contexto = "\n\n---\n\n".join(bloques)
    return (
        "Responde la siguiente pregunta en español usando ÚNICAMENTE el contexto dado.\n"
        "- Extrae cifras y porcentajes exactos de las tablas Markdown cuando existan.\n"
        "- Especifica el programa al que corresponde cada dato (priorizando Ingeniería de Sistemas / 7RAAC 2025 si la pregunta dice 'el programa').\n"
        "- Si el contexto contiene admitidos/graduados en tiempo estipulado (Tabla 6.1) y tasa de duración (Tabla 6.2), reporta ambos con claridad sin confundirlos.\n"
        "- Cita la fuente, página y chunk de donde tomaste la información. No inventes datos.\n\n"
        f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {query}\nRESPUESTA:"
    )


def _limpiar(raw: str) -> str:
    """Elimina bloques <think>...</think> completos y también bloques <think> truncados sin cerrar."""
    if not raw:
        return ""
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    clean = re.sub(r"<think>.*$", "", clean, flags=re.DOTALL | re.IGNORECASE)
    return clean.strip()


def _es_modelo_razonador(model_id: str) -> bool:
    low = (model_id or "").lower()
    return any(k in low for k in ("qwen3", "deepseek-r1", "-r1", "thinking", "/o1", "/o3"))


def _hf_local_disponible() -> bool:
    """True solo si hay GPU CUDA y transformers instalado para inferencia local real."""
    if importlib.util.find_spec("transformers") is None:
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def call_llm_hf(prompt: str, model_id: str, max_tok: int = 1100, system_msg: str | None = None) -> tuple[str, float]:
    """Inferencia local real con HuggingFace transformers (cuantización 4-bit si hay bitsandbytes)."""
    if not _hf_local_disponible():
        return "⚠️ HuggingFace local requiere GPU CUDA y la librería `transformers`.", 0.0
    t0 = time.perf_counter()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if model_id not in _HF_MODELS:
            if _HF_MODELS:
                _HF_MODELS.clear()
                _liberar_gpu()
            hf_tok = env("HF_TOKEN") or None
            tok = AutoTokenizer.from_pretrained(model_id, token=hf_tok)
            load_kw: dict = {"device_map": "auto", "token": hf_tok}
            if importlib.util.find_spec("bitsandbytes") is not None:
                from transformers import BitsAndBytesConfig
                load_kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            else:
                load_kw["torch_dtype"] = torch.float16
            mod = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
            _HF_MODELS[model_id] = (tok, mod)

        tok, mod = _HF_MODELS[model_id]
        sys_txt = SYSTEM_MSG if system_msg is None else system_msg
        messages = [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": prompt},
        ]
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            formatted = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            formatted = f"{sys_txt}\n\n{prompt}"
        enc = tok(formatted, return_tensors="pt").to(mod.device)
        with torch.no_grad():
            out = mod.generate(
                **enc,
                max_new_tokens=max_tok,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
        gen = out[0][enc["input_ids"].shape[1]:]
        clean = _limpiar(tok.decode(gen, skip_special_tokens=True))
        if not clean:
            return f"ERROR HuggingFace: respuesta vacía del modelo `{model_id}`.", time.perf_counter() - t0
        return clean, time.perf_counter() - t0
    except Exception as e:
        return f"ERROR HuggingFace ({model_id}): {type(e).__name__}: {e}", time.perf_counter() - t0


def call_llm_ollama(prompt: str, model_id: str, max_tok: int = 1100, system_msg: str | None = None) -> tuple[str, float]:
    from openai import OpenAI
    url = env("OLLAMA_URL", "http://localhost:11434")
    sys_txt = SYSTEM_MSG if system_msg is None else system_msg
    t0 = time.perf_counter()
    try:
        client = OpenAI(api_key="ollama", base_url=f"{url}/v1")
        messages = [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": prompt},
        ]
        extra_opts = [{"extra_body": {"think": False}}, {}] if _es_modelo_razonador(model_id) else [{}]
        last_finish = None
        for attempt_max in (max_tok, max(max_tok * 2, 1600)):
            resp = None
            for opt in extra_opts:
                try:
                    resp = client.chat.completions.create(
                        model=model_id,
                        messages=messages,
                        max_tokens=attempt_max,
                        temperature=temperature,
                        **opt,
                    )
                    break
                except Exception:
                    if opt:
                        continue
                    raise
            choice = resp.choices[0]
            last_finish = getattr(choice, "finish_reason", None)
            clean = _limpiar(choice.message.content or "")
            if clean:
                return clean, time.perf_counter() - t0
        return (
            f"ERROR Ollama: respuesta vacía de `{model_id}` (finish_reason={last_finish}).",
            time.perf_counter() - t0,
        )
    except Exception as e:
        return (
            f"⚠️ Ollama no responde en `{url}` para `{model_id}`. "
            f"La recuperación sigue disponible. Error: {type(e).__name__}: {e}"
        ), time.perf_counter() - t0


def call_llm_openrouter(
    prompt: str,
    model_id: str,
    max_tok: int = 1100,
    system_msg: str | None = None,
    temperature: float = 0.0,
) -> tuple[str, float]:
    from openai import OpenAI
    key = env("OPENROUTER_API_KEY")
    if not key:
        return "⚠️ Sin OPENROUTER_API_KEY: modo solo-recuperación (no se generó respuesta).", 0.0
    sys_txt = SYSTEM_MSG if system_msg is None else system_msg
    client = OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")
    messages = [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": prompt},
    ]
    t0 = time.perf_counter()
    # Para modelos razonadores (Qwen3/3.5, DeepSeek-R1), desactivar o excluir razonamiento oculto
    # con fallback limpio si el proveedor rechaza el parámetro extra_body.
    if _es_modelo_razonador(model_id):
        body_variants = [
            {"reasoning": {"effort": "none", "exclude": True}},
            {"reasoning": {"exclude": True}},
            None,
        ]
    else:
        body_variants = [None]

    try:
        last_finish = None
        for attempt_idx, attempt_max in enumerate((max_tok, max(max_tok * 2, 1600))):
            resp = None
            for body in body_variants:
                kw = dict(
                    model=model_id,
                    messages=messages,
                    max_tokens=attempt_max if body is not None else max(attempt_max, 1400),
                    temperature=temperature,
                    timeout=90,
                    extra_headers=OPENROUTER_HEADERS,
                )
                if body is not None:
                    kw["extra_body"] = body
                try:
                    resp = client.chat.completions.create(**kw)
                    break
                except Exception as inner_e:
                    msg = str(inner_e).lower()
                    if body is not None and any(k in msg for k in ("400", "422", "reasoning", "effort", "unsupported", "invalid", "bad request")):
                        continue
                    raise
            if resp is None or not getattr(resp, "choices", None):
                continue
            choice = resp.choices[0]
            last_finish = getattr(choice, "finish_reason", None)
            clean = _limpiar(choice.message.content or "")
            if clean:
                return clean, time.perf_counter() - t0
            # Si quedó vacío en el primer intento (p. ej. reasoning consumió max_tokens), reintenta una vez.
            if attempt_idx == 0:
                continue
        return (
            f"ERROR OpenRouter: respuesta vacía tras reintento (model={model_id}, finish_reason={last_finish}).",
            time.perf_counter() - t0,
        )
    except Exception as e:
        return f"ERROR OpenRouter: {type(e).__name__}: {e}", time.perf_counter() - t0


def call_llm(
    prompt: str,
    llm_key: str,
    max_tok: int = 1100,
    system_msg: str | None = None,
    temperature: float = 0.0,
) -> tuple[str, float]:
    cfg = LLM_OPCIONES[llm_key]
    if cfg["backend"] == "ollama":
        return call_llm_ollama(prompt, cfg["model"], max_tok, system_msg=system_msg)
    if cfg["backend"] == "hf":
        return call_llm_hf(prompt, cfg["model"], max_tok, system_msg=system_msg)
    return call_llm_openrouter(prompt, cfg["model"], max_tok, system_msg=system_msg, temperature=temperature)


def generar(query: str, hits: list[dict], llm_key: str, max_tok: int = 1100) -> tuple[str, float]:
    if not hits:
        return "⚠️ No hubo chunks recuperados; no se llama al LLM.", 0.0
    return call_llm(armar_prompt(query, hits), llm_key, max_tok=max_tok)


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS Y EVALUADOR AUTOMÁTICO (anti-índice y anti-negativas)
# ─────────────────────────────────────────────────────────────────────────────
_RE_PATRONES_NEGATIVA = re.compile(
    r"(?:"
    r"no\s+se\s+encuentra|"
    r"no\s+contiene|"
    r"no\s+proporciona|"
    r"no\s+menciona|"
    r"no\s+hay\s+informaci[oó]n|"
    r"no\s+dispone|"
    r"no\s+es\s+posible\s+(?:responder|reportar|determinar|calcular|extraer)|"
    r"no\s+puedo\s+responder|"
    r"no\s+se\s+encontr[oó]|"
    r"no\s+se\s+especifica|"
    r"no\s+incluye\s+informaci[oó]n|"
    r"no\s+aparece\s+en\s+el\s+contexto|"
    r"no\s+cuenta\s+con\s+informaci[oó]n"
    r")",
    re.IGNORECASE,
)


def es_chunk_indice(texto: str) -> bool:
    """
    Detecta chunks que son únicamente tablas de contenido / índices de tablas o figuras
    (puntos suspensivos '....' o listados consecutivos de 'Tabla X.Y' sin datos reales).
    """
    if not texto:
        return False
    # Si contiene una tabla Markdown de datos real, no es solo índice
    if "| ---" in texto:
        return False
    if len(re.findall(r"\.{4,}", texto)) >= 3:
        return True
    lineas_lista = re.findall(
        r"(?im)^\s*(?:tabla|figura|cuadro|gr[aá]fic[oa]|anexo)\s+\d+(?:\.\d+)*\b",
        texto,
    )
    if len(lineas_lista) >= 4:
        return True
    inicio = _norm_ascii_lower(texto[:220])
    if any(k in inicio for k in ("indice de tablas", "listado de tablas", "listado de figuras", "tabla de contenido")):
        if len(re.findall(r"\b(?:tabla|figura|factor)\s+\d+", _norm_ascii_lower(texto))) >= 3:
            return True
    return False


def _ancla_en_texto(ancla: str, texto: str) -> bool:
    """
    Coincidencia robusta de ancla factual:
    - Tolera separador decimal '.' o ',' en números (104.4 == 104,4).
    - Usa límites numéricos para evitar que '27' coincida dentro de '2711'.
    - Insensible a mayúsculas y tildes.
    """
    if not ancla or not texto:
        return False
    a_norm = _norm_ascii_lower(ancla)
    t_norm = _norm_ascii_lower(texto)
    # Anclas numéricas o porcentuales (p. ej. '27', '104.4%', '5.22', '7.65%')
    if re.fullmatch(r"\d+(?:[.,]\d+)?%?", a_norm):
        core = a_norm.rstrip("%")
        esc = re.escape(core).replace(r"\.", r"[.,]").replace(r"\,", r"[.,]")
        suffix = r"\s*%" if a_norm.endswith("%") else ""
        pat = rf"(?<!\d){esc}{suffix}(?!\d)"
        return bool(re.search(pat, t_norm))
    if len(a_norm) <= 5 and a_norm.isalnum():
        return bool(re.search(rf"\b{re.escape(a_norm)}\b", t_norm))
    return a_norm in t_norm


def _es_ancla_numerica(ancla: str) -> bool:
    return bool(re.search(r"\d", ancla or ""))


def cobertura_anclas(hits: list[dict], anclas: list[str], k: int) -> float | None:
    if not anclas:
        return None
    utiles = [h for h in hits[:k] if not es_chunk_indice(h.get("text", ""))]
    if not utiles:
        return 0.0
    blob = "\n".join(h["text"] for h in utiles)
    return sum(_ancla_en_texto(a, blob) for a in anclas) / len(anclas)


def hit_mrr(hits: list[dict], anclas: list[str], ks=(1, 3, 5)) -> dict:
    """
    Un chunk es relevante si NO es un índice/TOC y contiene suficientes anclas factuales
    (al menos 2 cuando hay >=3 anclas factuales, o todas si hay 1–2).
    """
    out = {f"hit@{k}": None for k in ks}
    out["mrr"] = None
    out["rank"] = None
    if not anclas:
        return out
    min_req = min(2, len(anclas)) if len(anclas) >= 3 else len(anclas)
    rank = None
    for i, h in enumerate(hits, start=1):
        text = h.get("text", "")
        if es_chunk_indice(text):
            continue
        matched = sum(_ancla_en_texto(a, text) for a in anclas)
        if matched >= min_req:
            rank = i
            break
    out["rank"] = rank
    out["mrr"] = (1.0 / rank) if rank else 0.0
    for k in ks:
        out[f"hit@{k}"] = 1.0 if rank is not None and rank <= k else 0.0
    return out


def jaccard_ids(ids_a: list, ids_b: list) -> float:
    a, b = set(map(str, ids_a)), set(map(str, ids_b))
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def es_respuesta_negativa(respuesta: str) -> bool:
    """Detecta si la respuesta afirma no encontrar / no contener el dato consultado."""
    if not respuesta:
        return True
    return bool(_RE_PATRONES_NEGATIVA.search(respuesta))


def calificar_por_anclas(respuesta: str, anclas: list[str]) -> int | None:
    """
    Calificación automática 1–3 por coincidencia con anclas factuales verificadas.
    - Si hay error, respuesta vacía o negativa ('no se encuentra', 'no contiene',
      'no proporciona', 'no menciona', 'no hay información', 'no dispone') sin
      aportar cifras factuales concretas (>=3 anclas), asigna automáticamente 1.
    - Para pools factuales (>=4 anclas): 0 -> 1, 1-2 -> 2, >=3 -> 3.
    - Para listas cortas (1-3 anclas): 0 -> 1, parcial -> 2, todas -> 3.
    """
    if not anclas:
        return None
    if not respuesta or not respuesta.strip():
        return 1
    if respuesta.startswith("⚠️") or respuesta.startswith("ERROR"):
        return 1
    matched = [a for a in anclas if _ancla_en_texto(a, respuesta)]
    n = len(matched)
    hay_numericas = any(_es_ancla_numerica(a) for a in anclas)
    n_num = sum(_es_ancla_numerica(a) for a in matched)
    if es_respuesta_negativa(respuesta):
        # Si afirma no tener el dato y no aporta evidencia factual rica (>=3 anclas / >=3 cifras), nota 1.
        if n < 3 or (hay_numericas and n_num < 3):
            return 1
    if n == 0:
        return 1
    if len(anclas) >= 4:
        if n >= 3 and (not hay_numericas or n_num >= 2):
            return 3
        return 2
    if n < len(anclas):
        return 2
    return 3


def cargar_gold() -> dict:
    if GOLD_PATH.exists():
        return json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# INTERFAZ STREAMLIT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    import streamlit as st
    import torch

    st.set_page_config(page_title="RAG Básico · Ejercicio PLN", page_icon="🧪", layout="wide")
    st.title("🧪 RAG Básico — Ejercicio PLN")
    st.caption("Segmentación, embedder, FAISS / ChromaDB / Qdrant · EISC Univalle")

    openrouter_key = env("OPENROUTER_API_KEY")
    qdrant_cloud = bool(env("QDRANT_URL") and env("QDRANT_API_KEY"))
    hf_ok = _hf_local_disponible()

    with st.expander("📖 ¿Qué debes explorar?", expanded=False):
        st.markdown("""
        | Componente | ¿Qué cambia? |
        |---|---|
        | **Chunk size / overlap** | Granularidad del contexto (de ≤50 a 1200 palabras, preservando tablas Markdown) |
        | **Embedder** | TF-IDF (ES), MiniLM, BGE-M3 y tres modelos multilingües sin truncamiento |
        | **Motor** | FAISS (exacto), ChromaDB (HNSW) y Qdrant (local o Cloud) |
        | **LLM** | OpenRouter, Ollama o HuggingFace local (si hay GPU CUDA). Sin clave, queda la recuperación. |
        """)

    st.sidebar.markdown("## ⚙️ Parámetros del experimento")
    st.sidebar.markdown("### 1️⃣ Segmentación")
    chunk_default = int(os.getenv("RAG_CHUNK", "400"))
    chunk_size = st.sidebar.slider("Tamaño del chunk (palabras)", 50, 1200, min(1200, max(50, chunk_default)), step=50)
    ov_max = max(0, chunk_size // 2)
    ov_default = int(os.getenv("RAG_OVERLAP", "0"))
    overlap = st.sidebar.slider("Solapamiento (palabras)", 0, ov_max, min(ov_max, max(0, ov_default)), step=max(1, ov_max // 10 or 1))
    modo_seg = st.sidebar.radio("Modo de segmentación", ["Ventana de palabras", "Párrafos (iniciativa)"], index=0)

    st.sidebar.markdown("### 2️⃣ Embedder")
    emb_env = os.getenv("RAG_EMBEDDER", EMBEDDERS[1])
    emb_idx = EMBEDDERS.index(emb_env) if emb_env in EMBEDDERS else 1
    embedder_name = st.sidebar.selectbox("Modelo de embedding", EMBEDDERS, index=emb_idx)

    st.sidebar.markdown("### 3️⃣ Motor de búsqueda")
    motores = list(MOTORES)
    if not qdrant_cloud:
        motores = [m for m in motores if not m.startswith("Qdrant (Cloud)")]
        st.sidebar.warning("Sin QDRANT_URL/API_KEY: Qdrant Cloud oculto. Qdrant local sigue disponible.")
    mot_env = os.getenv("RAG_MOTOR", motores[0])
    mot_idx = motores.index(mot_env) if mot_env in motores else 0
    motor = st.sidebar.selectbox("Índice vectorial", motores, index=mot_idx)
    top_k = st.sidebar.slider("Top-K chunks a recuperar", 1, 10, int(os.getenv("RAG_TOPK", "5")))

    st.sidebar.markdown("### 4️⃣ Modelo de generación (LLM)")
    opciones_llm = list(LLM_OPCIONES.keys())
    if not openrouter_key:
        opciones_llm = [k for k in opciones_llm if LLM_OPCIONES[k]["backend"] != "openrouter"]
        st.sidebar.warning("⚠️ Sin OPENROUTER_API_KEY — opciones ☁️ desactivadas. La app no se cae: puedes recuperar chunks u usar Ollama.")
    if not hf_ok:
        opciones_llm = [k for k in opciones_llm if LLM_OPCIONES[k]["backend"] != "hf"]
        st.sidebar.caption("🤗 HuggingFace local oculto (requiere GPU CUDA y `transformers`).")
    llm_env = os.getenv("RAG_LLM", "")
    llm_idx = opciones_llm.index(llm_env) if llm_env in opciones_llm else 0
    llm_key = st.sidebar.selectbox("LLM para generación", opciones_llm, index=llm_idx)
    cfg_llm = LLM_OPCIONES[llm_key]
    if cfg_llm["backend"] == "ollama":
        st.sidebar.info(f"🦙 Ollama · `{env('OLLAMA_URL', 'http://localhost:11434')}` · `{cfg_llm['model']}`")
    elif cfg_llm["backend"] == "hf":
        st.sidebar.info(f"🤗 GPU local: {torch.cuda.get_device_name(0)} · `{cfg_llm['model']}`")
    else:
        st.sidebar.caption(f"☁️ `{cfg_llm['model']}`")
    max_tok = st.sidebar.slider("Max tokens respuesta LLM", 100, 1800, int(os.getenv("RAG_MAXTOK", "1100")), step=50)

    st.sidebar.markdown("### 📄 Corpus")
    fuente = st.sidebar.radio(
        "Fuente del corpus",
        ["Texto de ejemplo (built-in)", f"PDFs CNA ({PDF_DIR_DEFAULT})"],
        index=1 if os.getenv("RAG_SNAPSHOT") == "1" else 0,
    )

    st.markdown("---")
    for k_init, v_init in (
        ("index_built", False),
        ("params_snap", {}),
        ("snapshot_asked", False),
        ("last_query", ""),
        ("last_hits", []),
        ("last_answer", ""),
        ("last_lat", 0.0),
        ("last_t_ret", 0.0),
        ("last_llm_model", ""),
        ("last_calif_guardada", ""),
    ):
        if k_init not in st.session_state:
            st.session_state[k_init] = v_init

    auto = os.getenv("RAG_SNAPSHOT") == "1"
    build_btn = st.button("🔨 Construir índice", type="primary")
    # Modo captura: construir solo la primera vez (evita bucle infinito de reruns).
    if auto and not st.session_state.index_built:
        build_btn = True

    params_actuales = dict(chunk_size=chunk_size, overlap=overlap, embedder=embedder_name, motor=motor, modo=modo_seg, fuente=fuente)
    debe = build_btn or (st.session_state.index_built and st.session_state.params_snap != params_actuales)

    if debe:
        with st.spinner("⚙️ Segmentando y construyendo índice…"):
            t0 = time.perf_counter()
            if fuente.startswith("PDFs"):
                docs = leer_pdfs(PDF_DIR_DEFAULT)
                if not docs:
                    st.error(f"No se encontraron PDFs en `{PDF_DIR_DEFAULT}`.")
                    st.stop()
            else:
                docs = [{"source": "texto_ejemplo", "archivo": "texto_ejemplo", "programa": "Ingeniería de Sistemas", "text": TEXTO_EJEMPLO}]
            if modo_seg.startswith("Párrafos"):
                chunks = segmentar_parrafos(docs, max_words=chunk_size)
            else:
                chunks = segmentar_documentos(docs, chunk_size, overlap)
            if not chunks:
                st.error("La segmentación no produjo chunks.")
                st.stop()
            try:
                bundle = indexar(chunks, embedder_name, motor)
            except Exception as e:
                st.error(f"No se pudo construir el índice ({motor}): {type(e).__name__}: {e}")
                st.stop()
            elapsed = time.perf_counter() - t0
        st.session_state.chunks = chunks
        st.session_state.bundle = bundle
        st.session_state.index_built = True
        st.session_state.params_snap = params_actuales
        st.session_state.last_query = ""
        st.session_state.last_hits = []
        st.session_state.last_answer = ""
        st.session_state.last_calif_guardada = ""
        st.success(
            f"✅ Índice construido en **{elapsed:.1f}s** — **{len(chunks)} chunks** · dim={bundle['dim']} · "
            f"embed={bundle['t_embed']:.1f}s · índice={bundle['t_index']:.1f}s · motor={motor.split('(')[0].strip()} · faiss_backend={FAISS_BACKEND}"
        )

    if not st.session_state.get("index_built"):
        st.info("👆 Ajusta los parámetros en el sidebar y presiona **Construir índice**.")
        return

    chunks = st.session_state.chunks
    bundle = st.session_state.bundle
    with st.expander(f"🔍 Vista previa de segmentación ({len(chunks)} chunks)", expanded=False):
        muestra = st.slider("Chunks a mostrar", 1, min(10, len(chunks)), min(3, len(chunks)))
        for c in chunks[:muestra]:
            pag_lbl = f" · pág. {c.get('pagina')}" if c.get("pagina") else ""
            st.markdown(f"**Chunk #{c['id']}** · {c.get('n_words', 0)} palabras · `{c.get('archivo', c.get('source', ''))}` ({c.get('programa', '')}{pag_lbl})")
            st.text(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))

    st.markdown("## 💬 Consulta")
    query_default = os.getenv("RAG_QUERY", "¿Cuál es la tasa de graduación del programa?")
    if auto:
        query = query_default
        st.text_input("Pregunta", value=query_default, disabled=True)
        st.markdown(f"> **Pregunta consultada:** {query_default}")
        ask = bool(query_default) and not st.session_state.get("snapshot_asked", False)
    else:
        query = st.text_input("Pregunta", value=st.session_state.get("last_query", ""), placeholder=query_default)
        ask = st.button("➤ Preguntar", type="primary")

    if ask and query and query.strip():
        q_clean = query.strip()
        hits, t_ret = recuperar(q_clean, bundle, chunks, top_k)
        answer, lat = generar(q_clean, hits, llm_key, max_tok=max_tok)
        st.session_state.last_query = q_clean
        st.session_state.last_hits = hits
        st.session_state.last_answer = answer
        st.session_state.last_lat = lat
        st.session_state.last_t_ret = t_ret
        st.session_state.last_llm_model = cfg_llm["model"]
        st.session_state.last_calif_guardada = ""
        st.session_state["calif"] = "(sin calificar)"
        if auto:
            st.session_state.snapshot_asked = True

    if st.session_state.get("last_query") and st.session_state.get("last_hits"):
        q_show = st.session_state.last_query
        hits = st.session_state.last_hits
        answer = st.session_state.last_answer
        lat = st.session_state.last_lat
        t_ret = st.session_state.last_t_ret

        st.markdown(f"### 📚 Chunks recuperados `({t_ret * 1000:.0f} ms)`")
        cols = st.columns(min(len(hits), 3))
        for i, d in enumerate(hits):
            with cols[i % 3]:
                marca = "🟢" if d["score"] > 0.7 else "🟡" if d["score"] > 0.4 else "🔴"
                pag_lbl = f" · pág. {d.get('pagina')}" if d.get("pagina") else ""
                prog_lbl = f" · _{d.get('programa', '')}_" if d.get("programa") else ""
                st.markdown(
                    f"**#{i+1}** {marca} `sim={d['score']:.3f}` · id `{d['id']}` · `{d.get('archivo', d.get('source', ''))}`{pag_lbl}{prog_lbl}"
                )
                st.text_area(f"chunk_{i}", value=d["text"][:600], height=160, disabled=True, label_visibility="collapsed")

        st.markdown("### 🤖 Respuesta generada")
        st.info(answer)
        c1, c2, c3 = st.columns(3)
        c1.metric("Latencia LLM (s)", f"{lat:.2f}")
        c2.metric("Latencia retrieval (ms)", f"{t_ret * 1000:.0f}")
        c3.metric("Chunks en índice", f"{len(chunks)}")
        st.caption(
            f"Embedder `{embedder_name}` · motor `{motor}` · chunk={chunk_size} overlap={overlap} · "
            f"top_k={top_k} · LLM `{st.session_state.get('last_llm_model', cfg_llm['model'])}`"
        )

        gold = cargar_gold()
        anclas = (gold.get(q_show) or {}).get("anclas") or []
        if anclas:
            mets = hit_mrr(hits, anclas)
            st.markdown("### 📐 Métricas de la iniciativa (anclas factuales verificadas)")
            st.write({
                "anclas": anclas,
                "hit@k": {k: mets[k] for k in mets if k.startswith("hit")},
                "mrr": mets["mrr"],
                "cobertura@k": cobertura_anclas(hits, anclas, top_k),
                "calificacion_auto": calificar_por_anclas(answer, anclas),
                "evidencia": (gold.get(q_show) or {}).get("evidencia", "")[:300],
            })

        st.markdown("### 🎓 Calificación opcional (1–3)")
        st.caption("1 = incorrecta o fuera de contexto · 2 = parcial · 3 = precisa y fundamentada. No se envía a ningún servidor.")
        cal = st.selectbox("Tu calificación", ["(sin calificar)", "1", "2", "3"], key="calif")
        firma_cal = f"{q_show}|{cal}|{chunk_size}|{overlap}|{embedder_name}|{motor}"
        if cal != "(sin calificar)":
            if st.session_state.get("last_calif_guardada") != firma_cal:
                dest = ROOT / "results" / "calificaciones_ui.csv"
                dest.parent.mkdir(parents=True, exist_ok=True)
                nuevo = not dest.exists()
                with dest.open("a", encoding="utf-8") as f:
                    if nuevo:
                        f.write("pregunta,calificacion,chunk,overlap,embedder,motor\n")
                    f.write(f"\"{q_show.replace(chr(34), '')}\",{cal},{chunk_size},{overlap},\"{embedder_name}\",\"{motor}\"\n")
                st.session_state.last_calif_guardada = firma_cal
            st.success(f"Calificación {cal} guardada en results/calificaciones_ui.csv")


if __name__ == "__main__":
    main()
