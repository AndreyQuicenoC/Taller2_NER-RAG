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

import os, time, re, json, uuid, textwrap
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

# Modelos disponibles para generación (mismos ids del script base + los del taller)
LLM_OPCIONES = {
    "☁️ Llama-3.3-70B  (OpenRouter)": {"backend": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct"},
    "☁️ Qwen3-8B       (OpenRouter)": {"backend": "openrouter", "model": "qwen/qwen3-8b"},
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
SYSTEM_MSG = (
    "Eres un asistente académico de la EISC, Universidad del Valle. "
    "Responde SIEMPRE en español usando únicamente el contexto proporcionado. "
    "Si el contexto no contiene la respuesta, dilo claramente. "
    "No inventes cifras que no aparezcan en el contexto."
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
# PASO 1 — SEGMENTACIÓN
# ─────────────────────────────────────────────────────────────────────────────
def leer_pdfs(pdf_dir: str | Path) -> list[dict]:
    """Extrae texto de cada PDF. Devuelve [{'source', 'text'}]."""
    import fitz  # PyMuPDF
    pdf_dir = Path(pdf_dir)
    archivos = sorted(pdf_dir.glob("*.pdf")) if pdf_dir.exists() else []
    docs = []
    for p in archivos:
        partes = []
        doc = fitz.open(p)
        for page in doc:
            t = page.get_text() or ""
            if t.strip():
                partes.append(t)
        doc.close()
        texto = "\n".join(partes).strip()
        if texto:
            docs.append({"source": p.name, "text": texto})
    return docs


def segmentar(texto: str, chunk_size: int, overlap: int, source: str = "") -> list[dict]:
    """
    Divide el texto en chunks de `chunk_size` palabras con solapamiento.
    Retorna lista de {'id', 'text', 'source', 'n_words'}.
    El id se reasigna después si se concatenan varios documentos.
    """
    chunk_size = max(1, int(chunk_size))
    overlap = max(0, min(int(overlap), chunk_size - 1))
    palabras = texto.split()
    chunks = []
    paso = max(1, chunk_size - overlap)
    i, idx = 0, 0
    while i < len(palabras):
        frag = palabras[i : i + chunk_size]
        if not frag:
            break
        fragmento = " ".join(frag)
        chunks.append({
            "id": idx,
            "text": fragmento,
            "source": source,
            "n_words": len(frag),
        })
        if i + chunk_size >= len(palabras):
            break
        i += paso
        idx += 1
    return chunks


def segmentar_documentos(docs: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    """Segmenta cada documento y concatena, reindexando id de forma global."""
    todos = []
    for d in docs:
        todos.extend(segmentar(d.get("text", ""), chunk_size, overlap, source=d.get("source", "")))
    for i, c in enumerate(todos):
        c["id"] = i
    return todos


def segmentar_parrafos(docs: list[dict], max_words: int = 1200) -> list[dict]:
    """
    Iniciativa: segmentación por párrafo (bloques separados por línea en blanco),
    partiendo un párrafo solo si supera max_words.
    """
    chunks = []
    idx = 0
    for d in docs:
        bloques = re.split(r"\n\s*\n", d.get("text", ""))
        for b in bloques:
            palabras = b.split()
            if len(palabras) < 20:
                continue
            inicio = 0
            while inicio < len(palabras):
                frag = palabras[inicio : inicio + max_words]
                chunks.append({
                    "id": idx,
                    "text": " ".join(frag),
                    "source": d.get("source", ""),
                    "n_words": len(frag),
                    "modo": "parrafo",
                })
                idx += 1
                if inicio + max_words >= len(palabras):
                    break
                inicio += max_words
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# PASO 2 — EMBEDDER
# ─────────────────────────────────────────────────────────────────────────────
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


def get_st_model(model_id: str):
    if model_id not in _ST_MODELS:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _ST_MODELS[model_id] = SentenceTransformer(model_id, device=device)
    return _ST_MODELS[model_id]


class TfidfEmbedder:
    """Misma idea del script base: TF-IDF → TruncatedSVD, luego L2 para cosine."""

    def __init__(self, n_components: int = 128, seed: int = 42):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(max_features=8000)
        self.n_components = n_components
        self.seed = seed
        self.svd = None

    def fit_transform(self, textos: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        mat = self.vec.fit_transform(textos).toarray().astype("float32")
        n = min(self.n_components, mat.shape[0] - 1, mat.shape[1] - 1)
        n = max(2, n)
        self.svd = TruncatedSVD(n_components=n, random_state=self.seed)
        return l2norm(self.svd.fit_transform(mat).astype("float32"))

    def transform(self, textos: list[str]) -> np.ndarray:
        q = self.vec.transform(textos).toarray().astype("float32")
        return l2norm(self.svd.transform(q).astype("float32"))


def embed_corpus(textos: list[str], embedder_name: str, seed: int = 42):
    """
    Genera la matriz de embeddings del corpus.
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
    mat = model.encode(
        _prefijar(textos, embedder_name, "passage"),
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=batch,
    )
    return np.ascontiguousarray(mat, dtype="float32"), model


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
    """Colección ChromaDB en memoria con embeddings precalculados."""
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
            metadatas=[{"source": c.get("source", ""), "n_words": int(c.get("n_words", 0))} for c in chunks[sl]],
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
    en la colección taller2_queries cuando el motor es Cloud.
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
                    "n_words": int(c.get("n_words", 0)),
                    "role": "passage",
                },
            ))
        client.upsert(collection_name=nombre, points=pts)
    return {"client": client, "name": nombre, "dim": dim, "motor": motor}


def search_qdrant(bundle, q_vec, top_k: int):
    """Busca en Qdrant enviando el vector de la consulta (no solo un id local)."""
    from qdrant_client.models import PointStruct
    client, nombre = bundle["client"], bundle["name"]
    q = q_vec[0].tolist()
    if bundle["motor"].startswith("Qdrant (Cloud)"):
        # El vector del query también se sube, en una colección aparte para no contaminar el índice.
        qname = "taller2_queries"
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
        metas.append({"source": payload.get("source", ""), "n_words": payload.get("n_words", 0)})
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
    """Recupera top-k chunks. Devuelve (hits, segundos)."""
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
            hits.append({
                "id": c["id"], "text": c["text"], "score": float(s),
                "source": c.get("source", ""), "n_words": c.get("n_words", 0),
            })
    else:
        if motor.startswith("Chroma"):
            scores, ids, docs, metas = search_chroma(bundle["index"], q_vec, top_k)
        else:
            scores, ids, docs, metas = search_qdrant(bundle["index"], q_vec, top_k)
        hits = []
        for s, i, doc, meta in zip(scores, ids, docs, metas):
            hits.append({
                "id": int(i) if str(i).isdigit() else i,
                "text": doc,
                "score": float(s),
                "source": (meta or {}).get("source", ""),
                "n_words": (meta or {}).get("n_words", 0),
            })
    return hits, time.perf_counter() - t0


# ─────────────────────────────────────────────────────────────────────────────
# PASO 4 — GENERACIÓN
# ─────────────────────────────────────────────────────────────────────────────
def armar_prompt(query: str, hits: list[dict]) -> str:
    contexto = "\n\n---\n\n".join(
        f"[Chunk {d['id']} | fuente={d.get('source','')} | sim={d['score']:.3f}]\n{d['text']}"
        for d in hits
    )
    return (
        "Responde la siguiente pregunta usando ÚNICAMENTE el contexto dado.\n"
        "Si el dato no está en el contexto, dilo. No completes con conocimiento externo.\n"
        "Menciona de qué chunk(s) tomaste la información.\n\n"
        f"CONTEXTO:\n{contexto}\n\nPREGUNTA: {query}\nRESPUESTA:"
    )


def _limpiar(raw: str) -> str:
    clean = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.DOTALL).strip()
    return clean or (raw or "")


def call_llm_ollama(prompt: str, model_id: str, max_tok: int = 500) -> tuple[str, float]:
    from openai import OpenAI
    url = env("OLLAMA_URL", "http://localhost:11434")
    t0 = time.perf_counter()
    try:
        client = OpenAI(api_key="ollama", base_url=f"{url}/v1")
        resp = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tok,
            temperature=0.0,
        )
        raw = resp.choices[0].message.content or ""
        return _limpiar(raw), time.perf_counter() - t0
    except Exception as e:
        return (
            f"⚠️ Ollama no responde en `{url}` para `{model_id}`. "
            f"La recuperación sigue disponible. Error: {type(e).__name__}: {e}"
        ), time.perf_counter() - t0


def call_llm_openrouter(prompt: str, model_id: str, max_tok: int = 500) -> tuple[str, float]:
    from openai import OpenAI
    key = env("OPENROUTER_API_KEY")
    if not key:
        return "⚠️ Sin OPENROUTER_API_KEY: modo solo-recuperación (no se generó respuesta).", 0.0
    client = OpenAI(api_key=key, base_url="https://openrouter.ai/api/v1")
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tok,
            temperature=0.0,
            timeout=90,
            extra_headers=OPENROUTER_HEADERS,
        )
        raw = resp.choices[0].message.content or ""
        return _limpiar(raw), time.perf_counter() - t0
    except Exception as e:
        return f"ERROR OpenRouter: {type(e).__name__}: {e}", time.perf_counter() - t0


def call_llm(prompt: str, llm_key: str, max_tok: int = 500) -> tuple[str, float]:
    cfg = LLM_OPCIONES[llm_key]
    if cfg["backend"] == "ollama":
        return call_llm_ollama(prompt, cfg["model"], max_tok)
    if cfg["backend"] == "hf":
        return (
            "⚠️ HuggingFace local está en la interfaz pero no se carga en el barrido "
            "automático (modelos de varios GB). Elige OpenRouter u Ollama.",
            0.0,
        )
    return call_llm_openrouter(prompt, cfg["model"], max_tok)


def generar(query: str, hits: list[dict], llm_key: str, max_tok: int = 400) -> tuple[str, float]:
    if not hits:
        return "⚠️ No hubo chunks recuperados; no se llama al LLM.", 0.0
    return call_llm(armar_prompt(query, hits), llm_key, max_tok=max_tok)


# ─────────────────────────────────────────────────────────────────────────────
# MÉTRICAS (iniciativa: hit@k, MRR, cobertura de anclas, solapamiento)
# ─────────────────────────────────────────────────────────────────────────────
def cobertura_anclas(hits: list[dict], anclas: list[str], k: int) -> float | None:
    if not anclas:
        return None
    blob = " ".join(h["text"].lower() for h in hits[:k])
    return sum(a.lower() in blob for a in anclas) / len(anclas)


def hit_mrr(hits: list[dict], anclas: list[str], ks=(1, 3, 5)) -> dict:
    """
    Un chunk es relevante si contiene todas las anclas (coincidencia literal).
    Si no hay anclas verificadas, las métricas quedan en null: no se estiman.
    """
    out = {f"hit@{k}": None for k in ks}
    out["mrr"] = None
    out["rank"] = None
    if not anclas:
        return out
    rank = None
    for i, h in enumerate(hits, start=1):
        text = h["text"].lower()
        if all(a.lower() in text for a in anclas):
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


def calificar_por_anclas(respuesta: str, anclas: list[str]) -> int | None:
    """
    Calificación automática 1–3 por coincidencia literal con anclas verificadas
    en el corpus. No sustituye una lectura humana: la columna manual queda vacía
    en el CSV para poder editarla.
    """
    if not anclas or not respuesta:
        return None
    if respuesta.startswith("⚠️") or respuesta.startswith("ERROR"):
        return 1
    low = respuesta.lower()
    n = sum(a.lower() in low for a in anclas)
    if n == 0:
        return 1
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

    with st.expander("📖 ¿Qué debes explorar?", expanded=False):
        st.markdown("""
        | Componente | ¿Qué cambia? |
        |---|---|
        | **Chunk size / overlap** | Granularidad del contexto (de ≤50 a 1200 palabras) |
        | **Embedder** | TF-IDF, MiniLM, BGE-M3 y tres modelos fuertes en español |
        | **Motor** | FAISS (exacto), ChromaDB (HNSW) y Qdrant (local o Cloud) |
        | **LLM** | OpenRouter, Ollama o HuggingFace. Sin clave, queda la recuperación. |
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
        st.sidebar.warning("Sin QDRANT_URL/API_KEY: Qdrant Cloud desactivado. Qdrant local sigue disponible.")
    mot_env = os.getenv("RAG_MOTOR", motores[0])
    mot_idx = motores.index(mot_env) if mot_env in motores else 0
    motor = st.sidebar.selectbox("Índice vectorial", motores, index=mot_idx)
    top_k = st.sidebar.slider("Top-K chunks a recuperar", 1, 10, int(os.getenv("RAG_TOPK", "3")))

    st.sidebar.markdown("### 4️⃣ Modelo de generación (LLM)")
    opciones_llm = list(LLM_OPCIONES.keys())
    if not openrouter_key:
        opciones_llm = [k for k in opciones_llm if "OpenRouter" not in k]
        st.sidebar.warning("⚠️ Sin OPENROUTER_API_KEY — opciones ☁️ desactivadas. La app no se cae: puedes recuperar chunks u usar Ollama.")
    llm_env = os.getenv("RAG_LLM", "")
    llm_idx = opciones_llm.index(llm_env) if llm_env in opciones_llm else 0
    llm_key = st.sidebar.selectbox("LLM para generación", opciones_llm, index=llm_idx)
    cfg_llm = LLM_OPCIONES[llm_key]
    if cfg_llm["backend"] == "ollama":
        st.sidebar.info(f"🦙 Ollama · `{env('OLLAMA_URL', 'http://localhost:11434')}` · `{cfg_llm['model']}`")
    elif cfg_llm["backend"] == "hf":
        if torch.cuda.is_available():
            st.sidebar.info(f"🤗 GPU: {torch.cuda.get_device_name(0)}")
        else:
            st.sidebar.info("🤗 Sin GPU: la inferencia HuggingFace local será muy lenta.")
    else:
        st.sidebar.caption(f"☁️ `{cfg_llm['model']}`")
    max_tok = st.sidebar.slider("Max tokens respuesta LLM", 100, 800, 400, step=50)

    st.sidebar.markdown("### 📄 Corpus")
    fuente = st.sidebar.radio(
        "Fuente del corpus",
        ["Texto de ejemplo (built-in)", f"PDFs CNA ({PDF_DIR_DEFAULT})"],
        index=1 if os.getenv("RAG_SNAPSHOT") == "1" else 0,
    )

    st.markdown("---")
    if "index_built" not in st.session_state:
        st.session_state.index_built = False
        st.session_state.params_snap = {}
        st.session_state.snapshot_asked = False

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
                docs = [{"source": "texto_ejemplo", "text": TEXTO_EJEMPLO}]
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
            st.markdown(f"**Chunk #{c['id']}** · {c.get('n_words', 0)} palabras · `{c.get('source', '')}`")
            st.text(c["text"][:400] + ("…" if len(c["text"]) > 400 else ""))

    st.markdown("## 💬 Consulta")
    query_default = os.getenv("RAG_QUERY", "¿Cuál es la tasa de graduación del programa?")
    if auto:
        query = query_default
        ask = bool(query_default) and not st.session_state.get("snapshot_asked", False)
    else:
        query = st.text_input("Pregunta", value="", placeholder=query_default)
        ask = st.button("➤ Preguntar", type="primary")

    if ask and query and query.strip():
        hits, t_ret = recuperar(query.strip(), bundle, chunks, top_k)
        st.markdown(f"### 📚 Chunks recuperados `({t_ret * 1000:.0f} ms)`")
        cols = st.columns(min(top_k, 3))
        for i, d in enumerate(hits):
            with cols[i % 3]:
                marca = "🟢" if d["score"] > 0.7 else "🟡" if d["score"] > 0.4 else "🔴"
                st.markdown(
                    f"**#{i+1}** {marca} `sim={d['score']:.3f}` · id `{d['id']}` · `{d.get('source','')}`"
                )
                st.text_area(f"chunk_{i}", value=d["text"][:500], height=160, disabled=True, label_visibility="collapsed")

        st.markdown("### 🤖 Respuesta generada")
        answer, lat = generar(query.strip(), hits, llm_key, max_tok=max_tok)
        st.info(answer)
        c1, c2, c3 = st.columns(3)
        c1.metric("Latencia LLM (s)", f"{lat:.2f}")
        c2.metric("Latencia retrieval (ms)", f"{t_ret * 1000:.0f}")
        c3.metric("Chunks en índice", f"{len(chunks)}")
        st.caption(f"Embedder `{embedder_name}` · motor `{motor}` · chunk={chunk_size} overlap={overlap} · top_k={top_k} · LLM `{cfg_llm['model']}`")
        if auto:
            st.session_state.snapshot_asked = True

        gold = cargar_gold()
        anclas = (gold.get(query.strip()) or {}).get("anclas") or []
        if anclas:
            mets = hit_mrr(hits, anclas)
            st.markdown("### 📐 Métricas de la iniciativa (anclas verificadas en el corpus)")
            st.write({
                "anclas": anclas,
                "hit@k": {k: mets[k] for k in mets if k.startswith("hit")},
                "mrr": mets["mrr"],
                "cobertura@k": cobertura_anclas(hits, anclas, top_k),
                "evidencia": (gold.get(query.strip()) or {}).get("evidencia", "")[:300],
            })

        st.markdown("### 🎓 Calificación opcional (1–3)")
        st.caption("1 = incorrecta o fuera de contexto · 2 = parcial · 3 = precisa y fundamentada. No se envía a ningún servidor.")
        cal = st.selectbox("Tu calificación", ["(sin calificar)", "1", "2", "3"], key="calif")
        if cal != "(sin calificar)":
            dest = ROOT / "results" / "calificaciones_ui.csv"
            dest.parent.mkdir(parents=True, exist_ok=True)
            nuevo = not dest.exists()
            with dest.open("a", encoding="utf-8") as f:
                if nuevo:
                    f.write("pregunta,calificacion,chunk,overlap,embedder,motor\n")
                f.write(f"\"{query.strip().replace(chr(34), '')}\",{cal},{chunk_size},{overlap},\"{embedder_name}\",\"{motor}\"\n")
            st.success(f"Calificación {cal} guardada en results/calificaciones_ui.csv")


if __name__ == "__main__":
    main()
