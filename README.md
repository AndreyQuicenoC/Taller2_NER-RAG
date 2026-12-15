# Taller 2 · NER y RAG

[![Python](https://img.shields.io/badge/python-3.12+-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Reconocimiento de entidades nombradas (CoNLL-2002 y texto clínico) y sistema RAG sobre los documentos de acreditación de la Escuela de Ingeniería de Sistemas y Computación (EISC), Universidad del Valle.

```mermaid
flowchart LR
    PDF[30 PDFs CNA] --> EXT[PyMuPDF tablas Markdown + bloques]
    EXT --> SEG[Segmentación + deduplicación]
    SEG --> EMB[TF-IDF ES o encoder denso sin truncamiento]
    EMB --> IDX[FAISS / ChromaDB / Qdrant]
    Q[Pregunta] --> IDX
    IDX --> LLM[OpenRouter / Ollama / HF local]
    LLM --> R[Respuesta + evaluación factual]
```

## Entregables

| Pieza | Ruta |
|---|---|
| App RAG (Streamlit + API) | `rag_app/rag_basico_ejercicio.py` |
| Barrido experimental y métricas | `rag_app/run_experiments.py`, `results/rag_experiments.csv` |
| Anclas factuales verificadas | `results/gold_verificado.json` |
| Notebooks NER (con salidas visibles) | `notebooks/01_ner_bilstm.ipynb`, `notebooks/02_ner_llm_finetuning.ipynb`, `notebooks/03_ner_prompt_engineering.ipynb` |
| Informe PDF y capturas | `entrega/informe.pdf`, `entrega/capturas/` |
| Paquete de entrega | `entrega/Taller2_NER-RAG.zip` (no versionado) |

## Ejecución local

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run rag_app/rag_basico_ejercicio.py
```

- Los PDF del CNA van en `rag_app/pdfs/` (o mediante `PDF_DIR` en `.env`, relativa a la raíz del repo).
- La extracción usa PyMuPDF página a página con detección de tablas (`find_tables`) serializadas a Markdown limpio, metadatos de archivo/página/programa y caché local en `results/corpus_cache.jsonl`.
- Los embedders densos (`all-MiniLM-L6-v2`, `BAAI/bge-m3`, `multilingual-e5-large`, `multilingual-e5-base`, `paraphrase-multilingual-mpnet-base-v2`) aplican subventanas solapadas con promedio ponderado y normalización L2 para evitar truncamiento silencioso en chunks largos; `TF-IDF` incorpora stopwords en español, bigramas, `sublinear_tf=True` y `TruncatedSVD(384)` sobre matriz dispersa.
- Sin `OPENROUTER_API_KEY`, la interfaz sigue operando en modo recuperación u Ollama local. Si en Windows el Control de aplicaciones bloquea la DLL de `faiss-cpu`, el motor FAISS aplica automáticamente producto interno exacto en NumPy (`_NumpyFlatIP`) y lo registra en `faiss_backend`.
- En Qdrant Cloud, los vectores de consulta se persisten por dimensión en `taller2_queries_{dim}`.

## Notebooks NER

1. `notebooks/01_ner_bilstm.ipynb`: BiLSTM base, BiLSTM+CRF+FastText (español) y BiLSTM+CRF+CharCNN+FastText sobre CoNLL-2002 (vocabulario sin fuga de `test`, preservación de mayúsculas en CharCNN y tokenización con puntuación).
2. `notebooks/02_ner_llm_finetuning.ipynb`: Fine-tuning de BETO y XLM-RoBERTa-Large en CoNLL-2002 (batch size 8, 16 y 32), contraste con `bert-base-cased` (~75% F1), inferencia directa desde Hugging Face Hub (`AndreyQuicenoC/BETO-bs32` y `AndreyQuicenoC/XLM-RoBERTa-Large-bs32`) sobre texto clínico completo y texto de la Federación Nacional de Cafeteros, y panel comparativo HTML/CSS. *(Nota: el material del taller no incluye `dataset-próstata-anotado-NER`, por lo que el fine-tuning supervisado clínico no se simula).*
3. `notebooks/03_ner_prompt_engineering.ipynb`: Extracción zero-shot sobre el texto clínico con Mistral-7B-Instruct-v0.2, Gemma-2-2B-it, Llama-3.2-3B-Instruct y DeepSeek-R1-Distill-Qwen-1.5B en 8-bit, más tabla comparativa frente a BETO y XLM-RoBERTa.

## Reproducción del flujo completo

1. `python scripts/phase2_preflight.py`
2. `python rag_app/run_experiments.py`
3. `python scripts/capture_screenshots.py`
4. Ejecutar los notebooks `notebooks/01..03*.ipynb`
5. `python scripts/build_report.py`
6. `python scripts/package_delivery.py`

El diseño factorial reducido del barrido RAG está documentado en `docs/diseno_experimental.md`.
