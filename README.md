# Taller 2 · NER y RAG

[![Python](https://img.shields.io/badge/python-3.12-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Reconocimiento de entidades (CoNLL-2002 y texto clínico) y un RAG sobre los PDF de acreditación de la EISC, Universidad del Valle.

```mermaid
flowchart LR
    PDF[PDF CNA] --> SEG[Segmentación]
    SEG --> EMB[TF-IDF o encoder]
    EMB --> IDX[FAISS / Chroma / Qdrant]
    Q[Pregunta] --> IDX
    IDX --> LLM[OpenRouter u Ollama]
    LLM --> R[Respuesta]
```

## Entregables

| Pieza | Dónde |
|---|---|
| App RAG | `rag_app/rag_basico_ejercicio.py` |
| Barrido y métricas | `rag_app/run_experiments.py`, `results/rag_experiments.csv` |
| Notebooks | `notebooks/01_ner_bilstm.ipynb`, `02_ner_llm_finetuning.ipynb`, `03_ner_prompt_engineering.ipynb` |
| Informe y capturas | `entrega/informe.pdf`, `entrega/capturas/` |
| Zip de aula | `entrega/Taller2_NER-RAG.zip` (no se versiona) |

## Local

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
streamlit run rag_app/rag_basico_ejercicio.py
```

Los PDF del CNA van en `rag_app/pdfs/` (o define `PDF_DIR` en `.env`, relativa a la raíz del repo). Sin `OPENROUTER_API_KEY` la app sigue en modo recuperación u Ollama. En este equipo la DLL de `faiss-cpu` la bloquea el Control de aplicaciones; el motor FAISS usa producto interno exacto en NumPy y lo anota en `faiss_backend`.

## Colab

Abrir el notebook, ejecutar la primera celda (`%pip`) y colocar `HF_TOKEN` en el entorno antes de descargar modelos con acceso restringido. Los resultados se escriben en `results/`.

## Fase 2

1. `python scripts/phase2_preflight.py`
2. `python rag_app/run_experiments.py`
3. `python scripts/capture_screenshots.py`
4. Ejecutar los notebooks (o sus copias `*_execute.ipynb`)
5. `python scripts/build_report.py`
6. `python scripts/package_delivery.py`

El diseño del barrido, más corto que el factorial completo y con más de cuatro configuraciones generadas, está en `docs/diseno_experimental.md`.
