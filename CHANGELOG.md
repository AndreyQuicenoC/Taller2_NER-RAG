# Changelog

Formato basado en Keep a Changelog. El proyecto sigue versionado semántico.

## [1.0.0] - 2026-12-06

### Added
- Tres notebooks de NER (BiLSTM-CRF, finetuning BETO/XLM-RoBERTa, prompt engineering) y la app RAG extendida.
- Barrido headless, preflight, capturas, informe y empaquetado.
- Métricas hit@k / MRR, latencia por etapa, segmentación por párrafos y pregunta propia.

### Changed
- El enunciado interno pedía detección `IN_COLAB` y `get_secret`. La instrucción de entrega pide `%pip` al inicio de cada notebook, sin esa variable. Se sigue la instrucción de entrega.
- El taller pide el informe sin portada. La instrucción de entrega pide portada, índice, resumen e introducción. El PDF las incluye y el cuerpo sigue teniendo los resultados y las 10 preguntas.
- El taller menciona `DataCollatorWithPadding` o, si el docente lo usa, `DataCollatorForTokenClassification`. Los notebooks de `base/` usan `DataCollatorForTokenClassification`. Se replica ese recopilador.
- El taller nombra BETO cased (`dccuchile/bert-base-spanish-wwm-cased`). Un notebook de `base/` usa la variante uncased. Prevalece el taller.
- `transformers` 5.26 no importa en este equipo: Windows bloquea la DLL `kernels._rust`. Se fijó `transformers==4.46.3`, la línea que usan los notebooks del docente, junto con `sentence-transformers==3.3.1`.
- XLM-RoBERTa-Large en batch 32 no cabe en 12 GB con ajuste completo. Si el intento completo agota la memoria, el notebook pasa a QLoRA (como `base/Qlora_xlm_roberta_large_conll2002_16.ipynb`) y lo deja escrito en el JSON.
- El dataset anotado de próstata no está en el material. Ese entrenamiento no se simula.
- `faiss-cpu` importa y Windows bloquea `_swigfaiss.pyd` (Control de aplicaciones). El motor «FAISS (IndexFlatIP)» ejecuta la misma búsqueda exacta por producto interno en NumPy y el CSV guarda `faiss_backend`. ChromaDB y Qdrant sí cargan.
- El id `qwen/qwen3-8b` del script base no está en el catálogo OpenRouter de esta cuenta. El barrido y las capturas usan `qwen/qwen3.5-9b`, que sí responde en `/models`.

## [Unreleased]

### Fixed
- Serialización JSON en BiLSTM (`to_jsonable`); eliminado `finalize_01_json.py`.
- Hub: `publicar_en_hub` con `model.push_to_hub` / `tokenizer.push_to_hub` (sin `Trainer.push_to_hub`).
- Prompt/parser DeepSeek, plantilla Gemma 2 y comprobación HF en notebook 03.
- Preflight: versión `bitsandbytes`, CUDA/cuDNN y acceso a repos gated.
- Ejecución: `disable_tqdm`, limpieza de salidas widget en `_execute`; `sync_base_from_execute` y `validate_notebook_pairs`.
