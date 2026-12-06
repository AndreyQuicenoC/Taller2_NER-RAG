# Diseño experimental del barrido RAG

El producto completo pedido por el taller es:

`4 tamaños de chunk × 2 overlaps × 6 embedders × 4 motores × ~40 preguntas`,
con generación en cada celda. Con BGE-M3 y e5-large sobre el corpus CNA
(~30 PDF) eso son cientos de índices densos y miles de llamadas al LLM.

El barrido de `rag_app/run_experiments.py` es un factorial reducido, en cuatro
bloques, y deja más de cuatro configuraciones completas (segmentar, embeber,
indexar, recuperar y generar):

| Bloque | Qué varía | Qué se mantiene | Generación |
|---|---|---|---|
| A | chunk 50/400/800/1200 y overlap 0 o la mitad | MiniLM + FAISS, top-5 | 4 combinaciones × pregunta fija y 3 de testeo |
| B | los 6 embedders | chunk 400, overlap 200, FAISS | pregunta fija en los 6; inglés en MiniLM, BGE-M3 y e5-large |
| C | FAISS, ChromaDB, Qdrant local y Qdrant Cloud | chunk 400, overlap 0, e5-base | pregunta fija |
| D | párrafos frente a ventana de palabras | MiniLM + FAISS | pregunta fija |

La recuperación del bloque A recorre todas las preguntas de
`preguntas_testeo.json`. Hit@k y MRR solo se calculan cuando la ancla aparece
de forma literal en el texto extraído de los PDF (`results/gold_verificado.json`).
Si la ancla no está, la métrica queda vacía: no se estima.

La calificación automática 1–3 es la coincidencia de esas anclas en la respuesta.
La columna `calificacion_manual` del CSV queda vacía para poder editarla.
Un juez LLM se aplica solo a la pregunta fija de hasta cuatro configuraciones
con respuesta real; el CSV guarda el número que devolvió el modelo.
