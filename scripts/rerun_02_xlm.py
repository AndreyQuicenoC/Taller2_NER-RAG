# -*- coding: utf-8 -*-
"""Re-ejecuta solo las 3 corridas XLM-RoBERTa-Large y actualiza results/02 + gráfica."""
from __future__ import annotations

import gc
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import nltk
import torch
from datasets import Dataset
from dotenv import load_dotenv
from seqeval.metrics import classification_report, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
load_dotenv(ROOT / ".env")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")

SEED = 42
EPOCHS = 6
LOTES = (8, 16, 32)
CHECKPOINT = "FacebookAI/xlm-roberta-large"
NOMBRE = "XLM-RoBERTa-Large"
JSON_PATH = ROOT / "results" / "02_ner_llm_finetuning.json"
HF_TOKEN = os.getenv("HF_TOKEN") or None

TEXTO_CLINICO = (
    "Paciente masculino de 72 años con antecedentes médicos de hipertensión arterial (HTA). "
    "Actualmente presenta un tumor prostático bilateral confirmado mediante biopsia. "
    "El diagnóstico histológico reveló un adenocarcinoma de próstata. El puntaje de Gleason reportado fue 3+3, "
    "lo que indica un cáncer de bajo grado. El PSA más alto registrado en la historia clínica fue de 9,9 ng/dL. "
    "La resonancia magnética no evidenció lesiones metastásicas ni afectación de la cápsula prostática. "
    "Las vesículas seminales se observaron normales en las imágenes por resonancia. "
    "No se detectaron adenopatías ni lesiones óseas sospechosas. La gammagrafía ósea fue negativa para metástasis. "
    "El cuadro clínico sugiere una neoplasia localizada de bajo riesgo."
)
TEXTO_CAFE = (
    "En el año de 1980 se creó la federación Nacional de cafeteros de Colombia es una entidad del estado "
    "creada en los años 70's. El primer presidente fue el Dr. Augusto Guerra y contó con el aval de la "
    "Asociación Colombiana de Aviación. En varias ciudades colombianas; Cali, Medellín y especialmente en "
    "Bogotá funcionan sus oficinas. Estas ciudades tuvieron el privilegio de emplear más de 1000 personas "
    "venidas del instituto colombiano del café"
)


def _json_safe(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    nltk.download("conll2002", quiet=True)
    label_names = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]
    label2id = {n: i for i, n in enumerate(label_names)}
    id2label = {i: n for n, i in label2id.items()}

    def toks(s):
        return [t for t, _, _ in s]

    def labs(s):
        return [l for _, _, l in s]

    raw = {
        "train": list(nltk.corpus.conll2002.iob_sents("esp.train")),
        "validation": list(nltk.corpus.conll2002.iob_sents("esp.testa")),
        "test": list(nltk.corpus.conll2002.iob_sents("esp.testb")),
    }

    def a_dataset(sents):
        return Dataset.from_dict({
            "tokens": [toks(s) for s in sents],
            "ner_tags": [[label2id[t] for t in labs(s)] for s in sents],
        })

    ds = {k: a_dataset(v) for k, v in raw.items()}

    def align_labels_with_tokens(labels, word_ids):
        new_labels, current = [], None
        for word_id in word_ids:
            if word_id is None:
                new_labels.append(-100)
            elif word_id != current:
                current = word_id
                new_labels.append(labels[word_id])
            else:
                label = labels[word_id]
                nombre = label_names[label]
                if nombre.startswith("B-"):
                    label = label2id.get("I-" + nombre[2:], label)
                new_labels.append(label)
        return new_labels

    def compute_metrics(eval_preds):
        logits, labels = eval_preds
        preds = np.argmax(logits, axis=-1)
        y_pred, y_true = [], []
        for p, l in zip(preds, labels):
            tp, tl = [], []
            for pi, li in zip(p, l):
                if li == -100:
                    continue
                tp.append(label_names[int(pi)])
                tl.append(label_names[int(li)])
            y_pred.append(tp)
            y_true.append(tl)
        return {
            "precision": float(precision_score(y_true, y_pred)),
            "recall": float(recall_score(y_true, y_pred)),
            "f1": float(f1_score(y_true, y_pred)),
        }

    salida = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    corridas = [c for c in salida.get("corridas", []) if c.get("nombre") == "BETO" and "f1" in c]
    limitaciones = list(salida.get("limitaciones", []))

    def tokenizar(tokenizer, split):
        def fn(examples):
            tok = tokenizer(
                examples["tokens"], truncation=True, is_split_into_words=True, max_length=128,
            )
            labs_out = []
            for i, labels in enumerate(examples["ner_tags"]):
                labs_out.append(align_labels_with_tokens(labels, tok.word_ids(batch_index=i)))
            tok["labels"] = labs_out
            return tok

        return split.map(fn, batched=True, remove_columns=split.column_names)

    def anotar(modelo, tokenizer, texto):
        palabras = texto.split()
        enc = tokenizer(
            palabras, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=128,
        )
        word_ids = enc.word_ids()
        enc = {k: v.to(modelo.device) for k, v in enc.items()}
        with torch.no_grad():
            pred = modelo(**enc).logits.argmax(-1)[0].tolist()
        vistos, pares = set(), []
        for i, wid in enumerate(word_ids):
            if wid is None or wid in vistos:
                continue
            vistos.add(wid)
            pares.append({"token": palabras[wid], "etiqueta": label_names[pred[i]]})
        return pares

    def publicar_en_hub(trainer, tokenizer, repo_slug: str) -> dict:
        try:
            from huggingface_hub import create_repo, whoami

            user = whoami(token=HF_TOKEN)["name"]
            repo_id = f"{user}/{repo_slug}"
            create_repo(repo_id, token=HF_TOKEN, exist_ok=True, repo_type="model")
            trainer.model.push_to_hub(repo_id, token=HF_TOKEN, commit_message=f"taller2 {repo_slug}")
            tokenizer.push_to_hub(repo_id, token=HF_TOKEN, commit_message=f"taller2 {repo_slug}")
            return {"hub": repo_id}
        except Exception as e:
            limitaciones.append(f"Hub {repo_slug}: {type(e).__name__}")
            return {"hub_error": f"{type(e).__name__}: {e}"}

    def entrenar(bs: int, qlora: bool = False):
        t0 = time.time()
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, add_prefix_space=True, token=HF_TOKEN)
        tok_ds = {k: tokenizar(tokenizer, ds[k]) for k in ds}
        out_dir = ROOT / "checkpoints" / f"{NOMBRE}-bs{bs}{'-qlora' if qlora else ''}"
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        modo = "qlora" if qlora else "full"
        if qlora:
            from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForTokenClassification.from_pretrained(
                CHECKPOINT,
                num_labels=len(label_names),
                id2label=id2label,
                label2id=label2id,
                quantization_config=bnb,
                device_map="auto",
                token=HF_TOKEN,
            )
            model = prepare_model_for_kbit_training(model)
            model = get_peft_model(
                model,
                LoraConfig(task_type=TaskType.TOKEN_CLS, r=16, lora_alpha=32, lora_dropout=0.1, bias="none"),
            )
        else:
            model = AutoModelForTokenClassification.from_pretrained(
                CHECKPOINT,
                num_labels=len(label_names),
                id2label=id2label,
                label2id=label2id,
                token=HF_TOKEN,
            )
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
        args = TrainingArguments(
            output_dir=str(out_dir),
            learning_rate=2e-5,
            per_device_train_batch_size=bs,
            per_device_eval_batch_size=max(1, min(bs, 16)),
            num_train_epochs=EPOCHS,
            weight_decay=0.01,
            fp16=torch.cuda.is_available(),
            eval_strategy="epoch",
            save_strategy="no",
            logging_steps=100,
            load_best_model_at_end=False,
            report_to="none",
            seed=SEED,
            dataloader_num_workers=0,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=tok_ds["train"],
            eval_dataset=tok_ds["validation"],
            data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
            processing_class=tokenizer,
            compute_metrics=compute_metrics,
        )
        trainer.train()
        pred = trainer.predict(tok_ds["test"])
        met = compute_metrics((pred.predictions, pred.label_ids))
        y_pred, y_true = [], []
        ids = np.argmax(pred.predictions, axis=-1)
        for p, l in zip(ids, pred.label_ids):
            tp, tl = [], []
            for pi, li in zip(p, l):
                if li == -100:
                    continue
                tp.append(label_names[int(pi)])
                tl.append(label_names[int(li)])
            y_pred.append(tp)
            y_true.append(tl)
        met["report"] = classification_report(y_true, y_pred)
        fila = {
            "nombre": NOMBRE,
            "checkpoint": CHECKPOINT,
            "batch_size": bs,
            "modo": modo,
            "precision": met["precision"],
            "recall": met["recall"],
            "f1": met["f1"],
            "report": met["report"],
            "segundos": round(time.time() - t0, 2),
            "log_history": trainer.state.log_history,
        }
        if bs == 32 and HF_TOKEN:
            fila.update(publicar_en_hub(trainer, tokenizer, "XLM-RoBERTa-Large-bs32"))
        fila["anotaciones"] = {
            "clinico": anotar(trainer.model, tokenizer, TEXTO_CLINICO),
            "cafeteros": anotar(trainer.model, tokenizer, TEXTO_CAFE),
        }
        del trainer, model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        shutil.rmtree(out_dir, ignore_errors=True)
        return fila

    for bs in LOTES:
        print(f"\n===== {NOMBRE} batch {bs} =====")
        try:
            fila = entrenar(bs, qlora=False)
        except RuntimeError as e:
            msg = str(e)
            if "out of memory" in msg.lower() or "CUDA" in msg:
                torch.cuda.empty_cache()
                limitaciones.append(f"{NOMBRE} batch {bs} OOM full; reintento QLoRA.")
                try:
                    fila = entrenar(bs, qlora=True)
                    fila["nota"] = "Reintento QLoRA tras OOM."
                except Exception as e2:
                    fila = {"nombre": NOMBRE, "batch_size": bs, "error": f"OOM y QLoRA falló: {type(e2).__name__}: {e2}"}
            else:
                fila = {"nombre": NOMBRE, "batch_size": bs, "error": f"{type(e).__name__}: {e}"}
        except Exception as e:
            fila = {"nombre": NOMBRE, "checkpoint": CHECKPOINT, "batch_size": bs, "error": f"{type(e).__name__}: {e}"}
        corridas.append(fila)
        salida["corridas"] = corridas
        salida["limitaciones"] = limitaciones
        JSON_PATH.write_text(json.dumps(salida, ensure_ascii=False, indent=2, default=_json_safe), encoding="utf-8")

    lineas = []
    for f in corridas:
        if "f1" in f:
            lineas.append(
                f"{f['nombre']} batch {f['batch_size']} ({f.get('modo')}): F1={f['f1']:.4f}, "
                f"P={f['precision']:.4f}, R={f['recall']:.4f}, {f['segundos']} s."
            )
        else:
            lineas.append(f"{f.get('nombre')} batch {f.get('batch_size')}: no terminó. {f.get('error')}")
    por_modelo = {}
    for f in corridas:
        if "f1" in f:
            por_modelo.setdefault(f["nombre"], []).append(f)
    for nombre, filas in por_modelo.items():
        mejor = max(filas, key=lambda x: x["f1"])
        peor = min(filas, key=lambda x: x["f1"])
        lineas.append(
            f"En {nombre}, el lote con mayor F1 fue {mejor['batch_size']} ({mejor['f1']:.4f}) "
            f"y el menor fue {peor['batch_size']} ({peor['f1']:.4f})."
        )
    lineas.append(
        "El texto clínico se anotó con etiquetas CoNLL porque no hubo finetuning de próstata. "
        "Esa anotación no es una métrica clínica."
    )
    salida["conclusiones"] = "\n".join(lineas)
    JSON_PATH.write_text(json.dumps(salida, ensure_ascii=False, indent=2, default=_json_safe), encoding="utf-8")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for nombre in ("BETO", NOMBRE):
        xs, ys = [], []
        for f in corridas:
            if f.get("nombre") == nombre and "f1" in f:
                xs.append(f["batch_size"])
                ys.append(f["f1"])
        if xs:
            ax.plot(xs, ys, marker="o", label=nombre)
    ax.set_xlabel("Batch size")
    ax.set_ylabel("F1 seqeval en esp.testb")
    ax.set_xticks([8, 16, 32])
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "02_ner_llm_f1.png", dpi=140)
    plt.close()
    print("OK", JSON_PATH, "corridas", len(corridas))


if __name__ == "__main__":
    main()