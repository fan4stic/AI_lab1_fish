"""Воспроизводимое обучение и оценивание BERT-моделей (SciBERT / RuBERT) для BIO-NER."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Отключаем скачивание удалённых CUDA-ядер из HF Hub (предотвращает HTTP 429) и предупреждение о symlink на Windows
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from src.alignment import IGNORE_INDEX, align_labels, decode_to_char_spans
from src.metrics import (
    bootstrap_entity_ci,
    compute_confusion_and_boundary_errors,
    compute_entity_metrics,
    compute_token_accuracy,
)
from src.schema import BIO_LABELS, ENTITY_CLASSES, ID2LABEL, LABEL2ID


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class NERDataset(Dataset):
    """Набор данных с согласованием BIO-меток и подтокенов токенизатора BERT."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        max_length: int,
        subtoken_strategy: str = "consistent_i",
    ) -> None:
        self.records = list(records)
        self.encoded_items: List[Dict[str, Any]] = []

        for rec in self.records:
            enc = tokenizer(
                rec["tokens"],
                is_split_into_words=True,
                truncation=True,
                max_length=max_length,
                padding="max_length",
                return_attention_mask=True,
            )
            word_ids = enc.word_ids()
            aligned = align_labels(
                word_labels=rec["bio_tags"],
                word_ids=word_ids,
                label2id=LABEL2ID,
                subtoken_strategy=subtoken_strategy,
            )
            assert len(aligned) == len(enc["input_ids"]), (
                f"Длина меток ({len(aligned)}) != длине input_ids ({len(enc['input_ids'])})"
            )
            self.encoded_items.append(
                {
                    "input_ids": enc["input_ids"],
                    "attention_mask": enc["attention_mask"],
                    "labels": aligned,
                    "word_ids": word_ids,
                }
            )

    def __len__(self) -> int:
        return len(self.encoded_items)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.encoded_items[idx]
        return {
            "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(item["labels"], dtype=torch.long),
            "idx": idx,
        }


def inspect_tokenizer_on_russian(
    tokenizer: Any,
    records: Sequence[Dict[str, Any]],
    max_length: int,
) -> Dict[str, Any]:
    """Проверяет, как токенизатор разбивает русскоязычный корпус (доля [UNK] и подтокены)."""
    unk_id = tokenizer.unk_token_id
    total_subtokens = 0
    unk_count = 0
    total_words = 0
    truncated_docs = 0

    for rec in records:
        enc = tokenizer(
            rec["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
        )
        word_ids = enc.word_ids()
        input_ids = enc["input_ids"]
        valid_ids = [tid for tid, wid in zip(input_ids, word_ids) if wid is not None]
        total_subtokens += len(valid_ids)
        unk_count += sum(1 for tid in valid_ids if tid == unk_id)
        total_words += len(rec["tokens"])
        max_seen_word = max((w for w in word_ids if w is not None), default=-1)
        if max_seen_word < len(rec["tokens"]) - 1:
            truncated_docs += 1

    # Показываем разбиение конкретной эталонной фразы (REC-TEST-P001, если есть)
    sample_rec = records[0]
    sample_enc = tokenizer(
        sample_rec["tokens"][:25],
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
    )
    sample_tokens = tokenizer.convert_ids_to_tokens(sample_enc["input_ids"])

    return {
        "vocab_size": int(tokenizer.vocab_size),
        "unk_token": tokenizer.unk_token,
        "total_words_checked": total_words,
        "total_subtokens_checked": total_subtokens,
        "avg_subtokens_per_word": round(total_subtokens / max(total_words, 1), 3),
        "unk_subtokens_count": unk_count,
        "unk_ratio": round(unk_count / max(total_subtokens, 1), 4),
        "truncated_docs_at_max_length": truncated_docs,
        "sample_record_id": sample_rec["id"],
        "sample_words": sample_rec["tokens"][:25],
        "sample_subtokens": sample_tokens,
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataset: NERDataset,
    batch_size: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Оценивает модель на заданном наборе и возвращает метрики + предсказания."""
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    n_batches = 0
    all_pred_ids: List[List[int]] = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        total_loss += float(outputs.loss.item())
        n_batches += 1

        preds = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
        all_pred_ids.extend(preds)

    gold_docs: List[List[Dict[str, Any]]] = []
    pred_docs: List[List[Dict[str, Any]]] = []
    gold_bio_seqs: List[List[str]] = []
    pred_bio_seqs: List[List[str]] = []
    per_doc_outputs: List[Dict[str, Any]] = []

    for rec, item, pred_seq in zip(dataset.records, dataset.encoded_items, all_pred_ids):
        offsets = [tuple(pair) for pair in rec["token_offsets"]]
        pred_bio, pred_spans = decode_to_char_spans(
            text=rec["text"],
            token_offsets=offsets,
            pred_label_ids=pred_seq,
            word_ids=item["word_ids"],
            id2label=ID2LABEL,
        )
        gold_docs.append(rec["entities"])
        pred_docs.append(pred_spans)
        gold_bio_seqs.append(rec["bio_tags"])
        pred_bio_seqs.append(pred_bio)
        per_doc_outputs.append(
            {
                "id": rec["id"],
                "template_family": rec["template_family"],
                "is_negative": rec["is_negative"],
                "text": rec["text"],
                "gold_entities": rec["entities"],
                "pred_entities": pred_spans,
                "gold_bio": rec["bio_tags"],
                "pred_bio": pred_bio,
                "token_offsets": rec["token_offsets"],
            }
        )

    entity_metrics = compute_entity_metrics(gold_docs, pred_docs, classes=ENTITY_CLASSES)
    token_acc = compute_token_accuracy(gold_bio_seqs, pred_bio_seqs)
    conf_boundary = compute_confusion_and_boundary_errors(gold_docs, pred_docs, classes=ENTITY_CLASSES)

    return {
        "loss": round(total_loss / max(n_batches, 1), 4),
        "token_accuracy": token_acc,
        "entity_metrics": entity_metrics,
        "confusion_and_boundary": conf_boundary,
        "gold_docs": gold_docs,
        "pred_docs": pred_docs,
        "per_doc_outputs": per_doc_outputs,
    }


def run_experiment(config_path: Path) -> Dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    model_name = str(cfg["model_name"])
    max_length = int(cfg["max_length"])
    batch_size = int(cfg["batch_size"])
    epochs = int(cfg["epochs"])
    lr = float(cfg["learning_rate"])
    weight_decay = float(cfg["weight_decay"])
    warmup_ratio = float(cfg.get("warmup_ratio", 0.1))
    max_grad_norm = float(cfg.get("max_grad_norm", 1.0))
    subtoken_strategy = str(cfg.get("subtoken_strategy", "consistent_i"))
    selection_metric = str(cfg.get("selection_metric", "micro_f1"))
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    train_records = load_jsonl(Path(cfg.get("train_path", "data/train.jsonl")))
    val_records = load_jsonl(Path(cfg.get("val_path", "data/val.jsonl")))
    test_records = load_jsonl(Path(cfg.get("test_path", "data/test.jsonl")))

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer_probe = inspect_tokenizer_on_russian(tokenizer, test_records, max_length=max_length)
    (output_dir / "tokenizer_probe.json").write_text(
        json.dumps(tokenizer_probe, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    train_ds = NERDataset(train_records, tokenizer, max_length=max_length, subtoken_strategy=subtoken_strategy)
    val_ds = NERDataset(val_records, tokenizer, max_length=max_length, subtoken_strategy=subtoken_strategy)
    test_ds = NERDataset(test_records, tokenizer, max_length=max_length, subtoken_strategy=subtoken_strategy)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    model = AutoModelForTokenClassification.from_pretrained(
        model_name,
        num_labels=len(BIO_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=lr)
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_score = (-1.0, -10**9)  # (primary metric, -critical_fn)
    best_epoch = 0
    best_state_dict: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()
            train_loss_sum += float(loss.item())

        avg_train_loss = round(train_loss_sum / max(len(train_loader), 1), 4)
        val_eval = evaluate_model(model, val_ds, batch_size=batch_size, device=device)
        val_micro_f1 = val_eval["entity_metrics"]["micro"]["f1"]
        val_macro_f1 = val_eval["entity_metrics"]["macro"]["f1"]
        val_crit_fn = val_eval["entity_metrics"]["critical_fn"]

        epoch_log = {
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "val_loss": val_eval["loss"],
            "val_micro_f1": val_micro_f1,
            "val_macro_f1": val_macro_f1,
            "val_token_accuracy": val_eval["token_accuracy"],
            "val_total_fn": val_eval["entity_metrics"]["total_fn"],
            "val_critical_fn": val_crit_fn,
        }
        history.append(epoch_log)

        primary = val_micro_f1 if selection_metric == "micro_f1" else val_macro_f1
        score_tuple = (primary, -val_crit_fn)
        if score_tuple > best_score:
            best_score = score_tuple
            best_epoch = epoch
            best_state_dict = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})

    train_duration_sec = round(time.perf_counter() - t_start, 2)

    # Загружаем лучшую контрольную точку по val и один раз оцениваем на test
    assert best_state_dict is not None
    model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
    val_best_eval = evaluate_model(model, val_ds, batch_size=batch_size, device=device)
    test_eval = evaluate_model(model, test_ds, batch_size=batch_size, device=device)
    test_ci = bootstrap_entity_ci(
        test_eval["gold_docs"],
        test_eval["pred_docs"],
        classes=ENTITY_CLASSES,
        n_resamples=1000,
        seed=seed,
    )

    if cfg.get("save_best_model", True):
        model_dir = output_dir / "best_model"
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

    (output_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in test_eval["per_doc_outputs"]:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    result = {
        "experiment": cfg["experiment_name"],
        "model_name": model_name,
        "subtoken_strategy": subtoken_strategy,
        "selection_metric": selection_metric,
        "best_epoch": best_epoch,
        "train_duration_sec": train_duration_sec,
        "hardware": {
            "device": str(device),
            "gpu_name": gpu_name,
        },
        "hyperparameters": {
            "learning_rate": lr,
            "batch_size": batch_size,
            "epochs": epochs,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "max_grad_norm": max_grad_norm,
            "max_length": max_length,
            "seed": seed,
        },
        "tokenizer_probe": tokenizer_probe,
        "val_best": {
            "loss": val_best_eval["loss"],
            "token_accuracy": val_best_eval["token_accuracy"],
            "micro": val_best_eval["entity_metrics"]["micro"],
            "macro": val_best_eval["entity_metrics"]["macro"],
            "total_fn": val_best_eval["entity_metrics"]["total_fn"],
            "critical_fn": val_best_eval["entity_metrics"]["critical_fn"],
        },
        "test": {
            "loss": test_eval["loss"],
            "token_accuracy": test_eval["token_accuracy"],
            "entity_metrics": test_eval["entity_metrics"],
            "bootstrap_ci": test_ci,
            "confusion_and_boundary": test_eval["confusion_and_boundary"],
        },
    }

    (output_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение и оценка NER-модели на базе BERT.")
    parser.add_argument("--config", type=Path, required=True, help="Путь к YAML-конфигурации.")
    args = parser.parse_args()

    res = run_experiment(args.config)
    summary = {
        "experiment": res["experiment"],
        "model_name": res["model_name"],
        "best_epoch": res["best_epoch"],
        "train_duration_sec": res["train_duration_sec"],
        "hardware": res["hardware"],
        "tokenizer_unk_ratio": res["tokenizer_probe"]["unk_ratio"],
        "tokenizer_avg_subtokens_per_word": res["tokenizer_probe"]["avg_subtokens_per_word"],
        "val_best_micro": res["val_best"]["micro"],
        "test_token_accuracy": res["test"]["token_accuracy"],
        "test_micro": res["test"]["entity_metrics"]["micro"],
        "test_macro": res["test"]["entity_metrics"]["macro"],
        "test_missed_by_class": res["test"]["entity_metrics"]["missed_by_class"],
        "test_critical_fn": res["test"]["entity_metrics"]["critical_fn"],
        "test_bootstrap_micro_f1": res["test"]["bootstrap_ci"]["micro_f1"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
