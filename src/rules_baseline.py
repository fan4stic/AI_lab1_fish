"""E0.1: Базовое решение на регулярных выражениях для ПОЧТА, ТЕЛЕФОН и одного формата ИДЕНТИФИКАТОР."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from src.masking import resolve_overlaps
from src.metrics import (
    bootstrap_entity_ci,
    compute_confusion_and_boundary_errors,
    compute_entity_metrics,
    compute_token_accuracy,
)
from src.schema import ENTITY_CLASSES, char_spans_to_bio

COVERED_CLASSES: Tuple[str, ...] = ("ПОЧТА", "ТЕЛЕФОН", "ИДЕНТИФИКАТОР")

# Правила: электронная почта, телефон РФ и один формат идентификатора (полис ОМС).
REGEX_RULES: Dict[str, re.Pattern[str]] = {
    "ПОЧТА": re.compile(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
    ),
    "ТЕЛЕФОН": re.compile(
        r"(?:\+7|(?<!\d)8)[\s\-]*(?:\(\d{3}\)|\d{3})[\s\-]*\d{3}[\s\-]*\d{2}[\s\-]*\d{2}(?!\d)"
    ),
    "ИДЕНТИФИКАТОР": re.compile(
        r"\bполис(?:\s+ОМС)?\s+\d{4}\s+\d{6}\b",
        re.IGNORECASE,
    ),
}


def predict_rules(text: str) -> List[Dict[str, Any]]:
    """Применяет регулярные выражения и возвращает непересекающийся список сущностей."""
    raw_spans: List[Dict[str, Any]] = []
    for label, pattern in REGEX_RULES.items():
        for match in pattern.finditer(text):
            raw_spans.append(
                {
                    "start": match.start(),
                    "end": match.end(),
                    "label": label,
                    "text": match.group(0),
                }
            )
    return resolve_overlaps(text, raw_spans)


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_rules(
    data_path: Path = Path("data/test.jsonl"),
    output_dir: Path = Path("runs/e0_rules"),
    seed: int = 42,
) -> Dict[str, Any]:
    records = load_jsonl(data_path)
    gold_docs = [r["entities"] for r in records]
    pred_docs = [predict_rules(r["text"]) for r in records]

    # Переводим предсказания в BIO-метки для расчёта вспомогательной token_accuracy
    gold_bio_seqs = [r["bio_tags"] for r in records]
    pred_bio_seqs: List[List[str]] = []
    for rec, preds in zip(records, pred_docs):
        _, _, p_bio = char_spans_to_bio(rec["text"], preds)
        pred_bio_seqs.append(p_bio)

    metrics_all = compute_entity_metrics(gold_docs, pred_docs, classes=ENTITY_CLASSES)
    metrics_covered = compute_entity_metrics(gold_docs, pred_docs, classes=COVERED_CLASSES)
    token_acc = compute_token_accuracy(gold_bio_seqs, pred_bio_seqs)
    conf_boundary = compute_confusion_and_boundary_errors(gold_docs, pred_docs, classes=ENTITY_CLASSES)
    ci_all = bootstrap_entity_ci(gold_docs, pred_docs, classes=ENTITY_CLASSES, n_resamples=1000, seed=seed)
    ci_covered = bootstrap_entity_ci(gold_docs, pred_docs, classes=COVERED_CLASSES, n_resamples=1000, seed=seed)

    result = {
        "experiment": "e0_rules",
        "split": data_path.stem,
        "num_documents": len(records),
        "covered_classes": list(COVERED_CLASSES),
        "rules": {k: v.pattern for k, v in REGEX_RULES.items()},
        "token_accuracy": token_acc,
        "metrics_all_classes": metrics_all,
        "metrics_covered_classes": metrics_covered,
        "bootstrap_ci_all": ci_all,
        "bootstrap_ci_covered": ci_covered,
        "confusion_and_boundary": conf_boundary,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (output_dir / "test_predictions.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for rec, preds, p_bio in zip(records, pred_docs, pred_bio_seqs):
            f.write(
                json.dumps(
                    {
                        "id": rec["id"],
                        "template_family": rec["template_family"],
                        "is_negative": rec["is_negative"],
                        "text": rec["text"],
                        "gold_entities": rec["entities"],
                        "pred_entities": preds,
                        "gold_bio": rec["bio_tags"],
                        "pred_bio": p_bio,
                        "token_offsets": rec["token_offsets"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    return result


def main() -> None:
    res = evaluate_rules()
    summary = {
        "experiment": res["experiment"],
        "token_accuracy": res["token_accuracy"],
        "covered_micro": res["metrics_covered_classes"]["micro"],
        "covered_per_class": res["metrics_covered_classes"]["per_class"],
        "all_micro": res["metrics_all_classes"]["micro"],
        "all_macro": res["metrics_all_classes"]["macro"],
        "missed_by_class": res["metrics_all_classes"]["missed_by_class"],
        "critical_fn": res["metrics_all_classes"]["critical_fn"],
        "bootstrap_ci_all_micro_f1": res["bootstrap_ci_all"]["micro_f1"],
        "bootstrap_ci_covered_micro_f1": res["bootstrap_ci_covered"]["micro_f1"],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
