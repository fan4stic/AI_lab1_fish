"""Сводное сравнение E0 (правила), E0 (SciBERT) и E1 (RuBERT) в единой таблице."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.schema import ENTITY_CLASSES


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def build_comparison() -> Dict[str, Any]:
    rules = load_json(Path("runs/e0_rules/metrics.json"))
    scibert = load_json(Path("runs/e0_scibert/metrics.json"))
    rubert = load_json(Path("runs/e1_rubert/metrics.json"))

    rows = [
        {
            "name": "E0.1 Правила (все 8 классов)",
            "micro_p": rules["metrics_all_classes"]["micro"]["precision"],
            "micro_r": rules["metrics_all_classes"]["micro"]["recall"],
            "micro_f1": rules["metrics_all_classes"]["micro"]["f1"],
            "ci_low": rules["bootstrap_ci_all"]["micro_f1"]["ci_low"],
            "ci_high": rules["bootstrap_ci_all"]["micro_f1"]["ci_high"],
            "macro_f1": rules["metrics_all_classes"]["macro"]["f1"],
            "token_acc": rules["token_accuracy"],
            "total_fn": rules["metrics_all_classes"]["total_fn"],
            "critical_fn": rules["metrics_all_classes"]["critical_fn"],
            "per_class": rules["metrics_all_classes"]["per_class"],
            "missed_by_class": rules["metrics_all_classes"]["missed_by_class"],
        },
        {
            "name": "E0.1 Правила (3 охваченных класса)",
            "micro_p": rules["metrics_covered_classes"]["micro"]["precision"],
            "micro_r": rules["metrics_covered_classes"]["micro"]["recall"],
            "micro_f1": rules["metrics_covered_classes"]["micro"]["f1"],
            "ci_low": rules["bootstrap_ci_covered"]["micro_f1"]["ci_low"],
            "ci_high": rules["bootstrap_ci_covered"]["micro_f1"]["ci_high"],
            "macro_f1": rules["metrics_covered_classes"]["macro"]["f1"],
            "token_acc": rules["token_accuracy"],
            "total_fn": rules["metrics_covered_classes"]["total_fn"],
            "critical_fn": rules["metrics_covered_classes"]["critical_fn"],
            "per_class": rules["metrics_covered_classes"]["per_class"],
            "missed_by_class": rules["metrics_covered_classes"]["missed_by_class"],
        },
        {
            "name": "E0.2 SciBERT (allenai/scibert_scivocab_uncased)",
            "micro_p": scibert["test"]["entity_metrics"]["micro"]["precision"],
            "micro_r": scibert["test"]["entity_metrics"]["micro"]["recall"],
            "micro_f1": scibert["test"]["entity_metrics"]["micro"]["f1"],
            "ci_low": scibert["test"]["bootstrap_ci"]["micro_f1"]["ci_low"],
            "ci_high": scibert["test"]["bootstrap_ci"]["micro_f1"]["ci_high"],
            "macro_f1": scibert["test"]["entity_metrics"]["macro"]["f1"],
            "token_acc": scibert["test"]["token_accuracy"],
            "total_fn": scibert["test"]["entity_metrics"]["total_fn"],
            "critical_fn": scibert["test"]["entity_metrics"]["critical_fn"],
            "per_class": scibert["test"]["entity_metrics"]["per_class"],
            "missed_by_class": scibert["test"]["entity_metrics"]["missed_by_class"],
        },
        {
            "name": "E1 RuBERT (DeepPavlov/rubert-base-cased)",
            "micro_p": rubert["test"]["entity_metrics"]["micro"]["precision"],
            "micro_r": rubert["test"]["entity_metrics"]["micro"]["recall"],
            "micro_f1": rubert["test"]["entity_metrics"]["micro"]["f1"],
            "ci_low": rubert["test"]["bootstrap_ci"]["micro_f1"]["ci_low"],
            "ci_high": rubert["test"]["bootstrap_ci"]["micro_f1"]["ci_high"],
            "macro_f1": rubert["test"]["entity_metrics"]["macro"]["f1"],
            "token_acc": rubert["test"]["token_accuracy"],
            "total_fn": rubert["test"]["entity_metrics"]["total_fn"],
            "critical_fn": rubert["test"]["entity_metrics"]["critical_fn"],
            "per_class": rubert["test"]["entity_metrics"]["per_class"],
            "missed_by_class": rubert["test"]["entity_metrics"]["missed_by_class"],
        },
    ]

    md_lines: List[str] = [
        "## Сводное сравнение моделей на тестовой выборке (`data/test.jsonl`, 26 записей, 145 сущностей)",
        "",
        "| Модель | Micro P | Micro R | Micro F1 (95% ДИ) | Macro F1 | Token Acc (доп.) | Пропуски FN (всего) | Пропуски FN (критич.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['name']} | {r['micro_p']:.4f} | {r['micro_r']:.4f} | "
            f"**{r['micro_f1']:.4f}** [{r['ci_low']:.4f}; {r['ci_high']:.4f}] | "
            f"{r['macro_f1']:.4f} | {r['token_acc']:.4f} | {r['total_fn']} | {r['critical_fn']} |"
        )

    md_lines.extend(
        [
            "",
            "## Поклассовое сравнение на тестовой выборке (P / R / F1 и пропуски FN)",
            "",
            "| Класс | Support | Правила F1 (FN) | SciBERT P / R / F1 (FN) | RuBERT P / R / F1 (FN) |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    r_all = rules["metrics_all_classes"]["per_class"]
    s_all = scibert["test"]["entity_metrics"]["per_class"]
    u_all = rubert["test"]["entity_metrics"]["per_class"]

    for cls in ENTITY_CLASSES:
        sup = int(u_all[cls]["support"])
        md_lines.append(
            f"| `{cls}` | {sup} | "
            f"{r_all[cls]['f1']:.4f} ({int(r_all[cls]['fn'])}) | "
            f"{s_all[cls]['precision']:.4f} / {s_all[cls]['recall']:.4f} / **{s_all[cls]['f1']:.4f}** ({int(s_all[cls]['fn'])}) | "
            f"{u_all[cls]['precision']:.4f} / {u_all[cls]['recall']:.4f} / **{u_all[cls]['f1']:.4f}** ({int(u_all[cls]['fn'])}) |"
        )

    md_lines.extend(
        [
            "",
            "## Сравнение токенизаторов SciBERT и RuBERT на тестовом корпусе",
            "",
            "| Параметр | SciBERT (`allenai/scibert_scivocab_uncased`) | RuBERT (`DeepPavlov/rubert-base-cased`) |",
            "|---|---:|---:|",
            f"| Размер словаря | {scibert['tokenizer_probe']['vocab_size']} | {rubert['tokenizer_probe']['vocab_size']} |",
            f"| Среднее число подтокенов на слово | {scibert['tokenizer_probe']['avg_subtokens_per_word']} | {rubert['tokenizer_probe']['avg_subtokens_per_word']} |",
            f"| Количество `[UNK]` подтокенов | {scibert['tokenizer_probe']['unk_subtokens_count']} | {rubert['tokenizer_probe']['unk_subtokens_count']} |",
            f"| Доля `[UNK]` подтокенов | {scibert['tokenizer_probe']['unk_ratio'] * 100:.2f}% | {rubert['tokenizer_probe']['unk_ratio'] * 100:.2f}% |",
            f"| Лучшая эпоха (по `val`) | {scibert['best_epoch']} / {scibert['hyperparameters']['epochs']} | {rubert['best_epoch']} / {rubert['hyperparameters']['epochs']} |",
            f"| Время обучения (RTX 5070) | {scibert['train_duration_sec']} с | {rubert['train_duration_sec']} с |",
        ]
    )

    out_md = Path("reports/comparison_table.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    summary = {
        "rows": rows,
        "scibert_confusion_and_boundary": scibert["test"]["confusion_and_boundary"],
        "rubert_confusion_and_boundary": rubert["test"]["confusion_and_boundary"],
    }
    Path("runs/comparison_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    build_comparison()
    print(Path("reports/comparison_table.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
