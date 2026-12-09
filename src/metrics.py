"""Строгие метрики на уровне сущностей, анализ ошибок границ/типов и бутстреп-интервалы."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np

from src.schema import CRITICAL_ENTITY_CLASSES, ENTITY_CLASSES

SpanKey = Tuple[int, int, str]  # (start, end, label)


def _safe_div(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


def _prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "support": int(tp + fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def _to_span_set(entities: Sequence[Dict[str, Any]]) -> Set[SpanKey]:
    return {(int(e["start"]), int(e["end"]), str(e["label"])) for e in entities}


def compute_entity_metrics(
    gold_docs: Sequence[Sequence[Dict[str, Any]]],
    pred_docs: Sequence[Sequence[Dict[str, Any]]],
    classes: Sequence[str] = ENTITY_CLASSES,
) -> Dict[str, Any]:
    """Считает строгие метрики на уровне сущностей (совпадение типа, начала и конца).

    Возвращает:
    - per_class: TP, FP, FN, support, Precision, Recall, F1 по каждому классу;
    - micro / macro: микро- и макроусреднённые Precision, Recall, F1;
    - missed_by_class: число пропусков (FN) по каждому классу и по критичным классам.
    """
    if len(gold_docs) != len(pred_docs):
        raise ValueError(
            f"Разное число документов: gold={len(gold_docs)}, pred={len(pred_docs)}"
        )

    tp_by_cls: Counter[str] = Counter()
    fp_by_cls: Counter[str] = Counter()
    fn_by_cls: Counter[str] = Counter()

    for gold_ents, pred_ents in zip(gold_docs, pred_docs):
        gold_set = _to_span_set(gold_ents)
        pred_set = _to_span_set(pred_ents)

        for _, _, lbl in gold_set & pred_set:
            tp_by_cls[lbl] += 1
        for _, _, lbl in pred_set - gold_set:
            fp_by_cls[lbl] += 1
        for _, _, lbl in gold_set - pred_set:
            fn_by_cls[lbl] += 1

    per_class: Dict[str, Dict[str, float]] = {}
    for cls in classes:
        per_class[cls] = _prf(tp_by_cls[cls], fp_by_cls[cls], fn_by_cls[cls])

    total_tp = sum(tp_by_cls[c] for c in classes)
    total_fp = sum(fp_by_cls[c] for c in classes)
    total_fn = sum(fn_by_cls[c] for c in classes)
    micro = _prf(total_tp, total_fp, total_fn)

    active_classes = [c for c in classes if per_class[c]["support"] > 0]
    denom = len(active_classes) if active_classes else 1
    macro_p = sum(per_class[c]["precision"] for c in active_classes) / denom
    macro_r = sum(per_class[c]["recall"] for c in active_classes) / denom
    macro_f1 = sum(per_class[c]["f1"] for c in active_classes) / denom

    missed_by_class = {cls: int(fn_by_cls[cls]) for cls in classes}
    critical_fn = sum(missed_by_class.get(c, 0) for c in CRITICAL_ENTITY_CLASSES)

    return {
        "per_class": per_class,
        "micro": micro,
        "macro": {
            "precision": round(macro_p, 4),
            "recall": round(macro_r, 4),
            "f1": round(macro_f1, 4),
            "active_classes": len(active_classes),
        },
        "missed_by_class": missed_by_class,
        "total_fn": int(total_fn),
        "critical_fn": int(critical_fn),
    }


def compute_token_accuracy(
    gold_tag_seqs: Sequence[Sequence[Any]],
    pred_tag_seqs: Sequence[Sequence[Any]],
    ignore_value: Any = -100,
) -> float:
    """Считает долю правильно размеченных токенов (вспомогательная метрика)."""
    if len(gold_tag_seqs) != len(pred_tag_seqs):
        raise ValueError("Разное число последовательностей для token accuracy")

    correct = 0
    total = 0
    for g_seq, p_seq in zip(gold_tag_seqs, pred_tag_seqs):
        if len(g_seq) != len(p_seq):
            raise ValueError(f"Длины последовательностей не совпадают: {len(g_seq)} != {len(p_seq)}")
        for g, p in zip(g_seq, p_seq):
            if g == ignore_value:
                continue
            total += 1
            if g == p:
                correct += 1
    return round(_safe_div(correct, total), 4)


def _overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return max(a[0], b[0]) < min(a[1], b[1])


def compute_confusion_and_boundary_errors(
    gold_docs: Sequence[Sequence[Dict[str, Any]]],
    pred_docs: Sequence[Sequence[Dict[str, Any]]],
    classes: Sequence[str] = ENTITY_CLASSES,
) -> Dict[str, Any]:
    """Строит матрицу путаницы типов и статистику ошибок границ на уровне сущностей."""
    matrix: Dict[str, Dict[str, int]] = {
        g: {p: 0 for p in list(classes) + ["ПРОПУСК"]}
        for g in list(classes) + ["ЛОЖНОЕ_СРАБАТЫВАНИЕ"]
    }

    boundary_errors = {
        "same_type_narrow": 0,   # предсказанная сущность короче эталонной
        "same_type_wide": 0,     # предсказанная сущность шире эталонной
        "same_type_shifted": 0,  # частичное смещение границ
        "total_boundary_errors": 0,
    }
    type_mismatch_exact_span = 0
    type_mismatch_partial_span = 0
    pure_misses = 0
    pure_spurious = 0

    for gold_ents, pred_ents in zip(gold_docs, pred_docs):
        g_list = [(int(e["start"]), int(e["end"]), str(e["label"])) for e in gold_ents]
        p_list = [(int(e["start"]), int(e["end"]), str(e["label"])) for e in pred_ents]

        matched_g: Set[int] = set()
        matched_p: Set[int] = set()

        # 1. Точные совпадения
        for gi, g in enumerate(g_list):
            for pi, p in enumerate(p_list):
                if pi in matched_p:
                    continue
                if g == p:
                    matched_g.add(gi)
                    matched_p.add(pi)
                    matrix[g[2]][p[2]] += 1
                    break

        # 2. Пересекающиеся несовпадения (ошибка границ или путаница типа)
        for gi, g in enumerate(g_list):
            if gi in matched_g:
                continue
            overlapping_preds = [
                (pi, p) for pi, p in enumerate(p_list)
                if pi not in matched_p and _overlaps((g[0], g[1]), (p[0], p[1]))
            ]
            if not overlapping_preds:
                pure_misses += 1
                matrix[g[2]]["ПРОПУСК"] += 1
                continue

            # Берём предсказание с наибольшим пересечением символов
            pi, p = max(
                overlapping_preds,
                key=lambda item: min(g[1], item[1][1]) - max(g[0], item[1][0]),
            )
            matched_g.add(gi)
            matched_p.add(pi)
            matrix[g[2]][p[2]] += 1

            if g[2] == p[2]:
                boundary_errors["total_boundary_errors"] += 1
                if p[0] >= g[0] and p[1] <= g[1]:
                    boundary_errors["same_type_narrow"] += 1
                elif p[0] <= g[0] and p[1] >= g[1]:
                    boundary_errors["same_type_wide"] += 1
                else:
                    boundary_errors["same_type_shifted"] += 1
            else:
                if (g[0], g[1]) == (p[0], p[1]):
                    type_mismatch_exact_span += 1
                else:
                    type_mismatch_partial_span += 1

        # 3. Лишние предсказания без пересечения с эталоном
        for pi, p in enumerate(p_list):
            if pi not in matched_p:
                pure_spurious += 1
                matrix["ЛОЖНОЕ_СРАБАТЫВАНИЕ"][p[2]] += 1

    return {
        "confusion_matrix": matrix,
        "boundary_errors": boundary_errors,
        "type_mismatch_exact_span": type_mismatch_exact_span,
        "type_mismatch_partial_span": type_mismatch_partial_span,
        "pure_misses": pure_misses,
        "pure_spurious": pure_spurious,
    }


def bootstrap_entity_ci(
    gold_docs: Sequence[Sequence[Dict[str, Any]]],
    pred_docs: Sequence[Sequence[Dict[str, Any]]],
    classes: Sequence[str] = ENTITY_CLASSES,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, Dict[str, float]]:
    """Вычисляет доверительные интервалы методом бутстрепа по документам."""
    n = len(gold_docs)
    if n == 0:
        raise ValueError("Пустая выборка для бутстрепа")

    rng = random.Random(seed)
    # Предвычисляем множества спанов на документ для быстрого ресэмплинга
    doc_stats: List[Tuple[Counter[str], Counter[str], Counter[str]]] = []
    for g_ents, p_ents in zip(gold_docs, pred_docs):
        g_set = _to_span_set(g_ents)
        p_set = _to_span_set(p_ents)
        tp_c: Counter[str] = Counter(lbl for _, _, lbl in (g_set & p_set))
        fp_c: Counter[str] = Counter(lbl for _, _, lbl in (p_set - g_set))
        fn_c: Counter[str] = Counter(lbl for _, _, lbl in (g_set - p_set))
        doc_stats.append((tp_c, fp_c, fn_c))

    samples_micro_p: List[float] = []
    samples_micro_r: List[float] = []
    samples_micro_f1: List[float] = []
    samples_macro_f1: List[float] = []

    for _ in range(n_resamples):
        tp_tot: Counter[str] = Counter()
        fp_tot: Counter[str] = Counter()
        fn_tot: Counter[str] = Counter()
        for _ in range(n):
            idx = rng.randrange(n)
            tp_c, fp_c, fn_c = doc_stats[idx]
            tp_tot.update(tp_c)
            fp_tot.update(fp_c)
            fn_tot.update(fn_c)

        t_tp = sum(tp_tot[c] for c in classes)
        t_fp = sum(fp_tot[c] for c in classes)
        t_fn = sum(fn_tot[c] for c in classes)
        m_p = _safe_div(t_tp, t_tp + t_fp)
        m_r = _safe_div(t_tp, t_tp + t_fn)
        m_f1 = _safe_div(2.0 * m_p * m_r, m_p + m_r)

        cls_f1s = []
        for c in classes:
            sup = tp_tot[c] + fn_tot[c]
            if sup > 0:
                cp = _safe_div(tp_tot[c], tp_tot[c] + fp_tot[c])
                cr = _safe_div(tp_tot[c], sup)
                cls_f1s.append(_safe_div(2.0 * cp * cr, cp + cr))
        mac_f1 = float(np.mean(cls_f1s)) if cls_f1s else 0.0

        samples_micro_p.append(m_p)
        samples_micro_r.append(m_r)
        samples_micro_f1.append(m_f1)
        samples_macro_f1.append(mac_f1)

    lo_q = 100.0 * (alpha / 2.0)
    hi_q = 100.0 * (1.0 - alpha / 2.0)

    def summarize(vals: Sequence[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=float)
        return {
            "mean": round(float(np.mean(arr)), 4),
            "ci_low": round(float(np.percentile(arr, lo_q)), 4),
            "ci_high": round(float(np.percentile(arr, hi_q)), 4),
        }

    return {
        "n_resamples": n_resamples,
        "confidence": round(1.0 - alpha, 2),
        "micro_precision": summarize(samples_micro_p),
        "micro_recall": summarize(samples_micro_r),
        "micro_f1": summarize(samples_micro_f1),
        "macro_f1": summarize(samples_macro_f1),
    }
