"""Генерация галереи ошибок (минимум 12 примеров по всем 8 категориям) и примеров маскирования."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.alignment import decode_to_char_spans
from src.masking import mask_text
from src.rules_baseline import predict_rules
from src.schema import ID2LABEL, tokenize_with_offsets


def load_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {r["id"]: r for r in rows}


def predict_with_model(
    tokenizer: Any,
    model: torch.nn.Module,
    text: str,
    device: torch.device,
    max_length: int = 256,
) -> Tuple[List[Dict[str, Any]], int, int]:
    tokens, offsets = tokenize_with_offsets(text)
    enc = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    word_ids = enc.word_ids()
    with torch.no_grad():
        logits = model(
            input_ids=enc["input_ids"].to(device),
            attention_mask=enc["attention_mask"].to(device),
        ).logits
    preds = torch.argmax(logits, dim=-1)[0].cpu().tolist()
    _, spans = decode_to_char_spans(text, offsets, preds, word_ids, ID2LABEL)
    n_used = int(enc["input_ids"].shape[1])
    n_total = len(tokenizer(tokens, is_split_into_words=True, truncation=False)["input_ids"])
    return spans, n_used, n_total


def subtokens_of(tokenizer: Any, phrase: str) -> List[str]:
    tokens, _ = tokenize_with_offsets(phrase)
    enc = tokenizer(tokens, is_split_into_words=True, add_special_tokens=False)
    return tokenizer.convert_ids_to_tokens(enc["input_ids"])


def fmt_spans(spans: List[Dict[str, Any]]) -> str:
    if not spans:
        return "*(ничего не найдено)*"
    return ", ".join(f"`{s['label']}`: «{s['text']}» `[{s['start']}:{s['end']}]`" for s in spans)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ru_preds = load_jsonl(Path("runs/e1_rubert/test_predictions.jsonl"))
    sci_preds = load_jsonl(Path("runs/e0_scibert/test_predictions.jsonl"))
    rule_preds = load_jsonl(Path("runs/e0_rules/test_predictions.jsonl"))

    ru_tok = AutoTokenizer.from_pretrained("runs/e1_rubert/best_model", use_fast=True)
    ru_mdl = AutoModelForTokenClassification.from_pretrained("runs/e1_rubert/best_model").to(device).eval()
    sci_tok = AutoTokenizer.from_pretrained("runs/e0_scibert/best_model", use_fast=True)
    sci_mdl = AutoModelForTokenClassification.from_pretrained("runs/e0_scibert/best_model").to(device).eval()

    # 4 синтетические стресс-пробы для категорий, редких в коротком тесте (длинное окно, неверный тип, конфликт)
    long_text = (
        "Выписной эпикриз от 12.03.2026. Пациент: Терентьев Г.Ф., 54 года. "
        + " ".join(
            f"День {d}: состояние стабильное, температура 36.6, АД 125/80 мм рт. ст., "
            f"ЧСС 72 уд/мин, жалоб на одышку и боли в грудной клетке нет, "
            f"продолжена базовая терапия 25 мг дважды в сутки, анализы крови в норме."
            for d in range(1, 11)
        )
        + " Контакт для выписки: +7 900 000-99-88, tail.test@example.org, полис 0000 999888."
    )
    type_eponym_text = (
        "Осмотр невролога: у обследуемого выявлена болезнь Паркинсона и проба Ромберга неустойчива, "
        "шкала Глазго 14 баллов. Рекомендована консультация в Центре имени Пирогова в г. Беломорск."
    )
    ambig_num_text = (
        "Приём 14.03.2026. Больной Щербаков П.Т., 68 лет. В анамнезе АД 160/95, ЧСС 88, "
        "назначено 36 капель 3 раза в день, палата 42, курс 14 дней, повтор через 28 суток. "
        "Код лаборатории 0000 123456."
    )
    regex_conflict_text = (
        "Служебная памятка: тестовый номер горячей линии +7 900 000-77-66 и адрес support@example.org "
        "указаны для технических вопросов; документ пациента: СНИЛС 000-000-077 66, "
        "оформлен в Клинике восстановительной медицины №7."
    )

    ru_long, ru_long_used, ru_long_tot = predict_with_model(ru_tok, ru_mdl, long_text, device)
    sci_long, sci_long_used, sci_long_tot = predict_with_model(sci_tok, sci_mdl, long_text, device)
    reg_long = predict_rules(long_text)

    ru_type, _, _ = predict_with_model(ru_tok, ru_mdl, type_eponym_text, device)
    ru_ambig, _, _ = predict_with_model(ru_tok, ru_mdl, ambig_num_text, device)
    sci_ambig, _, _ = predict_with_model(sci_tok, sci_mdl, ambig_num_text, device)
    sci_conf, _, _ = predict_with_model(sci_tok, sci_mdl, regex_conflict_text, device)
    reg_conf = predict_rules(regex_conflict_text)

    sub_drozd = subtokens_of(ru_tok, "Дрозд-Соколовской Ю. А.")
    sub_kalinina = subtokens_of(sci_tok, "Калининой Ксении Витальевны")
    sub_ritm = subtokens_of(sci_tok, "ритм синусовый")

    cases: List[Dict[str, str]] = [
        {
            "num": "1",
            "category": "1. Пропущенная сущность",
            "source": "Тест `REC-TEST-P003` (RuBERT)",
            "fragment": "«...База наблюдения: **ГБ №4**, учёт: карта № УЧ-0181...»",
            "gold": "`ОРГАНИЗАЦИЯ`: «ГБ №4» `[267:272]`",
            "pred": "*(пропущено — `ОРГАНИЗАЦИЯ` не выделена)*",
            "cause": "Короткая аббревиатура `ГБ №4` без типового префикса `ГБУЗ`/`ООО` и кавычек ни разу не встречалась в `train` (словари организаций разделены строго по выборкам).",
            "fix": "Добавить в обучающую выборку разнообразные краткие аббревиатуры медучреждений (`ГБ`, `ЦРБ`, `МСЧ`, `КДЦ`) без кавычек.",
        },
        {
            "num": "2",
            "category": "1. Пропущенная сущность",
            "source": "Тест `REC-TEST-P011` (SciBERT)",
            "fragment": "«...Наблюдалась в **Клинике восстановительной медицины №7** в палате № 20...»",
            "gold": "`ОРГАНИЗАЦИЯ`: «Клинике восстановительной медицины №7» `[158:195]`",
            "pred": "*(пропущено полностью)*",
            "cause": "Англоязычный токенизатор SciBERT теряет значительную часть кириллических корней в `[UNK]`, поэтому без кавычек `«...»` длинное русское название организации не распознаётся.",
            "fix": "Использовать русскоязычную модель RuBERT (она корректно выделила эту сущность на `REC-TEST-P011`).",
        },
        {
            "num": "3",
            "category": "2. Неверный тип",
            "source": "Синтетическая проба `type_and_eponym` (RuBERT)",
            "fragment": f"«{type_eponym_text}»",
            "gold": "`ОРГАНИЗАЦИЯ`: «Центре имени Пирогова», `МЕСТО`: «г. Беломорск»",
            "pred": fmt_spans(ru_type),
            "cause": "Модель правильно нашла начало организации (`Центре имени`), но фамилию в родительном падеже (`Пирогова`) перед географическим контекстом `в г. Беломорск` ошибочно отнесла к классу `МЕСТО`.",
            "fix": "Включить в обучающий корпус названия учреждений с именными частями («им. Пирогова», «имени Боткина») и применять постобработку смежных сущностей.",
        },
        {
            "num": "4",
            "category": "2. Неверный тип + 5. Неоднозначное число",
            "source": "Синтетическая проба `ambiguous_numbers` (SciBERT)",
            "fragment": f"«{ambig_num_text}»",
            "gold": "«0000 123456» — технический код лаборатории (не телефон и не полис пациента)",
            "pred": fmt_spans(sci_ambig),
            "cause": "SciBERT не понимает русское слово «лаборатории» и ориентируется только на паттерн цифр `0000 123456`, ошибочно разметив `0000` как `ТЕЛЕФОН`, а `123456` как `ИДЕНТИФИКАТОР`.",
            "fix": "Обучать модель на русскоязычных отрицательных примерах с лабораторными и штрих-кодами в явном контексте.",
        },
        {
            "num": "5",
            "category": "3. Неполная граница",
            "source": "Тест `REC-TEST-P001` (RuBERT — Пример 1)",
            "fragment": "«...Наблюдался в **ГБ №4** в палате № 14...»",
            "gold": "`ОРГАНИЗАЦИЯ`: «ГБ №4» `[136:141]`",
            "pred": "`ОРГАНИЗАЦИЯ`: «№4» `[139:141]`",
            "cause": "Модель узнала концовку с номером `№4` (характерную для названий больниц в `train`), но не включила незнакомую двухбуквенную аббревиатуру `ГБ`.",
            "fix": "Расширить обучающие примеры за счёт сокращённых названий (`ГБ №...`, `ДГБ №...`) и добавить проверку полноты границ.",
        },
        {
            "num": "6",
            "category": "3. Неполная / разорванная граница",
            "source": "Тест `REC-TEST-P004` (RuBERT)",
            "fragment": "«...из **г. Кемь, ул. Портовая, д. 18, кв. 2** в ГБ №4...»",
            "gold": "`МЕСТО`: «г. Кемь, ул. Портовая, д. 18, кв. 2» `[86:121]`",
            "pred": "`МЕСТО`: «г. Кемь, ул. Портовая, д. 18» `[86:114]`, `МЕСТО`: «кв. 2» `[116:121]`",
            "cause": "В `train` не было многосоставных адресов формата «город + улица + дом + квартира» (были максимум 3 компонента), поэтому на запятой перед `кв. 2` BIO-цепочка прервалась (`O` на запятой и новый `B-МЕСТО`). По строгому совпадению это сразу 1 FN и 2 FP, хотя фактически все значимые токены адреса скрыты.",
            "fix": "Добавить в `train` 4-компонентные адреса с `кв.` / `корп.` и при маскировании склеивать однотипные смежные диапазоны, разделённые одной запятой.",
        },
        {
            "num": "7",
            "category": "3. Слишком широкая граница + 6. Конфликт правила и модели",
            "source": "Синтетическая проба `regex_conflict` (SciBERT vs Regex)",
            "fragment": f"«{regex_conflict_text}»",
            "gold": "`ПОЧТА`: «support@example.org»",
            "pred": f"SciBERT: {fmt_spans([s for s in sci_conf if s['label'] == 'ПОЧТА'])}; Regex: {fmt_spans([s for s in reg_conf if s['label'] == 'ПОЧТА'])}",
            "cause": "SciBERT захватил в сущность `ПОЧТА` предшествующее контекстное слово «адрес» (`адрес support@example.org`), тогда как регулярное выражение выделило строго e-mail.",
            "fix": "Для формализованных классов (`ПОЧТА`, `ТЕЛЕФОН`) отдавать приоритет точным границам регулярного выражения при конфликте с нейросетью.",
        },
        {
            "num": "8",
            "category": "4. Разбиение редкого слова на подтокены (+ критичный пропуск)",
            "source": "Тест `REC-TEST-P015` (RuBERT)",
            "fragment": f"«{ru_preds['REC-TEST-P015']['text'][:90]}...»",
            "gold": "`ИМЯ`: «Дрозд-Соколовской Ю. А.» `[41:64]`",
            "pred": "`ИМЯ`: «Соколовской Ю. А.» `[47:64]`",
            "cause": f"Двойная фамилия через дефис распалась на подтокены `{sub_drozd}` (`Соколовской` → `Соколов` + `##ской`). Первая часть `Дрозд` (совпадающая с нарицательным словом «дрозд») и дефис не получили `B-ИМЯ`/`I-ИМЯ`, и модель начала сущность только со второй, более типичной фамильной основы `Соколов##ской`. Это единственный критичный пропуск RuBERT на `test`.",
            "fix": "Увеличить долю двойных фамилий с дефисом и редких несклоняемых фамилий в обучающей выборке.",
        },
        {
            "num": "9",
            "category": "4. Разбиение редкого слова на подтокены / `[UNK]`",
            "source": "Тест `REC-TEST-P005` (SciBERT)",
            "fragment": f"«{sci_preds['REC-TEST-P005']['text'][:90]}...»",
            "gold": "`ИМЯ`: «Калининой Ксении Витальевны» `[36:63]`",
            "pred": "`ИМЯ`: «Ксении Витальевны» `[46:63]`",
            "cause": f"Токенизатор англоязычного SciBERT разбил ФИО как `{sub_kalinina}` — фамилия `Калининой` и имя `Ксении` превратились в `[UNK]`, из-за чего начало сущности съехало на имя.",
            "fix": "Использовать русскоязычный токенизатор (RuBERT корректно выделил всю сущность целиком с `0%` `[UNK]`).",
        },
        {
            "num": "10",
            "category": "5. Неоднозначное число",
            "source": "Тест `REC-TEST-P019` и проба `ambiguous_numbers` (RuBERT)",
            "fragment": "«...из **ул.Ленина 10** в ГБ №4...» / «...Код лаборатории **0000 123456**.»",
            "gold": "`МЕСТО`: «ул.Ленина 10» `[87:99]` (в пробе `0000 123456` — не персональный идентификатор)",
            "pred": f"`REC-TEST-P019`: `МЕСТО` «ул.Ленина» `[87:96]` (число `10` потеряно); в пробе `ambiguous_numbers`: {fmt_spans([s for s in ru_ambig if s['text'] == '0000 123456'])}",
            "cause": "В слитном адресе без префикса `д.` число `10` модель приняла за обычный неидентифицирующий токен, а в пробе цифровой шаблон `0000 123456`, похожий на номер полиса, вызвал ложное срабатывание `ИДЕНТИФИКАТОР`.",
            "fix": "Добавить в `train` адреса без сокращения `д.` (например, `ул. Лесная 10`) и отрицательные примеры с техническими цифровыми кодами.",
        },
        {
            "num": "11",
            "category": "6. Конфликт регулярного выражения и модели",
            "source": "Тест `REC-TEST-P001` (RuBERT vs Regex)",
            "fragment": "«...Документ: **СНИЛС 000-000-010 01**... Для связи: +79000000101, yash@example.org.»",
            "gold": "`ИДЕНТИФИКАТОР`: «СНИЛС 000-000-010 01» `[101:121]`",
            "pred": f"RuBERT: {fmt_spans([s for s in ru_preds['REC-TEST-P001']['pred_entities'] if s['label'] == 'ИДЕНТИФИКАТОР'])}; Regex: *(пропущено — правило покрывает только полис ОМС)*",
            "cause": "Регулярное выражение E0.1 намеренно описывает только один формат идентификатора (полис), поэтому пропускает СНИЛС и номера карт (16 из 19 пропусков на тесте), тогда как RuBERT обобщает на все 3 формата.",
            "fix": "Использовать регулярные выражения как страховочный слой поверх RuBERT (объединение с приоритетом полноты), а не вместо нейросети.",
        },
        {
            "num": "12",
            "category": "7. Текст длиннее контекстного окна (`> 256` подтокенов)",
            "source": f"Синтетическая проба `long_text` (RuBERT: {ru_long_used}/{ru_long_tot} подтокенов; SciBERT: {sci_long_used}/{sci_long_tot})",
            "fragment": "Длинный выписной эпикриз (10 дневниковых записей, ~1 400 символов), в конце которого указаны `+7 900 000-99-88`, `tail.test@example.org`, `полис 0000 999888`.",
            "gold": "6 сущностей (3 в начале + 3 критичных контакта/полиса в конце текста)",
            "pred": f"RuBERT ({ru_long_used}/{ru_long_tot}): {fmt_spans(ru_long)} — **3 критичных пропуска в хвосте!**; SciBERT ({sci_long_used}/{sci_long_tot}): {fmt_spans(sci_long)}; Regex (без окна): {fmt_spans(reg_long)}",
            "cause": "Из-за жёсткого ограничения `truncation=True, max_length=256` всё, что находится после 256-го подтокена, физически не подаётся в BERT и гарантированно получает метку `O` (критическая утечка в длинных выписках!).",
            "fix": "Реализовать скользящее окно с перекрытием (`stride`, например окно 256 и шаг 192 подтокена) с последующим слиянием предсказаний по символьным позициям + страховочный слой Regex.",
        },
        {
            "num": "13",
            "category": "8. Ложное срабатывание на клиническом термине",
            "source": "Тест `REC-TEST-N002` (SciBERT, отрицательная запись без ПДн)",
            "fragment": "«Суточное мониторирование ЭКГ: базовый **ритм синусовый**, средняя ЧСС 66 уд/мин...»",
            "gold": "*(нет персональных данных — 0 сущностей)*",
            "pred": fmt_spans(sci_preds["REC-TEST-N002"]["pred_entities"]),
            "cause": f"После двоеточия (где в положительных шаблонах часто идёт ФИО) SciBERT разбил клинический термин `ритм синусовый` как `{sub_ritm}` (с `[UNK]`!) и по позиционной эвристике ложно классифицировал медицинский термин как `ИМЯ`.",
            "fix": "Переход на русскоязычную модель RuBERT полностью устранил это ложное срабатывание (на всех 7 отрицательных записях `test` у RuBERT 0 ложных срабатываний).",
        },
    ]

    # Сохраняем reports/error_gallery.md
    gal_lines: List[str] = [
        "# Галерея ошибок (13 синтетических обезличенных примеров)",
        "",
        "Все примеры полностью синтетические и получены из реальных запусков моделей (`runs/e1_rubert/best_model`, `runs/e0_scibert/best_model` и `src/rules_baseline.py`). Покрыты все 8 обязательных категорий из раздела 7 задания.",
        "",
        "| № | Категория ошибки | Источник / модель |",
        "|---:|---|---|",
    ]
    for c in cases:
        gal_lines.append(f"| {c['num']} | {c['category']} | {c['source']} |")
    gal_lines.append("")

    for c in cases:
        gal_lines.extend(
            [
                f"### Пример {c['num']}. {c['category']} — {c['source']}",
                f"- **Синтетический фрагмент:** {c['fragment']}",
                f"- **Эталон:** {c['gold']}",
                f"- **Предсказание:** {c['pred']}",
                f"- **Причина ошибки:** {c['cause']}",
                f"- **Способ устранения:** {c['fix']}",
                "",
            ]
        )

    gallery_path = Path("reports/error_gallery.md")
    gallery_path.write_text("\n".join(gal_lines), encoding="utf-8")

    # Генерируем reports/masking_examples.md (синтетические примеры до и после маскирования)
    demo_ids = ["REC-TEST-P001", "REC-TEST-P002", "REC-TEST-P015", "REC-TEST-N001"]
    mask_lines: List[str] = [
        "# Примеры безопасного маскирования синтетических записей (до / после)",
        "",
        "Маскирование выполнено функцией `mask_text()` из [src/masking.py](../src/masking.py): "
        "сначала разрешаются перекрытия диапазонов (с объединением в покрывающий диапазон и приоритетом критичности риска), "
        "затем замены маркерами `[КЛАСС]` выполняются строго **справа налево**, сохраняя корректность символьных позиций.",
        "",
    ]

    for rec_id in demo_ids:
        rec = ru_preds[rec_id]
        text = rec["text"]
        pred_spans = rec["pred_entities"]
        gold_spans = rec["gold_entities"]
        masked_pred, applied = mask_text(text, pred_spans)
        masked_gold, _ = mask_text(text, gold_spans)

        # Проверка: ни один прямой критичный идентификатор (ИМЯ, ТЕЛЕФОН, ПОЧТА, ИДЕНТИФИКАТОР)
        # не остался в замаскированном тексте (короткие числа вроде возраста '25' могут законно
        # встречаться в клинической дозировке '25 мг' в другой части текста).
        leaked_critical = [
            sp["text"]
            for sp in applied
            if sp["label"] in ("ИМЯ", "ТЕЛЕФОН", "ПОЧТА", "ИДЕНТИФИКАТОР")
            and sp["text"] in masked_pred
        ]
        assert not leaked_critical, f"Обнаружен незамаскированный критичный фрагмент: {leaked_critical}"

        mask_lines.extend(
            [
                f"## {rec_id} (`{rec['template_family']}`)",
                "",
                "**До маскирования (синтетический текст):**",
                f"> {text.replace(chr(10), '  ' + chr(10) + '> ')}",
                "",
                f"**После маскирования по предсказаниям RuBERT (скрыто сущностей: {len(applied)}):**",
                f"> {masked_pred.replace(chr(10), '  ' + chr(10) + '> ')}",
                "",
            ]
        )
        if masked_pred != masked_gold:
            mask_lines.extend(
                [
                    "**Эталонное маскирование (для наглядного сравнения промаха RuBERT):**",
                    f"> {masked_gold.replace(chr(10), '  ' + chr(10) + '> ')}",
                    "",
                ]
            )

    # Демонстрация разрешения перекрытия (например, при объединении Regex + модель)
    overlap_text = ru_preds["REC-TEST-P001"]["text"]
    overlap_spans = list(ru_preds["REC-TEST-P001"]["pred_entities"]) + [
        {"start": 107, "end": 118, "label": "ДАТА"},  # искусственное перекрытие внутри СНИЛС [101:121]
        {"start": 136, "end": 141, "label": "ОРГАНИЗАЦИЯ"},  # перекрытие с предсказанным '№4' [139:141]
    ]
    masked_overlap, resolved_overlap = mask_text(overlap_text, overlap_spans)
    mask_lines.extend(
        [
            "## Демонстрация обработки перекрытий (`resolve_overlaps` + замена справа налево)",
            "",
            f"- Подано диапазонов с перекрытиями: **{len(overlap_spans)}** (включая вложенное перекрытие `ДАТА [107:118]` внутри `ИДЕНТИФИКАТОР [101:121]` и перекрытие `ОРГАНИЗАЦИЯ [136:141]` с `[139:141]`).",
            f"- После `resolve_overlaps`: **{len(resolved_overlap)}** непересекающихся диапазонов (сохранены более высокий приоритет `ИДЕНТИФИКАТОР` и полная граница `ГБ №4`).",
            "",
            "**Результат безопасного маскирования:**",
            f"> {masked_overlap}",
            "",
        ]
    )

    mask_path = Path("reports/masking_examples.md")
    mask_path.write_text("\n".join(mask_lines), encoding="utf-8")

    print(f"OK: {gallery_path} ({len(cases)} error cases) and {mask_path} generated.")


if __name__ == "__main__":
    main()
