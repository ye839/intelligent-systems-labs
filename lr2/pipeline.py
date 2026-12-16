import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# -*- coding: utf-8 -*-
"""LR2: сборка контекста, промпты и схема ответа.

Правила бюджета и сборки — из методички (п. 3.3):
  * бюджет 2048 входных токенов после применения шаблона диалога;
  * документы идут в порядке выдачи поиска, внутри документа предложения
    нумеруются исходными номерами;
  * если документ не помещается целиком — добавляем столько предложений,
    сколько входит, и останавливаемся.
"""
import json
import re


BUDGET_TOKENS = 2048

# Точная схема из приложения к методичке
RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "verdict",
        "strict": True,
        "additionalProperties": False,
        "schema": {
            "type": "object",
            "required": ["label", "doc_id", "sentences"],
            "properties": {
                "label": {"enum": ["SUPPORT", "CONTRADICT", "NOINFO"]},
                "doc_id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "sentences": {"type": "array", "items": {"type": "integer"}},
            },
        },
    },
}

SYSTEM_RAG = (
    "Ты — система проверки научных утверждений. Тебе дан фрагмент коллекции "
    "аннотаций. Реши, подтверждает ли коллекция утверждение (SUPPORT), "
    "опровергает его (CONTRADICT) или в коллекции нет нужного обоснования (NOINFO). "
    "Опирайся только на переданные документы. Если для SUPPORT или CONTRADICT "
    "называешь документ, укажи номера предложений-обоснований строго из этого документа. "
    "Верни один JSON-объект без пояснений и без markdown: "
    '{"label": "SUPPORT|CONTRADICT|NOINFO", "doc_id": "строка или null", '
    '"sentences": [целые числа]}. Поле sentences — массив ЦЕЛЫХ чисел (номера предложений '
    "из переданного документа), без текста и без кавычек."
)

SYSTEM_LLM_ONLY = (
    "Ты — система проверки научных утверждений. Ответь, верно ли утверждение, "
    "опираясь только на собственные знания: SUPPORT, CONTRADICT или NOINFO "
    "(если знаний не хватает). Для NOINFO верни doc_id = null и пустой список предложений. "
    "Ответ — только JSON по схеме."
)

SYSTEM_ORACLE = (
    "Ты — система проверки научных утверждений. Ниже — фрагмент эталонного "
    "свидетельства. Реши, подтверждает он утверждение (SUPPORT) или опровергает "
    "(CONTRADICT), и укажи номера предложений-обоснований. "
    "Верни один JSON-объект без пояснений и без markdown. Поле label — ровно одно "
    "слово: SUPPORT или CONTRADICT (без черты и без перечисления вариантов). "
    "Поле doc_id — идентификатор из строки «Документ: N» в свидетельстве, а не из примера. "
    "Поле sentences — массив целых чисел из номеров [n] этого свидетельства; текст "
    "предложений не переписывай. Пример формы ответа (числа условные): "
    '{"label": "SUPPORT", "doc_id": "N", "sentences": [4]}. '
    "Ответ короче 60 токенов."
)


def est_tokens(text):
    """Оценка числа токенов, если токенизатор модели недоступен: ~4 символа на токен."""
    return max(1, (len(text) + 3) // 4)


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def doc_sentences(doc):
    """Предложения документа: сначала заголовок, затем текст (как в методичке)."""
    sents = []
    if doc.get("title"):
        sents.append(doc["title"].strip())
    sents.extend(split_sentences(doc.get("text", "")))
    return sents


def format_doc(doc, sentences_idx=None):
    """Документ в виде, который видит модель: <id> заголовок + [n] предложение."""
    sents = doc_sentences(doc)
    lines = [f"<doc id={doc['id']}>"]
    for i, s in enumerate(sents):
        if sentences_idx is None or i in sentences_idx:
            lines.append(f"[{i}] {s}")
    lines.append("</doc>")
    return "\n".join(lines)


def build_context(ranked_ids, corpus, budget=BUDGET_TOKENS, system_text=SYSTEM_RAG,
                  claim_text="", question_suffix=""):
    """Собирает контекст в порядке выдачи, пока не исчерпан бюджет.

    Возвращает: текст контекста, список переданных документов,
    dict doc_id -> множество переданных номеров предложений, оценку токенов.
    """
    head = system_text + "\n\nУтверждение: " + claim_text + "\n\nДокументы:\n"
    used = est_tokens(head + question_suffix)
    chunks, passed, passed_sentences = [], [], {}

    for doc_id in ranked_ids:
        doc = corpus[doc_id]
        sents = doc_sentences(doc)
        accepted = []
        for i, sent in enumerate(sents):
            piece = f"[{i}] {sent}"
            cost = est_tokens(piece + "\n")
            if used + cost > budget:
                break
            used += cost
            accepted.append(i)
        if not accepted:
            break
        chunks.append(format_doc(doc, set(accepted)))
        passed.append(doc_id)
        passed_sentences[doc_id] = set(accepted)
        if used >= budget:
            break
    return "\n\n".join(chunks), passed, passed_sentences, used


def user_message_rag(claim, context):
    return (f"Утверждение: {claim}\n\nДокументы:\n{context}\n\n"
            f"Верни JSON: label, doc_id, sentences.")


def user_message_llm_only(claim):
    return f"Утверждение: {claim}\n\nОтветь JSON: label, doc_id, sentences."


def user_message_oracle(claim, evidence_text):
    return (f"Утверждение: {claim}\n\nСвидетельство:\n{evidence_text}\n\n"
            f'Ответь одним JSON вида {{"label":"SUPPORT","doc_id":"12345","sentences":[0]}} '
            f"(label — SUPPORT или CONTRADICT; sentences — номера предложений числами).")


def gold_evidence(claim, corpus):
    """Эталонный текст для режима oracle: документ и предложения из разметки."""
    for doc_id, groups in (claim.get("evidence") or {}).items():
        doc = corpus.get(str(doc_id))
        if not doc:
            continue
        sents = doc_sentences(doc)
        lines = []
        for group in groups:
            for idx in group.get("sentences", []):
                if 0 <= idx < len(sents):
                    lines.append(f"[{idx}] {sents[idx]}")
        if lines:
            return doc["id"], f"Документ: {doc['id']}\n" + "\n".join(lines)
    return None, None


def parse_answer(raw):
    """Разбор ответа модели: JSON или None, если разобрать не удалось."""
    if not raw:
        return None, "пустой ответ"
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"не JSON: {exc}"
    if not isinstance(obj, dict):
        return None, "не объект"
    label = obj.get("label")
    if label not in ("SUPPORT", "CONTRADICT", "NOINFO"):
        return None, f"неизвестная метка {label!r}"
    doc_id = obj.get("doc_id")
    if doc_id is not None and not isinstance(doc_id, (str, int)):
        return None, "doc_id не строка"
    sents = obj.get("sentences")
    if not isinstance(sents, list):
        return None, "sentences не список"
    clean = []
    for x in sents:
        if isinstance(x, bool):
            return None, "sentences: bool вместо числа"
        if isinstance(x, int):
            clean.append(x)
        elif isinstance(x, str) and x.strip().lstrip("-").isdigit():
            clean.append(int(x.strip()))
        else:
            return None, "sentences: не номер предложения"
    sents = clean
    return {"label": label,
            "doc_id": None if doc_id is None else str(doc_id),
            "sentences": sents}, None
