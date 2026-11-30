"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable
from decimal import Decimal

from assistant.agent.tools import ERP_NOT_FOUND, TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

_REFUSAL = "В базе знаний не найдено."
_ERP_UNAVAILABLE = "Данные ERP получить не удалось."
_NUMBER = r"(?<![\w-])-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?![\w-])"
_MONEY_UNIT = r"(?:₽|руб(?:лей|ля|ль)?\b)"
_ITEM_UNIT = r"(?:шт|штук[аи]?|детал(?:ь|и|ей))\b"
_PRICE = re.compile(rf"({_NUMBER})\s*{_MONEY_UNIT}|\b(?:цена|стоимость|стоит)\s*[:=—–]?\s*({_NUMBER})", re.I)
_QUANTITY = re.compile(
    rf"({_NUMBER})\s*(?:шт|штук[аи]?)\b|\b(?:остаток|в наличии|на складе|осталось)\s*[:=—–]?\s*({_NUMBER})",
    re.I,
)
_ORDER_QTY_PREFIX = re.compile(
    r"\b(?:количеств[ое](?: деталей)?|закажи(?:те)?|оформи(?:те)? заказ(?: на)?)\s*[:=—–]?\s*$", re.I
)
_STOCK_CONTEXT = re.compile(r"\b(?:остаток|в наличии|осталось|есть)\b", re.I)
_CLAUSE_BREAK = re.compile(r"[\n;]+|,\s+(?=\D)|(?<=[.!?])\s+(?=[А-ЯЁA-Z])")
_WAREHOUSE_FORMS = {
    "Москва": r"\bмоскв[аеуы]\b",
    "Санкт-Петербург": r"\bсанкт-петербург[аеу]?\b",
    "Казань": r"\bказан[ьи]\b",
    "Новосибирск": r"\bновосибирск[аеу]?\b",
}
_WAREHOUSE_MENTION = re.compile(r"\b(?:на складе\s+(?:в\s+)?|[Вв]\s+)([А-ЯЁ][а-яё]+(?:-[А-ЯЁа-яё]+)?)\b")
_ORDER_ID = re.compile(r"\bSO-\d+\b", re.I)
_TOOL_PARAMETERS = {schema["function"]["name"]: schema["function"]["parameters"] for schema in TOOL_SCHEMAS}


def _number(raw: str) -> Decimal:
    return Decimal("".join(raw.split()).replace(",", "."))


def _qty_in_question(qty: object, question: str) -> bool:
    if type(qty) is not int or qty <= 0:
        return False
    quantities = set()
    for match in re.finditer(_NUMBER, question):
        before, after = question[: match.start()], question[match.end() :].lstrip()
        if re.match(_MONEY_UNIT, after, re.I):
            continue
        item_unit = re.match(_ITEM_UNIT, after, re.I)
        if _ORDER_QTY_PREFIX.search(before) or (
            item_unit
            and not _STOCK_CONTEXT.search(_CLAUSE_BREAK.split(before)[-1])
            and not re.match(r"[.\s]*(?:в наличии|на складе)\b", after[item_unit.end() :], re.I)
        ):
            prefix = re.search(r"\b[A-Za-zА-Яа-я]{1,2}\s+$", before)
            if not prefix or normalize_code(f"{prefix[0].strip()} {match[0]}") is None:
                quantities.add(_number(match[0]))
    return quantities == {qty}


def _valid_tool_args(name: str, args: dict) -> bool:
    schema = _TOOL_PARAMETERS.get(name)
    if schema is None:
        return True
    props = schema["properties"]
    return set(schema["required"]) <= args.keys() <= props.keys() and all(
        (isinstance(value, str) if props[key]["type"] == "string" else type(value) is int)
        and ("enum" not in props[key] or value in props[key]["enum"])
        for key, value in args.items()
    )


def _parts(text: str) -> set[str]:
    return {code for code in find_codes(text) if code.startswith("P-")}


def _warehouses(text: str) -> set[str]:
    warehouses = {name for name, pattern in _WAREHOUSE_FORMS.items() if re.search(pattern, text, re.I)}
    for mention in _WAREHOUSE_MENTION.findall(text):
        if not any(re.fullmatch(pattern, mention, re.I) for pattern in _WAREHOUSE_FORMS.values()):
            warehouses.add(mention)
    return warehouses


def _claims(text: str, pattern: re.Pattern):
    parts, warehouses = set(), set()
    for clause in _CLAUSE_BREAK.split(text):
        parts = _parts(clause) or parts
        warehouses = _warehouses(clause) or warehouses
        for a, b in pattern.findall(clause):
            yield parts, warehouses, _number(a or b)


def _answer_issues(answer: str, question: str, known_codes: set[str], results: list[dict]) -> list[str]:
    issues = sorted(set(find_codes(answer)) - known_codes)
    known_orders = {code.upper() for code in _ORDER_ID.findall(question)}
    known_orders.update(result["order_id"].upper() for result in results if isinstance(result.get("order_id"), str))
    issues.extend(sorted({code.upper() for code in _ORDER_ID.findall(answer)} - known_orders))
    if not answer.strip():
        issues.append("пустой ответ")
    question_parts, question_warehouses = _parts(question), _warehouses(question)
    for field, pattern, unit in (("price_rub", _PRICE, "руб."), ("qty", _QUANTITY, "шт.")):
        stock = field == "qty"
        allowed = {
            (normalize_code(result["part_id"]), result.get("warehouse") if stock else None, result[field])
            for result in results
            if type(result.get(field)) is int and isinstance(result.get("part_id"), str)
        }
        for text in (question, *(result.get("answer", "") for result in results)):
            for parts, warehouses, value in _claims(text, pattern):
                parts = parts or question_parts
                warehouses = (warehouses or question_warehouses) if stock else {None}
                if len(parts) == len(warehouses) == 1:
                    allowed.add((next(iter(parts)), next(iter(warehouses)), value))
        for parts, warehouses, value in _claims(answer, pattern):
            parts = parts or question_parts or {part for part, _, _ in allowed if part is not None}
            if not stock:
                warehouses = {None}
            elif not warehouses:
                warehouses = question_warehouses or {warehouse for part, warehouse, _ in allowed if part in parts}
            if len(parts) == len(warehouses) == 1 and (next(iter(parts)), next(iter(warehouses)), value) in allowed:
                continue
            context = ", ".join(sorted(parts | {warehouse for warehouse in warehouses if warehouse}))
            issues.append(f"{value} {unit} ({context or 'деталь не указана'})")
    if re.fullmatch(_NUMBER, answer.strip().rstrip(".")) and (
        any("price_rub" in result or "qty" in result for result in results)
        or re.search(r"\b(?:цена|стоит|остаток|склад[аеу]?)\b", question, re.I)
    ):
        issues.append("у числа нет единицы измерения и привязки к детали")
    return issues


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict[str, Callable[..., dict]],
    *,
    max_steps: int = 6,
    confirm: bool = False,
) -> AgentResult:
    """Ведёт диалог с моделью в цикле «рассуждение, вызов инструмента, наблюдение».

    Модель получает `TOOL_SCHEMAS` через `llm.chat(..., tools=...)`. Каждый вызов записывается
    в `steps` как `ToolStep`. Агент сам проверяет номер детали в аргументах (он должен встречаться
    в вопросе или в результатах прошлых инструментов), количество в заказе (должно быть названо
    пользователем) и повторные вызовы. При `ErpUnavailable` вызов повторяется до двух раз.
    Заказ создаётся только при `confirm=True`, иначе агент возвращает `needs_confirmation=True`
    и `pending_action`. Перед выдачей ответа коды, цены и остатки сверяются с вопросом
    и результатами инструментов.
    """
    cache = {}
    history = [
        {
            "role": "system",
            "content": "Для фактов о моделях, ошибках, регламентах и деталях вызывай search_knowledge. "
            "Для обзоров используй summarize_topic. "
            "Цену известной детали запрашивай через get_price, остаток через check_stock. "
            "Если код нужной детали неизвестен, сначала найди его через search_knowledge. "
            "Если поиск не подтвердил нужную деталь, сообщи, что данных недостаточно. "
            "У каждой цены укажи код детали и рубли. "
            "У каждого остатка укажи код детали, склад и количество в штуках. Разные факты пиши отдельными строками.",
        },
        {"role": "user", "content": question},
    ]
    steps = []
    sources = []
    known_codes = set(find_codes(question))
    erp_not_found = False

    while len(steps) < max_steps:
        resp = llm.chat(history, tools=TOOL_SCHEMAS)
        history.append(resp.as_message())

        if not resp.tool_calls:
            results = [step.result for step in steps if step.result is not None]
            if (erp_not_found or results) and all(result.get("refused") for result in results):
                return AgentResult(answer=_REFUSAL, steps=steps, sources=sources, refused=True)

            answer = resp.content
            issues = _answer_issues(answer, question, known_codes, results)
            if issues:
                correction = "Исправь ответ, используй только известные факты. "
                correction += f"Не подтверждено: {', '.join(issues)}."
                history.append({"role": "user", "content": correction})
                corrected = llm.chat(history)
                answer = corrected.content
                if corrected.tool_calls or _answer_issues(answer, question, known_codes, results):
                    answer = _REFUSAL
            refused = answer.strip() == _REFUSAL
            for order_id in dict.fromkeys(
                result["order_id"] for result in results if isinstance(result.get("order_id"), str)
            ):
                if order_id.casefold() not in answer.casefold():
                    answer += f"\nНомер созданного заказа: {order_id}."
            return AgentResult(answer=answer, steps=steps, sources=sources, refused=refused)

        for tc in resp.tool_calls:
            if len(steps) >= max_steps:
                break
            tc_res = None

            if tc.name not in tools:
                tc_res = {"error": f"Инструмента {tc.name} не существует среди доступных для вызова"}
            elif "_raw" in tc.arguments:
                tc_res = {"error": f"Для инструмента {tc.name} передана строка вместо JSON ({tc.arguments['_raw']})"}
            elif not _valid_tool_args(tc.name, tc.arguments):
                tc_res = {"error": f"Некорректные аргументы инструмента {tc.name}. Проверь его схему"}
            elif "part_id" in tc.arguments:
                raw = tc.arguments["part_id"]
                part_id = normalize_code(raw) if isinstance(raw, str) else None
                if part_id not in known_codes:
                    tc_res = {"error": f"Деталь {raw} не найдена. Вызови search_knowledge"}
            if tc_res is not None:
                steps.append(ToolStep(tool=tc.name, args=tc.arguments, error=tc_res["error"]))
                history.append(tool_message(tc, tc_res))
                continue

            if tc.name == "create_service_order":
                if not _qty_in_question(tc.arguments.get("qty"), question):
                    return AgentResult(answer="Уточните количество деталей для заказа.", steps=steps, sources=sources)

                if not confirm:
                    return AgentResult(
                        answer="Необходимо подтверждение создания заказа.",
                        steps=steps,
                        sources=sources,
                        needs_confirmation=True,
                        pending_action={"tool": tc.name, "args": tc.arguments},
                    )

            cache_key = (tc.name, json.dumps(tc.arguments, sort_keys=True))
            if cache_key in cache:
                tc_res = cache[cache_key]
            else:
                for _ in range(3):
                    try:
                        tc_res = tools[tc.name](**tc.arguments)
                        break
                    except ErpUnavailable:
                        continue
                else:
                    tc_res = {"error": _ERP_UNAVAILABLE}
                cache[cache_key] = tc_res

            if "error" not in tc_res:
                sources.extend(source for source in tc_res.get("sources", []) if source not in sources)
                known_codes.update(find_codes(json.dumps(tc_res, ensure_ascii=False)))
                steps.append(ToolStep(tool=tc.name, args=tc.arguments, result=tc_res))
            else:
                erp_not_found |= tc_res.get("error_code") == ERP_NOT_FOUND
                steps.append(ToolStep(tool=tc.name, args=tc.arguments, error=tc_res["error"]))
            history.append(tool_message(tc, tc_res))

    partial = [
        step.result.get("answer") or json.dumps(step.result, ensure_ascii=False)
        for step in steps
        if step.result is not None
    ]
    if any(step.error == _ERP_UNAVAILABLE for step in steps):
        partial.append(_ERP_UNAVAILABLE)
    refused = erp_not_found and all(step.result is None or step.result.get("refused") for step in steps)
    if refused and _REFUSAL not in partial:
        partial.append(_REFUSAL)
    answer = "\n".join(["Работа прервана: достигнут лимит вызовов.", *partial])
    return AgentResult(answer=answer, steps=steps, sources=sources, refused=refused)
