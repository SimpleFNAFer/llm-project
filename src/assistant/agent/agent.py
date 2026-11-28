"""Цикл агента. Требования FR-7, FR-8, FR-9 и FR-10."""

import json
import re
from collections.abc import Callable
from decimal import Decimal

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.grounding import find_codes, normalize_code
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

_REFUSAL = "В базе знаний не найдено."
_ERP_UNAVAILABLE = "Данные ERP получить не удалось."
_NUMBER = r"(?<![\w-])-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?![\w-])"
_PRICE = re.compile(
    rf"({_NUMBER})\s*(?:₽|руб(?:лей|ля|ль)?\b)|\b(?:цена|стоимость|стоит)\s*[:=—–]?\s*({_NUMBER})", re.I
)
_QUANTITY = re.compile(
    rf"({_NUMBER})\s*(?:шт|штук[аи]?)\b|\b(?:остаток|в наличии|на складе|осталось)\s*[:=—–]?\s*({_NUMBER})",
    re.I,
)


def _number(raw: str) -> Decimal:
    return Decimal("".join(raw.split()).replace(",", "."))


def _qty_in_question(qty: object, question: str) -> bool:
    if type(qty) is not int or qty <= 0:
        return False
    for match in re.finditer(_NUMBER, question):
        if _number(match[0]) == qty:
            prefix = re.search(r"\b[A-Za-zА-Яа-я]{1,2}\s+$", question[: match.start()])
            if not prefix or normalize_code(f"{prefix[0].strip()} {match[0]}") is None:
                return True
    return False


def _answer_issues(answer: str, question: str, known_codes: set[str], results: list[dict]) -> list[str]:
    issues = sorted(set(find_codes(answer)) - known_codes)
    if not answer.strip():
        issues.append("пустой ответ")
    evidence = "\n".join([question, *(result.get("answer", "") for result in results)])
    for field, pattern, unit in (("price_rub", _PRICE, "руб."), ("qty", _QUANTITY, "шт.")):
        allowed = {_number(a or b) for a, b in pattern.findall(evidence)}
        allowed.update(result[field] for result in results if type(result.get(field)) is int)
        claimed = {_number(a or b) for a, b in pattern.findall(answer)}
        issues.extend(f"{value} {unit}" for value in sorted(claimed - allowed))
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
        {"role": "system", "content": "Отвечай по полученным фактам. Указывай цены в рублях, а остатки в штуках."},
        {"role": "user", "content": question},
    ]
    steps = []
    sources = []
    known_codes = set(find_codes(question))

    while len(steps) < max_steps:
        resp = llm.chat(history, tools=TOOL_SCHEMAS)
        history.append(resp.as_message())

        if not resp.tool_calls:
            results = [step.result for step in steps if step.result is not None]
            if results and all(result.get("refused") for result in results):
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
                    return AgentResult(answer=_REFUSAL, steps=steps, sources=sources, refused=True)
            return AgentResult(answer=answer, steps=steps, sources=sources, refused=answer.strip() == _REFUSAL)

        for tc in resp.tool_calls:
            if len(steps) >= max_steps:
                break
            tc_res = None

            if tc.name not in tools:
                tc_res = {"error": f"Инструмента {tc.name} не существует среди доступных для вызова"}
            elif "_raw" in tc.arguments:
                tc_res = {"error": f"Для инструмента {tc.name} передана строка вместо JSON ({tc.arguments['_raw']})"}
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
                steps.append(ToolStep(tool=tc.name, args=tc.arguments, error=tc_res["error"]))
            history.append(tool_message(tc, tc_res))

    partial = [
        step.result.get("answer") or json.dumps(step.result, ensure_ascii=False)
        for step in steps
        if step.result is not None
    ]
    if any(step.error == _ERP_UNAVAILABLE for step in steps):
        partial.append(_ERP_UNAVAILABLE)
    answer = "\n".join(["Работа прервана: достигнут лимит вызовов.", *partial])
    return AgentResult(answer=answer, steps=steps, sources=sources)
