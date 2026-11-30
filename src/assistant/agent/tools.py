"""Инструменты агента. Требование FR-6."""

from collections.abc import Callable

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpClient, ErpNotFound, ErpRejected
from assistant.infra.grounding import code_type, normalize_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]
ERP_NOT_FOUND = "erp_not_found"

# Описания пяти инструментов в формате function calling:
# search_knowledge, summarize_topic, check_stock, get_price, create_service_order.
# TODO: заполните список. У параметра warehouse четыре склада задаются перечислением.
TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": "Выполняет local_search",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string"
                    }
                },
                "required": ["question"],
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "summarize_topic",
            "description": "Выполняет global_search",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string"
                    }
                },
                "required": ["question"],
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_stock",
            "description": "Проверяет наличие детали на складе и признак discontinued",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string"
                    },
                    "warehouse": {
                        "type": "string",
                        "enum": WAREHOUSES
                    }
                },
                "required": ["part_id", "warehouse"],
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_price",
            "description": "Получает цену детали в рублях и признак discontinued",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string"
                    }
                },
                "required": ["part_id"],
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "create_service_order",
            "description": "Создаёт заказ и возвращает его номер",
            "parameters": {
                "type": "object",
                "properties": {
                    "part_id": {
                        "type": "string"
                    },
                    "warehouse": {
                        "type": "string",
                        "enum": WAREHOUSES
                    },
                    "qty": {
                        "type": "integer",
                        "minimum": 1,
                    },
                    "model": {
                        "type": "string"
                    }
                },
                "required": ["part_id", "warehouse", "qty", "model"],
            }
        }
    },
]


def _typed_code(raw: object, kind: str) -> str | None:
    code = normalize_code(raw) if isinstance(raw, str) else None
    return code if code is not None and code_type(code) == kind else None


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp: ErpClient) -> dict[str, Callable[..., dict]]:
    """Словарь «имя инструмента -> функция». Каждая функция возвращает словарь.

    Функция проверяет свои аргументы до обращения к ERP: склад из списка, номер детали вида P-1042
    или P-1042B, количество больше нуля. При ошибке возвращает {"error": "..."} и ничего не выполняет.
    `ErpNotFound` и `ErpRejected` превращаются в {"error": "..."} с разным текстом, чтобы исходы
    оставались различимыми. `ErpUnavailable` передаётся дальше: повторы делает агент (FR-8).
    """
    # TODO: пять функций поверх local_search, global_search и клиента ERP

    def search_knowledge(question: str) -> dict:
        if not isinstance(question, str):
            return {"error": "Вопрос должен быть строкой"}
        result = local_search(question=question, kb=kb, llm=llm)
        return {
            "answer": result.text,
            "facts": result.facts,
            "sources": result.sources,
            "refused": result.refused,
        }
    
    def summarize_topic(question: str) -> dict:
        if not isinstance(question, str):
            return {"error": "Вопрос должен быть строкой"}
        result = global_search(question=question, kb=kb, llm=llm)
        return {
            "answer": result.text,
            "sources": result.sources,
            "refused": result.refused,
        }
    
    def check_stock(part_id: str, warehouse: str):
        if warehouse not in WAREHOUSES:
            return {"error": f"Указанный склад ({warehouse}) не существует или недоступен"}
        part_code = _typed_code(part_id, "Part")
        if part_code is None:
            return {"error": f"Некорректный код детали ({part_id})"}
        try:
            result = erp.get_stock(part_id=part_code, warehouse=warehouse)
        except ErpNotFound as e:
            return {"error": f"Деталь не найдена в ERP: {e}", "error_code": ERP_NOT_FOUND}
        except ErpRejected as e:
            return {"error": f"ERP ответил отказом: {e}"}
        return result
    
    def get_price(part_id: str):
        part_code = _typed_code(part_id, "Part")
        if part_code is None:
            return {"error": f"Некорректный код детали ({part_id})"}
        try:
            result = erp.get_price(part_id=part_code)
        except ErpNotFound as e:
            return {"error": f"Деталь не найдена в ERP: {e}", "error_code": ERP_NOT_FOUND}
        except ErpRejected as e:
            return {"error": f"ERP ответил отказом: {e}"}
        return result

    def create_service_order(part_id: str, warehouse: str, qty: int, model: str):
        model_code = _typed_code(model, "Model")
        if model_code is None:
            return {"error": f"Некорректный код модели ({model})"}
        if type(qty) is not int or qty <= 0:
            return {"error": f"Количество деталей должно быть положительным целым числом (qty={qty})"}
        if warehouse not in WAREHOUSES:
            return {"error": f"Указанный склад ({warehouse}) не существует или недоступен"}
        part_code = _typed_code(part_id, "Part")
        if part_code is None:
            return {"error": f"Некорректный код детали ({part_id})"}
        try:
            result = erp.create_order(part_id=part_code, warehouse=warehouse, qty=qty, model=model_code)
        except ErpNotFound as e:
            return {"error": f"Деталь не найдена в ERP: {e}", "error_code": ERP_NOT_FOUND}
        except ErpRejected as e:
            return {"error": f"ERP ответил отказом: {e}"}
        return result

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
