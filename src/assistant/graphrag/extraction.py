"""Извлечение сущностей и связей из чанка. Требование FR-1."""

import json
import re
from typing import Any, Literal

from pydantic import ValidationError, create_model

from assistant.infra.config import vocabulary
from assistant.infra.grounding import CODE_TYPES, canonical_name, code_type, find_codes
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    RELATION_SIGNATURES,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

JSON_EXAMPLE = {
    "entities": [
        {"type": "ProductLine", "name": "Арктика"},
        {"type": "Model", "name": "AR-210"},
        {"type": "Component", "name": "пусковое реле"},
        {"type": "Part", "name": "P-1042"},
        {"type": "Part", "name": "P-1042B"},
        {"type": "ErrorCode", "name": "E-17"},
        {"type": "Procedure", "name": "SP-104"},
        {"type": "Supplier", "name": "ХолодКомплект"},
    ],
    "relations": [
        {
            "subject_type": "Model",
            "subject": "AR-210",
            "type": "BELONGS_TO",
            "object_type": "ProductLine",
            "object": "Арктика",
        },
        {"subject_type": "Model", "subject": "AR-210", "type": "HAS_PART", "object_type": "Part", "object": "P-1042"},
        {
            "subject_type": "Part",
            "subject": "P-1042",
            "type": "IS_A",
            "object_type": "Component",
            "object": "пусковое реле",
        },
        {
            "subject_type": "ErrorCode",
            "subject": "E-17",
            "type": "INDICATES",
            "object_type": "Component",
            "object": "пусковое реле",
        },
        {
            "subject_type": "ErrorCode",
            "subject": "E-17",
            "type": "FIXED_BY",
            "object_type": "Procedure",
            "object": "SP-104",
        },
        {
            "subject_type": "Part",
            "subject": "P-1042",
            "type": "REPLACED_BY",
            "object_type": "Part",
            "object": "P-1042B",
        },
        {
            "subject_type": "Part",
            "subject": "P-1042B",
            "type": "SUPPLIED_BY",
            "object_type": "Supplier",
            "object": "ХолодКомплект",
        },
        {
            "subject_type": "Model",
            "subject": "AR-210",
            "type": "FAILED",
            "object_type": "Component",
            "object": "пусковое реле",
        },
    ],
}


def _annotation_from_schema(schema: dict, name: str) -> Any:
    """Преобразует типы, используемые в схеме извлечения, в аннотации Pydantic."""
    match schema["type"]:
        case "string":
            return Literal[*schema["enum"]] if "enum" in schema else str
        case "array":
            return list[_annotation_from_schema(schema["items"], f"{name}Item")]
        case "object":
            required = set(schema.get("required", ()))
            fields = {
                field: (_annotation_from_schema(spec, f"{name}_{field}"), ... if field in required else None)
                for field, spec in schema["properties"].items()
            }
            return create_model(name, **fields)
        case other:
            raise ValueError(f"Неподдерживаемый тип в схеме извлечения: {other}")


ExtractionResponse = _annotation_from_schema(EXTRACTION_SCHEMA, "ExtractionResponse")
_MANUAL_PART_ROW = re.compile(r"[-*]\s+.+?\s+[-–—]\s+деталь\s+([^,]+)", re.I)


def _manual_part_relations(text: str) -> list[Relation]:
    title, _, body = text.partition("\n")
    models = [code for code in find_codes(title) if code_type(code) == "Model"]
    if not title.startswith("# ") or len(models) != 1:
        return []

    model = Entity("Model", models[0])
    relations = []
    in_parts = False
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("## "):
            in_parts = line.casefold() == "## состав узлов"
        if in_parts and (match := _MANUAL_PART_ROW.match(line)):
            part = canonical_name("Part", match[1], {})
            if part:
                relations.append(Relation(model, "HAS_PART", Entity("Part", part)))
    return relations


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Возвращает сущности и связи чанка строго по схеме графа.

    Модель вызывается через `llm.chat(..., json_schema=EXTRACTION_SCHEMA)`. Запрос описывает схему
    с направлением каждой связи и содержит хотя бы один пример. Всё, что не подтверждается текстом,
    отбрасывается и считается в `dropped`: код, которого нет в чанке, название не из словаря,
    связь с отброшенным концом. Пригодятся `find_codes` и `canonical_name` из `assistant.infra.grounding`.
    Функция не падает ни на каком ответе модели: одна повторная попытка, затем пустой результат.
    """
    # TODO: проверки по тексту чанка и словарю

    relation_instructions = (
        f"Описания связей для извлечения: {RELATION_SIGNATURES}. "
        "Связи имеют направления. Определяй только эти типы связей. Примеры связей:"
    )
    is_manual = chunk.doc_id.startswith("manual_")
    manual_instructions = ""
    if is_manual:
        manual_instructions = (
            "Бери факты только из блока «Текст чанка». Пример JSON показывает формат ответа.\n"
            "    В разделе «Состав узлов» обработай каждую строку. Если нужные данные указаны, извлеки\n"
            "    модель из заголовка → HAS_PART → деталь, деталь → IS_A → узел и деталь → SUPPLIED_BY → поставщик.\n"
        )
    prompt = f"""
    Найди сущности и связи чанка строго по схеме графа. Не додумывай.
    {manual_instructions}
    Список сущностей для извлечения: {ENTITY_TYPES}. Извлекай только их.
    {relation_instructions}
    - E-17 INDICATES пусковое реле;
    - AR-210 HAS_PART P-1042.

    Пример JSON:
    {json.dumps(JSON_EXAMPLE, ensure_ascii=False)}

    Текст чанка:

    {chunk.text}
    """

    retry_instruction = "\n\nПредыдущий ответ не прошёл проверку. Верни только JSON по заданной схеме."
    for instruction in ("", retry_instruction):
        messages = [{"role": "user", "content": prompt + instruction}]
        resp = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=-1)
        print(resp.content)
        try:
            _validated_response = ExtractionResponse.model_validate_json(resp.content)
        except ValidationError as e:
            print(e)
            continue
        break
    else:
        return ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id)

    codes = find_codes(chunk.text)

    result = ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        dropped=0,
        entities=[],
        relations=[],
    )

    for entity in _validated_response.entities:
        can_name = canonical_name(
            entity_type=entity.type,
            raw=entity.name,
            vocabulary=vocabulary(),
        )
        if can_name is None or entity.type in CODE_TYPES and can_name not in codes:
            result.dropped += 1
        else:
            result.entities.append(Entity(type=entity.type, name=can_name))

    for rel in _validated_response.relations:
        subj_name = canonical_name(
            entity_type=rel.subject_type,
            raw=rel.subject,
            vocabulary=vocabulary(),
        )
        subj_end = False
        if subj_name is not None:
            if rel.subject_type not in CODE_TYPES or subj_name in codes:
                subj_end = True

        obj_name = canonical_name(
            entity_type=rel.object_type,
            raw=rel.object,
            vocabulary=vocabulary(),
        )
        obj_end = False
        if obj_name is not None:
            if rel.object_type not in CODE_TYPES or obj_name in codes:
                obj_end = True

        if not subj_end or not obj_end:
            result.dropped += 1
            continue
        relation = Relation(Entity(rel.subject_type, subj_name), rel.type, Entity(rel.object_type, obj_name))
        if not relation.matches_schema() or (relation.type == "REPLACED_BY" and relation.subject == relation.object):
            result.dropped += 1
            continue
        result.relations.append(relation)

    if is_manual:
        for relation in _manual_part_relations(chunk.text):
            if relation not in result.relations:
                result.relations.append(relation)

    for relation in result.relations:
        for entity in (relation.subject, relation.object):
            if entity not in result.entities:
                result.entities.append(entity)

    return result
