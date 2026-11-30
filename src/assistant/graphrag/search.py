"""Два режима поиска по графу. Требования FR-4, FR-5 и FR-10."""

import re
from itertools import combinations, pairwise

import networkx as nx
from pydantic import BaseModel, Field, ValidationError

from assistant.graphrag.communities import community_edges, failure_breakdown
from assistant.infra.grounding import code_type, find_codes, find_names
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

_REFUSAL = "В базе знаний не найдено."
_NO_EVIDENCE = re.compile(
    r"^(?:ответ:\s*)?(?:в (?:сводке(?: сообщества)?|базе знаний|доступных данных|предоставленных данных)\s+)?"
    r"(?:нет(?:\s+(?:данных|информации)\b|[.!?]*$)|неизвестно\b|не (?:найдено|указан[оаы]?|упоминается)\b)",
    re.I,
)


def _replacement_edges(graph: nx.DiGraph, parts: set[str]) -> set[tuple[str, str]]:
    edges = set()
    pending = list(parts)
    seen = set(parts)

    while pending:
        old = pending.pop()
        for new, attrs in graph[old].items():
            if attrs.get("type") != "REPLACED_BY":
                continue
            edges.add((old, new))
            if new not in seen:
                seen.add(new)
                pending.append(new)

    return edges


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на вопрос о конкретных сущностях по фактам из графа.

    Опорные сущности ищутся без модели: коды через `find_codes`, названия через `find_names`.
    При двух и более опорных сущностях берутся факты на путях длиной до трёх связей между ними
    и цепочки `REPLACED_BY` от деталей на этих путях. При одной берётся окрестность на глубину
    до двух связей. Модель получает пронумерованный список фактов и отвечает только по нему.
    Если в вопросе есть код, которого нет в графе, или фактов нет, возвращается
    `Answer(..., refused=True)` без вызова модели.
    """
    # TODO: опорные сущности, отбор фактов, запрос к модели, источники
    anchors = []
    codes = find_codes(question)
    anchors.extend(f"{code_type(code)}:{code}" for code in codes)
    names = find_names(question, kb.vocabulary)
    anchors.extend(f"{kind}:{name}" for kind, name in names)

    if len(anchors) == 0:
        return Answer(text=_REFUSAL, refused=True)

    for anchor in anchors:
        if anchor not in kb.graph.nodes:
            return Answer(text=_REFUSAL, refused=True)

    facts = []
    graph = kb.graph
    walk = graph.to_undirected(as_view=True)

    if len(anchors) == 1:
        nearby = nx.single_source_shortest_path_length(walk, anchors[0], cutoff=2)
        edges = graph.subgraph(nearby).edges(data=True)
        facts.extend(edges)
    else:
        edge_ids = set()
        parts_on_paths = set()
        for start, end in combinations(anchors, 2):
            for path in nx.all_simple_paths(walk, start, end, cutoff=3):
                parts_on_paths.update(node for node in path if graph.nodes[node].get("type") == "Part")
                for u, v in pairwise(path):
                    if graph.has_edge(u, v):
                        edge_ids.add((u, v))
                    if graph.has_edge(v, u):
                        edge_ids.add((v, u))
        edge_ids.update(_replacement_edges(graph, parts_on_paths))
        facts.extend((u, v, graph.edges[u, v]) for u, v in sorted(edge_ids))

    facts_str = []
    sources = set()
    length = 0
    for u, v, attrs in facts:
        subject = graph.nodes[u].get("name", u.split(":", 1)[-1])
        target = graph.nodes[v].get("name", v.split(":", 1)[-1])
        line = f"{len(facts_str) + 1}. {subject} -{attrs['type']}-> {target}"
        size = len(line) + bool(facts_str)
        if length + size > 8000:
            break
        facts_str.append(line)
        length += size
        sources.update(chunk_id.split("#", 1)[0] for chunk_id in attrs.get("sources", []))
    if not facts_str:
        return Answer(text=_REFUSAL, refused=True)
    facts_text = "\n".join(facts_str)

    prompt = f"""
        Ответь на вопрос строго в соответствии с предоставленными фактами.
        Если для нужной детали есть цепочка REPLACED_BY, назови последнюю деталь в этой цепочке.
        
        Вопрос: {question}

        Факты по номерам:
        {facts_text}
    """
    messages = [{"role": "user", "content": prompt}]

    return Answer(text=llm.chat(messages).content, sources=sorted(sources), facts=facts_str)


bounds = MAP_SCHEMA["properties"]["score"]


class MapResponse(BaseModel):
    answer: str
    score: int = Field(ge=bounds["minimum"], le=bounds["maximum"])


def _has_evidence(answer: str) -> bool:
    text = answer.replace("**", "").strip(" *_`\t\r\n")
    return bool(text) and not _NO_EVIDENCE.match(text)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Отвечает на обзорный вопрос по сводкам сообществ в два шага.

    Шаг map: для каждой сводки модель даёт частичный ответ и оценку полезности от 0 до 10.
    Шаг reduce: частичные ответы с оценкой выше 0 объединяются в итоговый ответ.
    Если таких ответов нет, возвращается `Answer(..., refused=True)`.
    """
    facts: list[str] = []
    answer_evidence: list[tuple[str, str, dict]] = []
    line_vocabulary = {"ProductLine": kb.vocabulary.get("ProductLine", [])}
    requested_lines = {name for _, name in find_names(question, line_vocabulary)}
    line_nodes = {f"ProductLine:{name}" for name in requested_lines}
    failure_overview = (
        bool(requested_lines)
        and re.search(r"\bотказ\w*\b", question, re.I) is not None
        and re.search(r"\b(?:чаще|больше|сколько|частот\w*|количеств\w*|число)\b", question, re.I) is not None
    )

    for community in kb.communities:
        evidence = community_edges(community, kb.graph)
        memberships = {source: target for source, target, attrs in evidence if attrs["type"] == "BELONGS_TO"}
        community_lines = set(memberships.values())
        community_lines.update(node for node in community.nodes if node.startswith("ProductLine:"))
        matching_lines = line_nodes & community_lines
        stats = ""
        if failure_overview:
            evidence = [
                (source, target, attrs)
                for source, target, attrs in evidence
                if memberships.get(source) in line_nodes and attrs["type"] in {"BELONGS_TO", "FAILED"}
            ]
            stats = failure_breakdown(evidence)
        summary = community.summary
        if stats:
            summary += f"\n\nПроверенные числа для запрошенных линеек:\n{stats}"
            answer_evidence.extend(evidence)
        prompt = f"""
            Ответь на вопрос по схеме, опираясь на конкретный факт или число из этой сводки.
            Если сводка не подтверждает ответ именно на этот вопрос, верни {{"answer": "", "score": 0}}.
            Оценку выше 0 ставь только ответу с подтверждающим фактом. Сохраняй данные о линейке или модели.

            Схема:
            {MAP_SCHEMA}

            Вопрос: {question}

            Сводка сообщества:
            {summary}
        """
        messages = [{"role": "user", "content": prompt}]
        response = llm.chat(messages, json_schema=MAP_SCHEMA)
        try:
            partial = MapResponse.model_validate_json(response.content, strict=True)
        except ValidationError:
            continue
        if partial.score <= 0 or not _has_evidence(partial.answer):
            continue
        if requested_lines:
            answer_lines = {name for _, name in find_names(partial.answer, line_vocabulary)}
            if answer_lines - requested_lines or (community_lines and not matching_lines):
                continue
        if failure_overview and not stats:
            continue

        if matching_lines:
            lines = ", ".join(sorted(node.removeprefix("ProductLine:") for node in matching_lines))
            facts.append(f"Линейки: {lines}. {partial.answer}")
        else:
            facts.append(partial.answer)
        if not failure_overview:
            answer_evidence.extend(evidence)

    if not facts:
        return Answer(text=_REFUSAL, refused=True)

    partial_answers = "\n".join(facts)
    if failure_overview:
        partial_answers += f"\n\nИтоговые числа для сравнения:\n{failure_breakdown(answer_evidence)}"
    prompt = f"""
        Ответь, используя только частичные ответы с фактами именно о запрошенной линейке, модели или детали.
        Если приложены итоговые числа, сравнивай частоты по этим числам.
        Если подтверждающих фактов нет, ответь «В базе знаний не найдено.».

        Вопрос: {question}

        Частичные ответы:
        {partial_answers}
    """
    messages = [{"role": "user", "content": prompt}]
    res = llm.chat(messages).content
    if not _has_evidence(res):
        return Answer(text=_REFUSAL, refused=True)
    sources = {chunk_id.split("#", 1)[0] for _, _, attrs in answer_evidence for chunk_id in attrs.get("sources", [])}
    return Answer(text=res, facts=facts, sources=sorted(sources))
