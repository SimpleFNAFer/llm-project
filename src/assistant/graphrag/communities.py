"""Сообщества графа и их сводки. Требование FR-3."""

from collections import Counter

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает узлы на сообщества алгоритмом Лувена с фиксированным `seed`.

    Каждый узел входит ровно в одно сообщество. Поле `summary` здесь остаётся пустым.
    """
    # TODO: снять направление рёбер, разбить с учётом weight, вернуть Community с номерами по порядку
    groups = nx.community.louvain_communities(graph.to_undirected(), weight="weight", seed=42)
    return [Community(community_id=i, nodes=sorted(nodes)) for i, nodes in enumerate(groups)]


def community_edges(community: Community, graph: nx.DiGraph) -> list[tuple[str, str, dict]]:
    """Связи для сводки, включая отказы и линейки моделей сообщества."""
    nodes = set(community.nodes)
    return [
        (source, target, attrs)
        for source, target, attrs in graph.out_edges(community.nodes, data=True)
        if target in nodes or attrs["type"] in {"BELONGS_TO", "FAILED"}
    ]


def failure_breakdown(evidence: list[tuple[str, str, dict]]) -> str:
    """Суммарные веса связей FAILED по моделям, линейкам и узлам."""
    failures_by_model: Counter[str] = Counter()
    failures_by_line: dict[str, Counter[str]] = {}
    model_lines = {source: target for source, target, attrs in evidence if attrs["type"] == "BELONGS_TO"}

    for source, target, attrs in evidence:
        if attrs["type"] != "FAILED":
            continue
        model = source.split(":", 1)[-1]
        if source in model_lines:
            line = model_lines[source].split(":", 1)[-1]
            component = target.split(":", 1)[-1]
            failures_by_line.setdefault(line, Counter())[component] += attrs["weight"]
            model = f"{line}/{model}"
        failures_by_model[model] += attrs["weight"]

    if not failures_by_model:
        return ""
    by_line = {line: dict(counts) for line, counts in failures_by_line.items()}
    return f"Отказы по моделям: {dict(failures_by_model)}. Отказы по линейкам и узлам: {by_line}."


def summarize_community(community: Community, graph: nx.DiGraph, llm: LLMClient) -> str:
    """Сводка сообщества не длиннее 150 слов: какие сущности входят, как связаны, что встречается чаще.

    Все числа считает код по весам рёбер и передаёт модели готовыми. Модель их только формулирует.
    """
    edges = []
    relation_counts: dict[str, int] = {}
    failure_counts: dict[str, int] = {}
    evidence = community_edges(community, graph)

    for source, target, attrs in evidence:
        kind, weight = attrs["type"], attrs["weight"]
        edges.append(f"{source} -{kind}-> {target} (вес {weight})")
        relation_counts[kind] = relation_counts.get(kind, 0) + weight
        if kind == "FAILED":
            failure_counts[target] = failure_counts.get(target, 0) + weight

    stats = failure_breakdown(evidence)
    prompt = f"""
        Сформулируй описание сообщества графа не длиннее 150 слов.
        В описании отрази, какие сущности входят, как связаны, что встречается чаще.

        Данные о сообществе:
        {community.nodes}

        Связи сущностей в сообществе:
        {edges}

        Суммарные веса по типам связей: {relation_counts}
        Частота отказов по компонентам: {failure_counts}
        {stats}
    """
    messages = [{"role": "user", "content": prompt}]

    summary = llm.chat(messages).content
    return " ".join(f"{stats} {summary}".split()[:150])
