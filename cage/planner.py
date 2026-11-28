from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .graph import STAGE_ORDER, DependencyGraph, NodeType


@dataclass(frozen=True)
class Item:
    kind: str
    id: str
    subject: str = "design"


@dataclass
class Plan:
    items: List[Item]
    nodes: Set[str]
    steps: List[str]
    missing: List[str]
    candidates: List[str]
    paths: Dict[Item, Set[str]] = field(default_factory=dict)
    evidence: Dict[Item, Dict[str, List[str]]] = field(default_factory=dict)


def targets(graph: DependencyGraph, item: Item) -> List[str]:
    if item.kind in ("value", "check", "verdict"):
        return [item.id]
    raise ValueError("unknown item kind %r" % item.kind)


def _predecessors(graph: DependencyGraph, node: str, stated: Set[str], producers: Dict[str, List[str]]) -> List[str]:
    kind = graph.node_type(node)
    if kind is NodeType.FACT:
        return [] if node in stated else producers.get(node, [])
    if kind in (NodeType.CALCULATION, NodeType.RULE):
        return graph.reads(node)
    if kind is NodeType.CANDIDATE_MIX:
        return graph.judges(node)
    raise KeyError("node %s is not in the graph" % node)


def backward_closure(graph: DependencyGraph, roots: Iterable[str], stated: Set[str],
                     producers: Dict[str, List[str]]) -> Set[str]:
    seen: Set[str] = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(_predecessors(graph, node, stated, producers))
    return seen


def topological_steps(graph: DependencyGraph, nodes: Set[str], producers: Dict[str, List[str]]) -> List[str]:
    steps = {n for n in nodes if graph.node_type(n) in (NodeType.CALCULATION, NodeType.RULE)}
    after: Dict[str, Set[str]] = {s: set() for s in steps}
    indegree = {s: 0 for s in steps}
    for s in steps:
        for f in graph.reads(s):
            for p in producers.get(f, []):
                if p in steps and s not in after[p]:
                    after[p].add(s)
                    indegree[s] += 1

    def key(s: str) -> Tuple[int, int, str]:
        node = graph.calculations.get(s) or graph.rules.get(s)
        return (STAGE_ORDER.get(node.stage, len(STAGE_ORDER)), 0 if s in graph.calculations else 1, s)

    ready = [key(s) for s in steps if indegree[s] == 0]
    heapq.heapify(ready)
    order: List[str] = []
    while ready:
        s = heapq.heappop(ready)[2]
        order.append(s)
        for t in sorted(after[s]):
            indegree[t] -= 1
            if indegree[t] == 0:
                heapq.heappush(ready, key(t))
    if len(order) != len(steps):
        raise ValueError("the plan contains a cycle; validate the graph first")
    return order


def plan(graph: DependencyGraph, items: Sequence[Item], stated: Iterable[str]) -> Plan:
    stated = set(stated)
    producers = graph.producers()
    paths: Dict[Item, Set[str]] = {}
    for item in items:
        paths[item] = backward_closure(graph, targets(graph, item), stated, producers)
    nodes: Set[str] = set().union(*paths.values()) if paths else set()

    required = {i.id for i in items if i.kind == "value"}
    for n in nodes:
        node = graph.calculations.get(n) or graph.rules.get(n)
        if node is not None:
            required.update(f for f in graph.reads(n) if f not in getattr(node, "optional", []))
    missing = sorted(n for n in nodes & required
                     if graph.node_type(n) is NodeType.FACT and n not in stated and not producers.get(n))
    candidates = sorted({i.id for i in items if i.kind == "verdict"} |
                        {i.subject for i in items if i.kind == "check" and i.subject != "design"})

    evidence: Dict[Item, Dict[str, List[str]]] = {}
    for item, on_path in paths.items():
        deciding: Set[str] = set()
        applicability: Set[str] = set()
        for n in on_path:
            node = graph.calculations.get(n) or graph.rules.get(n)
            if node is not None:
                deciding.update(node.evidence)
                applicability.update(node.applicability)
        evidence[item] = {"deciding": sorted(deciding), "applicability": sorted(applicability)}

    return Plan(items=list(items), nodes=nodes, steps=topological_steps(graph, nodes, producers),
                missing=missing, candidates=candidates, paths=paths, evidence=evidence)
