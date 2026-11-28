from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .completions import admissible_domains, evaluate
from .executor import Answer, Executor
from .facts import Status, TableOfFacts, stated_number, support_check
from .graph import DependencyGraph, Fact
from .interfaces import (ConsistencyCheck, Extracted, FeasibilityCheck, FunctionRegistry, LLMClient,
                         LLMConditionClassifier, LLMFactExtractor, LLMTargetedReReader)
from .planner import Item, Plan, plan
from .prompts import Prompts

NOT_FOUND = "not found"
DOES_NOT_FIT = "does not fit"


@dataclass
class CheckOutcome:
    answer: Answer
    table: TableOfFacts
    plan: Plan
    dropped: List[str] = field(default_factory=list)

    def inputs_to_supply(self) -> List[str]:
        return sorted({m for a in self.answer.items if not a.definite for m in a.missing})

    def to_dict(self) -> Dict[str, Any]:
        out = self.answer.to_dict()
        out.update({"facts": self.table.summary(), "dropped": list(self.dropped),
                    "inputs_to_supply": self.inputs_to_supply(), "plan": list(self.plan.steps)})
        return out


class CAGE:
    def __init__(self, graph: DependencyGraph, registry: FunctionRegistry, client: LLMClient, prompts: Prompts,
                 conventions: Optional[Mapping[str, Any]] = None, is_feasible: Optional[FeasibilityCheck] = None,
                 consistency_check: Optional[ConsistencyCheck] = None) -> None:
        problems = graph.validate(registry)
        if problems:
            raise ValueError("the knowledge model is not valid:\n  " + "\n  ".join(problems))
        self.graph, self.registry = graph, registry
        self.executor = Executor(graph, registry)
        self.extractor = LLMFactExtractor(client, prompts)
        self.classifier = LLMConditionClassifier(client, prompts)
        self.rereader = LLMTargetedReReader(client, prompts)
        self.conventions = dict(conventions or {})
        self.is_feasible = is_feasible
        self.consistency_check = consistency_check or (lambda facts: [])

    @property
    def schema(self) -> List[Fact]:
        return [f for f in self.graph.facts.values() if f.statement and not f.classified]

    def check(self, request: str, items: Sequence[Item]) -> CheckOutcome:
        table = TableOfFacts()
        dropped: List[str] = []
        named: Dict[str, List[Any]] = {}

        self._take(self.extractor.extract(request, self.schema), request, table, dropped, named)
        table.presume(self.conventions)

        p = plan(self.graph, items, table.known())
        for f in sorted(p.nodes):
            fact = self.graph.facts.get(f)
            if fact is not None and fact.classified and table.status(f) is Status.MISSING:
                definitions = [self.graph.provisions[d] for d in fact.defined_by]
                value = self.classifier.classify(request, fact, definitions)
                if value is not None:
                    table.set(f, value, Status.CLASSIFIED)

        suspect = self.consistency_check(table.values())
        for f in suspect:
            table.set(f, None, Status.MISSING)
        p = plan(self.graph, items, table.known())
        ask = [f for f in p.missing
               if self.graph.facts[f].statement and not self.graph.facts[f].classified and f not in named]
        ask = sorted(set(ask) | set(suspect))
        reasons = {f: DOES_NOT_FIT if f in suspect else NOT_FOUND for f in ask}
        self._take(self.rereader.reread(request, [self.graph.facts[f] for f in ask], reasons),
                   request, table, dropped, named)

        p = plan(self.graph, items, table.known())
        domains, unknown = admissible_domains(self.graph, p.missing, named)
        answer = evaluate(self.executor, p, table.values(), domains, self.is_feasible)
        if unknown:
            answer.notes.append("no admissible values, left unknown: %s" % ", ".join(unknown))
        return CheckOutcome(answer, table, p, dropped)

    def _take(self, extracted: Extracted, request: str, table: TableOfFacts, dropped: List[str],
              named: Dict[str, List[Any]]) -> None:
        kept, refused = support_check(extracted, request, {f.id: f for f in self.graph.facts.values()})
        dropped.extend(refused)
        for f, entry in kept.items():
            table.set(f, entry.value, Status.STATED, entry.quote)
        for f, e in extracted.items():
            fact = self.graph.facts.get(f)
            alternatives = e.get("alternatives") if isinstance(e, Mapping) else None
            if fact is None or e.get("value") is not None or not alternatives:
                continue
            if fact.must_be_stated:
                alternatives = [v for v in alternatives if isinstance(v, (int, float)) and not isinstance(v, bool)
                                and stated_number(float(v), fact.unit, request)]
            if alternatives:
                named[f] = list(alternatives)
