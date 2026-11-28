from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from . import conditions

STAGES = ("member", "material", "mix")
STAGE_ORDER = {name: i for i, name in enumerate(STAGES)}


class NodeType(str, Enum):
    PROVISION = "provision"
    FACT = "fact"
    CALCULATION = "calculation"
    RULE = "rule"
    CANDIDATE_MIX = "candidate_mix"


class RelationType(str, Enum):
    CROSS_REFERENCE = "cross_reference"
    APPLICABILITY = "applicability"
    CALCULATION = "calculation"
    CHECK = "check"
    EVIDENCE = "evidence"


@dataclass
class Provision:
    id: str
    text: str = ""
    source: str = ""
    kind: str = "clause"


@dataclass
class Fact:
    id: str
    type: str = "number"
    unit: Optional[str] = None
    description: str = ""
    statement: bool = True
    must_be_stated: bool = False
    zero_needs_quote: bool = False
    classified: bool = False
    values: Optional[List[Any]] = None
    defined_by: List[str] = field(default_factory=list)
    admissible: Optional[List[Any]] = None


@dataclass
class Calculation:
    id: str
    function: str
    inputs: List[str]
    outputs: List[str]
    optional: List[str] = field(default_factory=list)
    tables: List[str] = field(default_factory=list)
    applies: str = "always"
    stage: str = "member"
    evidence: List[str] = field(default_factory=list)
    applicability: List[str] = field(default_factory=list)


@dataclass
class Rule:
    id: str
    function: str
    inputs: List[str]
    subject: str = "design"
    mix_inputs: List[str] = field(default_factory=list)
    applies: str = "always"
    stage: str = "member"
    evidence: List[str] = field(default_factory=list)
    applicability: List[str] = field(default_factory=list)


@dataclass
class CandidateMix:
    id: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Premise:
    source: str
    target: str
    kind: str
    quote_source: str = ""
    quote_target: str = ""


Edge = Tuple[str, RelationType, str]


@dataclass
class DependencyGraph:
    provisions: Dict[str, Provision] = field(default_factory=dict)
    facts: Dict[str, Fact] = field(default_factory=dict)
    calculations: Dict[str, Calculation] = field(default_factory=dict)
    rules: Dict[str, Rule] = field(default_factory=dict)
    candidates: Dict[str, CandidateMix] = field(default_factory=dict)
    citations: List[Tuple[str, str]] = field(default_factory=list)
    premises: List[Premise] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DependencyGraph":
        def table(kind, rows):
            return {row["id"]: kind(**row) for row in rows or []}
        return cls(provisions=table(Provision, data.get("provisions")),
                   facts=table(Fact, data.get("facts")),
                   calculations=table(Calculation, data.get("calculations")),
                   rules=table(Rule, data.get("rules")),
                   candidates=table(CandidateMix, data.get("candidates")),
                   citations=[tuple(c) for c in data.get("citations") or []],
                   premises=[Premise(**p) for p in data.get("premises") or []])

    def node_type(self, node_id: str) -> Optional[NodeType]:
        for kind, table in ((NodeType.PROVISION, self.provisions), (NodeType.FACT, self.facts),
                            (NodeType.CALCULATION, self.calculations), (NodeType.RULE, self.rules),
                            (NodeType.CANDIDATE_MIX, self.candidates)):
            if node_id in table:
                return kind
        return None

    def reads(self, node_id: str) -> List[str]:
        node = self.calculations.get(node_id) or self.rules.get(node_id)
        if node is None:
            return []
        extra = node.optional if isinstance(node, Calculation) else []
        out: List[str] = []
        for f in list(node.inputs) + list(extra) + conditions.keys(node.applies):
            if f not in out:
                out.append(f)
        return out

    def producers(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for calc in self.calculations.values():
            for f in calc.outputs:
                out.setdefault(f, []).append(calc.id)
        return out

    def judges(self, candidate_id: str) -> List[str]:
        return [r.id for r in self.rules.values() if r.subject == "candidate" and candidate_id in self.candidates]

    def edges(self) -> List[Edge]:
        E: List[Edge] = [(a, RelationType.CROSS_REFERENCE, b) for a, b in self.citations]
        E += [(p.source, RelationType.CROSS_REFERENCE, p.target) for p in self.premises]
        for node in list(self.calculations.values()) + list(self.rules.values()):
            E += [(p, RelationType.APPLICABILITY, node.id) for p in node.applicability]
            E += [(node.id, RelationType.EVIDENCE, p) for p in node.evidence]
        for calc in self.calculations.values():
            E += [(f, RelationType.CALCULATION, calc.id) for f in self.reads(calc.id)]
            E += [(t, RelationType.CALCULATION, calc.id) for t in calc.tables]
            E += [(calc.id, RelationType.CALCULATION, f) for f in calc.outputs]
        for rule in self.rules.values():
            E += [(f, RelationType.CHECK, rule.id) for f in self.reads(rule.id)]
            if rule.subject == "candidate":
                E += [(rule.id, RelationType.CHECK, m) for m in self.candidates]
        return E

    def validate(self, registry: Any = None) -> List[str]:
        problems: List[str] = []
        seen: Dict[str, str] = {}
        for kind, table in (("provision", self.provisions), ("fact", self.facts), ("calculation", self.calculations),
                            ("rule", self.rules), ("candidate_mix", self.candidates)):
            for node_id in table:
                if node_id in seen:
                    problems.append("id %s used by a %s and a %s" % (node_id, seen[node_id], kind))
                seen[node_id] = kind

        def need_provision(pid: str, where: str) -> None:
            if pid not in self.provisions:
                problems.append("%s: provision %s does not exist" % (where, pid))

        for a, b in self.citations:
            need_provision(a, "citation")
            need_provision(b, "citation of %s" % a)
        for p in self.premises:
            need_provision(p.source, "premise")
            need_provision(p.target, "premise of %s" % p.source)
            for pid, quote in ((p.source, p.quote_source), (p.target, p.quote_target)):
                text = " ".join(self.provisions[pid].text.split()).lower() if pid in self.provisions else ""
                if not quote or " ".join(quote.split()).lower() not in text:
                    problems.append("premise %s -> %s: quotation not found in %s" % (p.source, p.target, pid))

        for fact in self.facts.values():
            for pid in fact.defined_by:
                need_provision(pid, fact.id)
        for node in list(self.calculations.values()) + list(self.rules.values()):
            for pid in node.evidence + node.applicability + getattr(node, "tables", []):
                need_provision(pid, node.id)
            written = node.outputs if isinstance(node, Calculation) else []
            for f in self.reads(node.id) + list(written):
                if f not in self.facts:
                    problems.append("%s: fact %s does not exist" % (node.id, f))
            if registry is not None:
                problems += self._check_binding(node, registry)

        cycle = self._find_cycle()
        if cycle:
            problems.append("calculation relations form a cycle: %s" % " -> ".join(cycle))
        return problems

    def _check_binding(self, node: Any, registry: Any) -> List[str]:
        fn = registry.get(node.function)
        if fn is None:
            return ["%s: function %s is not registered" % (node.id, node.function)]
        bound = set(node.inputs) | set(getattr(node, "optional", [])) | set(getattr(node, "mix_inputs", []))
        if getattr(node, "tables", None):
            bound.add("tables")
        out = []
        for name, param in inspect.signature(fn).parameters.items():
            if param.kind in (param.VAR_KEYWORD, param.VAR_POSITIONAL):
                continue
            if param.default is param.empty and name not in bound:
                out.append("%s: required parameter %s of %s is not bound" % (node.id, name, node.function))
            if name in getattr(node, "optional", []) and param.default is param.empty:
                out.append("%s: optional input %s has no default in %s" % (node.id, name, node.function))
        return out

    def _find_cycle(self) -> Optional[List[str]]:
        prod = self.producers()
        deps = {c.id: sorted({p for f in self.reads(c.id) for p in prod.get(f, [])}) for c in self.calculations.values()}
        state: Dict[str, int] = {}
        path: List[str] = []

        def visit(n: str) -> Optional[List[str]]:
            state[n] = 1
            path.append(n)
            for m in deps.get(n, []):
                if state.get(m) == 1:
                    return path[path.index(m):] + [m]
                if state.get(m) is None:
                    found = visit(m)
                    if found:
                        return found
            path.pop()
            state[n] = 2
            return None

        for n in deps:
            if state.get(n) is None:
                found = visit(n)
                if found:
                    return found
        return None
