from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .conditions import holds, keys
from .graph import Calculation, DependencyGraph, Rule
from .interfaces import FunctionRegistry
from .planner import Item, Plan

LABELS = ("satisfied", "violated", "needs_review", "not_applicable", "advisory", "insufficient_information")
VERDICTS = ("violated", "needs_review", "insufficient_information", "compatible")
RANK = {"violated": 4, "needs_review": 3, "insufficient_information": 2, "satisfied": 1, "advisory": 0, "not_applicable": 0}
INSUFFICIENT = "insufficient_information"


def verdict(labels: Sequence[str]) -> str:
    if not labels:
        return INSUFFICIENT
    worst = max(RANK.get(label, 0) for label in labels)
    return {4: "violated", 3: "needs_review", 2: INSUFFICIENT}.get(worst, "compatible")


@dataclass
class StepRecord:
    node: str
    status: str
    subject: str = "design"
    missing: List[str] = field(default_factory=list)
    default_used: List[str] = field(default_factory=list)
    note: str = ""


@dataclass
class CheckResult:
    rule: str
    subject: str
    label: str
    values: Dict[str, Any] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)


@dataclass
class ItemAnswer:
    item: Item
    value: Any = None
    missing: List[str] = field(default_factory=list)
    deciding: List[str] = field(default_factory=list)
    applicability: List[str] = field(default_factory=list)
    detail: Dict[str, Any] = field(default_factory=dict)

    @property
    def definite(self) -> bool:
        return self.value is not None and self.value != INSUFFICIENT


@dataclass
class Answer:
    items: List[ItemAnswer]
    facts: Dict[str, Any]
    trace: List[StepRecord] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"items": [asdict(a) for a in self.items],
                "notes": list(self.notes)}


class Executor:
    def __init__(self, graph: DependencyGraph, registry: FunctionRegistry) -> None:
        self.graph, self.registry = graph, registry
        self.producers = graph.producers()

    def run(self, plan: Plan, facts: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[Tuple[str, str], CheckResult], List[StepRecord]]:
        state = dict(facts)
        checks: Dict[Tuple[str, str], CheckResult] = {}
        trace: List[StepRecord] = []
        for step in plan.steps:
            if step in self.graph.calculations:
                trace.append(self._calculate(self.graph.calculations[step], state))
                continue
            rule = self.graph.rules[step]
            subjects = ["design"] if rule.subject == "design" else plan.candidates
            for subject in subjects:
                result, record = self._check(rule, state, subject)
                checks[(rule.id, subject)] = result
                trace.append(record)
        return state, checks, trace

    def _calculate(self, calc: Calculation, state: Dict[str, Any]) -> StepRecord:
        if calc.outputs and all(state.get(f) is not None for f in calc.outputs):
            return StepRecord(calc.id, "skipped", note="outputs already known")
        applies = holds(calc.applies, state)
        if applies is False:
            return StepRecord(calc.id, "not_applicable")
        missing = [f for f in calc.inputs if state.get(f) is None]
        if applies is None:
            missing += [f for f in keys(calc.applies) if state.get(f) is None]
        if missing:
            return StepRecord(calc.id, "blocked", missing=sorted(set(missing)))
        kwargs = {f: state[f] for f in calc.inputs}
        kwargs.update({f: state[f] for f in calc.optional if state.get(f) is not None})
        if calc.tables:
            kwargs["tables"] = {pid: self.graph.provisions[pid] for pid in calc.tables}
        default_used = [f for f in calc.optional if state.get(f) is None]
        try:
            out = self.registry.get(calc.function)(**kwargs) or {}
        except Exception as exc:
            return StepRecord(calc.id, "error", note="%s: %s" % (type(exc).__name__, exc))
        for f in calc.outputs:
            if state.get(f) is None and out.get(f) is not None:
                state[f] = out[f]
        return StepRecord(calc.id, "done", default_used=default_used)

    def _check(self, rule: Rule, state: Dict[str, Any], subject: str) -> Tuple[CheckResult, StepRecord]:
        props: Dict[str, Any] = {}
        if subject != "design":
            if subject not in self.graph.candidates:
                raise KeyError("candidate mix %s is not in the knowledge model" % subject)
            props = {k: self.graph.candidates[subject].properties.get(k) for k in rule.mix_inputs}
        view = dict(state, **props)
        applies = holds(rule.applies, view)
        if applies is False:
            return CheckResult(rule.id, subject, "not_applicable"), StepRecord(rule.id, "not_applicable", subject)
        missing = sorted({f for f in rule.inputs if view.get(f) is None})
        if applies is None:
            missing = sorted(set(missing) | {f for f in keys(rule.applies) if view.get(f) is None})
        missing += sorted(k for k in rule.mix_inputs if props.get(k) is None)
        if missing:
            return (CheckResult(rule.id, subject, INSUFFICIENT, missing=missing),
                    StepRecord(rule.id, "blocked", subject, missing=missing))
        kwargs = {f: view[f] for f in rule.inputs}
        kwargs.update(props)
        out = self.registry.get(rule.function)(**kwargs)
        label, values = (out if isinstance(out, tuple) else (out, {}))
        if label not in LABELS:
            raise ValueError("rule %s returned %r, not one of %s" % (rule.id, label, LABELS))
        return CheckResult(rule.id, subject, label, dict(values or {})), StepRecord(rule.id, "evaluated", subject)

    def answer(self, plan: Plan, facts: Dict[str, Any]) -> Answer:
        state, checks, trace = self.run(plan, facts)
        ran = {r.node for r in trace if r.status in ("done", "evaluated")}
        items: List[ItemAnswer] = []
        for item in plan.items:
            on_path = plan.paths.get(item, set())
            deciding = sorted({p for n in on_path & ran
                               for p in (self.graph.calculations.get(n) or self.graph.rules.get(n)).evidence})
            ans = ItemAnswer(item, deciding=deciding, applicability=plan.evidence.get(item, {}).get("applicability", []))
            if item.kind == "value":
                ans.value = state.get(item.id)
                if ans.value is None:
                    ans.missing = self.root_missing(item.id, state, trace, plan)
            elif item.kind == "check":
                if (item.id, item.subject) not in checks:
                    raise KeyError("check %s has no result for subject %s" % (item.id, item.subject))
                res = checks[(item.id, item.subject)]
                ans.value, ans.detail = res.label, {"values": res.values}
                if res.label == INSUFFICIENT:
                    ans.missing = sorted({m for f in res.missing for m in self.root_missing(f, state, trace, plan)})
            else:
                own = [checks[(r, item.id)] for r in sorted(on_path) if (r, item.id) in checks]
                ans.value = verdict([c.label for c in own])
                ans.detail = {"labels": {c.rule: c.label for c in own}}
                ans.missing = sorted({m for c in own for f in c.missing for m in self.root_missing(f, state, trace, plan)})
            items.append(ans)
        return Answer(items, state, trace)

    def root_missing(self, fact: str, state: Dict[str, Any], trace: List[StepRecord], plan: Plan,
                     seen: Optional[Set[str]] = None) -> List[str]:
        if state.get(fact) is not None:
            return []
        seen = seen if seen is not None else set()
        if fact in seen:
            return []
        seen.add(fact)
        producers = [c for c in self.producers.get(fact, []) if c in plan.nodes]
        if not producers:
            return [fact]
        records = {r.node: r for r in trace}
        out: Set[str] = set()
        for p in producers:
            for f in records.get(p, StepRecord(p, "blocked")).missing:
                out.update(self.root_missing(f, state, trace, plan, seen))
        return sorted(out) if out else [fact]
