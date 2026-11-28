from __future__ import annotations

import itertools
import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .executor import INSUFFICIENT, Answer, Executor, ItemAnswer, verdict
from .graph import DependencyGraph
from .interfaces import FeasibilityCheck
from .planner import Plan

MAX_COMPLETIONS = 256


def admissible_domains(graph: DependencyGraph, missing: Sequence[str],
                       named: Optional[Dict[str, List[Any]]] = None) -> Tuple[Dict[str, List[Any]], List[str]]:
    domains: Dict[str, List[Any]] = {}
    unknown: List[str] = []
    for f in missing:
        fact = graph.facts[f]
        values = (named or {}).get(f) or fact.admissible
        if not values and fact.type == "bool":
            values = [True, False]
        if not values and fact.type == "enum":
            values = fact.values
        if values:
            domains[f] = list(values)
        else:
            unknown.append(f)
    return domains, unknown


def cap_domains(domains: Dict[str, List[Any]]) -> Tuple[Dict[str, List[Any]], List[str]]:
    kept = dict(domains)
    dropped: List[str] = []

    def size(d: Dict[str, List[Any]]) -> int:
        n = 1
        for values in d.values():
            n *= max(1, len(values))
        return n
    while kept and size(kept) > MAX_COMPLETIONS:
        f = max(kept, key=lambda k: (len(kept[k]), k))
        dropped.append(f)
        kept.pop(f)
    return kept, dropped


def same(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    return a == b


def relevant_inputs(names: Sequence[str], assigns: Sequence[Dict[str, Any]], results: Sequence[Any]) -> List[str]:
    if len(names) < 2:
        return list(names)
    key = lambda v: json.dumps(v, sort_keys=True, default=str)
    domain = {f: {key(a.get(f)) for a in assigns} for f in names}
    keep: List[str] = []
    for f in names:
        others = [g for g in names if g != f]
        groups: Dict[Tuple[str, ...], Dict[str, Any]] = {}
        for a, r in zip(assigns, results):
            groups.setdefault(tuple(key(a.get(g)) for g in others), {})[key(a.get(f))] = r
        invariant = bool(groups)
        for g in groups.values():
            vs = list(g.values())
            if set(g) != domain[f] or not all(same(vs[0], v) for v in vs[1:]):
                invariant = False
                break
        if not invariant:
            keep.append(f)
    if not keep and not all(same(results[0], r) for r in results[1:]):
        return list(names)
    return keep


def completions(domains: Dict[str, List[Any]]) -> List[Dict[str, Any]]:
    names = sorted(domains)
    return [dict(zip(names, combo)) for combo in itertools.product(*[domains[f] for f in names])]


def _label(assign: Dict[str, Any]) -> str:
    return ", ".join("%s=%s" % (k, assign[k]) for k in sorted(assign))


def merge(base: Answer, runs: List[Tuple[Dict[str, Any], Answer]], names: Sequence[str]) -> Answer:
    assigns = [a for a, _ in runs]
    items: List[ItemAnswer] = []
    for i, b in enumerate(base.items):
        per = [r.items[i] for _, r in runs]
        vals = [x.value for x in per]
        out = ItemAnswer(b.item, applicability=b.applicability,
                         deciding=sorted({p for x in per for p in x.deciding}))
        agree = all(v is not None for v in vals) and all(same(vals[0], v) for v in vals[1:])
        if b.item.kind == "verdict":
            rules = sorted({r for x in per for r in x.detail.get("labels", {})})
            merged = {r: _agreed([x.detail["labels"].get(r) for x in per]) for r in rules}
            out.value = vals[0] if agree else verdict(list(merged.values()))
            out.detail = {"labels": merged}
        elif agree:
            out.value = vals[0]
            out.detail = dict(per[0].detail)
        else:
            out.value = None if b.item.kind == "value" else INSUFFICIENT
        behind = {m for x in per for m in x.missing}
        if agree and not out.definite:
            out.missing = sorted(behind)
        if not agree:
            changed = relevant_inputs(names, assigns, vals) if any(v not in (None, INSUFFICIENT) for v in vals) else []
            out.missing = sorted(set(changed) | behind) or list(names)
            out.detail["by_completion"] = {_label(a): x.value for a, x in zip(assigns, per)}
            nums = [v for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
            if b.item.kind == "value" and nums:
                out.detail["range"] = [min(nums), max(nums)]
        items.append(out)
    return Answer(items, base.facts, base.trace, list(base.notes))


def _agreed(labels: List[Optional[str]]) -> str:
    return labels[0] if labels and all(l == labels[0] for l in labels) and labels[0] is not None else INSUFFICIENT


def evaluate(executor: Executor, plan: Plan, facts: Dict[str, Any], domains: Dict[str, List[Any]],
             is_feasible: Optional[FeasibilityCheck] = None) -> Answer:
    base = executor.answer(plan, facts)
    domains, dropped = cap_domains(domains)
    if dropped:
        base.notes.append("left unknown (more than %d combinations): %s" % (MAX_COMPLETIONS, ", ".join(dropped)))
    if not domains:
        return base
    runs: List[Tuple[Dict[str, Any], Answer]] = []
    excluded: List[str] = []
    for assign in completions(domains):
        run = executor.answer(plan, dict(facts, **assign))
        why = is_feasible(run.facts) if is_feasible else None
        if why:
            excluded.append("%s (%s)" % (_label(assign), why))
        else:
            runs.append((assign, run))
    if not runs:
        base.notes.append("no feasible completion of %s; these inputs stay unknown" % ", ".join(sorted(domains)))
        return base
    answer = merge(base, runs, sorted(domains))
    if excluded:
        answer.notes.append("infeasible completions removed: %s" % "; ".join(excluded))
    answer.notes.append("evaluated over %d completion(s) of %s" % (len(runs), ", ".join(sorted(domains))))
    return answer
