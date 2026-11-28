from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from .graph import Fact


class Status(str, Enum):
    STATED = "stated"
    CLASSIFIED = "classified"
    PRESUMED = "presumed"
    MISSING = "missing"


@dataclass
class Entry:
    value: Any
    status: Status
    quote: Optional[str] = None
    note: str = ""


class TableOfFacts:
    def __init__(self) -> None:
        self.entries: Dict[str, Entry] = {}

    def set(self, fact: str, value: Any, status: Status, quote: Optional[str] = None, note: str = "") -> None:
        self.entries[fact] = Entry(value, status, quote, note)

    def status(self, fact: str) -> Status:
        entry = self.entries.get(fact)
        return entry.status if entry is not None and entry.value is not None else Status.MISSING

    def values(self) -> Dict[str, Any]:
        return {f: e.value for f, e in self.entries.items() if e.value is not None}

    def known(self) -> set:
        return set(self.values())

    def missing(self, facts: Iterable[str]) -> List[str]:
        return [f for f in facts if self.status(f) is Status.MISSING]

    def presume(self, conventions: Mapping[str, Any]) -> List[str]:
        done = []
        for fact, value in conventions.items():
            if self.status(fact) is Status.MISSING:
                self.set(fact, value, Status.PRESUMED, note="shared convention")
                done.append(fact)
        return done

    def summary(self) -> Dict[str, Dict[str, Any]]:
        return {f: {"value": e.value, "status": e.status.value, "quote": e.quote} for f, e in sorted(self.entries.items())}


UNIT_FAMILIES: Dict[str, Dict[str, float]] = {
    "length": {"mm": 1.0, "cm": 10.0, "m": 1000.0},
    "area": {"mm2": 1.0, "cm2": 100.0, "m2": 1.0e6},
    "force": {"n": 1.0e-3, "kn": 1.0, "mn": 1.0e3},
    "moment": {"nmm": 1.0e-6, "knm": 1.0, "mnm": 1.0e3},
    "stress": {"mpa": 1.0, "n/mm2": 1.0, "kpa": 1.0e-3, "kn/m2": 1.0e-3, "gpa": 1.0e3},
    "time": {"min": 1.0 / 60.0, "h": 1.0},
}
_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def unit_key(unit: Optional[str]) -> str:
    return re.sub(r"[\s.^*·]", "", str(unit or "")).lower().replace("²", "2").replace("³", "3")


def numbers_in(text: str) -> List[float]:
    return [float(m.group(0).replace(",", "")) for m in _NUMBER.finditer(text or "")]


def stated_number(value: float, unit: Optional[str], text: str) -> bool:
    key = unit_key(unit)
    scale = [1.0]
    for family in UNIT_FAMILIES.values():
        if key in family:
            scale = [family[key] / factor for factor in family.values()]
            break
    candidates = [value * s for s in scale]
    return any(abs(n - c) <= 1e-6 * max(1.0, abs(c)) for n in numbers_in(text) for c in candidates)


def quote_in_text(quote: Optional[str], text: str) -> bool:
    norm = lambda s: " ".join(str(s).split()).casefold()
    return bool(quote) and norm(quote) in norm(text)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def support_check(extracted: Mapping[str, Mapping[str, Any]], request: str,
                  schema: Mapping[str, Fact]) -> Tuple[Dict[str, Entry], List[str]]:
    kept: Dict[str, Entry] = {}
    dropped: List[str] = []
    for f, e in extracted.items():
        fact = schema.get(f)
        value, quote = e.get("value"), e.get("quote")
        if fact is None:
            dropped.append("%s: not a fact of the schema" % f)
            continue
        if value is None:
            continue
        problem = _problem(fact, value, quote, request)
        if problem:
            dropped.append("%s=%r: %s" % (f, value, problem))
        else:
            kept[f] = Entry(value, Status.STATED, quote)
    return kept, dropped


def _problem(fact: Fact, value: Any, quote: Optional[str], request: str) -> Optional[str]:
    if fact.type == "enum" and fact.values is not None and value not in fact.values:
        return "not a category of the fact"
    numbers = [value] if _is_number(value) else (list(value) if isinstance(value, (list, tuple)) else [])
    if fact.type == "number" and (not numbers or not all(_is_number(x) for x in numbers)):
        return "not a number"
    if fact.zero_needs_quote and numbers and all(x == 0 for x in numbers):
        return None if quote_in_text(quote, request) else "a stated zero without a quotation from the request"
    if fact.must_be_stated:
        for x in numbers:
            if x != 0 and not stated_number(float(x), fact.unit, request):
                return "the number does not occur in the request"
    return None
