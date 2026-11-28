from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_ATOM = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s+(in|==|!=|is)\s+(.+?)\s*$")


def _norm(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float) and value == int(value):
        return str(int(value))
    return str(value).strip()


def _atom(part: str, facts: Dict[str, Any]) -> Optional[bool]:
    match = _ATOM.match(part)
    if not match:
        raise ValueError("malformed condition: %r" % part)
    key, op, rhs = match.group(1), match.group(2), match.group(3).strip()
    value = facts.get(key)
    if op == "is":
        if rhs == "known":
            return value is not None
        if rhs == "unknown":
            return value is None
        raise ValueError("malformed 'is' condition: %r" % part)
    if value is None:
        return None
    if op == "in":
        options = [x.strip() for x in rhs.strip("[]").split(",") if x.strip()]
        return _norm(value) in options
    if op == "==":
        return _norm(value) == rhs
    return _norm(value) != rhs


def holds(condition: Optional[str], facts: Dict[str, Any]) -> Optional[bool]:
    if not condition or condition.strip() == "always":
        return True
    result: Optional[bool] = True
    for part in condition.split(" and "):
        outcome = _atom(part, facts)
        if outcome is False:
            return False
        if outcome is None:
            result = None
    return result


def keys(condition: Optional[str]) -> List[str]:
    if not condition or condition.strip() == "always":
        return []
    out = []
    for part in condition.split(" and "):
        match = _ATOM.match(part)
        if not match:
            raise ValueError("malformed condition: %r" % part)
        out.append(match.group(1))
    return out
