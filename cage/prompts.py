from __future__ import annotations

import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .graph import Fact, Provision


def fill(template: str, values: Mapping[str, str]) -> str:
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


def fact_rows(facts: Sequence[Fact], reasons: Optional[Mapping[str, str]] = None) -> str:
    rows = []
    for f in facts:
        row = [f.id, f.type, f.unit or "-", f.description]
        if f.values:
            row[3] = ("%s, one of %s" % (f.description, json.dumps(f.values))).lstrip(", ")
        if reasons is not None:
            row.append(reasons.get(f.id, ""))
        rows.append(" | ".join(row))
    return "\n".join(rows)


def definition_rows(provisions: Sequence[Provision]) -> str:
    return "\n".join("%s: %s" % (p.id, " ".join(p.text.split())) for p in provisions)


class Prompts:
    def __init__(self, templates: Mapping[str, str]) -> None:
        self.t = dict(templates)

    def _pair(self, call: str, values: Dict[str, str]) -> Tuple[str, str]:
        values = dict(values, shared_conventions=self.t.get("shared_conventions", ""),
                      worked_example=self.t.get("worked_example", ""))
        return fill(self.t.get(call + "_system", ""), values), fill(self.t.get(call + "_user", ""), values)

    def extraction(self, request: str, schema: Sequence[Fact]) -> Tuple[str, str]:
        return self._pair("extraction", {"request_text": request, "fact_schema": fact_rows(schema)})

    def classification(self, request: str, fact: Fact, definitions: Sequence[Provision]) -> Tuple[str, str]:
        return self._pair("classification", {"request_text": request, "condition": fact.id,
                                             "categories": json.dumps(fact.values or []),
                                             "definitions": definition_rows(definitions)})

    def reread(self, request: str, facts: Sequence[Fact], reasons: Mapping[str, str]) -> Tuple[str, str]:
        return self._pair("reread", {"request_text": request, "facts_to_read": fact_rows(facts, reasons)})


def parse_json_object(text: str) -> Dict[str, Any]:
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return {}


def as_extracted(obj: Dict[str, Any], facts: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for f in facts:
        entry = obj.get(f)
        if isinstance(entry, dict):
            out[f] = {"value": entry.get("value"), "quote": entry.get("quote")}
            if isinstance(entry.get("alternatives"), list):
                out[f]["alternatives"] = list(entry["alternatives"])
        elif entry is not None:
            out[f] = {"value": entry, "quote": None}
    return out
