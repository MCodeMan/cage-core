from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence

from .graph import Fact, Provision
from .prompts import Prompts, as_extracted, parse_json_object

Extracted = Dict[str, Dict[str, Any]]
FeasibilityCheck = Callable[[Dict[str, Any]], Optional[str]]
ConsistencyCheck = Callable[[Dict[str, Any]], List[str]]


class FunctionRegistry:
    def __init__(self) -> None:
        self._functions: Dict[str, Callable[..., Any]] = {}

    def register(self, name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        if name in self._functions:
            raise ValueError("function %s is already registered" % name)
        self._functions[name] = fn
        return fn

    def calculation(self, name: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        return lambda fn: self.register(name or fn.__name__, fn)

    def rule(self, name: Optional[str] = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        return lambda fn: self.register(name or fn.__name__, fn)

    def get(self, name: str) -> Optional[Callable[..., Any]]:
        return self._functions.get(name)

    def __contains__(self, name: str) -> bool:
        return name in self._functions


class LLMClient(Protocol):
    def complete(self, system: str, user: str) -> str: ...


class LLMFactExtractor:
    def __init__(self, client: LLMClient, prompts: Prompts) -> None:
        self.client, self.prompts = client, prompts

    def extract(self, request: str, schema: Sequence[Fact]) -> Extracted:
        if not schema:
            return {}
        obj = parse_json_object(self.client.complete(*self.prompts.extraction(request, schema)))
        return as_extracted(obj, [f.id for f in schema])


class LLMConditionClassifier:
    def __init__(self, client: LLMClient, prompts: Prompts) -> None:
        self.client, self.prompts = client, prompts

    def classify(self, request: str, fact: Fact, definitions: Sequence[Provision]) -> Optional[Any]:
        obj = parse_json_object(self.client.complete(*self.prompts.classification(request, fact, definitions)))
        value = obj.get("value")
        return value if fact.values is None or value in fact.values else None


class LLMTargetedReReader:
    def __init__(self, client: LLMClient, prompts: Prompts) -> None:
        self.client, self.prompts = client, prompts

    def reread(self, request: str, facts: Sequence[Fact], reasons: Mapping[str, str]) -> Extracted:
        if not facts:
            return {}
        obj = parse_json_object(self.client.complete(*self.prompts.reread(request, facts, reasons)))
        return as_extracted(obj, [f.id for f in facts])
