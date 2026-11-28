from __future__ import annotations

import json
import sys
from pathlib import Path

from .graph import DependencyGraph
from .interfaces import FunctionRegistry
from .pipeline import CAGE
from .planner import Item
from .prompts import Prompts


class Client:
    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


def main(folder: str = "inputs") -> None:
    root = Path(folder)
    model = json.loads((root / "knowledge_model.json").read_text(encoding="utf-8"))
    templates = json.loads((root / "prompts.json").read_text(encoding="utf-8"))
    request = (root / "request.txt").read_text(encoding="utf-8")
    items = [Item(**i) for i in json.loads((root / "items.json").read_text(encoding="utf-8"))]
    cage = CAGE(DependencyGraph.from_dict(model), FunctionRegistry(), Client(), Prompts(templates),
                conventions=model.get("conventions"))
    print(json.dumps(cage.check(request, items).to_dict(), indent=2, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])
