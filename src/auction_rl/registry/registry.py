from typing import Any, Dict


class Registry:
    def __init__(self) -> None:
        self._items: Dict[str, Any] = {}

    def register(self, name: str, item: Any) -> None:
        if name in self._items:
            raise KeyError(f"duplicate registry key: {name}")
        self._items[name] = item

    def get(self, name: str) -> Any:
        return self._items[name]

    def items(self) -> Dict[str, Any]:
        return dict(self._items)
