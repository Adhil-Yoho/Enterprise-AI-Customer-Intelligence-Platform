from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolSpec:
    name: str
    description: str
    required_parameters: tuple[str, ...]
    optional_parameters: tuple[str, ...]
    handler: Callable[..., Any]


class ToolRegistry:
    """Register and safely execute explicitly defined platform tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, tool: ToolSpec) -> None:
        if not isinstance(tool, ToolSpec):
            raise TypeError("tool must be a ToolSpec instance")

        if not tool.name or not isinstance(tool.name, str):
            raise ValueError("Tool name must be a non-empty string")

        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")

        if not callable(tool.handler):
            raise ValueError("Tool handler must be callable")

        if set(tool.required_parameters) & set(tool.optional_parameters):
            raise ValueError("Required and optional parameters must not overlap")

        self._tools[tool.name] = tool

    def get(self, tool_name: str) -> ToolSpec:
        if tool_name not in self._tools:
            raise ValueError(f"Unknown tool: {tool_name}")

        return self._tools[tool_name]

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "required_parameters": list(tool.required_parameters),
                "optional_parameters": list(tool.optional_parameters),
            }
            for tool in self._tools.values()
        ]

    def execute(
        self,
        tool_name: str,
        tool_input: dict[str, Any],
    ) -> Any:
        if not isinstance(tool_input, dict):
            raise TypeError("Tool input must be a dictionary")

        tool = self.get(tool_name)

        supplied = set(tool_input)
        required = set(tool.required_parameters)
        allowed = required | set(tool.optional_parameters)

        missing = required - supplied
        unexpected = supplied - allowed

        if missing:
            raise ValueError(
                f"Missing required parameters for {tool_name}: "
                f"{sorted(missing)}"
            )

        if unexpected:
            raise ValueError(
                f"Unexpected parameters for {tool_name}: "
                f"{sorted(unexpected)}"
            )

        return tool.handler(**tool_input)
