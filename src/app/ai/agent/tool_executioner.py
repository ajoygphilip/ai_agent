import json

from app.ai.exceptions import ToolCallException
from app.ai.llm.tools import BaseTool as Tool
from app.ai.models import ToolCall, ToolResult
from app.observability import span


class ToolExecutor:
    """Dispatches tool calls safely with error recovery."""

    def __init__(self, tools: list[Tool]):
        self._tools = {t.name: t for t in tools}

    def add_tool(self, tool: Tool, override: bool = True):
        if not override and tool.name in self._tools:
            return
        self._tools[tool.name] = tool

    @property
    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    async def execute(self, call: ToolCall) -> ToolResult:
        async with span("tool.execute", tool=call.name) as rec:
            tool = self._tools.get(call.name)
            err = None
            output = None

            if not tool:
                rec.status = "error"
                return ToolResult(
                    name=call.name,
                    tool_call_id=call.tool_call_id,
                    output=f"Unknown tool: '{call.name}'",
                    is_error=True,
                )
            try:
                args = call.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        pass

                if isinstance(args, dict):
                    res = await tool(**args)
                else:
                    res = await tool(args)

                output = res if isinstance(res, str) else json.dumps(res)
                result = ToolResult(
                    name=call.name, tool_call_id=call.tool_call_id, output=output
                )
                rec.set(is_error=result.is_error)
                rec.set(tool_name=tool.name)
                return result
            except Exception as e:
                err = e
                return ToolResult(
                    name=call.name,
                    tool_call_id=call.tool_call_id,
                    output=f"{type(err).__name__}: {err}",
                    is_error=True,
                )
