import json
import sys
import uuid
from datetime import datetime
from typing import Any, TextIO

from pydantic import BaseModel

from app.ai.agent.agent import AIAgent
from app.ai.agent.models import AgentResult, Budget, Event, Usage
from app.ai.models import ChatRole, GenerationConfig, LLMClient, Message
from app.observability import span


class ChatSession:
    def __init__(
        self,
        agent: AIAgent,
        budget: Budget,
    ):
        self.agent = agent
        self.budget = budget or Budget()
        self.events: list[Event] = []
        self.usage = Usage()
        self.steps: int = 0
        self.last_result: AgentResult | None = None
        self.id = uuid.uuid4()

    async def chat(
        self,
        user_text: str,
    ) -> AgentResult | None:
        user_msg = Message(role=ChatRole.USER, content=user_text)
        event = Event(author="user", contents=[user_msg])
        self.events.append(event)
        async with span("session.chat", agent=self.agent.name) as rec:
            result: AgentResult = await self.agent.run(
                events=self.events.copy(),
                budget=self.budget,
            )
            rec.set(steps=result.total_steps)
            self.update_from_result(result)
            return self.last_result

    def update_from_result(self, result: AgentResult):
        self.last_result = result
        self.events.extend(result.events)
        self.usage += result.total_usage
        self.steps += result.total_steps

    @staticmethod
    def _stringify(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, BaseModel):
            return content.model_dump_json()
        try:
            return json.dumps(content, default=str)
        except (TypeError, ValueError):
            return str(content)

    @classmethod
    def _fmt(cls, content: Any, limit: int) -> str:
        text = cls._stringify(content).replace("\n", "\\n")
        return text if len(text) <= limit else text[: limit - 1] + "…"

    def display_trace(
        self,
        *,
        max_content_chars: int = 300,
        show_usage: bool = True,
        show_ids: bool = False,
        file: TextIO | None = None,
    ) -> None:
        """Print a human-readable trace of every event in the session."""
        out = file or sys.stdout
        width = 80

        def emit(line: str = "") -> None:
            print(line, file=out)

        emit("=" * width)
        emit(f"SESSION TRACE | events={len(self.events)} steps={self.steps}")
        emit("=" * width)

        t0 = self.events[0].timestamp if self.events else 0.0
        prev_ts = t0

        for i, event in enumerate(self.events, start=1):
            clock = datetime.fromtimestamp(event.timestamp).strftime("%H:%M:%S.%f")[:-3]
            elapsed = event.timestamp - t0
            delta = event.timestamp - prev_ts
            prev_ts = event.timestamp

            header = f"[{i}] {event.author}  {clock}  +{elapsed:.2f}s (Δ{delta:.2f}s)"
            if show_ids:
                header += f"  id={event.id[:8]}"
            emit(f"\n{header}")

            for msg in event.contents:
                role = getattr(msg.role, "value", msg.role)
                if msg.content:
                    emit(
                        f"    ├─ {str(role):<10} {self._fmt(msg.content, max_content_chars)}"
                    )

                for call in msg.tool_calls or []:
                    args = self._fmt(call.arguments, max_content_chars)
                    emit(f"    │    ↳ call   {call.name}({args})")

                for res in msg.tool_results or []:
                    name = getattr(res, "name", None) or getattr(
                        res, "tool_call_id", "?"
                    )
                    body = self._fmt(getattr(res, "content", res), max_content_chars)
                    err = " [ERROR]" if getattr(res, "is_error", False) else ""
                    emit(f"    │    ↳ result {name}{err}: {body}")

        if show_usage:
            emit("\n" + "-" * width)
            emit(f"TOTAL USAGE : {self.usage}")
            emit(f"TOTAL STEPS : {self.steps}")
            emit(
                f"BUDGET      : max_steps={self.budget.max_steps} "
                f"max_tokens={self.budget.max_tokens} "
                f"timeout={self.budget.timeout_seconds}s"
            )
            if self.events:
                emit(f"WALL TIME   : {self.events[-1].timestamp - t0:.2f}s")
        emit("=" * width)
