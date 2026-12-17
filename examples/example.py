import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from pydantic import BaseModel
from tavily import TavilyClient

from app.ai.agent.agent import AIAgent
from app.ai.agent.models import Budget
from app.ai.agent.session import ChatSession
from app.ai.llm.providers import provider_factory
from app.ai.llm.tools import tool
from app.ai.llm.tools.library import calculator, web_search
from app.ai.models import GenerationConfig
from app.config import settings
from app.observability import reset_sink, set_sink
from app.observability.models import Span
from app.observability.sinks import make_to_file_sink
from app.observability.telemetry import setup_telemetry


class WeatherReport(BaseModel):
    city: str
    temperature: float
    condition: str
    outdoor_friendly: bool


async def main():
    setup_telemetry()

    client = provider_factory("groq")
    # client = LLMTracer(provider_factory("bedrock"),sink=to_file)

    budget = Budget()
    tools = [web_search]

    config = GenerationConfig(
        temperature=0.5,
        max_tokens=300,
    )

    agent = AIAgent(
        tools=tools,
        client=client,
        config=config,
        # model="amazon.nova-lite-v1:0",
        # model="gemini-3.8-flash",
        model="openai/gpt-oss-120b",
        # output_schema=WeatherReport,
    )

    session = ChatSession(agent=agent, budget=budget)

    to_file = make_to_file_sink(Path("var/logs") / f"{session.id}.jsonl")
    token = set_sink(to_file)
    try:
        while True:
            try:
                user_text = await asyncio.to_thread(input, "You: ")

                user_text = user_text.strip()

                if not user_text:
                    continue

                if user_text.lower() in {"exit", "quit", "q"}:
                    print("Agent stopped.")
                    break

                result = await session.chat(user_text=user_text)

                print("\nAgent (Final Result):")
                print(session.events[-1].extract_final_result())

                if result.structured_output: # type: ignore
                    print("\nValidated Structured Output (Pydantic model):")
                    print(repr(result.structured_output))# type: ignore

                print("\nUsage:")
                print(session.usage)
                print("-" * 50)

            except KeyboardInterrupt:
                print("\nAgent interrupted.")
                break

            except EOFError:
                break

            except Exception as exc:
                print(f"Request failed: {type(exc).__name__}: {exc}")
    finally:
        reset_sink(token)


if __name__ == "__main__":
    asyncio.run(main())
