
import asyncio
from typing import Any

from datasets import load_dataset
from pydantic import BaseModel

from app.ai.agent.agent import AIAgent
from app.ai.llm.providers import provider_factory
from app.ai.llm.tools.library import calculator, web_search
from app.ai.models import GenerationConfig
from app.ai.models import LLMClient

from app.eval import Evaluator


GAIA_PROMPT = """You are a general AI assistant. I will ask you a question.
First, determine if you can solve this problem with your current capabilities
and set "is_solvable" accordingly.

If you can solve it, set "is_solvable" to true and provide your answer
in "final_answer".

If you cannot solve it, set "is_solvable" to false and explain why
in "unsolvable_reason".

Your final answer should be a number OR as few words as possible OR
a comma-separated list of numbers and/or strings.

If you are asked for a number, don't use a comma to write your number
neither use units such as $ or percent sign unless specified otherwise.

If you are asked for a string, don't use articles, neither abbreviations
(e.g., for cities), and write the digits in plain text unless specified otherwise.

If you are asked for a comma-separated list, apply the above rules depending
on whether the element is a number or a string.

For mathematical operations always use tools."""


class GaiaOutput(BaseModel):
    is_solvable: bool
    unsolvable_reason: str = ""
    final_answer: str = ""


class GaiaBenchmark:

    def __init__(
        self,
        model: str ,
        client:LLMClient,
        max_concurrency: int = 5,
    ):

        self.agent = AIAgent(
            tools=[web_search, calculator],
            client=client,
            config=GenerationConfig(
                temperature=0,
                max_tokens=100,
            ),
            model=model,
            output_schema=GaiaOutput,
            instructions=[GAIA_PROMPT],
        )

        self.evaluator = Evaluator(
            agent=self.agent,
            max_concurrency=max_concurrency,
        )

    def load_problems(
        self,
        split: str = "validation",
        level: str = "2023_level1",
        limit: int | None = None,
    ):
        dataset = load_dataset(
            "gaia-benchmark/GAIA",
            level,
            split=split,
        )

        if limit is not None:
            dataset = dataset.select(range(min(limit, len(dataset))))

        return dataset

    async def run(
        self,
        split: str = "validation",
        level: str = "2023_level1",
        limit: int | None = None,
    ):

        problems = self.load_problems(
            split=split,
            level=level,
            limit=limit,
        )

        results = await self.evaluator.evaluate(
            problems,
            get_prediction=lambda output: (
                output.structured_output.final_answer
            ),
            get_answer=lambda problem: problem["Final answer"],
            get_metadata=lambda output: {
                "is_solvable": output.structured_output.is_solvable,
                "unsolvable_reason": output.structured_output.unsolvable_reason,
            },
        )

        solvable = sum(
            result.metadata.get("is_solvable", False)
            for result in results
        )

        print(f"{solvable}/{len(results)} judged solvable")

        return results


if __name__ == "__main__":
    client = provider_factory("bedrock")

    benchmark = GaiaBenchmark(
        client=client,
        model="us.amazon.nova-2-lite-v1:0",
        max_concurrency=5,
    )

    results = asyncio.run(
        benchmark.run(limit=5)
    )
