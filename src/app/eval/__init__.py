
import asyncio
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel

from app.ai.agent.agent import AIAgent
from app.ai.agent.models import Budget
from app.ai.agent.session import ChatSession
from app.observability import set_sink, reset_sink
from app.observability.sinks import make_to_file_sink


class EvalResult(BaseModel):
    task_id: str
    model: str
    correct: bool
    prediction: Any = None
    answer: Any = None
    error: str | None = None
    metadata: dict[str, Any] = {}


class Evaluator:
    def __init__(
        self,
        agent: AIAgent,
        output_dir: Path = Path("var/logs"),
        max_concurrency: int = 5,
        budget: Budget | None = None,
    ):
        self.agent = agent
        self.output_dir = output_dir
        self.max_concurrency = max_concurrency
        self.budget = budget or Budget()

    async def evaluate_one(
        self,
        problem: dict,
        *,
        get_prediction: Callable[[Any], Any],
        get_answer: Callable[[dict], Any],
        get_metadata: Callable[[Any], dict] | None = None,
    ) -> EvalResult:

        async with self._semaphore:
            session = ChatSession(
                agent=self.agent,
                budget=self.budget,
            )

            sink = make_to_file_sink(
                self.output_dir / f"{session.id}.jsonl"
            )
            token = set_sink(sink)

            try:
                output = await session.chat(
                    user_text=problem["Question"]
                )

                prediction = (
                    get_prediction(output)
                    if output else None
                )
                answer = get_answer(problem)

                return EvalResult(
                    task_id=str(problem["task_id"]),
                    model=self.agent.model,
                    correct=self.is_correct(prediction, answer),
                    prediction=prediction,
                    answer=answer,
                    metadata=get_metadata(output) if output and get_metadata else {},
                )

            except Exception as exc:
                return EvalResult(
                    task_id=str(problem["task_id"]),
                    model=self.agent.model,
                    correct=False,
                    answer=get_answer(problem),
                    error=f"{type(exc).__name__}: {exc}",
                )

            finally:
                session.display_trace()
                reset_sink(token)

    @staticmethod
    def is_correct(prediction: Any, answer: Any) -> bool:
        if prediction is None:
            return False

        return str(prediction).strip().lower() == str(answer).strip().lower()

    async def evaluate(
        self,
        problems,
        *,
        get_prediction: Callable[[Any], Any],
        get_answer: Callable[[dict], Any],
        get_metadata: Callable[[Any], dict] | None = None,
    ) -> list[EvalResult]:

        self._semaphore = asyncio.Semaphore(self.max_concurrency)

        tasks = [
            self.evaluate_one(
                problem,
                get_prediction=get_prediction,
                get_answer=get_answer,
                get_metadata=get_metadata,
            )
            for problem in problems
        ]

        results = await asyncio.gather(*tasks)

        correct = sum(result.correct for result in results)
        total = len(results)

        print(f"{correct}/{total} correct")

        return results
