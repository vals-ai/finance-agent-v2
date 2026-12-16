import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from model_library.base import LLMConfig

from finance_agent.get_agent import Parameters
from finance_agent.run_agent import run_tests_parallel


def _parameters() -> Parameters:
    return Parameters(
        model_name="synthetic-finance",
        max_time_seconds=1,
        tools=[],
        llm_config=LLMConfig(),
    )


def _ok_result(output_dir: Path) -> MagicMock:
    result = MagicMock()
    result.success = True
    result.final_error = None
    result.total_turns = 1
    result.final_answer = "42"
    result.output_dir = output_dir
    result.model_dump.return_value = {"final_answer": "42"}
    return result


def _agent(out: Path) -> MagicMock:
    async def run(agent_input: str, **_kwargs: object) -> MagicMock:
        if agent_input == "bad":
            raise RuntimeError("boom")
        return _ok_result(out)

    agent = MagicMock()
    agent.run = AsyncMock(side_effect=run)
    return agent


class RunTestsParallelTest(unittest.IsolatedAsyncioTestCase):
    async def test_one_failing_task_keeps_successful_result(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run" / "q001"
            out.mkdir(parents=True)
            with (
                patch("finance_agent.run_agent.get_agent", return_value=_agent(out)),
                patch("finance_agent.run_agent.build_input", side_effect=lambda q: q),
            ):
                results = await run_tests_parallel(["bad", "good"], 2, _parameters())

            self.assertEqual(
                results[0], {"question": "bad", "success": False, "error": "boom"}
            )
            self.assertEqual(results[1]["question"], "good")
            self.assertTrue(results[1]["success"])
            saved = json.loads((Path(directory) / "run" / "results.json").read_text())
            self.assertEqual(saved, results)

    async def test_all_tasks_succeed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "run" / "q001"
            out.mkdir(parents=True)
            with (
                patch("finance_agent.run_agent.get_agent", return_value=_agent(out)),
                patch("finance_agent.run_agent.build_input", side_effect=lambda q: q),
            ):
                results = await run_tests_parallel(["a", "b"], 2, _parameters())

            self.assertEqual([r["success"] for r in results], [True, True])
            self.assertEqual([r["question"] for r in results], ["a", "b"])
            self.assertTrue((Path(directory) / "run" / "results.json").exists())
