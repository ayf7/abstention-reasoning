"""Task registry."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .base import BaseTask

# Task registry - add new tasks here
TASKS: dict[str, type["BaseTask"]] = {}


def _register_tasks():
    """Import tasks to populate registry."""
    from .countdown.task import CountdownTask
    from .math.task import MathTask
    from .code_output.task import CodeOutputTask
    from .sql.task import SqlTask
    from .leetcode.task import LeetCodeTask
    TASKS["countdown"] = CountdownTask
    TASKS["math"] = MathTask
    TASKS["code_output"] = CodeOutputTask
    TASKS["sql"] = SqlTask
    TASKS["leetcode"] = LeetCodeTask


def get_task(name: str) -> "BaseTask":
    """Get task instance by name."""
    if not TASKS:
        _register_tasks()

    if name not in TASKS:
        available = list(TASKS.keys())
        raise ValueError(f"Unknown task: {name}. Available: {available}")

    return TASKS[name]()


def list_tasks() -> list[str]:
    """List available task names."""
    if not TASKS:
        _register_tasks()
    return list(TASKS.keys())
