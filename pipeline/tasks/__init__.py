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
    from .leetcode.task import LeetCodeTask
    TASKS["countdown"] = CountdownTask
    TASKS["math"] = MathTask
    TASKS["code_output"] = CodeOutputTask
    TASKS["leetcode"] = LeetCodeTask
    # A dataset variant is a task name of its own: the same class (code, templates,
    # verifier, reward), with its own data/, models/ and configs/methods/ directories.
    TASKS["leetcode_o2"] = LeetCodeTask
    TASKS["leetcode_o3"] = LeetCodeTask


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
