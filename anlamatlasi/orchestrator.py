"""Deterministic, in-process task orchestration."""
from dataclasses import dataclass, field
from enum import Enum
from graphlib import TopologicalSorter
from typing import Callable


class State(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class Task:
    id: str
    dependencies: tuple[str, ...] = ()


@dataclass
class Result:
    state: State = State.PENDING
    error: str | None = None


@dataclass
class Orchestrator:
    tasks: tuple[Task, ...]
    results: dict[str, Result] = field(init=False)
    order: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        graph = {t.id: t.dependencies for t in self.tasks}
        if len(graph) != len(self.tasks) or any(not k for k in graph):
            raise ValueError("Duplicate or empty task ID")
        if any(dep not in graph for deps in graph.values() for dep in deps):
            raise ValueError("Unknown dependency")
        self.order = tuple(TopologicalSorter(graph).static_order())
        self.results = {key: Result() for key in self.order}

    def run(self, handlers: dict[str, Callable[[], None]]) -> dict[str, Result]:
        if any(r.state != State.PENDING for r in self.results.values()):
            raise RuntimeError("Create a new orchestrator for a new run")
        by_id = {t.id: t for t in self.tasks}
        for key in self.order:
            result = self.results[key]
            if any(self.results[d].state != State.PASSED for d in by_id[key].dependencies):
                result.state = State.BLOCKED
                result.error = "DEPENDENCY_NOT_PASSED"
                continue
            result.state = State.RUNNING
            try:
                handlers[key]()
            except Exception as exc:
                result.state = State.FAILED
                result.error = type(exc).__name__
            else:
                result.state = State.PASSED
        return self.results
