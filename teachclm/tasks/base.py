"""What the agent loop needs from a task. MEM1 QA (teachclm.tasks.mem1_qa.Mem1Task) implements it;
a BrowseComp-Plus task class only has to provide the same four members to run on the same loop.

grade() receives the answers the agent recorded with the `answer` command ({question number: text})
and must return at least {"score": float in [0, 1], "success": bool}.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Task(Protocol):
    id: str
    n: int  # number of answers expected (questions)

    def instruction(self) -> str: ...

    def grade(self, answers: dict[int, str]) -> dict[str, Any]: ...
