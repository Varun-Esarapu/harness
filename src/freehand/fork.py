"""Budget-metered sub-agent forking for Adaptive-FREEHAND (Stage 5)."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

from .config import ModelTier
from .loop import FreehandLoop, RunResult


@dataclass
class ForkResult:
    worker_id: str
    task: str
    final_answer: str
    turns: int
    cost_usd: float
    elapsed_s: float
    session_dir: str

    def to_summary(self) -> str:
        return (
            f"[fork_agent:{self.worker_id}] turns={self.turns} | "
            f"cost=${self.cost_usd:.5f} | time={self.elapsed_s:.1f}s\n"
            f"{self.final_answer}"
        )


def fork_agent(
    task: str,
    model: str,
    max_cost_usd: float = 0.25,
    max_turns: int = 8,
    workdir: str | Path = ".",
    parent_session_dir: str | Path | None = None,
    mode: str = "adaptive",
    tier: ModelTier | None = None,
    client=None,
) -> ForkResult:
    """Spawn an isolated child FreehandLoop with its own transcript and budget."""
    worker_id = uuid.uuid4().hex[:8]
    base_dir = Path(parent_session_dir or os.environ.get("FREEHAND_SESSION", ".freehand"))
    child_session = base_dir / "forks" / worker_id
    child_session.mkdir(parents=True, exist_ok=True)

    loop = FreehandLoop(
        model=model,
        workdir=workdir,
        session_dir=child_session,
        mode=mode,
        tier=tier,
        max_turns=max_turns,
        max_cost_usd=max_cost_usd,
        client=client,
    )
    res: RunResult = loop.run(task, verbose=False)

    meta_path = child_session / "fork_result.json"
    meta_path.write_text(
        json.dumps(
            {
                "worker_id": worker_id,
                "task": task,
                "turns": res.turns,
                "cost_usd": res.total_cost_usd,
                "elapsed_s": res.elapsed_s,
                "final_answer": res.final_answer,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return ForkResult(
        worker_id=worker_id,
        task=task,
        final_answer=res.final_answer,
        turns=res.turns,
        cost_usd=res.total_cost_usd,
        elapsed_s=res.elapsed_s,
        session_dir=str(child_session),
    )
