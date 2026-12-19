"""Lightweight benchmark runner comparing vanilla vs. adaptive FREEHAND (Stage 6)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from dotenv import load_dotenv

from .loop import FreehandLoop


@dataclass(frozen=True)
class EvalTask:
    id: str
    prompt: str
    expected_substrings: tuple[str, ...] = ()


DEFAULT_TASKS: list[EvalTask] = [
    EvalTask(
        id="list_src",
        prompt="List the filenames directly inside src/freehand/ and reply with just the list.",
        expected_substrings=("loop.py", "memctl.py"),
    ),
    EvalTask(
        id="count_tests",
        prompt="Count how many def test_ functions exist in tests/test_harness.py and reply with the number.",
        expected_substrings=("7",),
    ),
    EvalTask(
        id="find_class",
        prompt="Search src/freehand/adaptive.py and reply with the exact class name defined in it.",
        expected_substrings=("AdaptivePolicy",),
    ),
    EvalTask(
        id="check_config",
        prompt="Check src/freehand/config.py and reply with the default context window size for openai/gpt-oss-120b.",
        expected_substrings=("131",),
    ),
]


@dataclass
class EvalRow:
    task_id: str
    mode: str
    model: str
    passed: bool
    turns: int
    input_tokens: int
    cache_hit_pct: float
    cost_usd: float
    elapsed_s: float
    edits: int
    reverts: int


def run_eval(
    model: str,
    modes: tuple[str, ...] = ("vanilla", "adaptive"),
    tasks: list[EvalTask] | None = None,
    workdir: str | Path = ".",
    out_dir: str | Path = ".freehand/eval",
    max_turns: int = 8,
    max_cost_usd: float = 0.25,
    client=None,
) -> list[EvalRow]:
    tasks = tasks or DEFAULT_TASKS
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows: list[EvalRow] = []
    for task in tasks:
        for mode in modes:
            session = out_path / f"{task.id}_{mode}"
            loop = FreehandLoop(
                model=model,
                workdir=workdir,
                session_dir=session,
                mode=mode,
                max_turns=max_turns,
                max_cost_usd=max_cost_usd,
                client=client,
            )
            res = loop.run(task.prompt, verbose=False)
            answer_low = res.final_answer.lower()
            passed = all(s.lower() in answer_low for s in task.expected_substrings)
            rows.append(
                EvalRow(
                    task_id=task.id,
                    mode=mode,
                    model=model,
                    passed=passed,
                    turns=res.turns,
                    input_tokens=res.total_input_tokens,
                    cache_hit_pct=round(res.cache_hit_pct, 1),
                    cost_usd=round(res.total_cost_usd, 6),
                    elapsed_s=round(res.elapsed_s, 2),
                    edits=res.transcript_edits,
                    reverts=res.transcript_reverts,
                )
            )

    report_path = out_path / "report.json"
    report_path.write_text(json.dumps([asdict(r) for r in rows], indent=2), encoding="utf-8")
    return rows


def format_table(rows: list[EvalRow]) -> str:
    header = (
        f"{'task':<14} {'mode':<10} {'pass':<6} {'turns':>5} "
        f"{'in_tok':>8} {'cache%':>7} {'cost($)':>9} {'time(s)':>8}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"{r.task_id:<14} {r.mode:<10} {str(r.passed):<6} {r.turns:>5} "
            f"{r.input_tokens:>8} {r.cache_hit_pct:>6.1f}% {r.cost_usd:>9.5f} {r.elapsed_s:>8.1f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="freehand-eval", description="Compare vanilla vs adaptive FREEHAND")
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--max-cost", type=float, default=0.25)
    parser.add_argument("--out-dir", default=".freehand/eval")
    args = parser.parse_args(argv)

    rows = run_eval(
        model=args.model,
        max_turns=args.max_turns,
        max_cost_usd=args.max_cost,
        out_dir=args.out_dir,
    )
    print(format_table(rows))
    print(f"\nSaved report to {Path(args.out_dir) / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
