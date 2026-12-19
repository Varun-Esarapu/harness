from __future__ import annotations

import argparse
from dotenv import load_dotenv

from .loop import FreehandLoop


def main(argv: list[str] | None = None) -> int:
    load_dotenv()

    parser = argparse.ArgumentParser(prog="freehand", description="Adaptive-FREEHAND agent harness")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run a single task")
    p_run.add_argument("task", help="Task prompt for the agent")
    p_run.add_argument("--model", default="openai/gpt-oss-120b", help="Groq model ID")
    p_run.add_argument("--mode", choices=("vanilla", "adaptive"), default="adaptive")
    p_run.add_argument("--tier", choices=("frontier", "mid", "fast"), default=None)
    p_run.add_argument("--workdir", default=".")
    p_run.add_argument("--session-dir", default=".freehand")
    p_run.add_argument("--max-turns", type=int, default=20)
    p_run.add_argument("--max-cost", type=float, default=1.0)
    p_run.add_argument("--quiet", action="store_true")

    args = parser.parse_args(argv)

    loop = FreehandLoop(
        model=args.model,
        workdir=args.workdir,
        session_dir=args.session_dir,
        mode=args.mode,
        tier=args.tier,
        max_turns=args.max_turns,
        max_cost_usd=args.max_cost,
    )
    result = loop.run(args.task, verbose=not args.quiet)
    print("\n=== FINAL ANSWER ===")
    print(result.final_answer)
    print(
        f"\n[summary] turns={result.turns} | in={result.total_input_tokens} "
        f"(cache={result.cache_hit_pct:.1f}%) | out={result.total_output_tokens} | "
        f"cost=${result.total_cost_usd:.5f} | time={result.elapsed_s:.1f}s | "
        f"edits={result.transcript_edits} | reverts={result.transcript_reverts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
