from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .adaptive import AdaptivePolicy
from .config import ModelTier, get_context_window, infer_tier
from .memory import TranscriptStore, message_tokens
from .providers import BASH_TOOL_SCHEMA, GroqClient
from .sandbox import run_shell

SYSTEM_PROMPT_BASE = """You are a coding agent. You run inside a minimal framework: one loop that sends this conversation to you, executes the tools you call, and appends their results. Nothing else is decided for you. How you approach the task, how you use your context, and so on are all yours to manage. Your goal is to complete the task as efficiently and accurately as possible.

Tool: bash(command, timeout_s?). Set timeout_s for long commands instead of polling.

Your editable context is stored in {transcript_path}. The framework writes it after every turn. You can edit it to remove, shorten, or reorganize anything; if the file changes, your version is what gets sent next.{memctl_note}

After each turn the framework appends one line with the turn number, context size, cache hit %, tokens, cost so far, and elapsed time. When the task is done, reply without calling a tool."""

MEMCTL_NOTE = (
    "\nFor safe atomic edits, you may use `memctl stats`, "
    "`memctl prune --turns START:END --summary \"...\"`, or "
    "`memctl attach-img PATH --ttl 1`."
)


@dataclass
class RunResult:
    final_answer: str
    turns: int
    total_input_tokens: int
    total_cached_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    elapsed_s: float
    transcript_edits: int
    transcript_reverts: int

    @property
    def cache_hit_pct(self) -> float:
        if self.total_input_tokens <= 0:
            return 0.0
        return 100.0 * self.total_cached_tokens / self.total_input_tokens


class FreehandLoop:
    """Core observe-reason-act loop for both vanilla and adaptive FREEHAND."""

    def __init__(
        self,
        model: str,
        workdir: str | Path = ".",
        session_dir: str | Path = ".freehand",
        mode: str = "adaptive",
        tier: ModelTier | None = None,
        max_turns: int = 30,
        max_cost_usd: float = 2.0,
        client: GroqClient | None = None,
    ) -> None:
        self.model = model
        self.workdir = Path(workdir).resolve()
        self.session_dir = Path(session_dir).resolve()
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.max_turns = max_turns
        self.max_cost_usd = max_cost_usd
        self.client = client or GroqClient()

        effective_tier: ModelTier = tier or (infer_tier(model) if mode == "adaptive" else "frontier")
        self.policy = AdaptivePolicy.for_tier(effective_tier if mode == "adaptive" else "frontier")
        self.store = TranscriptStore(self.session_dir / "transcript.json")
        self.log_path = self.session_dir / "events.jsonl"

    def _build_system_prompt(self) -> str:
        note = MEMCTL_NOTE if self.policy.show_memctl_hint else ""
        return SYSTEM_PROMPT_BASE.format(transcript_path=self.store.path, memctl_note=note)

    def _log(self, event: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _format_footer(
        self,
        turn: int,
        context_tok: int,
        total_in: int,
        total_cached: int,
        total_out: int,
        total_cost: float,
        elapsed_s: float,
    ) -> str:
        cache_pct = (100.0 * total_cached / total_in) if total_in > 0 else 0.0
        return (
            f"[harness] turn {turn} | ctx ~{context_tok} tok | "
            f"cache {cache_pct:.0f}% | in {total_in} out {total_out} | "
            f"${total_cost:.4f} | {elapsed_s / 60.0:.2f} min elapsed"
        )

    def _fallback_compact(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Last-resort truncation when mid/fast tier crosses its context threshold."""
        if len(messages) <= 6:
            return messages
        head = messages[:1]
        tail = messages[-4:]
        middle = messages[1:-4]
        summary = {
            "role": "user",
            "content": f"[harness auto-compact] Dropped {len(middle)} older messages to stay within context budget.",
        }
        return head + [summary] + tail

    def run(self, task: str, verbose: bool = True) -> RunResult:
        t0 = time.monotonic()
        os.environ["FREEHAND_SESSION"] = str(self.session_dir)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": task},
        ]
        self.store.save(messages)

        total_in = total_cached = total_out = 0
        total_cost = 0.0
        edits = reverts = 0
        ctx_window = get_context_window(self.model)

        for turn in range(1, self.max_turns + 1):
            os.environ["FREEHAND_TURN"] = str(turn)

            if total_cost >= self.max_cost_usd:
                return RunResult(
                    final_answer=f"[harness] Stopped: reached max_cost_usd=${self.max_cost_usd:.2f}.",
                    turns=turn - 1,
                    total_input_tokens=total_in,
                    total_cached_tokens=total_cached,
                    total_output_tokens=total_out,
                    total_cost_usd=total_cost,
                    elapsed_s=time.monotonic() - t0,
                    transcript_edits=edits,
                    transcript_reverts=reverts,
                )

            # Expire TTL-tagged ephemeral messages (e.g. screenshots).
            messages, expired = self.store.expire_ttl_messages(messages, turn)
            if expired and verbose:
                print(f"[harness] expired {expired} TTL message(s) at turn {turn}")

            # Optional fallback auto-compaction for mid/fast tiers.
            est_ctx = sum(message_tokens(m) for m in messages)
            if self.policy.auto_compact_ratio and est_ctx > ctx_window * self.policy.auto_compact_ratio:
                messages = self._fallback_compact(messages)
                self.store.save(messages)

            try:
                resp = self.client.chat(
                    model=self.model,
                    messages=messages,
                    tools=[BASH_TOOL_SCHEMA],
                )
            except RuntimeError as exc:
                err_msg = str(exc)
                if "tool_use_failed" in err_msg:
                    if verbose:
                        print(f"[turn {turn}] tool_use_failed — asking model to retry with 'bash'")
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "[harness] Your previous tool call failed validation. "
                                "The ONLY available tool is `bash(command, timeout_s?)`. "
                                "Please retry using `bash`."
                            ),
                        }
                    )
                    escalation_note = self.policy.record_turn_outcome(True)
                    if escalation_note:
                        messages.append({"role": "user", "content": escalation_note})
                    self.store.save(messages)
                    continue
                if "413" in err_msg or "Request too large" in err_msg:
                    compacted = self._fallback_compact(messages)
                    if len(compacted) < len(messages):
                        if verbose:
                            print(f"[turn {turn}] 413 payload too large — auto-compacting ({len(messages)} -> {len(compacted)} msgs)")
                        messages = compacted
                        self.store.save(messages)
                        continue
                raise
            total_in += resp.usage.input_tokens
            total_cached += resp.usage.cached_tokens
            total_out += resp.usage.output_tokens
            total_cost += resp.usage.cost_usd

            assistant_msg = resp.message
            messages.append(assistant_msg)
            self._log(
                {
                    "turn": turn,
                    "input_tokens": resp.usage.input_tokens,
                    "cached_tokens": resp.usage.cached_tokens,
                    "output_tokens": resp.usage.output_tokens,
                    "cost_usd": resp.usage.cost_usd,
                }
            )

            tool_calls = assistant_msg.get("tool_calls") or []
            if not tool_calls:
                self.store.save(messages, cached_tokens=resp.usage.cached_tokens)
                return RunResult(
                    final_answer=assistant_msg.get("content") or "",
                    turns=turn,
                    total_input_tokens=total_in,
                    total_cached_tokens=total_cached,
                    total_output_tokens=total_out,
                    total_cost_usd=total_cost,
                    elapsed_s=time.monotonic() - t0,
                    transcript_edits=edits,
                    transcript_reverts=reverts,
                )

            # Persist transcript before running tool calls so bash/memctl sees current history.
            self.store.save(messages, cached_tokens=resp.usage.cached_tokens)

            turn_had_error = False
            tool_outputs: list[dict[str, Any]] = []

            for call in tool_calls:
                fn = call.get("function", {})
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception as exc:
                    turn_had_error = True
                    tool_outputs.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", "call_0"),
                            "content": f"[harness] invalid tool arguments JSON: {exc}",
                        }
                    )
                    continue

                command = str(args.get("command", ""))
                timeout_s = int(args.get("timeout_s") or self.policy.default_timeout_s)
                if verbose:
                    print(f"[turn {turn}] bash({timeout_s}s): {command}")

                res = run_shell(
                    command=command,
                    cwd=str(self.workdir),
                    timeout_s=timeout_s,
                    max_output_chars=self.policy.max_output_chars,
                )
                if res.exit_code != 0 or res.timed_out:
                    turn_had_error = True

                tool_outputs.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id", "call_0"),
                        "content": f"{res.output}\n[exit_code={res.exit_code}]",
                    }
                )

            # Check if the model modified transcript.json during this turn.
            loaded = self.store.load_if_modified()
            if loaded.modified:
                edits += 1
                messages = loaded.messages
            elif loaded.reverted:
                reverts += 1
                turn_had_error = True
                messages = loaded.messages
                tool_outputs.append({"role": "user", "content": f"[harness] {loaded.error}"})

            messages.extend(tool_outputs)

            escalation_note = self.policy.record_turn_outcome(turn_had_error)
            if escalation_note:
                messages.append({"role": "user", "content": escalation_note})

            elapsed_s = time.monotonic() - t0
            est_ctx = sum(message_tokens(m) for m in messages)
            footer = self._format_footer(
                turn=turn,
                context_tok=est_ctx,
                total_in=total_in,
                total_cached=total_cached,
                total_out=total_out,
                total_cost=total_cost,
                elapsed_s=elapsed_s,
            )
            messages.append({"role": "user", "content": footer})
            self.store.save(messages, cached_tokens=resp.usage.cached_tokens)

        return RunResult(
            final_answer=f"[harness] Stopped: reached max_turns={self.max_turns}.",
            turns=self.max_turns,
            total_input_tokens=total_in,
            total_cached_tokens=total_cached,
            total_output_tokens=total_out,
            total_cost_usd=total_cost,
            elapsed_s=time.monotonic() - t0,
            transcript_edits=edits,
            transcript_reverts=reverts,
        )
