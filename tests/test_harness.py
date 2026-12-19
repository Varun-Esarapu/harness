from __future__ import annotations

import json
import os
import time
from pathlib import Path

from freehand.adaptive import AdaptivePolicy
from freehand.eval import EvalTask, format_table, run_eval
from freehand.fork import fork_agent
from freehand.memctl import main as memctl_main
from freehand.memory import TranscriptStore
from freehand.providers import LLMResponse, LLMUsage
from freehand.sandbox import truncate_output


def test_transcript_revert_on_malformed_json(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path / "transcript.json")
    original = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]
    store.save(original)

    time.sleep(0.02)
    store.path.write_text("{not valid json", encoding="utf-8")

    res = store.load_if_modified()
    assert res.reverted is True
    assert res.modified is False
    assert res.messages == original
    assert json.loads(store.path.read_text(encoding="utf-8")) == original


def test_ttl_expiry(tmp_path: Path) -> None:
    store = TranscriptStore(tmp_path / "transcript.json")
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "ephemeral", "_ttl_expire_turn": 2},
        {"role": "user", "content": "permanent"},
    ]
    kept, expired = store.expire_ttl_messages(msgs, current_turn=2)
    assert expired == 1
    assert len(kept) == 2
    assert kept[1]["content"] == "permanent"


def test_memctl_prune_respects_cached_prefix(tmp_path: Path, capsys) -> None:
    store = TranscriptStore(tmp_path / "transcript.json")
    msgs = [
        {"role": "system", "content": "a" * 40},
        {"role": "user", "content": "b" * 40},
        {"role": "assistant", "content": "c" * 40},
        {"role": "user", "content": "d" * 40},
    ]
    store.save(msgs, cached_tokens=30)
    assert store.cached_prefix_count >= 2

    # Trying to prune inside cached prefix should warn and return 1.
    rc = memctl_main(
        ["--transcript", str(store.path), "prune", "--turns", "1:3", "--summary", "old"]
    )
    assert rc == 1
    assert "cached prefix" in capsys.readouterr().out

    # Pruning with --force-prefix succeeds.
    rc2 = memctl_main(
        ["--transcript", str(store.path), "prune", "--turns", "1:3", "--summary", "old", "--force-prefix"]
    )
    assert rc2 == 0
    updated = json.loads(store.path.read_text(encoding="utf-8"))
    assert len(updated) == 3
    assert "old" in updated[1]["content"]


def test_adaptive_policy_escalation() -> None:
    policy = AdaptivePolicy.for_tier("frontier")
    assert policy.max_output_chars is None
    assert policy.record_turn_outcome(True) is None
    assert policy.record_turn_outcome(True) is None
    note = policy.record_turn_outcome(True)
    assert note is not None
    assert policy.guardrails_escalated is True
    assert policy.max_output_chars == 12_000


def test_truncate_output() -> None:
    text = "H" * 100 + "M" * 100 + "T" * 100
    out = truncate_output(text, max_chars=80)
    assert out.startswith("H" * 40)
    assert out.endswith("T" * 40)
    assert "chars omitted" in out


class _DummyClient:
    def chat(self, model, messages, tools=None, temperature=0.0, timeout_s=120.0):
        return LLMResponse(
            message={"role": "assistant", "content": "found loop.py and memctl.py"},
            usage=LLMUsage(input_tokens=100, cached_tokens=50, output_tokens=10, cost_usd=0.001),
            raw={},
        )


def test_fork_agent_isolated_session(tmp_path: Path) -> None:
    res = fork_agent(
        task="check files",
        model="openai/gpt-oss-20b",
        parent_session_dir=tmp_path,
        client=_DummyClient(),
    )
    assert res.turns == 1
    assert "loop.py" in res.final_answer
    assert (Path(res.session_dir) / "fork_result.json").exists()
    assert "fork_agent:" in res.to_summary()


def test_run_eval_generates_report(tmp_path: Path) -> None:
    tasks = [EvalTask(id="t1", prompt="list", expected_substrings=("loop.py",))]
    rows = run_eval(
        model="openai/gpt-oss-20b",
        tasks=tasks,
        out_dir=tmp_path / "eval",
        client=_DummyClient(),
    )
    assert len(rows) == 2
    assert all(r.passed for r in rows)
    assert (tmp_path / "eval" / "report.json").exists()
    table = format_table(rows)
    assert "vanilla" in table and "adaptive" in table
