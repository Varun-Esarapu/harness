from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass


@dataclass
class CommandResult:
    output: str
    exit_code: int
    timed_out: bool = False


def truncate_output(text: str, max_chars: int | None) -> str:
    """Head/tail truncation used only when adaptive guardrails are active."""
    if not max_chars or len(text) <= max_chars:
        return text
    half = max_chars // 2
    omitted = len(text) - max_chars
    return f"{text[:half]}\n\n... [{omitted} chars omitted] ...\n\n{text[-half:]}"


def run_shell(
    command: str,
    cwd: str,
    timeout_s: int = 120,
    max_output_chars: int | None = None,
) -> CommandResult:
    """Execute a command via bash if available, otherwise Windows PowerShell."""
    timeout_s = max(1, min(int(timeout_s), 86_400))

    if os.name == "nt" and shutil.which("bash") is None:
        args = ["powershell", "-NoProfile", "-Command", command]
    else:
        bash = shutil.which("bash") or "bash"
        args = [bash, "-lc", command]

    try:
        proc = subprocess.run(
            args,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_s,
            errors="replace",
        )
        out = truncate_output(proc.stdout or "", max_output_chars)
        return CommandResult(output=out, exit_code=proc.returncode, timed_out=False)
    except subprocess.TimeoutExpired as exc:
        partial = exc.stdout if isinstance(exc.stdout, str) else ""
        out = truncate_output(
            f"{partial}\n[harness] command timed out after {timeout_s}s",
            max_output_chars,
        )
        return CommandResult(output=out, exit_code=124, timed_out=True)
