# Adaptive-FREEHAND

A minimalist, **cache-aware, capability-adaptive** Python agent harness built on the paradigm introduced in Microsoft's [*FREEHAND: The Bitter Lesson Comes to Agent Harnesses*](https://arxiv.org/abs/2612.02442) (arXiv:2612.02442v2).

---

## Why This Exists

FREEHAND strips heavy agent harnesses down to a ~200-word prompt, a single `bash(command, timeout_s?)` tool, an editable `transcript.json`, and a one-line resource meter. However, the paper leaves several practical engineering gaps in production:

| Paper Gap / Limitation | Adaptive-FREEHAND Solution | Module |
| :--- | :--- | :--- |
| **Crutch-to-Cage Cliff** (smaller/fast models lose 5–7 pp without guardrails) | Capability-aware tier profiles (`frontier`, `mid`, `fast`) with output truncation, `memctl` hints, auto-compaction, and live escalation after 3 consecutive errors | `src/freehand/adaptive.py` |
| **Prompt-Cache Thrashing** (mid-history edits break KV/prompt cache prefixes) | Tracks `cached_tokens`, stores the cached-prefix watermark in `cache_state.json`, reports `cache %` in the status footer, and blocks pruning inside the cached prefix unless `--force-prefix` is passed | `src/freehand/memory.py`, `src/freehand/memctl.py` |
| **Brittle Raw JSON Edits** (syntax errors waste LLM turns) | Atomic, schema-validated `memctl` CLI (`stats`, `prune`, `attach-img --ttl N`) plus automatic malformed-JSON rollback | `src/freehand/memctl.py` |
| **Single-Loop Bottleneck (`A5`)** | Budget-metered `fork_agent(task, model, max_cost_usd, max_turns)` spawning isolated child workers with their own `transcript.json` | `src/freehand/fork.py` |
| **Real-World API Fragility** | Graceful recovery from `tool_use_failed` (hallucinated tool names like `exec`), HTTP `429` retry/backoff, and `413` payload auto-compaction | `src/freehand/loop.py`, `src/freehand/providers.py` |

---

## Architecture

```text
┌───────────────────────────────────────────────────────────────────┐
│                   Adaptive-FREEHAND Loop                          │
├───────────────────────────────────────────────────────────────────┤
│  System Prompt (~200 words) + optional memctl hint (mid/fast)     │
│  Single Tool: bash(command, timeout_s?)                           │
│  Memory: /freehand/transcript.json + cache_state.json + TTL       │
│  Helper CLI: memctl stats | prune --turns A:B | attach-img --ttl  │
│  Meter: [harness] turn | ctx | cache% | in/out | $ | min elapsed  │
│  Isolation: fork_agent() -> .freehand/forks/<worker_id>/          │
└───────────────────────────────────────────────────────────────────┘
```

---

## Setup

```powershell
# 1. Create a .env file with your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env

# 2. Run unit tests (no API cost)
$env:PYTHONPATH="src"
pytest -v
```

---

## Usage

### Run a Single Task
```powershell
$env:PYTHONPATH="src"
python -m freehand.main run "List the files in this folder and summarize what this repo contains." --model openai/gpt-oss-120b --mode adaptive --max-turns 12
```

### Inspect or Prune `transcript.json`
```powershell
python -m freehand.memctl --transcript .freehand/transcript.json stats
python -m freehand.memctl --transcript .freehand/transcript.json prune --turns 1:3 --summary "Inspected repository layout."
```

### Run Side-by-Side Benchmark (`vanilla` vs. `adaptive`)
```powershell
python -m freehand.eval --model openai/gpt-oss-20b --max-turns 8 --max-cost 0.25
```

---

## Live Groq 4-Task Benchmark (`openai/gpt-oss-20b`)

| task | mode | pass | turns | in_tok | cache% | cost($) | time(s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `list_src` | `vanilla` | True | 2 | 1190 | 0.0% | 0.00023 | 10.4 |
| `list_src` | `adaptive` | True | 2 | 1092 | 46.9% | 0.00015 | 1.6 |
| `count_tests` | `vanilla` | True | 3 | 4136 | 37.1% | 0.00033 | 1.9 |
| `count_tests` | `adaptive` | True | 5 | 7852 | 9.8% | 0.00065 | 32.2 |
| `find_class` | `vanilla` | True | 2 | 1366 | 0.0% | 0.00013 | 7.0 |
| `find_class` | `adaptive` | True | 2 | 1444 | 17.7% | 0.00013 | 9.5 |
| `check_config` | `vanilla` | True | 3 | 2490 | 0.0% | 0.00023 | 21.6 |
| `check_config` | `adaptive` | True | 2 | 1565 | 0.0% | 0.00016 | 13.6 |

All 4 tasks passed in both modes (`8/8`). Total cost across all 8 runs: **$0.00201**.

---

## Project Structure

```text
Harness/
├── src/freehand/
│   ├── main.py         # CLI entrypoint
│   ├── loop.py         # Core ReAct loop, meter, 413/tool_use_failed recovery
│   ├── providers.py    # Groq Chat Completions client + 429 backoff
│   ├── sandbox.py      # Cross-platform shell runner + head/tail truncation
│   ├── memory.py       # Atomic transcript.json, cache watermark, TTL expiry
│   ├── memctl.py       # Atomic CLI helper for safe transcript editing
│   ├── adaptive.py     # Tier profiles & dynamic error escalation
│   ├── fork.py         # Budget-metered sub-agent forking
│   ├── eval.py         # Side-by-side benchmark runner
│   └── config.py       # Model pricing, context windows, tier inference
├── tests/
│   └── test_harness.py # 7 unit tests (all passing)
├── pyproject.toml
└── README.md
```

---

## Citation

This repository is an **independent open-source prototype** inspired by and extending:

> Zezi Zeng, Yuke Zhao, Muzhao Tian, Yifan Yang, et al. (2026). **Freehand: The Bitter Lesson Comes to Agent Harnesses.** *arXiv:2612.02442v2*.

```bibtex
@article{zeng2026freehand,
  title   = {Freehand: The Bitter Lesson Comes to Agent Harnesses},
  author  = {Zeng, Zezi and Zhao, Yuke and Tian, Muzhao and Yang, Yifan and Dai, Qi and Liu, Bei and Qiu, Kai and Luo, Zhaoxin and Li, Ji and Fu, Rao and Castro, Carlos and Fu, Shengyu and Zhuang, Bohan and Zhu, Jihua and Luo, Chong},
  journal = {arXiv preprint arXiv:2612.02442v2},
  year    = {2026}
}
```
