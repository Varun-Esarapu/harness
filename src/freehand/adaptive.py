from __future__ import annotations

from dataclasses import dataclass

from .config import ModelTier


@dataclass
class AdaptivePolicy:
    """Capability-aware scaffolding policy solving the Crutch-to-Cage cliff."""

    tier: ModelTier
    max_output_chars: int | None
    default_timeout_s: int
    auto_compact_ratio: float | None
    show_memctl_hint: bool
    consecutive_errors: int = 0
    guardrails_escalated: bool = False

    @classmethod
    def for_tier(cls, tier: ModelTier) -> "AdaptivePolicy":
        if tier == "frontier":
            # Pure FREEHAND: minimal interference.
            return cls(
                tier="frontier",
                max_output_chars=None,
                default_timeout_s=120,
                auto_compact_ratio=None,
                show_memctl_hint=False,
            )
        if tier == "mid":
            return cls(
                tier="mid",
                max_output_chars=12_000,
                default_timeout_s=120,
                auto_compact_ratio=0.85,
                show_memctl_hint=True,
            )
        # "fast" / smaller open-weight models get stronger guardrails.
        return cls(
            tier="fast",
            max_output_chars=6_000,
            default_timeout_s=60,
            auto_compact_ratio=0.75,
            show_memctl_hint=True,
        )

    def record_turn_outcome(self, had_error: bool) -> str | None:
        """Dynamically escalate guardrails after repeated failures."""
        if had_error:
            self.consecutive_errors += 1
        else:
            self.consecutive_errors = 0

        if not self.guardrails_escalated and self.consecutive_errors >= 3:
            self.guardrails_escalated = True
            self.max_output_chars = self.max_output_chars or 12_000
            self.show_memctl_hint = True
            return (
                "[harness] note: 3 consecutive errors detected; enabling output "
                "truncation (12K chars). Use `memctl stats` / `memctl prune` if context grows large."
            )
        return None
