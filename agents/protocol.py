"""Dual-mode agent turn protocol (Antigravity interactive & future API adapters)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol

from environments.linear_gaussian_f1 import DiscoverySession, SessionRecord


@dataclass(frozen=True)
class TurnRequest:
    """Stateless, ground-truth-free turn packet passed to any agent adapter."""

    task_spec: Dict[str, Any]
    initial_observations: List[List[float]]
    intervention_history: List[Dict[str, float]]
    turn_index: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_spec": self.task_spec,
            "initial_observations": self.initial_observations,
            "intervention_history": self.intervention_history,
            "turn_index": self.turn_index,
        }


@dataclass(frozen=True)
class TurnResponse:
    """Structured action returned by an agent adapter."""

    action_type: str  # "INTERVENE" | "SUBMIT"
    do_v1: Optional[float] = None
    submission: Optional[Dict[str, Any]] = None


class DiscoveryAgent(Protocol):
    """Unified interface for baselines, Antigravity interactive runners, and future API adapters."""

    name: str

    def run_session(self, session: DiscoverySession) -> SessionRecord:
        ...
