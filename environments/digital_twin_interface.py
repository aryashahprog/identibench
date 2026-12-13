"""Generic industrial digital-twin telemetry interface with full trajectory replay.

Completely decoupled from Blender / 3D rendering. Simulators and interactive
sessions emit standardized SensorReading, EquipmentState, InterventionCommand,
and ExperimentalOutcome records that can be serialized to JSON and replayed
step-by-step for future Blender animation or post-hoc auditing.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


TELEMETRY_SCHEMA_VERSION = "1.1.0"


@dataclass(frozen=True)
class SensorReading:
    """Single scalar measurement emitted by a simulated physical sensor."""

    timestamp_s: float
    channel_id: str
    value: float
    unit: str = "dimensionless"
    quality: str = "OK"


@dataclass(frozen=True)
class EquipmentState:
    """Snapshot of visible equipment operating state (never contains hidden ground truth)."""

    step: int
    equipment_id: str
    operating_mode: str  # "PASSIVE_MONITORING" | "INTERVENTION_CLAMP" | "EVALUATION"
    channels: Dict[str, float]


@dataclass(frozen=True)
class InterventionCommand:
    """Bounded control intervention applied to an actuator/setpoint."""

    step: int
    target_channel: str
    setpoint_value: float
    clamp_mode: str = "HARD_DO"


@dataclass
class TelemetryExportBundle:
    """Portable, visualization-agnostic telemetry log with deterministic replay."""

    environment_family: str
    task_id: str
    equipment_id: str
    schema_version: str = TELEMETRY_SCHEMA_VERSION
    metadata: Dict[str, Any] = field(default_factory=dict)
    timeline: List[Dict[str, Any]] = field(default_factory=list)

    def record_step(
        self,
        step: int,
        timestamp_s: float,
        channel_values: Dict[str, float],
        operating_mode: str,
        intervention: Optional[InterventionCommand] = None,
        units: Optional[Dict[str, str]] = None,
        hypothesis_note: Optional[str] = None,
    ) -> None:
        unit_map = units or {}
        sensors = [
            SensorReading(
                timestamp_s=timestamp_s,
                channel_id=ch,
                value=float(val),
                unit=unit_map.get(ch, "dimensionless"),
            )
            for ch, val in sorted(channel_values.items())
        ]
        state = EquipmentState(
            step=step,
            equipment_id=self.equipment_id,
            operating_mode=operating_mode,
            channels={ch: float(val) for ch, val in sorted(channel_values.items())},
        )
        outcome: Dict[str, Any] = {
            "step": step,
            "sensors": [asdict(s) for s in sensors],
            "equipment_state": asdict(state),
            "intervention_applied": asdict(intervention) if intervention else None,
        }
        if hypothesis_note is not None:
            outcome["hypothesis_note"] = hypothesis_note
        self.timeline.append(outcome)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "environment_family": self.environment_family,
            "task_id": self.task_id,
            "equipment_id": self.equipment_id,
            "metadata": self.metadata,
            "n_steps": len(self.timeline),
            "timeline": self.timeline,
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, sort_keys=True)

    @classmethod
    def load_json(cls, path: Path) -> "TelemetryExportBundle":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            environment_family=raw["environment_family"],
            task_id=raw["task_id"],
            equipment_id=raw["equipment_id"],
            schema_version=raw.get("schema_version", TELEMETRY_SCHEMA_VERSION),
            metadata=raw.get("metadata", {}),
            timeline=raw["timeline"],
        )

    def replay(self) -> Iterator[Dict[str, Any]]:
        """Yield normalized chronological frames for downstream digital-twin renderers."""
        ordered = sorted(self.timeline, key=lambda frame: frame["step"])
        for frame in ordered:
            yield {
                "step": frame["step"],
                "operating_mode": frame["equipment_state"]["operating_mode"],
                "channels": dict(frame["equipment_state"]["channels"]),
                "intervention": frame.get("intervention_applied"),
                "hypothesis_note": frame.get("hypothesis_note"),
            }
