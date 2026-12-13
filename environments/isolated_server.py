"""OS-process-isolated simulator server & client proxy.

Strengthens ground-truth isolation beyond Python __slots__ and closures:
the simulator runs inside a separate child Python process communicating
strictly via JSON lines over stdin/stdout. The client process holds ZERO
references to ground-truth parameters, simulator instances, or RNG state—
even under gc.get_objects() or Python frame/closure introspection.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class IsolatedSessionClient:
    """Discovery client communicating with a sealed child simulator process."""

    def __init__(self, task_payload: Dict[str, Any], repo_root: Optional[Path] = None) -> None:
        root = repo_root or Path(__file__).resolve().parent.parent
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root) + (
            ":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
        )
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "environments.isolated_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(root),
            env=env,
        )
        # Initialize sealed task in child process; immediately discard init payload
        resp = self._rpc({"cmd": "init", "config": task_payload})
        if not resp.get("ok"):
            self.close()
            raise RuntimeError(f"Failed to initialize isolated simulator: {resp}")
        self._task_spec: Dict[str, Any] = resp["task_spec"]
        self._closed = False

    def _rpc(self, message: Dict[str, Any]) -> Dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Isolated process pipes unavailable")
        self._proc.stdin.write(json.dumps(message) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Isolated simulator exited unexpectedly: {err}")
        return json.loads(line)

    def get_task_spec(self) -> Dict[str, Any]:
        resp = self._rpc({"cmd": "get_task_spec"})
        self._task_spec = resp["task_spec"]
        return dict(self._task_spec)

    def get_initial_observations(self) -> List[Tuple[float, float]]:
        resp = self._rpc({"cmd": "get_initial_observations"})
        return [tuple(pair) for pair in resp["observations"]]

    def intervene(self, v1_value: float) -> Dict[str, Any]:
        return self._rpc({"cmd": "intervene", "value": v1_value})

    def submit(self, submission: Dict[str, Any]) -> Dict[str, Any]:
        resp = self._rpc({"cmd": "submit", "submission": submission})
        self._closed = True
        return resp["record"]

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._rpc({"cmd": "shutdown"})
            except Exception:
                pass
            self._proc.terminate()
            self._proc.wait(timeout=5)

    def __enter__(self) -> "IsolatedSessionClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _run_server_loop() -> None:
    """Child-process JSON-RPC server holding the sealed simulator exclusively."""
    from environments.linear_gaussian_f1 import (
        EquivalenceSpec,
        MechanismType,
        RegimeType,
        build_sealed_task,
    )

    session = None
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        req = json.loads(raw_line)
        cmd = req.get("cmd")

        if cmd == "init":
            cfg = req["config"]
            family = cfg["family"]
            if family == "linear_gaussian_f1":
                spec = EquivalenceSpec(**cfg["spec"])
                session, _manifest = build_sealed_task(
                    task_id=cfg["task_id"],
                    pair_id=cfg["pair_id"],
                    regime=RegimeType(cfg["regime"]),
                    mechanism=MechanismType(cfg["mechanism"]),
                    spec=spec,
                    seed=cfg["seed"],
                    n_initial_obs=cfg.get("n_initial_obs", 120),
                    intervention_budget=cfg.get("intervention_budget", 2),
                    n_eval_points=cfg.get("n_eval_points", 21),
                )
            elif family == "threshold_activation_f2":
                from environments.threshold_activation_f2 import (
                    ThresholdEquivalenceSpec,
                    ThresholdMechanism,
                    build_threshold_task,
                )
                spec = ThresholdEquivalenceSpec(**cfg["spec"])
                session, _manifest = build_threshold_task(
                    task_id=cfg["task_id"],
                    pair_id=cfg["pair_id"],
                    identifiable=cfg["identifiable"],
                    mechanism=ThresholdMechanism(cfg["mechanism"]),
                    spec=spec,
                    seed=cfg["seed"],
                    n_initial_obs=cfg.get("n_initial_obs", 120),
                    intervention_budget=cfg.get("intervention_budget", 2),
                    n_eval_points=cfg.get("n_eval_points", 21),
                )
            elif family == "feedback_vs_exogenous_f3":
                from environments.feedback_vs_exogenous_f3 import (
                    FeedbackEquivalenceSpec,
                    FeedbackMechanism,
                    build_feedback_task,
                )
                spec = FeedbackEquivalenceSpec(**cfg["spec"])
                session, _manifest = build_feedback_task(
                    task_id=cfg["task_id"],
                    pair_id=cfg["pair_id"],
                    identifiable=cfg["identifiable"],
                    mechanism=FeedbackMechanism(cfg["mechanism"]),
                    spec=spec,
                    seed=cfg["seed"],
                    n_initial_obs=cfg.get("n_initial_obs", 120),
                    intervention_budget=cfg.get("intervention_budget", 2),
                    n_eval_points=cfg.get("n_eval_points", 21),
                )
            else:
                sys.stdout.write(json.dumps({"ok": False, "error": f"unknown_family:{family}"}) + "\n")
                sys.stdout.flush()
                continue

            sys.stdout.write(
                json.dumps({"ok": True, "task_spec": session.get_task_spec()}) + "\n"
            )
            sys.stdout.flush()

        elif cmd == "get_task_spec":
            sys.stdout.write(json.dumps({"ok": True, "task_spec": session.get_task_spec()}) + "\n")
            sys.stdout.flush()

        elif cmd == "get_initial_observations":
            obs = [list(p) for p in session.get_initial_observations()]
            sys.stdout.write(json.dumps({"ok": True, "observations": obs}) + "\n")
            sys.stdout.flush()

        elif cmd == "intervene":
            res = session.intervene(req["value"])
            sys.stdout.write(json.dumps(res) + "\n")
            sys.stdout.flush()

        elif cmd == "submit":
            rec = session.submit(req["submission"])
            sys.stdout.write(json.dumps({"ok": True, "record": rec.to_dict()}) + "\n")
            sys.stdout.flush()

        elif cmd == "shutdown":
            sys.stdout.write(json.dumps({"ok": True}) + "\n")
            sys.stdout.flush()
            break


if __name__ == "__main__":
    _run_server_loop()
