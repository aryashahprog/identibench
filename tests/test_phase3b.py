"""Automated tests for Phase 3B operator workflow (malformed preservation, replay & baseline compare)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import phase3b_operator as op


class TestPhase3BOperator(unittest.TestCase):
    def test_turn0_prompt_renders_for_all_three_conditions(self) -> None:
        packet = json.loads(
            (op.PILOT_DIR / "agent_packets" / "case_6218af.json").read_text(encoding="utf-8")
        )
        p_pass = op._render_turn0_prompt(packet, "frontier_passive_only", 0, None)
        p_act = op._render_turn0_prompt(packet, "frontier_active", 4, None)
        p_oed = op._render_turn0_prompt(packet, "frontier_oed_assisted", 4, 2.5)
        self.assertIn("frontier_passive_only", p_pass)
        self.assertIn("frontier_active", p_act)
        self.assertIn("oed_assistant_suggestion", p_oed)
        self.assertNotIn("sealed_vault", p_oed.lower())
        self.assertNotIn("true_mechanism", p_oed.lower())

    def test_malformed_response_preserved_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            with mock.patch.object(op, "RUNS_DIR", td_path), mock.patch.object(
                op, "LEDGER_PATH", td_path / "ledger.jsonl"
            ):
                # Initialize a passive run
                ns_start = op.argparse.Namespace(
                    case_id="case_6218af",
                    condition="frontier_passive_only",
                    model_version="test-model",
                    reasoning_setting="default",
                    tool_availability="none",
                    interface="unit-test",
                    run_id="test_malformed_run",
                    copy=False,
                )
                op.cmd_start(ns_start)

                # Feed a non-JSON malformed response
                bad_file = td_path / "bad.txt"
                bad_file.write_text("I think it is probably Mechanism A, no JSON here.", encoding="utf-8")
                ns_resp = op.argparse.Namespace(
                    run_id="test_malformed_run",
                    keyfile=None,
                    passphrase=None,
                    copy=False,
                    from_clipboard=False,
                    response_file=str(bad_file),
                    paste=False,
                )
                op.cmd_respond(ns_resp)

                ledger_rows = [
                    json.loads(ln)
                    for ln in (td_path / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(ledger_rows), 1)
                self.assertEqual(ledger_rows[0]["outcome_label"], "MALFORMED")
                self.assertTrue(ledger_rows[0]["telemetry_replay_verified"])


if __name__ == "__main__":
    unittest.main()
