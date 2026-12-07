import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "agent_long_task"
sys.path.insert(0, str(BENCH))

import scenario  # noqa: E402
from run import Sandbox  # noqa: E402


class AgentLongTaskScenarioTests(unittest.TestCase):
    def test_untouched_repo_fails_every_edit_phase_and_final_check(self):
        facts = scenario.make_facts(3)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scenario.build_sandbox(root, facts)
            digest = scenario.tests_digest(root)
            for phase in scenario.PHASES:
                if phase.before:
                    phase.before(root, facts)
                if phase.kind == "edit":
                    ok, _ = phase.grade(root, "", facts)
                    self.assertFalse(ok, phase.pid)
                else:
                    ok, _ = phase.grade(root, "I don't know.", facts)
                    self.assertFalse(ok, phase.pid)
            final = scenario.final_state(root, facts, scenario.tests_digest(root))
            self.assertEqual(final["passed"], 0)
            self.assertNotEqual(digest, scenario.tests_digest(root))  # harness added test_tax.py

    def test_memory_sources_are_removed_before_memory_phases(self):
        facts = scenario.make_facts(4)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            scenario.build_sandbox(root, facts)
            self.assertIn(f"at most {facts.retry_limit} attempts", (root / "docs/OPERATIONS.md").read_text())
            by_id = {p.pid: p for p in scenario.PHASES}
            by_id["p05_retry_from_memory"].before(root, facts)
            doc = (root / "docs/OPERATIONS.md").read_text()
            self.assertNotIn("retry policy", doc.lower())
            self.assertIn(f"threshold is {facts.low_stock_threshold} units", doc)
            by_id["p08_guard_from_memory"].before(root, facts)
            self.assertFalse((root / f"logs/incident-{facts.incident_id}.log").exists())

    def test_sandbox_rejects_escapes_and_shell_operators(self):
        with tempfile.TemporaryDirectory() as td:
            box = Sandbox(Path(td))
            self.assertIn("ERROR", box.call("read_file", {"path": "../etc/passwd"}))
            self.assertIn("ERROR", box.call("write_file", {"path": "/tmp/x", "content": "x"}))
            self.assertIn("ERROR", box.call("terminal", {"command": "ls; rm -rf ."}))
            self.assertIn("ERROR", box.call("terminal", {"command": "curl http://example.com"}))
            self.assertIn("ERROR", box.call("terminal", {"command": "cat /etc/passwd"}))
            self.assertIn("ERROR", box.call("nope", {}))


if __name__ == "__main__":
    unittest.main()
