"""Offline checks for the live planner boundary. No benchmark or API calls."""
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import planner

PROFILE = {"columns": {"zip": {"missing": 2}}, "samples": [{"zip": "1234"}]}
CONFIG = ("https://test.invalid/v1", "test-model", "local-placeholder")
PLAN = {
    "rules": [
        {
            "rule_type": "C01",
            "reason": "Check format",
            "columns": ["zip"],
            "parameters": {
                "max_lhs": 1,
                "min_support": 5,
                "min_confidence": 0.95,
                "max_error": 0.01,
                "max_rules": 10,
                "sample_rows": 100,
            },
        }
    ],
    "excluded": [{"rule_type": f"C{i:02}", "reason": "No second column"} for i in range(2, 10)],
}


def response(plan):
    return {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(plan)}}]}


class Planning(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "planner"

    @patch.object(planner, "settings", return_value=CONFIG)
    @patch.object(planner, "complete")
    def test_nine_families_and_local_rejection(self, complete, settings):
        invalid = dict(PLAN, rules=[dict(PLAN["rules"][0], columns=["wrong"])])
        complete.side_effect = [response(invalid), response(PLAN)]
        self.assertEqual(planner.select(PROFILE, self.folder), PLAN)
        self.assertEqual(complete.call_count, 2)
        payload = json.loads(complete.call_args_list[0].args[2])
        schema = payload["response_format"]["json_schema"]["schema"]
        families = schema["properties"]["rules"]["items"]["properties"]["rule_type"]["enum"]
        self.assertEqual(families, [f"C{i:02}" for i in range(1, 10)])
        self.assertIn("1234", payload["messages"][-1]["content"])
        log = (self.folder / "attempts.json").read_text()
        self.assertNotIn(CONFIG[2], log)
        self.assertEqual([x["accepted"] for x in json.loads(log)], [False, True])

    @patch.object(planner, "build_opener")
    def test_quota_stops_first_request(self, make):
        make.return_value.open.side_effect = HTTPError(
            CONFIG[0], 429, "limit", {}, io.BytesIO(b'{"error":"insufficient_quota"}')
        )
        with self.assertRaisesRegex(RuntimeError, "quota"):
            planner.complete(CONFIG[0], CONFIG[2], b"{}")
        self.assertEqual(make.return_value.open.call_count, 1)

    @patch.object(planner, "settings", return_value=CONFIG)
    @patch.object(planner, "complete", return_value=response({"rules": [], "excluded": []}))
    def test_no_fallback_to_saved_plan(self, complete, settings):
        with self.assertRaises(RuntimeError):
            planner.select(PROFILE, self.folder)
        self.assertEqual(complete.call_count, 3)


if __name__ == "__main__":
    unittest.main()
