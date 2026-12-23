import json
import subprocess
import sys
import unittest

from evaluate import ABSTAIN, Citation, FIXTURES, Output, evaluate, guard, parse, read_json, score


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.cases = read_json(FIXTURES / "cases.json")

    def test_guard_removes_citations_from_abstention(self):
        raw = Output("insufficient", None, (Citation("u1", "Text"),))
        self.assertEqual(guard(raw, {"u1": "Text"})[0], ABSTAIN)

    def test_missing_exact_evidence_returns_abstention(self):
        raw = Output("answer", 0, (Citation("u1", "Made up"),))
        self.assertEqual(guard(raw, {"u1": "Actual"})[0], ABSTAIN)

    def test_guard_retains_exact_quote_without_claiming_relevance(self):
        case = self.cases[0]
        raw = Output("answer", case["gold"]["choice"], (Citation("u2", case["utterances"]["u2"]),))
        self.assertEqual(guard(raw, case["utterances"]), (raw, "unchanged"))
        self.assertFalse(score(raw, case)["strict_pass"])

    def test_deduplicate_preserving_order(self):
        good = Citation("u1", "Exact")
        raw = Output("answer", 0, (good, Citation("u2", "missing"), good))
        self.assertEqual(guard(raw, {"u1": "Exact passage"})[0].citations, (good,))

    def test_boolean_and_out_of_range_are_not_choice_indices(self):
        for choice in (True, -1, 2, "0"):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                parse(json.dumps({"decision": "answer", "choice": choice, "citations": []}), 2)

    def test_after_does_not_hide_abstention_on_answerable_case(self):
        self.assertFalse(score(ABSTAIN, self.cases[0])["strict_pass"])
        self.assertTrue(score(ABSTAIN, self.cases[2])["strict_pass"])

    def test_replay_scores_are_deterministic(self):
        for name, expected in {"mock-a.json": (7, 10), "mock-b.json": (8, 9)}.items():
            with self.subTest(name=name):
                report = evaluate(self.cases, read_json(FIXTURES / name))
                self.assertEqual(tuple(report["metrics"]["all"][p]["strict_pass"]
                                       for p in ("before", "after")), expected)

    def test_incomplete_predictions_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate(self.cases, {})

    def test_cli_gate_and_report(self):
        proc = subprocess.run([sys.executable, "evaluate.py", "--json", "--min-pass-rate", "0.85"],
                              check=False, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data[0]["metrics"]["all"]["cases"], 12)
        self.assertEqual(data[1]["metrics"]["all"]["before"]["valid_output"], 11)


if __name__ == "__main__":
    unittest.main()
