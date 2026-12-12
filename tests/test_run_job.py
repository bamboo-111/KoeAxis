import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.server.run_job import run_job


def response(code, category=None):
    value = {"mode": "execute", "status": "completed" if code == 0 else "failed"}
    if category is not None:
        value["category"] = category
    return subprocess.CompletedProcess([], code, json.dumps(value), "")


class RunJobTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.calls = []
        self.delays = []

    def run_sequence(self, results, prepare=None, **options):
        responses = iter(results)
        def launch(argv):
            self.calls.append(argv)
            if prepare:
                prepare(argv, len(self.calls))
            return next(responses)
        return run_job("config.json", "runs/experiments/job", launcher=launch,
                       sleeper=self.delays.append, root=self.root, **options)

    def test_first_success(self):
        result = self.run_sequence([response(0)])
        self.assertEqual(result, {"status": "completed", "attempts": 1})
        self.assertEqual(self.calls[0][-1], "--execute")
        self.assertEqual(self.delays, [])

    def test_retry_success_with_cache_and_unique_output(self):
        def prepare(argv, attempt):
            if attempt == 1:
                (self.root / argv[argv.index("--output") + 1] / "work/cloud-asr-cache").mkdir(parents=True)
        result = self.run_sequence([response(1, "transport_error"), response(0)], prepare)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(self.delays, [1.0])
        self.assertEqual(self.calls[1][self.calls[1].index("--output") + 1], "runs/experiments/job-a2")
        self.assertEqual(self.calls[1][self.calls[1].index("--seed-cloud-cache") + 1], str(self.root / "runs/experiments/job/work/cloud-asr-cache"))

    def test_nonretryable_categories_and_launch_error(self):
        for category in ("unsafe_url", "secret_in_header", "invalid_value", "artifact_exists", "missing_api_key", "config_error", "ValidationError", "ValueError", "NoSpeechDetected"):
            with self.subTest(category=category):
                result = self.run_sequence([response(1, category)])
                self.assertEqual(result["reason"], "non_retryable")
        self.assertEqual(self.run_sequence([response(2)])["attempts"], 1)
        self.assertEqual(self.run_sequence([subprocess.CompletedProcess([], 1, "sensitive text", "")])["reason"], "non_retryable")

    def test_limit_and_increasing_delay(self):
        result = self.run_sequence([response(1, "transport_error")] * 3)
        self.assertEqual(result, {"status": "failed", "reason": "retry_limit", "attempts": 3})
        self.assertEqual(self.delays, [1.0, 2.0])
        self.assertEqual([x[x.index("--output") + 1] for x in self.calls], ["runs/experiments/job", "runs/experiments/job-a2", "runs/experiments/job-a3"])

    def test_existing_output_is_never_reused(self):
        (self.root / "runs/experiments/job-a2").mkdir(parents=True)
        result = self.run_sequence([response(1, "transport_error")])
        self.assertEqual(result["reason"], "output_exists")
        self.assertEqual(len(self.calls), 1)

    def test_exception_not_exposed(self):
        def launch(argv):
            raise RuntimeError("secret-in-exception")
        result = run_job("config", "runs/experiments/job", launcher=launch, root=self.root)
        self.assertNotIn("secret-in-exception", str(result))
        self.assertEqual(result["reason"], "launcher_unavailable")

    def test_output_traversal_rejected(self):
        result = run_job("config", "runs/experiments/../escape", launcher=lambda x: self.fail(), root=self.root)
        self.assertEqual(result["reason"], "invalid_output")


if __name__ == "__main__":
    unittest.main()
