import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.server import mem_sampler


class SamplerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.proc = self.root / "proc"
        self.proc.mkdir()

    def process(self, pid, ppid, rss=10, hwm=20, threads=2):
        directory = self.proc / str(pid)
        directory.mkdir()
        (directory / "status").write_text(
            f"Name:\ttest\nPPid:\t{ppid}\nVmRSS:\t{rss} kB\n"
            f"VmHWM:\t{hwm} kB\nThreads:\t{threads}\n", encoding="utf-8")

    def sample(self, **kwargs):
        return mem_sampler.sample(10, proc_root=self.proc, platform="linux", **kwargs)

    def test_normal_stage_cgroup(self):
        self.process(10, 1)
        cg = self.root / "cgroup"
        cg.mkdir()
        (cg / "memory.current").write_text("123\n", encoding="utf-8")
        (cg / "memory.peak").write_text("456\n", encoding="utf-8")
        stage = self.root / "stage"
        stage.write_text("align\n", encoding="utf-8")
        value = self.sample(cgroup_dir=cg, stage_file=stage)
        self.assertEqual(value["status"], "available")
        self.assertEqual(value["rss_sum_bytes"], 10240)
        self.assertEqual(value["processes"][0]["hwm_bytes"], 20480)
        self.assertEqual(value["threads_sum"], 2)
        self.assertEqual(value["stage"], "align")
        self.assertEqual(value["cgroup"]["memory_peak_bytes"], 456)
        self.assertIsInstance(value["monotonic_ns"], int)

    def test_process_disappeared_and_missing_proc(self):
        self.assertEqual(self.sample()["reason"], "root_process_unavailable")
        self.assertEqual(mem_sampler.sample(10, self.root / "absent", platform="linux")["reason"], "proc_unavailable")

    def test_cgroup_and_stage_missing(self):
        self.process(10, 1)
        value = self.sample(cgroup_dir=self.root / "missing", stage_file=self.root / "missing")
        self.assertEqual(value["cgroup"]["status"], "unavailable")
        self.assertEqual(value["stage_status"], "unavailable")
        self.assertEqual(value["status"], "available")

    def test_tree_and_unrelated_process(self):
        self.process(10, 1, 10, 30, 2)
        self.process(11, 10, 20, 40, 3)
        self.process(12, 11, 30, 50, 4)
        self.process(13, 1, 100, 100, 10)
        value = self.sample()
        self.assertEqual([p["pid"] for p in value["processes"]], [10, 11, 12])
        self.assertEqual(value["rss_sum_bytes"], 60 * 1024)
        self.assertEqual(value["threads_sum"], 9)

    def test_incomplete_scan_and_fields_are_not_zero(self):
        self.process(10, 1)
        (self.proc / "11").mkdir()
        value = self.sample()
        self.assertEqual(value["status"], "partial")
        self.assertIsNone(value["rss_sum_bytes"])
        (self.proc / "11" / "status").write_text("PPid: 10\nThreads: 1\n", encoding="utf-8")
        value = self.sample()
        self.assertEqual(value["status"], "partial")
        self.assertIsNone(value["threads_sum"])

    def test_non_linux(self):
        value = mem_sampler.sample(10, proc_root=self.proc, platform="win32")
        self.assertEqual(value["reason"], "non_linux")
        self.assertIsNone(value["rss_sum_bytes"])

    def test_cli_jsonl_and_stop(self):
        self.process(10, 1)
        output = io.StringIO()
        real_sample = mem_sampler.sample
        with patch.object(mem_sampler, "sample", side_effect=lambda pid, **kw: real_sample(pid, proc_root=self.proc, platform="linux", **kw)), contextlib.redirect_stdout(output):
            self.assertEqual(mem_sampler.main(["10", "--count", "2", "--interval", "0.001"]), 0)
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertLessEqual(lines[0]["monotonic_ns"], lines[1]["monotonic_ns"])


if __name__ == "__main__":
    unittest.main()
