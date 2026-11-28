import threading
import unittest
from modules.official.workflow_pipeline.performance import Performance


class PerformanceTests(unittest.TestCase):
    def test_unknown_values_and_stage_timing(self):
        performance = Performance()
        performance.stage('prepare', 0.5)
        report = performance.report()
        self.assertGreaterEqual(report['wall_seconds'], 0)
        self.assertEqual(report['stages'], [{'name': 'prepare', 'wall_seconds': 0.5}])
        for key in ('model_lifecycle', 'requests', 'usage', 'reuse_count'):
            self.assertIsNone(report[key])
        self.assertIsNone(report['resources']['ram_peak_bytes'])
        self.assertIsNone(report['resources']['gpu_peak_bytes'])

    def test_events_count_retries_concurrency_and_reuse(self):
        perf = Performance()
        perf.model_event('load', 0.1)
        a = perf.request_start()
        b = perf.request_start(retry=True)
        perf.request_end(a, True, {'input_tokens': 4, 'output_tokens': 2})
        perf.request_end(b, False)
        perf.reused()
        report = perf.report()
        self.assertEqual((report['request_count'], report['retry_count'], report['peak_concurrency']), (2, 1, 2))
        self.assertEqual(report['reuse_count'], 1)
        self.assertEqual(report['usage']['input_tokens'], 4)
        self.assertIsNone(report['usage']['cached_tokens'])
        self.assertEqual(report['model_lifecycle'][0]['action'], 'load')
        with self.assertRaises(ValueError):
            perf.request_end(a, True)
        with self.assertRaises(ValueError):
            perf.request_end(perf.request_start(), True, {'endpoint': 'secret'})

    def test_periodic_sampling(self):
        called = threading.Event()
        def sample():
            called.set()
            return {'ram_bytes': 123, 'gpu_bytes': None}
        perf = Performance(sampler=sample, interval=0.01)
        perf.start_sampling()
        self.assertTrue(called.wait(2))
        perf.stop_sampling()
        report = perf.report()['resources']
        self.assertGreaterEqual(report['sample_count'], 1)
        self.assertEqual(report['ram_peak_bytes'], 123)
        self.assertIsNone(report['gpu_peak_bytes'])

    def test_cpu_interval_and_missing_values(self):
        perf = Performance()
        perf._record_cpu({'cpu_process_seconds': 10, 'monotonic_seconds': 100})
        self.assertIsNone(perf.report()['resources']['cpu_percent_single_core'])
        perf._record_cpu({'cpu_process_seconds': 13, 'monotonic_seconds': 102})
        resources = perf.report()['resources']
        self.assertEqual(resources['cpu_percent_single_core'], 150)
        self.assertEqual(resources['cpu_interval_seconds'], 2)
        self.assertEqual(resources['cpu_sample_count'], 2)
        perf._record_cpu({'cpu_process_seconds': None, 'monotonic_seconds': None})
        self.assertIsNone(perf.report()['resources']['cpu_percent_single_core'])
        self.assertIsNotNone(perf.report()['resources']['cpu_missing_reason'])

    def test_failed_sampler_is_nonfatal_and_disabled_does_not_sample(self):
        called = threading.Event()
        def bad_sample():
            called.set()
            raise RuntimeError('synthetic')
        perf = Performance(sampler=bad_sample, interval=0.01)
        perf.start_sampling()
        self.assertTrue(called.wait(2))
        perf.stop_sampling()
        self.assertGreater(perf.report()['resources']['cpu_failure_count'], 0)
        self.assertIsNone(perf.report()['resources']['cpu_percent_single_core'])
        called.clear()
        disabled = Performance(sampler=bad_sample, enabled=False)
        disabled.start_sampling()
        disabled.stop_sampling()
        self.assertFalse(called.is_set())


if __name__ == '__main__':
    unittest.main()
