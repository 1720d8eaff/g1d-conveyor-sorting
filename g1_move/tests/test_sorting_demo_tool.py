import importlib.util
from pathlib import Path
import unittest


class SyntheticBenchmarkDemo(unittest.TestCase):
    def test_complete_demo_retains_initial_failure_and_retry_without_hardware_claim(self):
        root = Path(__file__).parents[1]
        path = root / "tools" / "build_sorting_benchmark_demo.py"
        self.assertTrue(path.exists(), "synthetic benchmark package builder is missing")
        spec = importlib.util.spec_from_file_location("sorting_benchmark_demo", path)
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        package = module.build_package(root)
        self.assertEqual(len(package["attempts"]), 121)
        self.assertEqual(package["report"]["overall"]["successful_first_attempts"], 119)
        self.assertTrue(package["report"]["performance_pass"])
        self.assertFalse(package["report"]["hardware_pass"])
        self.assertFalse(package["report"]["overall_upper_body_complete"])
        self.assertEqual(package["report"]["retry_count"], 1)
        self.assertTrue(package["report"]["baseline_comparison"]["comparable"])
        self.assertLess(package["report"]["baseline_comparison"]["mean_cycle_time_delta_s"], 0)
