# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Tests for qaic_bench.py. Needs pandas, no card: python3 -m unittest test_qaic_bench"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

for name in ["psutil", "tqdm", "requests", "huggingface_hub", "transformers", "QEfficient", "QEfficient.utils",
             "QEfficient.utils.hash_utils", "QEfficient.generation", "QEfficient.generation.text_generation_inference"]:
    sys.modules.setdefault(name, mock.MagicMock())
import qaic_bench

GOOD = {'QEff TTFT (seconds)': 0.1, 'QEff E2E (tok/s)': 50.0, 'QEff Normalized E2E (tok/s)': 50.0}
FAILED = dict.fromkeys(GOOD, 0)


class QaicBenchTest(unittest.TestCase):
    def bench(self, stats, cards=1, devices=1):
        """Run one model per entry in stats. Returns the exit value and the saved CSV."""
        def scan(self, device_filter=None):
            self.device_info = {'info': [], 'device_list': list(range(cards))} if cards else None

        config = {'models': [{'name': 'm{}'.format(i), 'model': 'm', 'configs': [
            {'devices': devices, 'qpc': 'qpc', 'prompt_len': 8, 'generation_len': 8, 'batch_size': 1}]} for i in range(len(stats))]}
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'config.json').write_text(json.dumps(config))
            os.chdir(tmp)
            try:
                with mock.patch.object(sys, 'argv', ['qaic_bench.py', 'config.json']), \
                     mock.patch.object(qaic_bench, 'BaseManager'), \
                     mock.patch.object(qaic_bench.QBenchDeviceList, 'scan', scan), \
                     mock.patch.object(qaic_bench.QBenchQEff, 'benchmark_throughput', side_effect=stats) as run, \
                     contextlib.redirect_stdout(io.StringIO()):
                    code = 0
                    try:
                        qaic_bench.main()
                    except SystemExit as e:
                        code = e.code
                self.runs = run.call_count
                return code, ''.join(p.read_text() for p in Path(tmp).glob('results_*.csv'))
            finally:
                os.chdir(cwd)

    def test_every_model_is_in_the_results(self):
        code, csv = self.bench([GOOD, GOOD])
        self.assertEqual(code, 0)
        self.assertIn('m0,', csv)
        self.assertIn('m1,', csv)

    def test_a_failed_benchmark_fails_the_run(self):
        code, csv = self.bench([FAILED, GOOD])
        self.assertIn('1 of 2 benchmarks failed', str(code))
        self.assertIn('m1,', csv)

    def test_too_few_devices_stops_before_any_work(self):
        code, _ = self.bench([GOOD], cards=2, devices=4)
        self.assertEqual(code, 'Error: the config needs 4 devices, only 2 available')
        self.assertEqual(self.runs, 0)

    def test_no_devices(self):
        code, _ = self.bench([GOOD], cards=0)
        self.assertIn('only 0 available', str(code))


if __name__ == '__main__':
    unittest.main()
