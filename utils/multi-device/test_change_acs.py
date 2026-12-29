# Copyright (c) Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause-Clear

"""Tests for QAicChangeAcs.py. No card, sudo or pyudev needed: python3 -m unittest test_change_acs"""

import contextlib
import io
import subprocess
import sys
import types
import unittest
from unittest import mock

sys.modules.setdefault("pyudev", types.ModuleType("pyudev"))
import QAicChangeAcs as acs

NO_ACS = "setpci: 0000:32:03.0: Instance #0 of Extended capability 000d not found - there are no capabilities with that id."


class ChangeAcsTest(unittest.TestCase):
  def change(self, *results):
    """Run changeAcs() on one bridge per (exit code, stderr) that setpci gives."""
    done = [subprocess.CompletedProcess([], code, stderr=err) for code, err in results]
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with mock.patch.object(acs, "content", ["bridge" + str(i) for i in range(len(done))]), \
         mock.patch.object(acs.subprocess, "run", side_effect=done), \
         mock.patch.object(acs.glob, "glob", return_value=[]), \
         contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
      try:
        acs.changeAcs()
      except SystemExit as e:
        code = e.code
    return code, out.getvalue(), err.getvalue()

  def test_success(self):
    self.assertEqual(self.change((0, "")), (0, "bridge0\n", ""))

  def test_bridge_without_acs_is_skipped(self):
    self.assertEqual(self.change((1, NO_ACS)), (0, "bridge0 (no ACS, skipped)\n", ""))

  def test_failure_is_reported_and_the_rest_still_runs(self):
    code, out, err = self.change((1, "setpci: Permission denied"), (0, ""))
    self.assertEqual((code, out), (1, "bridge1\n"))
    self.assertIn("ACS not changed on bridge0: setpci: Permission denied", err)

  def test_unknown_device(self):
    with mock.patch.object(acs, "allDevices", []), self.assertRaises(SystemExit) as e:
      acs.findTree("0000:99:00.0")
    self.assertIn("Could not find device: 0000:99:00.0", str(e.exception))


if __name__ == "__main__":
  unittest.main()
