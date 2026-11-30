"""CPU regression for vendor PYTHONPATH preservation and failed preflight."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


class LaunchEnvironmentTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        binaries = self.root / "bin"
        binaries.mkdir()
        cann = self.root / "cann.sh"
        atb = self.root / "atb.sh"
        cann.write_text('export PYTHONPATH="$TEST_CANN_PATH"\n')
        atb.write_text('export PYTHONPATH="$TEST_ATB_PATH${PYTHONPATH:+:$PYTHONPATH}"\n')
        python = binaries / "python3"
        python.write_text('''#!/usr/bin/env bash
set -eu
[[ "$PYTHONPATH" == "$TEST_EXPECTED_PATH" ]] || exit 42
printf '%s\\n' "$*" >> "$TEST_CALL_LOG"
if [[ "$2" == check && "${TEST_FAIL_CHECK:-0}" == 1 ]]; then
    printf "ModuleNotFoundError: No module named 'acl'\\n" >&2
    exit 17
fi
printf 'mock python completed\\n'
''')
        python.chmod(0o755)
        framework = str(self.root / "framework")
        self.calls = self.root / "calls.txt"
        self.env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
                        CANN_ENV=str(cann), ATB_ENV=str(atb), SGLANG_SOURCE_ROOT=framework,
                        TEST_CANN_PATH="/vendor/cann/python", TEST_ATB_PATH="/vendor/atb/python",
                        TEST_EXPECTED_PATH=framework + "/python:/vendor/atb/python:/vendor/cann/python",
                        TEST_CALL_LOG=str(self.calls), LOG_FILE=str(self.root / "serve.log"),
                        PYTHONPATH="/old/user/path")
        self.script = Path(__file__).with_name("run_perf.sh")

    def run_script(self, *args):
        return subprocess.run(["bash", str(self.script), *args], env=self.env,
                              capture_output=True, text=True, timeout=10)

    def test_check_only_preserves_both_vendor_paths(self):
        result = self.run_script("--check-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls.read_text().splitlines()
        self.assertEqual(len(calls), 1)
        self.assertIn("prepare.py check --dest", calls[0])

    def test_startup_uses_the_same_checked_environment(self):
        result = self.run_script()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls.read_text().splitlines()
        self.assertEqual(len(calls), 2)
        self.assertIn("-m sglang.launch_server", calls[1])
        for call in calls:
            self.assertIn('{"ngram_embedding_use_global_tp": true}', call)

    def test_missing_acl_stops_before_server_launch(self):
        self.env["TEST_FAIL_CHECK"] = "1"
        result = self.run_script()
        self.assertEqual(result.returncode, 17)
        self.assertIn("No module named 'acl'", result.stderr)
        self.assertEqual(len(self.calls.read_text().splitlines()), 1)


if __name__ == "__main__":
    unittest.main()
