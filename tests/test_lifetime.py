"""Exercise the real launcher, including the parent-death race before prctl is installed."""

import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest

from crisp_qwen.workflow.executors.lifetime import guarded


class LifetimeTests(unittest.TestCase):
    def test_guard_propagates_task_exit(self):
        cmd = guarded([sys.executable, "-c", "raise SystemExit(23)"])
        p = subprocess.run(cmd, start_new_session=True, timeout=10)
        self.assertEqual(p.returncode, 23)

    @unittest.skipUnless(sys.platform == "linux", "Linux parent-death notification")
    def test_never_starts_after_parent_has_exited(self):
        with tempfile.TemporaryDirectory() as tmp:
            flag = Path(tmp) / "started"
            # Build the launch in a short-lived controller. It exits before the guardian can arm.
            parent = (
                "from crisp_qwen.workflow.executors.lifetime import guarded;import json,sys;"
                "print(json.dumps(guarded(sys.argv[1:])))"
            )
            task = [
                sys.executable,
                "-c",
                "from pathlib import Path;import sys;Path(sys.argv[1]).touch()",
                str(flag),
            ]
            cmd = json.loads(subprocess.check_output([sys.executable, "-c", parent, *task], timeout=10))
            p = subprocess.run(cmd, start_new_session=True, timeout=10)
            self.assertEqual(p.returncode, -signal.SIGKILL)
            self.assertFalse(flag.exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux parent-death notification")
    def test_guard_cannot_kill_callers_session(self):
        # Without a private session, even a valid parent must be refused.
        p = subprocess.run(guarded([sys.executable, "-c", "pass"]), capture_output=True, timeout=10)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn(b"private session", p.stderr)
