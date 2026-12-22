"""Linux job session leader. Kill the session's process group if the runner vanishes."""

import os
import signal
import sys


def guarded(command):
    if sys.platform != "linux":
        return command
    # A fresh interpreter avoids preexec_fn in a threaded controller. The task itself
    # still runs in its configured interpreter, cwd and environment.
    return [sys.executable, "-I", "-S", __file__, str(os.getpid()), *command]


def watch(parent, command):
    import ctypes
    import subprocess

    if os.getsid(0) != os.getpid():
        raise RuntimeError("Job guardian requires a private session")

    def abandon(*_):
        os.killpg(os.getpid(), signal.SIGKILL)

    signal.signal(signal.SIGUSR1, abandon)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGUSR1, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    # The controller may have exited while this interpreter was starting.
    if os.getppid() != parent:
        abandon()
    code = subprocess.call(command)
    return 128 - code if code < 0 else code


if __name__ == "__main__":
    sys.exit(watch(int(sys.argv[1]), sys.argv[2:]))
