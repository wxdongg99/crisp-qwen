"""Seed and worker queues."""

from crisp_qwen.core.io import require
from crisp_qwen.core.io import locked


def add_worker_selection(parser):
    """Divide one shared queue or assign a protocol seed to a separate machine."""
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--worker", type=int, choices=(0, 1), help="Preferred half of a shared work queue")
    group.add_argument("--seed", type=int, help="Only run jobs for this seed from the frozen protocol")


def run_queue(jobs, worker, locks, key, run, *, seed=None):
    """Keep lock names stable. A single-seed assignment must not silently skip a busy job."""
    from contextlib import ExitStack

    if seed is not None:
        require(worker is None, "Choose a worker or a seed")
        order = [job for job in jobs if job[-1] == seed]
        require(order, f"Seed {seed} absent from the evaluation protocol")
    else:
        require(worker in (0, 1), "Missing worker")
        order = jobs[worker::2] + jobs[1 - worker :: 2]
    for job in order:
        with ExitStack() as stack:
            try:
                stack.enter_context(locked(locks / key(*job)))
            except BlockingIOError:
                if seed is not None:
                    raise
                continue
            run(*job)
