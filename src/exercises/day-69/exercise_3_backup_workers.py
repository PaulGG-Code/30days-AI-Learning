"""
Lesson 69, Exercise 3: Backup workers against stragglers

A synchronous step needs gradients from 256 workers. Each worker normally
finishes in 1.0 s, but 1 time in 100 it takes 5 s. Waiting for all 256 means
that almost every step waits for somebody.

A published remedy is to start a few EXTRA workers and take the first 256
gradients that arrive, ignoring the rest of that step.

The script runs as it is, but `time_until_enough` is a placeholder that still
waits for every worker, so the backups make things worse, not better.
"""
import numpy as np

NEEDED = 256                                     # gradients needed for one step
STEPS = 4000                                     # simulated steps
rng = np.random.default_rng(0)


def worker_times(n_workers):
    """Seconds each worker takes, for every simulated step: shape (STEPS, n_workers)."""
    return np.where(rng.random((STEPS, n_workers)) < 0.01, 5.0, 1.0)


def time_until_enough(times, needed):
    """For each step, the moment at which `needed` workers have finished."""
    # TODO 1: this waits for the slowest worker. Return instead the time of the
    # `needed`-th fastest worker in each row (np.sort along axis 1 helps).
    return times.max(axis=1)


print(f"{'extra workers':>13}{'average step':>14}{'steps delayed':>15}"
      f"{'gradients wasted':>18}{'examples/s per worker':>23}")
for extra in [0, 1, 2, 4, 8, 16]:
    times = worker_times(NEEDED + extra)
    step = time_until_enough(times, NEEDED)
    # TODO 2: the share of computed gradients that is thrown away: extra / (NEEDED + extra).
    wasted = 0.0
    # TODO 3: useful work per worker and second. Each of the NEEDED gradients covers 16
    # examples, so one step processes NEEDED * 16 examples, in step.mean() seconds, with
    # NEEDED + extra workers running.
    per_worker = 0.0
    print(f"{extra:>13}{step.mean():>13.2f}s{(step > 1.0).mean():>15.0%}{wasted:>18.1%}{per_worker:>23.1f}")
