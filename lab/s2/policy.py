"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on queued work over a drain horizon, accounting for starting workers,
    sub-cold-start micro-bursts, and a short scale-down hysteresis."""
    current = obs.ready + obs.starting
    cap_per_worker = max(obs.capacity, 1e-6)
    drain_horizon_s = float(DECIDE_EVERY)
    work_per_worker = cap_per_worker * drain_horizon_s

    # Skip scaling up if currently ready workers can drain the queue before a new cold start finishes.
    ready_rate = max(obs.ready, 1) * cap_per_worker
    backlog_drain_s = obs.waiting / ready_rate

    raw_needed = max(MIN_WORKERS, math.ceil((obs.waiting + obs.running) / work_per_worker))
    if raw_needed > current and backlog_drain_s <= obs.cold_s:
        raw_needed = current

    # Keep a short hysteresis window (2 decision intervals) to avoid flapping without idling too long.
    window = float(DECIDE_EVERY * 2)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, raw_needed))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]

    if raw_needed < current:
        return max(d for _, d in hist)
    return raw_needed


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
