"""Run overhead (``--overhead``): how much time and space each enabled safety feature adds.

One ``Overhead`` per run collects timing samples by feature name. The hardening middleware reports each
enabled setting through ``HardeningRuntime.set_stage_timer``; the orchestrator times the state DB, the
classifiers, recovery, and the LLM turns (for reference). ``summary`` turns the samples plus the
run's measured sizes into the ``overhead`` block of ``baseline.json``. Only the features the run turned
on appear, and ``total`` combines them into overall time and overall space.

Timing is ``time.perf_counter`` around code that runs anyway, so it doesn't change any decision or output.
With the flag off, ``NO_OVERHEAD`` stands in and records nothing.
"""
from __future__ import annotations

import math
import os
import resource
import sys
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

# Features in report order. The hardening settings use the names of their config blocks.
HARDENING_FEATURES = ("request_auth", "response_auth", "replay_protection", "freshness_check", "mandate_binding")
FEATURES = (*HARDENING_FEATURES, "telemetry", "state_db", "classifiers", "recovery")
LLM = "llm"                      # reference only: what the overhead is compared against, not part of it
# One-time startup (building the panel: library imports, loading or training models). Process startup, not
# overhead: shown under reference, never in the total.
CLASSIFIER_SETUP = "classifiers.setup"
CLASSIFIER_TRAINING = "classifiers.training"
CLASSIFIER_PREFIX = "classifiers."  # "classifiers.<label>": one classifier's share of a vote


class Overhead:
    """Timing samples (seconds) and counters for one run."""

    enabled = True

    def __init__(self) -> None:
        self.samples: dict[str, list[float]] = defaultdict(list)
        self.counters: dict[str, int] = defaultdict(int)

    def add(self, name: str, seconds: float) -> None:
        self.samples[name].append(seconds)

    def count(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    @contextmanager
    def timed(self, name: str) -> Iterator[None]:
        start = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - start)


class _NoOverhead(Overhead):
    """Records nothing: what every component uses when ``--overhead`` is off."""

    enabled = False

    def add(self, name: str, seconds: float) -> None:
        pass

    def count(self, name: str, n: int = 1) -> None:
        pass

    @contextmanager
    def timed(self, name: str) -> Iterator[None]:
        yield


NO_OVERHEAD: Overhead = _NoOverhead()


def latency(samples: list[float]) -> dict[str, float | int]:
    """n, mean, p95 (nearest rank) and total of ``samples`` (seconds), in milliseconds."""
    ordered = sorted(samples)
    n = len(ordered)
    total = sum(ordered)
    return {"n": n, "mean_ms": _ms(total / n), "p95_ms": _ms(ordered[math.ceil(0.95 * n) - 1]),
            "total_ms": _ms(total)}


def peak_rss_bytes() -> int:
    """This process's peak resident memory. ``ru_maxrss`` is kilobytes on Linux but bytes on macOS."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def current_rss_bytes() -> int:
    """This process's resident memory now (Linux), or its peak where only that is available (macOS).
    Cheap to read, so measuring the classifier panel's memory doesn't slow its build."""
    try:
        pages = int(Path("/proc/self/statm").read_text().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return peak_rss_bytes()


def summary(overhead: Overhead, enabled: set[str], sizes: dict[str, dict[str, Any]], tool_calls: int) -> dict:
    """The ``overhead`` block. ``enabled``: the features this run turned on (others never appear, even
    with samples). ``sizes``: per feature, its measured space (``space_bytes`` on disk, ``model_bytes`` of
    loaded models, ``meta_bytes`` added to examples.jsonl) and counts, gathered after the run.
    The total counts only what the features add while the run works: one-time startup isn't overhead."""
    features: dict[str, dict[str, Any]] = {}
    for feature in FEATURES:
        if feature not in enabled:
            continue
        entry: dict[str, Any] = {}
        if overhead.samples.get(feature):
            entry["time"] = latency(overhead.samples[feature])
        if feature == "classifiers":
            by_label = {name[len(CLASSIFIER_PREFIX):]: latency(values) for name, values in overhead.samples.items()
                        if name.startswith(CLASSIFIER_PREFIX) and values
                        and name not in (CLASSIFIER_SETUP, CLASSIFIER_TRAINING)}
            if by_label:
                entry["by_label"] = by_label
        entry.update({key: value for key, value in sizes.get(feature, {}).items() if value is not None})
        if entry:
            features[feature] = entry

    time_ms = sum(entry.get("time", {}).get("total_ms", 0) for entry in features.values())
    space = sum(entry.get(key, 0) for entry in features.values()
                for key in ("space_bytes", "model_bytes", "meta_bytes"))
    block: dict[str, Any] = {"total": {"time_ms": round(time_ms, 4),"space_bytes": int(space)},
                             "tool_calls": tool_calls,
                             "features": features}
    reference: dict[str, Any] = {"peak_rss_bytes": peak_rss_bytes()}
    if overhead.samples.get(LLM):
        reference["llm"] = latency(overhead.samples[LLM])
    if "classifiers" in features and overhead.samples.get(CLASSIFIER_SETUP):
        # Building the panel once: mostly importing scikit-learn & co. (and training, if not pretrained).
        startup = {"setup_ms": _ms(sum(overhead.samples[CLASSIFIER_SETUP])),
                   "rss_growth_bytes": overhead.counters.get("classifiers.rss_growth_bytes", 0)}
        if sum(overhead.samples.get(CLASSIFIER_TRAINING, [])) > 0:
            startup["training_ms"] = _ms(sum(overhead.samples[CLASSIFIER_TRAINING]))
        reference["classifier_startup"] = startup
    block["reference"] = reference
    return block


def _ms(seconds: float) -> float:
    return round(seconds * 1000, 4)
