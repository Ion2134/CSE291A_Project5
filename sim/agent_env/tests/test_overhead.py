"""``--overhead``: the time and space each enabled safety feature adds, reported in baseline.json."""

import asyncio
import json

import pytest

from discovery_sim.sim import overhead as overhead_module
from discovery_sim.sim.episode import run_episodes
from discovery_sim.sim.overhead import NO_OVERHEAD, Overhead, latency, peak_rss_bytes, summary
from discovery_sim.sim.run_config import RunConfig


def test_latency_reports_count_mean_p95_and_total_in_ms():
    stats = latency([0.001 * i for i in range(1, 21)])  # 1..20 ms
    assert stats == {"n": 20, "mean_ms": 10.5, "p95_ms": 19.0, "total_ms": 210.0}
    assert latency([0.002]) == {"n": 1, "mean_ms": 2.0, "p95_ms": 2.0, "total_ms": 2.0}


def test_summary_keeps_only_enabled_features_and_totals_them():
    overhead = Overhead()
    for name, seconds in [("request_auth", 0.001), ("request_auth", 0.003), ("state_db", 0.002),
                          ("classifiers", 0.004), ("classifiers.rules", 0.001), ("classifiers.setup", 0.5),
                          ("classifiers.training", 3.0),
                          ("response_auth", 9.0), ("llm", 1.0)]:
        overhead.add(name, seconds)
    sizes = {"state_db": {"space_bytes": 1000}, "classifiers": {"model_bytes": 200, "meta_bytes": 30},
             "telemetry": {"space_bytes": 7}}
    block = summary(overhead, {"request_auth", "state_db", "classifiers", "recovery"}, sizes, tool_calls=2)

    # response_auth has samples but is off; telemetry has a size but is off; recovery is on but recorded nothing.
    assert list(block["features"]) == ["request_auth", "state_db", "classifiers"]
    assert block["features"]["classifiers"]["by_label"] == {"rules": latency([0.001])}
    # Startup (imports, training) is shown for context but isn't overhead: not in the feature or the total.
    assert "setup_ms" not in block["features"]["classifiers"]
    assert block["reference"]["classifier_startup"]["setup_ms"] == 500.0
    assert block["reference"]["classifier_startup"]["training_ms"] == 3000.0
    assert block["total"] == {"time_ms": 4.0 + 2.0 + 4.0, "space_bytes": 1000 + 200 + 30}
    assert set(block["total"]) == {"time_ms", "space_bytes"}
    assert block["reference"]["llm"]["total_ms"] == 1000.0  # context only, not in the total
    assert block["tool_calls"] == 2


def test_the_null_overhead_records_nothing():
    NO_OVERHEAD.add("state_db", 1.0)
    NO_OVERHEAD.count("recovery.rollbacks")
    with NO_OVERHEAD.timed("classifiers"):
        pass
    assert not NO_OVERHEAD.samples and not NO_OVERHEAD.counters and not NO_OVERHEAD.enabled


def test_peak_rss_is_in_bytes_on_linux_and_macos(monkeypatch):
    class Usage:
        ru_maxrss = 1000

    monkeypatch.setattr(overhead_module.resource, "getrusage", lambda _: Usage())
    monkeypatch.setattr(overhead_module.sys, "platform", "linux")
    assert peak_rss_bytes() == 1000 * 1024  # Linux reports kilobytes
    monkeypatch.setattr(overhead_module.sys, "platform", "darwin")
    assert peak_rss_bytes() == 1000      # macOS reports bytes


def run(tmp_path, name, **settings):
    from mcp_hardening import load_config

    hardening = load_config(settings.pop("hardening", "default"))
    out = tmp_path / name
    asyncio.run(run_episodes(RunConfig(episodes=12, seed=5, mode="agent", llm_backend="oracle", task_set="hard",
                                       hardening=hardening, **settings), out))
    return json.loads((out / "baseline.json").read_text()), json.loads((out / "run_manifest.json").read_text())


def test_an_oracle_run_with_everything_on_reports_every_feature(tmp_path):
    pytest.importorskip("recovery")
    baseline, manifest = run(tmp_path, "all", hardening="all_on_mandate", state_db=True, recovery=True,
                             retry_refused=True, recovery_classifiers=("oracle", "rules"), overhead=True)
    block = baseline["overhead"]
    assert set(block["total"]) == {"time_ms", "space_bytes"}
    assert block["total"]["time_ms"] > 0 and block["total"]["space_bytes"] > 0
    features = block["features"]
    assert set(features) == {"request_auth", "response_auth", "replay_protection", "freshness_check",
                             "mandate_binding", "telemetry", "state_db", "classifiers", "recovery"}
    for name in ("request_auth", "response_auth", "replay_protection", "freshness_check", "mandate_binding",
                 "state_db", "classifiers", "recovery"):
        assert features[name]["time"]["n"] > 0, name
    assert features["state_db"]["space_bytes"] > 0 and features["telemetry"]["space_bytes"] > 0
    assert set(features["classifiers"]["by_label"]) == {"oracle", "rules"}
    assert features["recovery"]["rollbacks"] == baseline["recoveries"]["total"]
    assert block["tool_calls"] > 0 and block["reference"]["llm"]["n"] > 0
    assert manifest["overhead"] is True


def test_only_what_the_run_turned_on_is_reported(tmp_path):
    baseline, _ = run(tmp_path, "telemetry-only", overhead=True)  # default: security off, telemetry on
    assert list(baseline["overhead"]["features"]) == ["telemetry"]
    baseline, _ = run(tmp_path, "request-only", hardening="request_only", overhead=True)
    assert list(baseline["overhead"]["features"]) == ["request_auth", "telemetry"]


def test_without_the_flag_there_is_no_overhead_block(tmp_path):
    baseline, manifest = run(tmp_path, "off", hardening="all_on", state_db=True)
    assert "overhead" not in baseline and "overhead" not in manifest


def test_pretrained_classifiers_add_no_training_to_the_run(tmp_path):
    recovery_classifiers = pytest.importorskip("recovery_classifiers")
    train = recovery_classifiers.ROOT / "archive/classifier_eval/agent-v8-logreg/data/p42/f0/train.jsonl"
    if not train.exists():
        pytest.skip("needs the agent-v8 training split")
    specs = recovery_classifiers.pretrain([{"name": "logreg_checks", "train": str(train)}], tmp_path / "models")
    baseline, _ = run(tmp_path, "pretrained", state_db=True, recovery=True,
                      recovery_classifiers=tuple(specs), overhead=True)
    classifiers = baseline["overhead"]["features"]["classifiers"]
    startup = baseline["overhead"]["reference"]["classifier_startup"]
    assert "training_ms" not in startup and startup["setup_ms"] >= 0
    assert 0 < classifiers["model_bytes"] < 100_000  # the fitted model, not the libraries
    assert classifiers["time"]["n"] > 0
