"""A run that reuses a folder (``--overwrite``, or after an interrupted run) keeps only its own telemetry."""

import asyncio
import dataclasses
import json

from mcp_hardening import load_config
from mcp_hardening.telemetry.reader import read_telemetry

from discovery_sim.sim.episode import run_episodes
from discovery_sim.sim.run_config import RunConfig


def run(out, **settings):
    config = RunConfig(episodes=6, seed=5, mode="agent", llm_backend="oracle", task_set="hard",
                       hardening=settings.pop("hardening", load_config("default")), **settings)
    asyncio.run(run_episodes(config, out))
    return json.loads((out / "baseline.json").read_text())


def test_an_overwrite_rerun_replaces_the_old_telemetry(tmp_path):
    out = tmp_path / "run"
    first = run(out, overwrite_output=True, overhead=True)
    spans = read_telemetry(out / "telemetry").num_rows
    second = run(out, overwrite_output=True, overhead=True)

    assert read_telemetry(out / "telemetry").num_rows == spans  # not twice as many
    assert len(list((out / "telemetry").glob("part-*.parquet"))) == 1
    first_size = first["overhead"]["features"]["telemetry"]["space_bytes"]
    second_size = second["overhead"]["features"]["telemetry"]["space_bytes"]
    assert abs(second_size - first_size) < 0.1 * first_size  # same run, same size (not doubled)


def test_an_interrupted_run_s_telemetry_is_cleared_on_the_next_run(tmp_path):
    out = tmp_path / "run"
    (out / "telemetry").mkdir(parents=True)
    stale = out / "telemetry" / "part-00000-deadbeef.parquet"
    stale.write_bytes(b"left by a run that crashed")  # no episodes.jsonl: the folder is reused as is
    run(out)
    assert not stale.exists()
    assert read_telemetry(out / "telemetry").num_rows > 0


def test_a_telemetry_folder_outside_the_run_is_left_alone(tmp_path):
    shared = tmp_path / "shared-telemetry"
    shared.mkdir()
    other = shared / "part-00000-cafef00d.parquet"
    other.write_bytes(b"another run's spans")
    hardening = load_config("default")
    hardening = dataclasses.replace(hardening, telemetry=dataclasses.replace(hardening.telemetry, dir=str(shared)))
    run(tmp_path / "run", hardening=hardening, overwrite_output=True)
    assert other.exists()
