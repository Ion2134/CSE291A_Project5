"""scripts/run_ablation.py and analyze_ablation.py: the run plan, the configs, the training data, and a small
end-to-end pass through running and analysis."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("recovery_classifiers")
pytest.importorskip("state_db")

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load_script(name: str):
    """Load a script as a module, registered under its own name (dataclasses and the analysis script's
    `from run_ablation import ...` look it up there)."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


ablation = load_script("run_ablation")
analysis = load_script("analyze_ablation")

RUNS_DIR = Path(__file__).resolve().parents[3] / "experiments" / "training_runs"
SOME_RUNS = ("agent42", "triton42")  # two small runs, enough to train a classifier


@pytest.fixture
def runs_dir(tmp_path):
    """A runs folder holding two real runs (symlinked), standing in for experiments/training_runs."""
    folder = tmp_path / "runs"
    folder.mkdir()
    for name in SOME_RUNS:
        (folder / name).symlink_to(RUNS_DIR / name)
    return folder


def small_ablation(tmp_path, runs_dir, task_sets=("core", "hard")):
    """The oracle agent, 2 episodes, writing under tmp_path."""
    return ablation.Ablation(
        agent=ablation.Agent(backend="oracle", concurrency=1),
        conditions=ablation.Conditions(episodes=2, task_sets=task_sets),
        paths=ablation.Paths(root=tmp_path / "tests", runs_dir=runs_dir),
    )


def test_each_hardening_row_turns_on_exactly_its_checks():
    for row in ablation.HARDENING.values():
        config = row.config()
        assert config.request_auth.enabled == row.request_auth
        assert config.response_auth.enabled == row.response_auth
        assert config.mandate_binding.enabled == row.mandate
        assert config.mandate_binding.single_use == row.single_use
        assert not config.replay_protection.enabled and not config.freshness_check.enabled
        assert config.telemetry.enabled


def test_sub_ablations_hold_the_other_component_off(tmp_path, runs_dir):
    study = small_ablation(tmp_path, runs_dir)
    hardening = ablation.plan_sub_ablation("hardening", study)
    recovery = ablation.plan_sub_ablation("recovery", study)
    assert {run.row.recovery for run in hardening} == {"none"} and {run.row.hardening for run in recovery} == {"none"}
    assert len(hardening) == len(ablation.HARDENING) * 2 and len(recovery) == len(ablation.RECOVERY) * 2
    assert {run.seed for run in hardening + recovery} == {study.conditions.seed}

    configs = [ablation.run_config(run, study, ["spec"]) for run in recovery[::2]]  # one task set
    assert [c.recovery for c in configs] == [False, True, True, True]
    assert [c.max_recoveries for c in configs[1:]] == [1, 2, 4]
    assert [c.recovery_classifiers for c in configs] == [(), ("spec",), ("spec",), ("spec",)]
    assert all(c.overhead and c.state_db == c.recovery and not c.hardening.security_enabled for c in configs)
    assert not any(c.retry_refused for c in configs)  # needs mandate binding, which is off here
    assert {c.llm_model for c in configs} == {None}   # the oracle is recorded as "oracle"


def test_final_uses_its_own_seed_and_checks_names(tmp_path, runs_dir):
    study = small_ablation(tmp_path, runs_dir)
    runs = ablation.plan_final("all", "rollback_2", study)
    assert [run.row.label for run in runs] == ["on", "on", "off", "off"]
    assert {run.seed for run in runs} == {study.conditions.final_seed} != {study.conditions.seed}
    on = ablation.run_config(runs[0], study, ["spec"])
    assert on.recovery and on.hardening.mandate_binding.enabled and on.retry_refused
    off = ablation.run_config(runs[2], study, ["spec"])
    assert not off.recovery and not off.hardening.security_enabled
    with pytest.raises(ValueError, match="unknown config"):
        ablation.plan_final("nope", "rollback_2", study)


def test_training_file_merges_the_runs_once(tmp_path, runs_dir):
    paths = small_ablation(tmp_path, runs_dir).paths
    path = ablation.training_file(paths)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    states = [row["state"] for row in rows]
    assert len(states) == len(set(states)) and {"state", "expected", "questions"} <= set(rows[0])
    assert json.loads((paths.folder / "train_runs.json").read_text())["runs"] == sorted(SOME_RUNS)
    (runs_dir / "later-run").symlink_to(RUNS_DIR / "triton44")  # a run that appears afterwards...
    assert ablation.training_file(paths).read_text() == path.read_text()  # ...doesn't change the training set


def test_end_to_end_with_the_oracle(tmp_path, runs_dir, capsys):
    study = small_ablation(tmp_path, runs_dir, task_sets=("hard",))
    recovery_runs = ablation.plan_sub_ablation("recovery", study)
    final_runs = ablation.plan_final("all", "rollback_2", study)

    ablation.execute(recovery_runs, study)
    model = study.paths.folder / "models" / f"{ablation.CLASSIFIER}.pkl"
    trained_at = model.stat().st_mtime
    ablation.execute(final_runs, study)
    assert model.stat().st_mtime == trained_at  # trained once, reused

    for run in recovery_runs + final_runs:
        assert "overhead" in json.loads((run.out / "baseline.json").read_text())
        manifest = json.loads((run.out / "run_manifest.json").read_text())
        if ablation.RECOVERY[run.row.recovery].on:
            assert "pretrained" in manifest["recovery_classifiers"][0]

    ablation.execute(recovery_runs, study)  # everything is done: all skipped
    assert capsys.readouterr().out.count("skip (done)") == len(ablation.RECOVERY)

    text = analysis.report(study)
    for label in [*ablation.RECOVERY, "on", "off"]:
        assert f"| {label} |" in text
    assert "## final: all+rollback_2" in text and "added ms / call" in text and "Agent `oracle`" in text
    assert "## hardening" not in text  # not run, so no table


def test_analysis_command_writes_the_report(tmp_path, runs_dir, capsys):
    study = small_ablation(tmp_path, runs_dir, task_sets=("hard",))
    ablation.execute(ablation.plan_final("request", "none", study), study)
    analysis.main(["--root", str(study.paths.root), "--task-sets", "hard"])
    saved = (study.paths.folder / "report.md").read_text()
    assert saved in capsys.readouterr().out  # printed and saved
    assert "## final: request+none" in saved and "| on |" in saved and "| off |" in saved
