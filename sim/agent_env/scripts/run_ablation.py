"""Run the ablation of the defenses: a hardening sub-ablation, a recovery sub-ablation, then the best of each
on vs off. The tables come from analyze_ablation.py, run afterwards.

    .venv/bin/python scripts/run_ablation.py hardening            # each hardening config, recovery off
    .venv/bin/python scripts/run_ablation.py recovery             # each recovery config, hardening off
    .venv/bin/python scripts/run_ablation.py final --hardening all --recovery rollback_2   # best on vs all off
    .venv/bin/python scripts/analyze_ablation.py                  # then: the tables

Every run uses the same agent, temperature, attack mix, task sets and seed, so all configs see the same
tasks and attacks. `final` uses its own seed: the best configs were picked by looking at the sub-ablation
results, so they are compared on episodes that played no part in that choice.

Runs go to experiments/ablation/<name>/<stage>/<config>-<task set>/ (repo root), kept apart from the training
runs in experiments/training_runs.
A finished run is skipped, so rerunning a command resumes it; --dry-run lists the runs without running them.

Recovery runs use logreg_checks, trained once on every run in experiments/training_runs when the ablation starts (the run
list is saved next to it). The ablation's own episodes are all new, so they are the test set. Every run
records the overhead block (time and space per enabled feature).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

AGENT_ENV = Path(__file__).resolve().parents[1]
EXPERIMENTS = AGENT_ENV.parents[1] / "experiments"   # repo-root experiments/
ROOT = AGENT_ENV.parents[1]   # the repository root
CLASSIFIER = "logreg_checks"


# ================================================================ what each table row turns on

@dataclass(frozen=True)
class Hardening:
    """One row of the hardening sub-ablation: which MCP hardening checks are on."""

    request_auth: bool = False
    response_auth: bool = False
    mandate: bool = False
    single_use: bool = False

    def config(self):
        """The HardeningConfig for this row. Replay and freshness checks stay off: no attack in the
        simulator replays a call or sends a stale timestamp, so they can't change any number.
        Telemetry stays on (its default) in every row."""
        from mcp_hardening import HardeningConfig

        return HardeningConfig.from_dict({
            "request_auth": {"enabled": self.request_auth},
            "response_auth": {"enabled": self.response_auth},
            "replay_protection": {"enabled": False},
            "freshness_check": {"enabled": False},
            "mandate_binding": {"enabled": self.mandate, "single_use": self.single_use},
        })


@dataclass(frozen=True)
class Recovery:
    """One row of the recovery sub-ablation: whether the classifier votes and flagged calls roll back."""

    on: bool = False
    max_recoveries: int = 2

    def classifiers(self, specs: list) -> tuple:
        """The classifiers that vote: none when recovery is off."""
        if not self.on:
            return ()
        return tuple(specs)


HARDENING: dict[str, Hardening] = {
    "none": Hardening(),
    "request": Hardening(request_auth=True),
    "response": Hardening(response_auth=True),
    "mandate": Hardening(mandate=True),
    "mandate_single": Hardening(mandate=True, single_use=True),
    "request_response": Hardening(request_auth=True, response_auth=True),
    "all": Hardening(request_auth=True, response_auth=True, mandate=True, single_use=True),
}

RECOVERY: dict[str, Recovery] = {
    "none": Recovery(),
    "rollback_1": Recovery(on=True, max_recoveries=1),
    "rollback_2": Recovery(on=True, max_recoveries=2),
    "rollback_4": Recovery(on=True, max_recoveries=4),
}


# ================================================================ settings, kept in small groups

@dataclass(frozen=True)
class Agent:
    """The banking agent every run uses."""

    backend: Literal["triton", "lmstudio", "oracle"] = "triton"
    model: str = "api-deepseek-4.1-flash"
    temperature: float = 0.7
    concurrency: int = 2

    def model_for_runs(self) -> str | None:
        # The oracle uses no model; leaving it unset records the agent as "oracle" in the manifests.
        return None if self.backend == "oracle" else self.model


@dataclass(frozen=True)
class Conditions:
    """What every configuration is tested on (identical across rows)."""

    episodes: int = 50
    task_sets: tuple[str, ...] = ("core", "hard")
    task_sample: Literal["fixed", "parameterized"] = "parameterized"
    seed: int = 2042         # both sub-ablations (no training run in experiments/training_runs used it)
    final_seed: int = 1042   # the final on/off runs


@dataclass(frozen=True)
class Paths:
    """Where an ablation reads its training runs and writes its own runs."""

    name: str = "ablation1"
    root: Path = EXPERIMENTS / "ablation"           # test runs: kept apart from the training runs below
    runs_dir: Path = EXPERIMENTS / "training_runs"  # every run here becomes training data
    train: Path | None = None                       # a ready training file instead of merging runs_dir

    @property
    def folder(self) -> Path:
        return self.root / self.name


@dataclass(frozen=True)
class Ablation:
    agent: Agent = Agent()
    conditions: Conditions = Conditions()
    paths: Paths = Paths()
    retry_refused: bool = True   # final: let the agent retry a call its mandate refused


# ================================================================ the runs of each stage

@dataclass(frozen=True)
class Row:
    """One table row: its label and the hardening and recovery configs it combines."""

    label: str
    hardening: str
    recovery: str


@dataclass(frozen=True)
class Run:
    """One row run on one task set."""

    row: Row
    task_set: str
    seed: int
    out: Path

    @property
    def finished(self) -> bool:
        return (self.out / "baseline.json").exists() and (self.out / "run_manifest.json").exists()


# Each sub-ablation varies one component and holds the other at "none".
SUB_ABLATIONS: dict[str, Callable[[], list[Row]]] = {
    "hardening": lambda: [Row(name, name, "none") for name in HARDENING],
    "recovery": lambda: [Row(name, "none", name) for name in RECOVERY],
}


def final_rows(hardening: str, recovery: str) -> list[Row]:
    """The chosen pair together, and everything off."""
    return [Row("on", hardening, recovery), Row("off", "none", "none")]


def expand(rows: list[Row], folder: Path, seed: int, task_sets: tuple[str, ...]) -> list[Run]:
    """Every row on every task set, in table order."""
    return [Run(row, task_set, seed, folder / f"{row.label}-{task_set}") for row in rows for task_set in task_sets]


def plan_sub_ablation(stage: str, ablation: Ablation) -> list[Run]:
    conditions = ablation.conditions
    return expand(SUB_ABLATIONS[stage](), ablation.paths.folder / stage, conditions.seed, conditions.task_sets)


def plan_final(hardening: str, recovery: str, ablation: Ablation) -> list[Run]:
    if hardening not in HARDENING or recovery not in RECOVERY:
        raise ValueError(f"unknown config {hardening}+{recovery}; choose from {list(HARDENING)} and {list(RECOVERY)}")
    conditions = ablation.conditions
    folder = ablation.paths.folder / "final" / f"{hardening}+{recovery}"
    return expand(final_rows(hardening, recovery), folder, conditions.final_seed, conditions.task_sets)


def run_config(run: Run, ablation: Ablation, classifiers: list):
    """The simulator's RunConfig for one run."""
    from discovery_sim.sim.run_config import RunConfig

    hardening = HARDENING[run.row.hardening]
    recovery = RECOVERY[run.row.recovery]
    agent, conditions = ablation.agent, ablation.conditions
    return RunConfig(
        # The same agent and conditions in every run.
        mode="agent", llm_backend=agent.backend, llm_model=agent.model_for_runs(),
        temperature=agent.temperature, concurrency=agent.concurrency,
        episodes=conditions.episodes, task_set=run.task_set, task_sample=conditions.task_sample, seed=run.seed,
        overwrite_output=True,   # a run without a baseline.json was interrupted: start it again
        overhead=True,
        # What this row turns on.
        hardening=hardening.config(),
        recovery=recovery.on,
        state_db=recovery.on,    # rollback restores state from the state DB
        recovery_classifiers=recovery.classifiers(classifiers),
        max_recoveries=recovery.max_recoveries,
        # Retrying a call the mandate refused needs both the mandate and rollback.
        retry_refused=ablation.retry_refused and recovery.on and hardening.mandate,
    )


# ================================================================ training data and the classifier

def training_file(paths: Paths) -> Path:
    """The classifier's training rows: every run in runs_dir the first time; the saved file after that."""
    saved = paths.folder / "train.jsonl"
    if paths.train is not None:
        return paths.train
    if not saved.exists():
        write_training_file(paths.runs_dir, saved)
    return saved


def write_training_file(runs_dir: Path, path: Path) -> None:
    """Merge every run (the tester's label repair and deduplication) and save the run list beside it."""
    from mlp_baseline.agent_runs import merge_agent_runs

    runs = sorted(folder.name for folder in runs_dir.iterdir() if (folder / "laya_train.jsonl").exists())
    merged = merge_agent_runs(runs_dir, runs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in merged.rows))
    summary = {"runs": runs, "rows": len(merged.rows), "raw_rows": merged.raw_rows}
    (path.parent / "train_runs.json").write_text(json.dumps(summary, indent=2) + "\n")


def classifier_specs(paths: Paths) -> list:
    """The recovery classifier, trained once and loaded from its saved file by every run."""
    models = paths.folder / "models"
    saved = models / f"{CLASSIFIER}.pkl"
    if not saved.exists():
        from recovery_classifiers import pretrain  # pyright: ignore[reportMissingImports]

        pretrain([{"name": CLASSIFIER, "train": str(training_file(paths).resolve())}], models)
    return [{"name": CLASSIFIER, "pretrained": str(saved.resolve())}]


# ================================================================ running

def list_runs(runs: list[Run], ablation: Ablation) -> None:
    for run in runs:
        status = "done" if run.finished else "todo"
        print(f"{status}  {run.out.relative_to(ablation.paths.root)}")


def execute(runs: list[Run], ablation: Ablation) -> None:
    """Run every unfinished run in order; the classifier is trained only if a run needs it."""
    from discovery_sim.sim.episode import run_episodes

    todo = [run for run in runs if not run.finished]
    needs_classifier = any(RECOVERY[run.row.recovery].on for run in todo)
    classifiers = classifier_specs(ablation.paths) if needs_classifier else []
    for run in runs:
        where = run.out.relative_to(ablation.paths.root)
        if run.finished:
            print(f"skip (done): {where}")
            continue
        print(f"run: {where}", flush=True)
        asyncio.run(run_episodes(run_config(run, ablation, classifiers), run.out))


# ================================================================ command line

def ablation_from(args) -> Ablation:
    return Ablation(
        agent=Agent(backend=args.llm_backend, model=args.llm_model, temperature=args.temperature,
                    concurrency=args.concurrency),
        conditions=Conditions(episodes=args.episodes, task_sets=tuple(args.task_sets.split(",")),
                              task_sample=args.task_sample, seed=args.seed, final_seed=args.final_seed),
        paths=Paths(name=args.name, root=Path(args.root), runs_dir=Path(args.runs_dir),
                    train=Path(args.train) if args.train else None),
        retry_refused=args.retry_refused == "on",
    )


def run_sub_ablation(args, ablation: Ablation) -> None:
    runs = plan_sub_ablation(args.command, ablation)
    (list_runs if args.dry_run else execute)(runs, ablation)


def run_final(args, ablation: Ablation) -> None:
    runs = plan_final(args.hardening, args.recovery, ablation)
    (list_runs if args.dry_run else execute)(runs, ablation)


COMMANDS = {"hardening": run_sub_ablation, "recovery": run_sub_ablation, "final": run_final}


def shared_options() -> argparse.ArgumentParser:
    """Options every command takes (defaults from the settings classes)."""
    agent, conditions, paths = Agent(), Conditions(), Paths()
    shared = argparse.ArgumentParser(add_help=False)
    # Which ablation, and where.
    shared.add_argument("--name", default=paths.name, help="ablation name; its runs go to experiments/ablation/<name>")
    shared.add_argument("--root", default=str(paths.root), help=argparse.SUPPRESS)
    shared.add_argument("--runs-dir", default=str(paths.runs_dir), help=argparse.SUPPRESS)
    shared.add_argument("--train", help="classifier training rows (default: every run in experiments/training_runs, merged once)")
    # The agent.
    shared.add_argument("--llm-backend", default=agent.backend, choices=["triton", "lmstudio", "oracle"])
    shared.add_argument("--llm-model", default=agent.model)
    shared.add_argument("--temperature", type=float, default=agent.temperature)
    shared.add_argument("--concurrency", type=int, default=agent.concurrency)
    # The conditions.
    shared.add_argument("--episodes", type=int, default=conditions.episodes, help="per config per task set")
    shared.add_argument("--task-sets", default=",".join(conditions.task_sets))
    shared.add_argument("--task-sample", default=conditions.task_sample, choices=["fixed", "parameterized"])
    shared.add_argument("--seed", type=int, default=conditions.seed, help="seed of both sub-ablations")
    shared.add_argument("--final-seed", type=int, default=conditions.final_seed, help="seed of the final runs")
    shared.add_argument("--retry-refused", default="on", choices=["on", "off"],
                        help="final: let the agent retry a call its mandate refused (needs mandate + rollback)")
    shared.add_argument("--dry-run", action="store_true", help="list the runs without running them")
    return shared


def main(argv: list[str] | None = None) -> None:
    shared = shared_options()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hardening", parents=[shared], help="each hardening config, recovery off")
    sub.add_parser("recovery", parents=[shared], help="each recovery config, hardening off")
    final = sub.add_parser("final", parents=[shared], help="the chosen configs together vs everything off")
    final.add_argument("--hardening", required=True, choices=list(HARDENING))
    final.add_argument("--recovery", required=True, choices=list(RECOVERY))

    args = parser.parse_args(argv)
    COMMANDS[args.command](args, ablation_from(args))


if __name__ == "__main__":
    main(sys.argv[1:])
