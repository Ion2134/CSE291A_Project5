"""The monitors as plug-in classifiers, so the simulator can ask them about each tool call as it runs.

Every classifier has the same two methods (dependency injection: the simulator only knows this shape):

    fit(train_rows) -> self          # no-op for the ones that need no training
    predict(rows)   -> (n, 3) array   # cause probabilities in LABELS order: none, agent, adversary

Rows are the monitor format the rest of the project uses (``{"state", "expected", "questions"}``, as in
``laya_train.jsonl``). Every classifier except ``oracle`` sees the **middleware view** of the state (no
``ledger_snapshot`` or ``received_args``), unless its spec says ``"view": "full"``.

A run lists classifiers by spec: a name, or a dict with the name and that classifier's inputs::

    ["rules", {"name": "logreg_checks", "train": "path/train.jsonl"}, {"name": "mlp", "checkpoint": "path/model"}]

``Panel(specs)`` builds and fits them once; ``panel.classify(row)`` returns every output, and
``decide(outputs)`` says whether recovery should run (more than half of the classifiers flag the call).
To add a classifier, write a class with ``fit``/``predict`` and add it to ``CLASSIFIERS``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from mlp_baseline.checks import apply_view, fit_balance_memory, rule_cause
from mlp_baseline.common import LABELS, cause_of, read_jsonl
from mlp_baseline.variants import rule_cause_plus, rule_probabilities

ROOT = Path(__file__).resolve().parent.parent  # the repo root; relative paths in specs start here
# logreg, GBM and kNN are script folders, not installed packages.
for _folder in ("logreg_baseline", "gbm_baseline", "knn_baseline"):
    if str(ROOT / "classifiers" / _folder) not in sys.path:
        sys.path.append(str(ROOT / "classifiers" / _folder))


class Classifier(Protocol):
    def fit(self, train_rows: list[dict]) -> "Classifier": ...
    def predict(self, rows: list[dict]) -> np.ndarray: ...


# ---------------------------------------------------------------- the classifiers

@dataclass
class Oracle:
    """The true label as a certain prediction: a perfect classifier (the recovery upper bound)."""

    def fit(self, train_rows):
        return self

    def predict(self, rows):
        return np.eye(len(LABELS))[[LABELS.index(cause_of(row)) for row in rows]]


@dataclass
class Rules:
    """The hand-written checks cascade (``mlp_baseline.checks.rule_cause``)."""

    def fit(self, train_rows):
        return self

    def predict(self, rows):
        return rule_probabilities(rows, rule_cause)


@dataclass
class RulesPlus:
    """The rules plus checks that remember the training rows' balances."""

    memory: dict = field(default_factory=dict)

    def fit(self, train_rows):
        self.memory = fit_balance_memory(train_rows)
        return self

    def predict(self, rows):
        return rule_probabilities(rows, lambda state: rule_cause_plus(state, self.memory))


@dataclass
class Logreg:
    """``logreg_checks`` (``memory=False``) or ``logreg_memory``; extra spec keys go to ``fit_logreg``."""

    memory: bool = False
    options: dict = field(default_factory=dict)
    model: Any = None

    def fit(self, train_rows):
        from logreg import fit_logreg
        self.model = fit_logreg(train_rows, memory=self.memory, **self.options)
        return self

    def predict(self, rows):
        return self.model.predict(rows)


@dataclass
class Gbm:
    """``gbm_checks`` (``memory=False``) or ``gbm_memory``: logreg's features, gradient-boosted trees."""

    memory: bool = False
    options: dict = field(default_factory=dict)
    model: Any = None

    def fit(self, train_rows):
        from gbm import fit_gbm
        self.model = fit_gbm(train_rows, memory=self.memory, **self.options)
        return self

    def predict(self, rows):
        return self.model.predict(rows)


@dataclass
class Knn:
    """``knn`` (TF-IDF) or ``knn_embed``; extra spec keys go to ``fit_knn`` (default: checks on, 5 neighbours)."""

    embedding: bool = False
    options: dict = field(default_factory=dict)
    model: Any = None

    def fit(self, train_rows):
        from knn import fit_knn
        from mlp_baseline.embeddings import DEFAULT_EMBEDDING
        options = {"use_checks": True, "neighbors": 5, **self.options}
        if self.embedding:
            options.setdefault("embedding", DEFAULT_EMBEDDING)
        self.model = fit_knn(train_rows, **options)
        return self

    def predict(self, rows):
        return self.model.predict(rows)


@dataclass
class Checkpoint:
    """``mlp`` / ``mlp_embed`` / ``stacking``: load a model saved by ``mlp-baseline`` instead of training."""

    kind: str
    checkpoint: Path | None = None
    model: Any = None

    def fit(self, train_rows):
        if self.checkpoint is None:
            raise ValueError(f"{self.kind} needs a 'checkpoint' (a saved model folder) in its spec")
        if self.kind == "stacking":
            from mlp_baseline.stacking import load_stacker
            self.model = load_stacker(self.checkpoint)
        else:
            from mlp_baseline.mlp import load_mlp
            self.model = load_mlp(self.checkpoint)
        return self

    def predict(self, rows):
        if self.kind == "stacking":
            return self.model.predict(rows)[0]
        return self.model.predict_proba(rows)


# name -> (factory taking the spec's extra keys, does it need training rows?)
CLASSIFIERS: dict[str, tuple[Callable[..., Classifier], bool]] = {
    "oracle": (lambda **_: Oracle(), False),
    "rules": (lambda **_: Rules(), False),
    "rules_plus": (lambda **_: RulesPlus(), True),
    "logreg_checks": (lambda **options: Logreg(memory=False, options=options), True),
    "logreg_memory": (lambda **options: Logreg(memory=True, options=options), True),
    "gbm_checks": (lambda **options: Gbm(memory=False, options=options), True),
    "gbm_memory": (lambda **options: Gbm(memory=True, options=options), True),
    "knn": (lambda **options: Knn(embedding=False, options=options), True),
    "knn_embed": (lambda **options: Knn(embedding=True, options=options), True),
    "mlp": (lambda checkpoint=None, **_: Checkpoint("mlp", _optional_path(checkpoint)), False),
    "mlp_embed": (lambda checkpoint=None, **_: Checkpoint("mlp_embed", _optional_path(checkpoint)), False),
    "stacking": (lambda checkpoint=None, **_: Checkpoint("stacking", _optional_path(checkpoint)), False),
}
SPEC_KEYS = ("name", "label", "train", "view", "pretrained")  # every other key is passed to the classifier
PRETRAINED_FORMAT = 1


# ---------------------------------------------------------------- building a panel and deciding

@dataclass
class Member:
    label: str  # the key its outputs are recorded under (the name, unless the spec sets "label")
    classifier: Classifier
    view: str   # "middleware" or "full"; oracle always reads the label, so its view is irrelevant
    training_seconds: float = 0.0  # time spent reading its training rows and fitting (0 when pretrained)


class Panel:
    """The configured classifiers, built and fitted once; ``classify`` scores one monitor row with each."""

    def __init__(self, specs) -> None:
        training: dict = {}  # members sharing a training file and view read it once
        self.members = [build(spec, training) for spec in specs]
        labels = [member.label for member in self.members]
        if len(set(labels)) != len(labels):
            raise ValueError(f"classifier labels must be unique, got {labels}; set 'label' in the spec")

    @property
    def training_seconds(self) -> float:
        """Time the panel spent training while it was built (0 when every model is pretrained or untrained)."""
        return sum(member.training_seconds for member in self.members)

    def classify(self, row: dict, timer: Callable[[str, float], None] | None = None) -> dict[str, dict[str, float]]:
        """Every classifier's cause probabilities for ``row``. ``timer(label, seconds)``, when given, gets how
        long each classifier's prediction took (``--overhead``)."""
        outputs = {}
        views: dict[str, list[dict]] = {}  # the row through each view, filtered once for all its members
        for member in self.members:
            if member.view not in views:
                views[member.view] = apply_view([row], member.view)
            start = time.perf_counter()
            probabilities = member.classifier.predict(views[member.view])[0]
            if timer is not None:
                timer(member.label, time.perf_counter() - start)
            outputs[member.label] = {label: round(float(p), 6) for label, p in zip(LABELS, probabilities)}
        return outputs


def build(spec, training: dict | None = None) -> Member:
    """One spec (a name, or a dict with ``name`` and that classifier's inputs) -> a fitted classifier.
    ``training`` caches training rows by (path, view) across the specs of one panel."""
    spec = {"name": spec} if isinstance(spec, str) else dict(spec)
    name = spec.get("name")
    if name not in CLASSIFIERS:
        raise ValueError(f"unknown classifier {name!r}; choose from {sorted(CLASSIFIERS)}")
    if "pretrained" in spec:
        return _load_pretrained(spec)
    factory, needs_training = CLASSIFIERS[name]
    view = spec.get("view", "middleware")
    train_rows = []
    start = time.perf_counter()
    if needs_training:
        if "train" not in spec:
            raise ValueError(f"{name} needs 'train' (a monitor-format .jsonl of training rows) in its spec")
        key = (_path(spec["train"]), view)
        cache = training if training is not None else {}
        if key not in cache:
            cache[key] = apply_view(read_jsonl(key[0]), view)
        train_rows = cache[key]
    classifier = factory(**{key: value for key, value in spec.items() if key not in SPEC_KEYS}).fit(train_rows)
    return Member(spec.get("label", name), classifier, view,
                  time.perf_counter() - start if needs_training else 0.0)


# ---------------------------------------------------------------- pretrained classifiers

def pretrain(specs, out_dir: str | Path) -> list:
    """Fit every spec that needs training once and save it to ``out_dir/<label>.pkl``. Returns the specs to
    run with instead: trained ones point at their file (``"pretrained"``), the rest are unchanged."""
    out_dir = _path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = []
    for spec in specs:
        spec = {"name": spec} if isinstance(spec, str) else dict(spec)
        if spec.get("name") not in CLASSIFIERS or not CLASSIFIERS[spec["name"]][1] or "pretrained" in spec:
            result.append(spec if len(spec) > 1 else spec["name"])
            continue
        member = build(spec)
        path = out_dir / f"{member.label}.pkl"
        train = _path(spec["train"])
        with path.open("wb") as stream:
            pickle.dump({"format": PRETRAINED_FORMAT, "name": spec["name"], "view": member.view,
                         "options": {key: value for key, value in spec.items() if key not in SPEC_KEYS},
                         "train": str(spec["train"]), "train_sha256": hashlib.sha256(train.read_bytes()).hexdigest(),
                         "versions": _versions(), "classifier": member.classifier}, stream)
        relative = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        result.append({"name": spec["name"], **({"label": spec["label"]} if "label" in spec else {}),
                       "pretrained": str(relative)})
    return result


def _load_pretrained(spec: dict) -> Member:
    """A classifier saved by ``pretrain``: no training rows are read and nothing is fitted."""
    with _path(spec["pretrained"]).open("rb") as stream:
        saved = pickle.load(stream)  # our own files, written by pretrain()
    if saved.get("format") != PRETRAINED_FORMAT or saved.get("name") != spec["name"]:
        raise ValueError(f"{spec['pretrained']} holds a {saved.get('name')!r} classifier, not {spec['name']!r}")
    if "view" in spec and spec["view"] != saved["view"]:
        raise ValueError(f"{spec['pretrained']} was trained on the {saved['view']!r} view, not {spec['view']!r}")
    return Member(spec.get("label", spec["name"]), saved["classifier"], saved["view"])


def _versions() -> dict[str, str]:
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scikit-learn": sklearn.__version__}


def top_cause(probabilities: dict[str, float]) -> str:
    """The most likely cause (ties go to the earlier label: none, agent, adversary)."""
    return max(probabilities.items(), key=lambda item: item[1])[0]


def decide(outputs: dict[str, dict[str, float]]) -> dict:
    """Recover when more than half of the classifiers flag the call (their top cause is not ``none``)."""
    flagged = [label for label, probabilities in outputs.items() if top_cause(probabilities) != "none"]
    return {"recover": bool(outputs) and len(flagged) * 2 > len(outputs), "flagged_by": flagged}


def _path(value: str | Path) -> Path:
    """A spec path: absolute as given, otherwise relative to the repo root."""
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _optional_path(value: str | Path | None) -> Path | None:
    return None if value is None else _path(value)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Pretrain recovery classifiers so runs load them instead of training.")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("pretrain", help="Fit the specs that need training and save them; prints the specs to run with")
    cmd.add_argument("--specs", required=True, help="the --recovery-classifiers JSON list, or a path to a .json file")
    cmd.add_argument("--out", default="experiments/models", help="folder for the saved models (default: experiments/models)")
    args = parser.parse_args(argv)
    text = Path(args.specs).read_text() if args.specs.endswith(".json") else args.specs
    print(json.dumps(pretrain(json.loads(text), args.out)))


if __name__ == "__main__":
    # Run through the importable module, so saved models refer to recovery_classifiers.Logreg, not __main__.Logreg.
    import recovery_classifiers
    recovery_classifiers.main()
