"""Shared data types of the rsi package (see docs/rsi_接口约定.md section 2)."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class TaskInfo:
    kind: str                 # "classification" | "regression"
    metric: str               # primary metric name from rnd.task, e.g. "macro_f1", "rmse"
    higher_is_better: bool
    classes: list[str]        # classification: from parent checkpoint metadata; regression: empty
    paths: list[str]          # feature paths, same order as parent metadata["paths"]


@dataclass
class Dataset:
    x: np.ndarray             # float64 (n, d), raw (unnormalized) features, columns follow TaskInfo.paths
    y: np.ndarray             # regression: float64 original unit; classification: int64 class index
    ids: list[str]
    new: np.ndarray           # bool (n,), rows newly arrived in this stage (default all False)
    group: np.ndarray         # int64 (n,), arrival stage index, 0 for initial data
    role: str                 # "train" | "validation"


@dataclass
class ModelState:             # parent model and every training result
    trunk: dict[str, np.ndarray]        # w1, b1, w2, b2 (float64)
    adam_first: dict[str, np.ndarray]
    adam_second: dict[str, np.ndarray]
    mean: np.ndarray
    scale: np.ndarray
    meta: dict                          # official metadata (steps, epochs, hidden, learning_rate, ...)
    extension: dict | None              # extension parameters and structure (section 3); None = pure official
    digests: dict[str, str]             # file name -> sha256, provenance


@dataclass
class BranchSpec:
    hidden: int = 8
    weight_decay: float = 1e-3
    novelty_gate: bool = False
    derived: list[str] = field(default_factory=list)     # branch input transforms, e.g. ["arcsinh"]
    regime_columns: list[int] | None = None              # binned operating-condition columns found in data
    seed: int = 0
    derived_columns: list[int] | None = None             # skewed columns: extra arcsinh(x / c) inputs, c = median |x| on train rows
    regime_cells: bool = False                           # True: regimes are the occupied joint level cells of
                                                         # regime_columns (unified rule), else k-means (98 % rule)


@dataclass
class TrainPlan:
    tool: str                            # tool that produced this plan
    params: dict                         # tool parameters (recorded)
    epochs: int = 5
    learning_rate: float | None = None   # None keeps the parent's
    batch_size: int | None = None
    seed: int | None = None
    sample_weight: np.ndarray | None = None   # length equals number of training rows
    class_weight: np.ndarray | None = None    # classification
    l2sp: float = 0.0                         # loss += l2sp * mean squared difference of trunk parameters from parent
    freeze: tuple[str, ...] = ()              # subset of {"w1","b1","w2","b2","branch"}
    widen: int = 0                            # extra trunk hidden units (output preserving)
    branch: BranchSpec | None = None
    calibration: str | None = None            # None | "monotone"
    loss: dict = field(default_factory=lambda: {"kind": "default"})   # regression: {"kind": "asymmetric", "over": 1.3, "under": 1.0}; classification: {"kind": "focal", "gamma": 2.0}
    early_stop: dict | None = None            # {"source": "holdout"|"validation", "fraction": 0.2, "patience": 2}
    post: list[dict] = field(default_factory=list)   # [{"op": "interpolate", "alphas": [...]}, {"op": "solve_output", "ridge": 1e-3}]
    members: int = 1                          # > 1: train several seeds, then average
    # rsi-4 switches; every default reproduces the official continued training bit for bit.
    own_adam_steps: bool = False              # True: branch / calibration parameters created in this run get their
                                              # own Adam step counter from 0 (stored in extension spec "adam_steps",
                                              # used in every later round); widened trunk units are bias-corrected
                                              # on their own count within this run, then handed back debiased
    lr_schedule: str = "constant"             # "constant" | "cosine": decay over the planned steps of this run
                                              # from the run learning rate to lr_floor * that rate
    lr_floor: float = 0.05                    # cosine floor as a fraction of the run learning rate, in [0, 1]
    weight_average: str = "none"              # "none" | "tail": running mean of the trainable weights over the last
                                              # half of the planned steps; Adam moments and metadata stay last-step


# Switch names and defaults, so a caller can map flat threshold keys onto a plan.
TRAIN_SWITCHES = {"own_adam_steps": False, "lr_schedule": "constant", "lr_floor": 0.05, "weight_average": "none"}


def apply_switches(plan: TrainPlan, settings: dict) -> TrainPlan:
    """Return `plan` with the TRAIN_SWITCHES keys found in `settings` applied (other keys ignored)."""
    chosen = {k: settings[k] for k in TRAIN_SWITCHES if k in settings and settings[k] is not None}
    return replace(plan, **chosen) if chosen else plan


@dataclass
class Trained:
    state: ModelState
    history: list[dict]       # per-epoch loss and metrics
    seconds: float
    steps_added: int
