"""Training core: load, train, export, predict and weight-space operations.

Everything except `train` is NumPy only; `train` (PyTorch) is imported lazily so the
prediction process never loads torch.
"""
from .types import BranchSpec, Dataset, ModelState, TaskInfo, TrainPlan, Trained
from .checkpoint import load_model
from .data import load_rows, task_info
from .metrics import evaluate
from .predictor import Predictor
from .exporting import export
from . import weights

__all__ = ["BranchSpec", "Dataset", "ModelState", "TaskInfo", "TrainPlan", "Trained", "load_model", "load_rows",
           "task_info", "evaluate", "Predictor", "weights", "train", "export"]


def __getattr__(name):
    if name == "train":
        from .training import train
        return train
    raise AttributeError(name)
