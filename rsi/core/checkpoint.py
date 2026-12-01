"""Checkpoint I/O for the official 15-entry `checkpoint.npz` and the rsi `extension.npz`.

NumPy only: this module is imported by the prediction process.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np

from .types import ModelState

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
EXTENSION_FORMAT = "rsi-extension-1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024
MAX_EXTENSION_BYTES = 16 * 1024 * 1024
MAX_HIDDEN = 128
MAX_PARAMETERS = 100_000  # exclusive upper bound on trunk + extension parameters
CHECKPOINT_NAME = "checkpoint.npz"
EXTENSION_NAME = "extension.npz"
EXTENSION_PREFIXES = ("branch_", "calib_", "regime_", "widen_", "tree_", "view_")
# tree_: additive tree ensemble on the regression output (rsi.core.addon_tree); view_: class-probability heads on
# derived feature views (rsi.core.addon_view). Both are empty-at-start extensions; their arrays are fixed values.
# Parameter groups that may carry their own Adam step counter in extension spec "adam_steps" (see training).
ADAM_STEP_GROUPS = ("branch", "calib")
OFFICIAL_ENTRIES = frozenset({*PARAMETERS, *("adam_first_" + k for k in PARAMETERS),
                              *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"})


def digest_bytes(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def digest_file(path) -> str:
    return digest_bytes(Path(path).read_bytes())


# ---------------------------------------------------------------- validation

def validate_meta_and_trunk(meta, trunk, first, second, mean, scale) -> None:
    """Replicates the official `Model.validate` checks."""
    m = meta
    if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported checkpoint")
    for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
        if type(m.get(name)) is not int or m[name] < 0:
            raise ValueError("invalid checkpoint integer")
    if not 1 <= m["hidden"] <= MAX_HIDDEN or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < MAX_PARAMETERS:
        raise ValueError("invalid checkpoint architecture")
    if not 0 <= m["seed"] < 2 ** 32:
        raise ValueError("seed must fit an unsigned 32-bit integer")
    paths = m.get("paths")
    if (not isinstance(paths, list) or not 1 <= len(paths) <= 4096 or any(not isinstance(p, str) for p in paths)
            or len(set(paths)) != len(paths)):
        raise ValueError("invalid checkpoint feature schema")
    classes = m.get("classes")
    if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
        raise ValueError("invalid checkpoint classes")
    if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
        raise ValueError("invalid checkpoint classes")
    for name in ("learning_rate", "target_mean", "target_scale"):
        if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
            raise ValueError("invalid checkpoint numeric state")
    if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
        raise ValueError("invalid optimizer/scaler state")
    input_size, hidden = len(paths), m["hidden"]
    output = len(classes) if m["task"] == "classification" else 1
    shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
    for group in (trunk, first, second):
        if set(group) != set(PARAMETERS):
            raise ValueError("checkpoint tensors missing")
        for name, shape in shapes.items():
            value = group[name]
            if value.shape != shape or value.dtype != np.dtype("float64") or not np.all(np.isfinite(value)):
                raise ValueError("checkpoint tensor shape or values invalid")
    if sum(value.size for value in trunk.values()) != m["parameter_count"]:
        raise ValueError("checkpoint parameter count mismatch")
    if (mean.dtype != np.dtype("float64") or scale.dtype != np.dtype("float64") or mean.shape != (input_size,)
            or scale.shape != (input_size,) or not np.all(np.isfinite(mean)) or not np.all(np.isfinite(scale))
            or np.any(scale <= 0)):
        raise ValueError("checkpoint normalization invalid")
    if any(np.any(value < 0) for value in second.values()):
        raise ValueError("invalid Adam second moment")


def extension_parameter_count(extension: dict | None) -> int:
    if not extension:
        return 0
    return int(sum(v.size for v in extension["params"].values()) + sum(v.size for v in extension["fixed"].values()))


def validate_extension(extension: dict, meta: dict) -> None:
    spec = extension.get("spec")
    if not isinstance(spec, dict) or spec.get("format") != EXTENSION_FORMAT:
        raise ValueError("invalid extension spec")
    if spec.get("task") != meta["task"]:
        raise ValueError("extension task mismatch")
    params, first, second, fixed = (extension.get(k) for k in ("params", "adam_first", "adam_second", "fixed"))
    if not all(isinstance(g, dict) for g in (params, first, second, fixed)):
        raise ValueError("extension groups missing")
    if set(params) != set(first) or set(params) != set(second):
        raise ValueError("extension Adam state does not match parameters")
    names = list(params) + list(fixed)
    if len(set(names)) != len(names):
        raise ValueError("duplicate extension array names")
    for name in names:
        if not name.startswith(EXTENSION_PREFIXES):
            raise ValueError(f"extension array {name!r} has an unknown prefix")
    for group in (params, first, second, fixed):
        for name, value in group.items():
            if not isinstance(value, np.ndarray) or value.dtype != np.dtype("float64") or not np.all(np.isfinite(value)):
                raise ValueError(f"extension array {name!r} invalid")
    for name, value in params.items():
        if first[name].shape != value.shape or second[name].shape != value.shape:
            raise ValueError(f"extension Adam shape mismatch for {name!r}")
        if np.any(second[name] < 0):
            raise ValueError("invalid extension Adam second moment")
    shapes = spec.get("shapes", {})
    for name, value in {**params, **fixed}.items():
        if list(shapes.get(name, [])) != list(value.shape):
            raise ValueError(f"extension spec shape mismatch for {name!r}")
    if set(shapes) != set(params) | set(fixed):
        raise ValueError("extension spec lists unknown arrays")
    steps = spec.get("adam_steps")
    if steps is not None:
        if not isinstance(steps, dict) or any(g not in ADAM_STEP_GROUPS or type(v) is not int or v < 0
                                              for g, v in steps.items()):
            raise ValueError("extension adam_steps must map branch/calib to nonnegative integers")
        for group in steps:
            if not any(name.startswith(group + "_") for name in params):
                raise ValueError(f"extension adam_steps names {group!r} without its parameters")
    if spec.get("calibration") and meta["task"] != "regression":
        raise ValueError("monotone calibration is only defined for regression")


def validate_state(state: ModelState) -> None:
    validate_meta_and_trunk(state.meta, state.trunk, state.adam_first, state.adam_second, state.mean, state.scale)
    if state.extension is not None:
        validate_extension(state.extension, state.meta)
    total = state.meta["parameter_count"] + extension_parameter_count(state.extension)
    if total >= MAX_PARAMETERS:
        raise ValueError(f"trunk plus extension parameters must stay below {MAX_PARAMETERS} (got {total})")


# ---------------------------------------------------------------- serialization

def _npz_bytes(arrays: dict) -> bytes:
    # Same writer as the official `Model.save`: sorted entries, fixed ZIP metadata, no pickle.
    buffer_out = io.BytesIO()
    with zipfile.ZipFile(buffer_out, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o600 << 16
            archive.writestr(info, buffer.getvalue())
    return buffer_out.getvalue()


def _json_array(value: dict) -> np.ndarray:
    return np.array(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False))


def checkpoint_bytes(state: ModelState, meta: dict | None = None) -> bytes:
    meta = state.meta if meta is None else meta
    validate_meta_and_trunk(meta, state.trunk, state.adam_first, state.adam_second, state.mean, state.scale)
    arrays = {**state.trunk, **{"adam_first_" + k: v for k, v in state.adam_first.items()},
              **{"adam_second_" + k: v for k, v in state.adam_second.items()},
              "mean": state.mean, "scale": state.scale, "metadata": _json_array(meta)}
    raw = _npz_bytes(arrays)
    if len(raw) > MAX_CHECKPOINT_BYTES:
        raise ValueError("checkpoint exceeds 16 MiB")
    return raw


def extension_bytes(state: ModelState) -> bytes:
    ext = state.extension
    validate_extension(ext, state.meta)
    arrays = {**ext["params"], **ext["fixed"],
              **{"adam_first_" + k: v for k, v in ext["adam_first"].items()},
              **{"adam_second_" + k: v for k, v in ext["adam_second"].items()},
              "spec": _json_array(ext["spec"])}
    raw = _npz_bytes(arrays)
    if len(raw) > MAX_EXTENSION_BYTES:
        raise ValueError("extension exceeds 16 MiB")
    return raw


def _read_npz(path: Path, limit: int, expected: frozenset | None = None) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f"{path.name} must be a regular file no larger than {limit} bytes")
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if sum(e.file_size for e in infos) > limit or any(not e.filename.endswith(".npy") for e in infos):
            raise ValueError(f"invalid archive {path.name}")
        names = [e.filename[:-4] for e in infos]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate entries in {path.name}")
        if expected is not None and set(names) != expected:
            raise ValueError(f"invalid archive entries in {path.name}")
    try:
        with np.load(path, allow_pickle=False) as arrays:
            loaded = {name: arrays[name] for name in names}
    except Exception as error:  # corrupt member, pickle request, ...
        raise ValueError(f"cannot read {path.name}: {error}") from error
    if any(not isinstance(v, np.ndarray) for v in loaded.values()):
        raise ValueError(f"invalid array entry in {path.name}")
    return {name: value.copy() for name, value in loaded.items()}


def _parse_json_array(value: np.ndarray) -> dict:
    if value.ndim != 0 or value.dtype.kind != "U":
        raise ValueError("invalid JSON metadata entry")
    return json.loads(str(value))


def read_checkpoint(path) -> tuple[dict, dict, dict, np.ndarray, np.ndarray, dict]:
    path = Path(path)
    arrays = _read_npz(path, MAX_CHECKPOINT_BYTES, OFFICIAL_ENTRIES)
    meta = _parse_json_array(arrays["metadata"])
    trunk = {k: arrays[k] for k in PARAMETERS}
    first = {k: arrays["adam_first_" + k] for k in PARAMETERS}
    second = {k: arrays["adam_second_" + k] for k in PARAMETERS}
    validate_meta_and_trunk(meta, trunk, first, second, arrays["mean"], arrays["scale"])
    return trunk, first, second, arrays["mean"], arrays["scale"], meta


def read_extension(path) -> dict:
    arrays = _read_npz(Path(path), MAX_EXTENSION_BYTES)
    if "spec" not in arrays:
        raise ValueError("extension spec missing")
    spec = _parse_json_array(arrays.pop("spec"))
    trainable = set(spec.get("trainable", []))
    ext = {"spec": spec, "params": {}, "adam_first": {}, "adam_second": {}, "fixed": {}}
    for name, value in arrays.items():
        if name.startswith("adam_first_"):
            ext["adam_first"][name[len("adam_first_"):]] = value
        elif name.startswith("adam_second_"):
            ext["adam_second"][name[len("adam_second_"):]] = value
        elif name in trainable:
            ext["params"][name] = value
        else:
            ext["fixed"][name] = value
    return ext


def load_model(model_dir) -> ModelState:
    """Load `checkpoint.npz` plus the optional `extension.npz` from a model directory.

    The official checks are applied to the main file; when the metadata names an extension digest the
    extension file must be present with that digest (and vice versa), so a lost extension is an error.
    """
    model_dir = Path(model_dir)
    main = model_dir / CHECKPOINT_NAME
    trunk, first, second, mean, scale, meta = read_checkpoint(main)
    digests = {CHECKPOINT_NAME: digest_file(main)}
    declared = (meta.get("rsi") or {}).get("extension") if isinstance(meta.get("rsi"), dict) else None
    ext_path = model_dir / EXTENSION_NAME
    extension = None
    if ext_path.exists():
        digest = digest_file(ext_path)
        if declared != digest:
            raise ValueError("extension.npz digest does not match checkpoint metadata")
        extension = read_extension(ext_path)
        digests[EXTENSION_NAME] = digest
    elif declared:
        raise ValueError("checkpoint metadata declares an extension but extension.npz is missing")
    state = ModelState(trunk=trunk, adam_first=first, adam_second=second, mean=mean, scale=scale,
                       meta=meta, extension=extension, digests=digests)
    validate_state(state)
    return state


def clone_state(state: ModelState) -> ModelState:
    ext = None
    if state.extension is not None:
        ext = {"spec": copy.deepcopy(state.extension["spec"]),
               **{g: {k: v.copy() for k, v in state.extension[g].items()}
                  for g in ("params", "adam_first", "adam_second", "fixed")}}
    return ModelState(trunk={k: v.copy() for k, v in state.trunk.items()},
                      adam_first={k: v.copy() for k, v in state.adam_first.items()},
                      adam_second={k: v.copy() for k, v in state.adam_second.items()},
                      mean=state.mean.copy(), scale=state.scale.copy(), meta=copy.deepcopy(state.meta),
                      extension=ext, digests=dict(state.digests))


def finalize_extension_spec(extension: dict) -> None:
    """Refresh the `shapes` and `trainable` lists of an extension spec."""
    spec = extension["spec"]
    spec["format"] = EXTENSION_FORMAT
    spec["shapes"] = {k: list(v.shape) for k, v in {**extension["params"], **extension["fixed"]}.items()}
    spec["trainable"] = sorted(extension["params"])
