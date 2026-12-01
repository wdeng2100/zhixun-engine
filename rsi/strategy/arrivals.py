"""Row fingerprints and arrival stages, remembered across rounds in /state.

A fingerprint hashes the content of one row (its feature values, i.e. ``inputs``, and its
target, i.e. ``answer``); file order and ids play no part. The first round records every row
as stage 0. A later round in which unseen fingerprints appear opens a new stage; those rows
carry its number. Rows of the latest stage (> 0) are the "new" rows of the current stage,
also in later rounds of the same stage.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

STATE_DIR = "rsi"
HASH_FILE = "arrivals.npz"
META_FILE = "arrivals.json"
VERSION = 1


def fingerprints(data) -> np.ndarray:
    """uint64 content fingerprint per row of a Dataset (features plus target)."""
    x = np.ascontiguousarray(np.asarray(data.x, dtype=np.float64))
    y = np.asarray(data.y)
    y = y.astype(np.float64) if y.dtype.kind == "f" else y.astype(np.int64)
    out = np.empty(len(x), dtype=np.uint64)
    for i in range(len(x)):
        digest = hashlib.blake2b(x[i].tobytes() + b"|" + y[i].tobytes(), digest_size=8).digest()
        out[i] = int.from_bytes(digest, "little")
    return out


def read_state(state_dir: Path | None) -> dict | None:
    """Recorded fingerprints and stage counter, or None (first round or unreadable record)."""
    if not state_dir:
        return None
    folder = Path(state_dir) / STATE_DIR
    try:
        meta = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
        with np.load(folder / HASH_FILE, allow_pickle=False) as arrays:
            hashes, groups = arrays["hashes"].astype(np.uint64), arrays["groups"].astype(np.int64)
        if meta.get("version") != VERSION or hashes.shape != groups.shape:
            return None
        return {"meta": meta, "hashes": hashes, "groups": groups}
    except (OSError, ValueError, KeyError):
        return None


def _lookup(known_hashes, known_groups, hashes):
    """Recorded stage per hash, -1 when unseen."""
    if not len(known_hashes):
        return np.full(len(hashes), -1, dtype=np.int64)
    order = np.argsort(known_hashes, kind="stable")
    keys, values = known_hashes[order], known_groups[order]
    at = np.minimum(np.searchsorted(keys, hashes), len(keys) - 1)
    return np.where(keys[at] == hashes, values[at], -1).astype(np.int64)


def file_digests(paths: dict) -> dict:
    """{split: blake2b of the data file's bytes}; a split whose file cannot be read is left out."""
    out = {}
    for split, path in paths.items():
        try:
            digest = hashlib.blake2b(digest_size=16)
            with Path(path).open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            out[str(split)] = digest.hexdigest()
        except OSError:
            continue
    return out


def unchanged(state_dir: Path | None, files: dict) -> dict | None:
    """The arrival info of a round whose data files are byte for byte those of the previous round (their digests
    are in the record), without reading a row: same stage, nothing new. None when the record has no digests, a
    digest differs or a split is missing; the caller then reads the rows and calls ``mark_arrivals``."""
    state = read_state(state_dir)
    if state is None:
        return None
    known = state["meta"].get("files")
    if not isinstance(known, dict) or set(files) != {"train", "validation"} or any(known.get(k) != v for k, v in files.items()):
        return None
    stage = int(state["meta"].get("stage", 0))
    counts = (state["meta"].get("stages") or {}).get(str(stage)) or {}
    return {"first": False, "changed": False, "stage": stage, "state_found": True, "quick": True,
            "new_train": int(counts.get("new_train", 0)), "new_validation": int(counts.get("new_validation", 0)),
            "unseen_train": 0, "unseen_validation": 0,
            "record": {"meta": dict(state["meta"]), "hashes": state["hashes"], "groups": state["groups"]}}


def mark_arrivals(train, val, state_dir: Path | None, files: dict | None = None):
    """Mark new rows and arrival stages of both splits.

    Returns (train, val, info). ``info["record"]`` is what ``write_arrivals`` stores for the next round; with
    ``files`` (``file_digests`` of the two data files) the record also keeps them, so a later round with the same
    files is recognised by ``unchanged`` before any row is read.
    """
    hashes = {"train": fingerprints(train), "validation": fingerprints(val)}
    state = read_state(state_dir)
    info = {"first": state is None, "changed": False, "stage": 0, "new_train": 0, "new_validation": 0,
            "unseen_train": 0, "unseen_validation": 0, "state_found": state is not None}
    if state is None:
        groups = {split: np.zeros(len(h), dtype=np.int64) for split, h in hashes.items()}
        stage = 0
    else:
        stage = int(state["meta"].get("stage", 0))
        found = {split: _lookup(state["hashes"], state["groups"], h) for split, h in hashes.items()}
        unseen = {split: int((g < 0).sum()) for split, g in found.items()}
        info["unseen_train"], info["unseen_validation"] = unseen["train"], unseen["validation"]
        if unseen["train"] or unseen["validation"]:
            stage += 1
            info["changed"] = True
        groups = {split: np.where(g < 0, stage, g) for split, g in found.items()}
    new = {split: (g == stage) & (stage > 0) for split, g in groups.items()}
    info.update(stage=stage, new_train=int(new["train"].sum()), new_validation=int(new["validation"].sum()))
    all_hashes = np.concatenate([hashes["train"], hashes["validation"]])
    all_groups = np.concatenate([groups["train"], groups["validation"]])
    if state is not None:
        # Rows only earlier files held stay remembered with their stage.
        gone = ~np.isin(state["hashes"], all_hashes)
        all_hashes = np.concatenate([all_hashes, state["hashes"][gone]])
        all_groups = np.concatenate([all_groups, state["groups"][gone]])
    stages = dict(state["meta"].get("stages", {})) if state else {}
    if info["changed"] or state is None:
        stages[str(stage)] = {"train_rows": len(hashes["train"]), "validation_rows": len(hashes["validation"]),
                              "new_train": info["new_train"], "new_validation": info["new_validation"]}
    info["record"] = {"meta": {"version": VERSION, "stage": stage, "stages": stages},
                      "hashes": all_hashes.astype(np.uint64), "groups": all_groups.astype(np.int64)}
    if files:
        info["record"]["meta"]["files"] = dict(files)
    train = replace(train, new=new["train"], group=groups["train"])
    val = replace(val, new=new["validation"], group=groups["validation"])
    return train, val, info


def write_arrivals(info: dict, state_dir: Path) -> None:
    """Store the fingerprint record of mark_arrivals into a writable state copy."""
    folder = Path(state_dir) / STATE_DIR
    folder.mkdir(parents=True, exist_ok=True)
    record = info["record"]
    target = folder / HASH_FILE
    if target.exists():
        target.unlink()
    with target.open("wb") as handle:
        np.savez(handle, hashes=record["hashes"], groups=record["groups"])
    (folder / META_FILE).write_text(json.dumps(record["meta"], sort_keys=True), encoding="utf-8")
