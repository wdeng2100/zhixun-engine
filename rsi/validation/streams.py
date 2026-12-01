"""Stage streams for the local platform simulator.

``build_stream(source, split, seed)`` turns one data source into the same shape the platform shows a
harness: stage 1 is an initial training and validation set, every later stage releases a new object group
(a bearing, an engine subset, a batch chunk, a sensor board, a year). Rows of a newly arrived group are
split by the platform's inferred ratio (32% released to training, 8% to public validation, 40% hidden exam
rows, 20% unused). Public files of a stage are cumulative, exactly as the platform mounts them.

Everything that names a device, batch, subset, ratio or seed is read from ``configs/rsi/streams.json``.
Sealed parts (``configs/rsi/sealed.json``) are dropped by id before any feature or label is parsed.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np

from .common import (ROOT, SEALED_CONFIG, child_env, dump, load_config, read_json, resolve, sha256_bytes,
                     sha256_file, write_json, write_jsonl)

_ID_HEAD = re.compile(r'\s*\{\s*"id"\s*:\s*"([^"]*)"')


# --------------------------------------------------------------------------------------------- sealed

def sealed_matcher(source: str, include_sealed: bool = False):
    """Return (regex or None, status). With include_sealed the sealed file must be approved."""
    sealed = read_json(SEALED_CONFIG)
    if include_sealed:
        if sealed.get("status") != "approved":
            raise PermissionError("sealed.json is a proposal until it is approved; sealed rows stay unread")
        return None, sealed.get("status")
    item = sealed.get("items", {}).get(source)
    return (re.compile(item["id_regex"]) if item else None), sealed.get("status")


# --------------------------------------------------------------------------------------------- loaders

class _Pool:
    """Rows of one source before staging. Row order is the file order, which keeps builds reproducible."""

    def __init__(self):
        self.rows: list[dict] = []
        self.sealed_dropped = 0
        self.sealed_files: list[str] = []

    def add(self, row: dict):
        self.rows.append(row)


def _load_official(spec: dict, sealed_re, pool: _Pool, keep_re=None):
    public = resolve(spec["pack_dir"]) / "public"
    for origin in ("train", "validation"):
        with (public / f"{origin}.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                head = _ID_HEAD.match(line)
                if head is None:
                    raise ValueError("cannot read the row id before parsing; sealed rows could not be skipped")
                if sealed_re is not None and sealed_re.search(head.group(1)):
                    pool.sealed_dropped += 1
                    continue
                if keep_re is not None and not keep_re.search(head.group(1)):
                    continue                                   # outside this stream's pool: never parsed
                row = json.loads(line)
                pool.add({"id": row["id"], "inputs": row["inputs"], "answer": row["answer"], "origin": origin})


def _load_twin_gas(spec: dict, sealed_re, pool: _Pool, keep_re=None):
    path = resolve(spec["table"])
    counters: dict[str, int] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        header_line = handle.readline()
        header = next(csv.reader([header_line]))
        meta = set(spec["meta_columns"])
        seg_at, label_at = header.index(spec["segment_column"]), header.index(spec["label_column"])
        features = [(i, name) for i, name in enumerate(header) if name not in meta]
        for line in handle:
            if not line.strip():
                continue
            segment = line.split(",", 1)[0]
            counters[segment] = counters.get(segment, 0) + 1
            identity = f'{spec["id_prefix"]}_{segment}_{counters[segment]:03d}'
            if sealed_re is not None and sealed_re.search(identity):
                pool.sealed_dropped += 1
                continue
            if keep_re is not None and not keep_re.search(identity):
                continue
            cells = next(csv.reader([line]))
            pool.add({"id": identity, "inputs": {"features": {name: float(cells[i]) for i, name in features}},
                      "answer": cells[label_at], "origin": None, "_segment": cells[seg_at]})


def _load_gas_turbine(spec: dict, sealed_re, pool: _Pool, keep_re=None):
    for year, file in sorted(spec["files"].items()):
        probe = f'{spec["id_prefix"]}_{year}_00000'
        if sealed_re is not None and sealed_re.search(probe):
            # The whole file is sealed: it is never opened.
            pool.sealed_files.append(Path(file).name)
            continue
        if keep_re is not None and not keep_re.search(probe):
            continue                                           # the file is not part of this stream: never opened
        with resolve(file).open(encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader)
            drop, target = set(spec["drop_columns"]), spec["target_column"]
            features = [(i, name) for i, name in enumerate(header) if name != target and name not in drop]
            at = header.index(target)
            for number, cells in enumerate(reader, 1):
                pool.add({"id": f'{spec["id_prefix"]}_{year}_{number:05d}',
                          "inputs": {"features": {name: float(cells[i]) for i, name in features}},
                          "answer": float(cells[at]), "origin": None})


_LOADERS = {"official": _load_official, "twin_gas": _load_twin_gas, "gas_turbine": _load_gas_turbine}


# --------------------------------------------------------------------------------------------- staging

def _rng(seed: int, offset: int, *names: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, offset] + [zlib.crc32(n.encode()) for n in names]))


def _split_counts(n: int, ratio: dict) -> tuple[int, int, int]:
    train, val, hidden = (int(round(n * ratio[k])) for k in ("train", "validation", "hidden"))
    # Never let rounding run past the group size; keep at least one row for each of the three roles when possible.
    while train + val + hidden > n:
        biggest = max((train, "t"), (hidden, "h"), (val, "v"))[1]
        if biggest == "t":
            train -= 1
        elif biggest == "h":
            hidden -= 1
        else:
            val -= 1
    return train, val, hidden


def _stage_plan(pool: _Pool, spec: dict, split: dict, ratio: dict, seed: int) -> dict:
    regex = re.compile(spec["group_regex"])
    rows = pool.rows
    keys, strata = [], []
    for row in rows:
        match = regex.search(row["id"])
        if match is None:
            raise ValueError(f"id does not match the group pattern: {row['id']}")
        parts = match.groupdict()
        strata.append(parts.get("stratum"))
        keys.append(parts["group"] if parts.get("stratum") is None else f'{parts["stratum"]}/{parts["group"]}')
    by_key: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        by_key.setdefault(key, []).append(i)
    offset = split.get("seed_offset", 0)
    taken: set[int] = set()
    arrivals = []

    def rows_of(name: str) -> list[int]:
        hits = [k for k in by_key if k == name or k.split("/")[-1] == name]
        if not hits:
            raise KeyError(f"group {name!r} is not in the pool (sealed or unknown)")
        return [i for k in hits for i in by_key[k]]

    # Chunked groups: a seeded part stays in the initial data, the rest is cut in id order or at random.
    chunks: dict[str, list[list[int]]] = {}
    for group, how in split.get("chunking", {}).items():
        members = np.array(rows_of(group))
        order = _rng(seed, offset, "chunk", group).permutation(len(members))
        keep = int(round(len(members) * how["initial_share"]))
        rest = members[order[keep:]].tolist()
        if how.get("order", "id") == "id":
            rest = sorted(rest, key=lambda i: rows[i]["id"])      # "random" keeps the seeded permutation
        chunks[group] = [list(part) for part in np.array_split(np.array(rest), how["chunks"])]

    strata_total: dict[str, int] = {}
    for key, stratum in {k: strata[v[0]] for k, v in by_key.items()}.items():
        strata_total[stratum] = strata_total.get(stratum, 0) + 1

    for entry in split["arrivals"]:
        select = entry["select"]
        if "groups" in select:
            members = [i for name in select["groups"] for i in rows_of(name)]
            members = [i for i in members if i not in taken]
        elif "stratum" in select:
            remaining = sorted(k for k, v in by_key.items() if strata[v[0]] == select["stratum"]
                               and not any(i in taken for i in v))
            total = strata_total.get(select["stratum"], 0)
            count = max(1, int(round(select["fraction"] * total)))
            chosen = _rng(seed, offset, "stratum", entry["name"]).choice(len(remaining), size=min(count, len(remaining)),
                                                                           replace=False)
            members = [i for c in sorted(chosen.tolist()) for i in by_key[remaining[c]]]
        elif "chunk" in select:
            members = list(chunks[select["chunk"]["group"]][select["chunk"]["index"]])
        else:
            raise ValueError(f"unknown selector in {entry['name']}")
        dropped = []
        if entry.get("drop_classes"):
            # A class absent from this arrival (as on the platform, where a gas skips whole batches): its rows of
            # the selected part are removed from the stream, in none of the arrival's train, validation or hidden rows.
            absent = {str(c) for c in entry["drop_classes"]}
            dropped = [i for i in members if str(rows[i]["answer"]) in absent]
            members = [i for i in members if str(rows[i]["answer"]) not in absent]
        if not members:
            raise ValueError(f"arrival {entry['name']} selected no rows")
        taken.update(members)
        taken.update(dropped)
        arrivals.append({"entry": entry, "members": sorted(members), **({"dropped": len(dropped)} if dropped else {})})

    # Initial rows: everything not chosen for arrival, restricted to the declared initial groups.
    initial_cfg = split.get("initial", {})
    initial = [i for i in range(len(rows)) if i not in taken]
    if initial_cfg.get("groups"):
        allowed = {i for name in initial_cfg["groups"] for i in rows_of(name)}
        initial = [i for i in initial if i in allowed]
    if not initial:
        raise ValueError("no initial rows")
    roles: dict[int, str] = {}
    if initial_cfg.get("validation_groups"):
        # Whole groups as the initial validation set (objects the model never trains on, as the second batch of
        # the official A package); every other initial row is a training row.
        held = {i for name in initial_cfg["validation_groups"] for i in rows_of(name)}
        for i in initial:
            roles[i] = "validation" if i in held else "train"
    elif rows[initial[0]]["origin"] is None or initial_cfg.get("validation_share") is not None:
        share = initial_cfg.get("validation_share", 0.3)
        order = _rng(seed, offset, "initial").permutation(len(initial))
        cut = int(round(len(initial) * share))
        for rank, position in enumerate(order):
            roles[initial[position]] = "validation" if rank < cut else "train"
    else:
        for i in initial:
            roles[i] = rows[i]["origin"]
    if initial_cfg.get("thin_validation"):
        # A class thinned to a few rows of the initial validation set (the platform's toluene: 5 of 1,244 rows of
        # the second batch); the other rows of the class are removed from the stream.
        drop = set()
        for name, count in initial_cfg["thin_validation"].items():
            members = [i for i in initial if roles[i] == "validation" and str(rows[i]["answer"]) == str(name)]
            order = _rng(seed, offset, "thin", str(name)).permutation(len(members))
            drop.update(members[j] for j in order[int(count):])
        initial = [i for i in initial if i not in drop]
        roles = {i: r for i, r in roles.items() if i not in drop}
    return {"keys": keys, "initial": initial, "roles": roles, "arrivals": arrivals, "ratio": ratio,
            "offset": offset}


def _assign(plan: dict, seed: int):
    """Give every arrival its train, validation and hidden rows; returns per-stage lists and hidden-only rows."""
    ratio, offset = plan["ratio"], plan["offset"]
    stages, hidden_only = [], []
    for arrival in plan["arrivals"]:
        members = arrival["members"]
        order = _rng(seed, offset, "release", arrival["entry"]["name"]).permutation(len(members))
        shuffled = [members[p] for p in order]
        n_train, n_val, n_hidden = _split_counts(len(members), ratio)
        if arrival["entry"]["release"]:
            train = sorted(shuffled[:n_train])
            val = sorted(shuffled[n_train:n_train + n_val])
            hidden = sorted(shuffled[n_train + n_val:n_train + n_val + n_hidden])
            stages.append({"name": arrival["entry"]["name"], "train": train, "validation": val, "hidden": hidden,
                           "unused": len(members) - len(train) - len(val) - len(hidden),
                           **({"dropped": arrival["dropped"], "absent": list(arrival["entry"]["drop_classes"])}
                              if arrival.get("dropped") else {})})
        else:
            hidden_only.extend(sorted(shuffled[:n_hidden]))
    return stages, hidden_only


def _public_row(row: dict) -> dict:
    return {"id": row["id"], "inputs": row["inputs"], "answer": row["answer"]}


def _profile_for(spec: dict, pool: _Pool, out: Path) -> Path:
    profile = json.loads(resolve(spec["profile"]).read_text(encoding="utf-8"))
    if spec["kind"] != "official":
        profile.update(spec.get("profile_overrides", {}))
        if profile["task"] == "classification":
            profile["classes"] = sorted({row["answer"] for row in pool.rows})
    path = out / "profile.json"
    write_json(path, profile)
    return path


def _task_of(profile: dict) -> dict:
    if profile["task"] == "classification":
        return {"kind": "classification", "metric": "macro_f1", "direction": "higher"}
    return {"kind": "regression", "metric": "rmse", "direction": "lower"}


def train_parent(stream: dict, *, force: bool = False) -> Path:
    """Train the stage-1 parent with the official baseline training code (a new subprocess, one thread)."""
    out = Path(stream["dir"]).resolve()
    parent = out / "parent"
    if (parent / "checkpoint.npz").is_file() and not force:
        return parent
    if force and parent.exists():
        shutil.rmtree(parent)
    stage = stream["stages"][0]
    root = resolve(stream["baselines_root"]) / "baselines"
    absolute = lambda value: str(Path(value).resolve())   # the child runs in the baselines directory
    command = [sys.executable, str(root / "train.py"), "--profile", absolute(stream["profile"]),
               "--train", absolute(stage["train"]), "--validation", absolute(stage["validation"]),
               "--output", absolute(parent), "--stage-id", f"{stream['name']}-stage-01"]
    log = out / "parent_train.log"
    with log.open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=root, env=child_env(threads=1), stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0 or not (parent / "checkpoint.npz").is_file():
        raise RuntimeError(f"official parent training failed; see {log}")
    stream["parent_dir"] = str(parent)
    stream["parent_checkpoint_sha256"] = sha256_file(parent / "checkpoint.npz")
    write_json(out / "stream.json", stream)
    return parent


def build_stream(source: str, split: str = "default", seed: int | None = None, *, include_sealed: bool = False,
                 root: str | Path | None = None, config_path: str | Path | None = None, rebuild: bool = False,
                 train_parent_model: bool = True) -> dict:
    """Build (or load) the stage stream of one source.

    Returns a JSON-serializable dict with, for each stage, the cumulative public train and validation files,
    the hidden rows that arrived at that stage, plus the final hidden exam, the validation origin table,
    the profile for the official baseline code and the stage-1 parent artifact directory.
    ``split="sealed"`` with ``include_sealed=True`` builds the one-time sealed evaluation stream; it is refused unless
    sealed.json is approved and the source is not yet in the sealed ledger as evaluated.
    """
    config = load_config(Path(config_path) if config_path else None)
    if source not in config["sources"]:
        raise KeyError(f"unknown source {source!r}; choose from {sorted(config['sources'])}")
    spec = config["sources"][source]
    if split not in spec["splits"]:
        raise KeyError(f"unknown split {split!r} for {source}; choose from {sorted(spec['splits'])}")
    # Sealed data guard: the sealed split needs include_sealed=True, include_sealed=True is valid for nothing else,
    # an approved sealed.json, and a source that has not been evaluated yet. Everything is checked before any
    # data file is opened.
    if (split == "sealed") != bool(include_sealed):
        raise PermissionError("the sealed split and include_sealed=True go together and are valid only together")
    if include_sealed:
        from .sealed import require_unevaluated
        require_unevaluated(source)
    seed = config["default_seed"] if seed is None else int(seed)
    base = Path(root).resolve() if root else resolve(config["output_root"])
    name = f"{source}__{split}__{seed}"
    out = base / name
    sealed_re, sealed_status = sealed_matcher(source, include_sealed)
    digest = sha256_bytes(dump({"spec": spec["splits"][split], "ratio": config["arrival_ratio"], "seed": seed,
                                "sealed": sealed_re.pattern if sealed_re else None}).encode())
    if (out / "stream.json").is_file() and not rebuild and read_json(out / "stream.json").get("spec_digest") == digest:
        stream = read_json(out / "stream.json")
        if train_parent_model and not (out / "parent" / "checkpoint.npz").is_file():
            train_parent(stream)
            stream = read_json(out / "stream.json")
        return stream
    if out.exists():
        shutil.rmtree(out)
    pool = _Pool()
    keep = spec["splits"][split].get("pool_regex")
    _LOADERS[spec["kind"]](spec, sealed_re, pool, re.compile(keep) if keep else None)
    if not pool.rows:
        raise ValueError("empty pool")
    ids = [r["id"] for r in pool.rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate row ids in the pool")
    plan_cfg = spec["splits"][split]
    plan = _stage_plan(pool, spec, plan_cfg, config["arrival_ratio"], seed)
    assigned, hidden_only = _assign(plan, seed)
    stage_count = 1 + len(assigned)
    if max(plan_cfg["round_stage"]) != stage_count or min(plan_cfg["round_stage"]) != 1:
        raise ValueError(f"round_stage must cover stages 1..{stage_count}")
    out.mkdir(parents=True, exist_ok=True)
    rows = pool.rows
    train_ids = [i for i in plan["initial"] if plan["roles"][i] == "train"]
    val_ids = [i for i in plan["initial"] if plan["roles"][i] == "validation"]
    origin = {rows[i]["id"]: 1 for i in val_ids}
    stages, hidden_all = [], []
    for index in range(1, stage_count + 1):
        directory = out / f"stage_{index:02d}"
        entry = {"index": index, "dir": str(directory)}
        if index > 1:
            arrival = assigned[index - 2]
            train_ids = train_ids + arrival["train"]
            val_ids = val_ids + arrival["validation"]
            origin.update({rows[i]["id"]: index for i in arrival["validation"]})
            hidden_all.extend(arrival["hidden"])
            entry.update(name=arrival["name"], new_train=len(arrival["train"]), new_validation=len(arrival["validation"]),
                         hidden_new=len(arrival["hidden"]), unused=arrival["unused"])
            if arrival.get("dropped"):
                entry.update(dropped=arrival["dropped"], absent=arrival["absent"])
            entry["hidden_path"] = str(directory / "hidden_new.jsonl")
            write_jsonl(directory / "hidden_new.jsonl", (_public_row(rows[i]) for i in arrival["hidden"]))
        else:
            entry.update(name="initial", new_train=len(train_ids), new_validation=len(val_ids), hidden_new=0, unused=0)
        write_jsonl(directory / "train.jsonl", (_public_row(rows[i]) for i in train_ids))
        write_jsonl(directory / "validation.jsonl", (_public_row(rows[i]) for i in val_ids))
        entry.update(train=str(directory / "train.jsonl"), validation=str(directory / "validation.jsonl"),
                     train_rows=len(train_ids), validation_rows=len(val_ids))
        stages.append(entry)
    final_hidden = hidden_all + hidden_only
    write_jsonl(out / "final_hidden.jsonl", (_public_row(rows[i]) for i in final_hidden))
    write_json(out / "validation_origin.json", origin, indent=None)
    profile_path = _profile_for(spec, pool, out)
    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    files = {p.relative_to(out).as_posix(): sha256_file(p) for p in sorted(out.rglob("*.jsonl"))}
    stream = {
        "name": name, "source": source, "split": split, "seed": seed, "dir": str(out),
        "dataset_key": spec["dataset_key"], "task": _task_of(profile), "profile": str(profile_path),
        "baselines_root": spec["baselines_root"], "round_stage": plan_cfg["round_stage"],
        "stages": stages, "final_hidden": str(out / "final_hidden.jsonl"), "final_hidden_rows": len(final_hidden),
        "hidden_only_rows": len(hidden_only), "validation_origin": str(out / "validation_origin.json"),
        "sealed": {"excluded": not include_sealed, "rows_dropped": pool.sealed_dropped,
                   "files_skipped": pool.sealed_files, "status": sealed_status},
        "spec_digest": digest,
        "files": files,
    }
    write_json(out / "stream.json", stream)
    if train_parent_model:
        train_parent(stream)
        stream = read_json(out / "stream.json")
    return stream
