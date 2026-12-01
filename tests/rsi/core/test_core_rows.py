"""Fast row loading equals the official baselines.data flattening item by item."""
import importlib.util
import json

import numpy as np
import pytest

from rsi.core.data import Flattener, flatten

from core_helpers import OFFICIAL, PACKAGES, rows, task


def _official_data(package):
    spec = importlib.util.spec_from_file_location(f"official_data_{package}", OFFICIAL / package / "baselines" / "data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("role", ["train", "validation"])
def test_load_rows_equals_official_read_dataset(package, role):
    module = _official_data(package)
    info = task(package)
    name = "train.jsonl" if role == "train" else "validation.jsonl"
    official = module.read_dataset(OFFICIAL / package / "public" / name, info.kind, info.classes or None, info.paths)
    ours = rows(package, role)
    assert official["paths"] == info.paths
    assert official["ids"] == ours.ids
    np.testing.assert_array_equal(official["x"], ours.x)
    np.testing.assert_array_equal(official["y"], ours.y)
    assert ours.x.dtype == np.float64


@pytest.mark.parametrize("package", PACKAGES)
def test_flattener_matches_reference_per_row(package):
    module = _official_data(package)
    fast = Flattener()
    with (OFFICIAL / package / "public" / "validation.jsonl").open(encoding="utf-8") as stream:
        for number, line in enumerate(stream):
            if number >= 300:
                break
            inputs = json.loads(line)["inputs"]
            assert fast(inputs) == module.flatten(inputs)


CASES = [
    {"a": [1, 2.5, {"b": 3}], "c": 0},
    {"c": 0, "a": [1, 2.5, {"b": 3}]},          # same structure, different key order
    {"a": [1, 2.5, {"b": 3, "d": 4}], "c": 0},  # changed structure
    {"a": [1, 2], "c": [0, 1, 2]},
    {"x": 1, "y": True},                         # bool is rejected
    {"x": float("nan")},                         # nonfinite
    {"x": 1, "RUL": 3},                          # forbidden key
    {"x": "text"},
    {"x": None},
    {},
    {"x": []},
    {"deep": [[[[[[[[[[[[[[[[[1]]]]]]]]]]]]]]]]]},
    {"many": list(range(4097))},
    {"ok": list(range(4096))},
]


def _outcome(function, inputs):
    try:
        return ("ok", function(inputs))
    except ValueError as error:
        return ("error", str(error))


def test_flattener_edge_cases_match_reference():
    module = _official_data("A")
    fast = Flattener()
    for inputs in CASES * 2:  # second pass uses the cached structures
        assert _outcome(fast, inputs) == _outcome(module.flatten, inputs)
        assert _outcome(flatten, inputs) == _outcome(module.flatten, inputs)


def test_flattener_number_lists_take_one_pass_and_keep_every_check():
    """A plain list of numbers is read in one pass; ints become floats, and a bool, a string, None or a value that
    is not finite still ends in the reference error. A sum that overflows goes back to the element-wise walk."""
    fast = Flattener()
    for inputs in ({"features": [1, 2.5, 3]}, {"features": [1e308, 1e308]}, {"s": [1.0, 2.0], "t": [3, 4]},
                   {"features": [True, 1.0]}, {"features": [1.0, float("nan")]}, {"features": [1.0, float("inf")]},
                   {"features": [1.0, "x"]}, {"features": [None, 1.0]}, {"features": []}, {"a": [[1.0, 2], [3]], "b": 4}):
        for _ in range(2):
            assert _outcome(fast, inputs) == _outcome(flatten, inputs)
    paths, values = fast({"features": [1, 2, 3]})
    assert values == [1.0, 2.0, 3.0] and all(type(v) is float for v in values)
