import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for path in (str(ROOT), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

# The strategy tests describe the decision semantics of the rsi-4 configuration (K11). They take their base from
# ``B.thresholds()``, so that call is pinned to K11 here: the production file can move to a newer configuration
# without changing what these tests assert. A test that wants another configuration passes it explicitly, and a
# call with an explicit path or with RSI_THRESHOLDS set goes to the real function.
import json  # noqa: E402
import os  # noqa: E402

from rsi.strategy import backend as _backend  # noqa: E402

_K11 = json.loads((ROOT / "configs" / "rsi" / "calibration" / "K11.json").read_text(encoding="utf-8"))
_real_thresholds = _backend.thresholds


def _pinned_thresholds(path=None):
    if path is not None or os.environ.get("RSI_THRESHOLDS"):
        return _real_thresholds(path)
    return dict(_backend.DEFAULT_THRESHOLDS, **_K11)


_backend.thresholds = _pinned_thresholds
