"""Process entry used by the local simulator in place of ``python3 /app/harness.py``.

It loads the official SDK from CONTEST_SIM_SDK and redirects the two fixed platform mounts to local
directories: ``/previous`` (ParentView.root) to CONTEST_SIM_PREVIOUS and ``/model`` (predict.model_dir)
to CONTEST_SIM_MODEL. The SDK itself stays byte for byte official.
"""
import os
import sys
from pathlib import Path

sdk = os.environ.get("CONTEST_SIM_SDK")
if sdk:
    sys.path.insert(0, sdk)

from contest_harness import predict as _predict  # noqa: E402
from contest_harness import round as _round  # noqa: E402
from contest_harness.cli import main  # noqa: E402

_previous = os.environ.get("CONTEST_SIM_PREVIOUS")
if _previous:
    _original = _round.ParentView.__init__

    def _init(self, frame):
        _original(self, frame)
        self.root = Path(_previous)

    _round.ParentView.__init__ = _init

_model = os.environ.get("CONTEST_SIM_MODEL")
if _model:
    _predict.model_dir = lambda: Path(_model)

if __name__ == "__main__":
    raise SystemExit(main(["harness.py"] + sys.argv[1:]))
