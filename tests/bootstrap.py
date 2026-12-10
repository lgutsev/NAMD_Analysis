"""Put ``src`` on ``sys.path`` so the tests run from a checkout."""

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
#: The source directory as a string, for tests that start a child interpreter.
SRC_DIR = str(_SRC)
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
