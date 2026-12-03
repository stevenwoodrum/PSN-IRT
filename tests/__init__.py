"""Make src/, scripts/ and the test helpers importable in tests.

Run from the repository root: python -m unittest discover -s tests -t .
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for folder in ("tests", "scripts", "src"):
    sys.path.insert(0, str(REPO / folder))
