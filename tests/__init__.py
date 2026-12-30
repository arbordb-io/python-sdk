import sys
from pathlib import Path

# Run the tests against this checkout's source: python -m unittest discover -s tests -t .
_SRC = str(Path(__file__).resolve().parent.parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
