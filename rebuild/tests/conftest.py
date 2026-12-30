import sys
from pathlib import Path

# Make ``qsnn`` importable however pytest is started.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
