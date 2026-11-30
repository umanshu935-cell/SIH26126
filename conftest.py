"""Root conftest.py — adds project root to sys.path so 'src' is importable."""
import sys
from pathlib import Path

# Ensure the project root is on the Python path for all test modules
sys.path.insert(0, str(Path(__file__).parent))
