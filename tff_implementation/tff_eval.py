"""Evaluate a TFF checkpoint using the same independent NPZ evaluator as Flower."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flower_implementation.evaluate_global import main

if __name__ == "__main__":
    main()
