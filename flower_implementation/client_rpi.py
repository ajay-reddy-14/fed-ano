"""Raspberry Pi entry point: train and evaluate the actual Flower model."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flower_implementation.flower_client_ssl import main

if __name__ == "__main__":
    main()
