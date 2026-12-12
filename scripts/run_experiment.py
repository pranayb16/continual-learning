"""
Main entry point for running research experiments.

Usage:
    python scripts/run_experiment.py --config configs/experiment.yaml
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Run a continual-learning research experiment"
    )

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to experiment configuration YAML file",
    )

    args = parser.parse_args()

    if not args.config.exists():
        raise FileNotFoundError(f"Configuration not found: {args.config}")

    print(f"Experiment configuration: {args.config}")
    print("Experiment runner initialized.")
    print("Training pipeline will be implemented next.")


if __name__ == "__main__":
    main()
