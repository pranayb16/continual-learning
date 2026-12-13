"""Export a completed local run into the Git-native experiment catalog."""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.components import build
from src.configuration import load_config


def main():
    parser = argparse.ArgumentParser(description="Export lightweight experiment results")
    parser.add_argument("run_id")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    args = parser.parse_args()
    os.chdir(ROOT)
    config = load_config((ROOT / args.config).resolve())
    storage = build(
        config["storage"],
        experiment_id=config["id"],
        resume_run_id=args.run_id,
        repo_root=ROOT,
    )
    destination = storage.publish_summary()
    if destination is None:
        parser.error("Configured storage does not define catalog_root")
    print(destination)


if __name__ == "__main__":
    main()
