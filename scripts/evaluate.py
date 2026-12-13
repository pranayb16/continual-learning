"""Evaluate a stored run on the official test split without retraining."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.components import build, resolve_target
from src.configuration import load_config, validate_config
from src.datasets.base import normalize_bundle
from src.runtime import choose_device, runtime_information
from src.training import run_epoch


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved experiment")
    parser.add_argument("run_id")
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--best", action="store_true", help="Evaluate model_best.pt")
    args = parser.parse_args()
    os.chdir(ROOT)
    locator_config = load_config((ROOT / args.config).resolve())
    storage = build(
        locator_config["storage"],
        experiment_id=locator_config["id"],
        resume_run_id=args.run_id,
        repo_root=ROOT,
    )
    config = storage.read_config()
    validate_config(config)
    device = choose_device(config["compute"]["device"])
    data = normalize_bundle(build(config["dataset"]))
    model = build(config["model"]).to(device)
    model.load_state_dict(storage.load_model_state(device, best=args.best))
    criterion = build(config["loss"])
    metrics = {name: resolve_target(path) for name, path in config["metrics"].items()}
    results = run_epoch(model, data.test_loader, criterion, metrics, device)
    evaluation = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_loss": results["loss"],
        **{f"test_{name}": value for name, value in results.items() if name != "loss"},
        "runtime": runtime_information(device),
    }
    storage.append_evaluation(evaluation)
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
