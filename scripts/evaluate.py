"""Evaluate a stored run on the official test split without retraining."""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.components import build, resolve_target
from src.configuration import validate_config
from src.datasets.base import normalize_bundle
from src.runtime import choose_device, runtime_information
from src.storage import append_evaluation
from src.training import run_epoch


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved experiment")
    parser.add_argument("run_id")
    parser.add_argument("--runs-dir", type=Path, default=Path("outputs/runs"))
    args = parser.parse_args()
    os.chdir(ROOT)
    run_dir = (ROOT / args.runs_dir / args.run_id).resolve()
    config_path = run_dir / "config.yaml"
    model_path = run_dir / "model.pt"
    if not config_path.is_file() or not model_path.is_file():
        parser.error(f"Stored config/model not found for run: {args.run_id}")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))["experiment"]
    validate_config(config)
    device = choose_device(config["compute"]["device"])
    data = normalize_bundle(build(config["dataset"]))
    model = build(config["model"]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    criterion = build(config["loss"])
    metrics = {name: resolve_target(path) for name, path in config["metrics"].items()}
    results = run_epoch(model, data.test_loader, criterion, metrics, device)
    evaluation = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_loss": results["loss"],
        **{f"test_{name}": value for name, value in results.items() if name != "loss"},
        "runtime": runtime_information(device),
    }
    append_evaluation(run_dir, evaluation)
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
