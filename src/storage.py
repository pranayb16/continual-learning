"""Local run storage interface and implementation."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
import yaml


class LocalRunStorage:
    def __init__(self, root, experiment_id, resume_run_id=None, repo_root=None):
        root = Path(root)
        self.root = (Path(repo_root) / root).resolve() if repo_root and not root.is_absolute() else root
        self.run_id = resume_run_id or (
            f"{experiment_id}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        )
        self.run_dir = root / self.run_id
        if resume_run_id and not self.run_dir.is_dir():
            raise ValueError(f"Run to resume was not found: {resume_run_id}")
        self.run_dir.mkdir(parents=True, exist_ok=bool(resume_run_id))
        self.history_path = self.run_dir / "history.csv"

    def write_config(self, config):
        (self.run_dir / "config.yaml").write_text(
            yaml.safe_dump({"experiment": config}, sort_keys=False), encoding="utf-8"
        )

    def write_dataset(self, metadata, indices):
        payload = {"metadata": metadata, "indices": indices}
        (self.run_dir / "dataset.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )

    def append_history(self, row):
        exists = self.history_path.is_file()
        with self.history_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def read_history(self):
        if not self.history_path.is_file():
            return []
        with self.history_path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def save_checkpoint(
        self, model, optimizer, scheduler, epoch, config, best, reproducibility_state
    ):
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "config": config,
            "reproducibility_state": reproducibility_state,
        }
        torch.save(checkpoint, self.run_dir / "checkpoint.pt")
        torch.save(model.state_dict(), self.run_dir / "model.pt")
        if best:
            torch.save(model.state_dict(), self.run_dir / "model_best.pt")

    def load_checkpoint(self, device):
        path = self.run_dir / "checkpoint.pt"
        if not path.is_file():
            raise ValueError(f"Checkpoint not found for run {self.run_id}")
        return torch.load(path, map_location=device, weights_only=False)

    def write_results(self, results):
        serialized = json.dumps(results, indent=2) + "\n"
        (self.run_dir / "results.json").write_text(serialized, encoding="utf-8")
        (self.run_dir / "summary.json").write_text(serialized, encoding="utf-8")


def append_evaluation(run_dir, evaluation):
    path = run_dir / "evaluations.json"
    evaluations = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
    evaluations.append(evaluation)
    path.write_text(json.dumps(evaluations, indent=2) + "\n", encoding="utf-8")

