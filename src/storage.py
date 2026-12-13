"""Local run storage interface and implementation."""

import csv
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch
import yaml


class LocalRunStorage:
    def __init__(
        self, root, experiment_id, resume_run_id=None, repo_root=None,
        catalog_root=None,
    ):
        root = Path(root)
        self.root = (Path(repo_root) / root).resolve() if repo_root and not root.is_absolute() else root
        catalog = Path(catalog_root) if catalog_root else None
        self.catalog_root = (
            (Path(repo_root) / catalog).resolve()
            if catalog is not None and repo_root and not catalog.is_absolute()
            else catalog
        )
        self.run_id = resume_run_id or (
            f"{experiment_id}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:8]}"
        )
        self.run_dir = self.root / self.run_id
        if resume_run_id and not self.run_dir.is_dir():
            raise ValueError(f"Run to resume was not found: {resume_run_id}")
        self.run_dir.mkdir(parents=True, exist_ok=bool(resume_run_id))
        self.history_path = self.run_dir / "history.csv"

    def write_config(self, config):
        _atomic_text_write(
            self.run_dir / "config.yaml",
            yaml.safe_dump({"experiment": config}, sort_keys=False),
        )

    def read_config(self):
        path = self.run_dir / "config.yaml"
        if not path.is_file():
            raise ValueError(f"Stored config not found for run {self.run_id}")
        return yaml.safe_load(path.read_text(encoding="utf-8"))["experiment"]

    def write_dataset(self, metadata, indices):
        payload = {"metadata": metadata, "indices": indices}
        _atomic_text_write(
            self.run_dir / "dataset.json", json.dumps(payload, indent=2) + "\n"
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

    def write_analysis(self, epoch, analysis):
        directory = self.run_dir / "analysis" / f"epoch_{epoch:04d}"
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_text_write(
            directory / "analysis.json", json.dumps(analysis, indent=2) + "\n"
        )
        for split, payload in analysis.get("confusion_matrices", {}).items():
            rows = [",".join(["actual/predicted", *map(str, payload["labels"])])]
            for label, values in zip(payload["labels"], payload["matrix"]):
                rows.append(",".join([str(label), *map(str, values)]))
            _atomic_text_write(
                directory / f"{split}_confusion_matrix.csv",
                "\n".join(rows) + "\n",
            )

    def save_checkpoint(
        self, model, optimizer, scheduler, epoch, config, best,
        reproducibility_state, analysis_state=None,
    ):
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "epoch": epoch,
            "config": config,
            "reproducibility_state": reproducibility_state,
            "analysis_state": analysis_state,
        }
        _atomic_torch_save(checkpoint, self.run_dir / "checkpoint.pt")
        if best:
            _atomic_torch_save(model.state_dict(), self.run_dir / "model_best.pt")

    def save_model(self, model):
        _atomic_torch_save(model.state_dict(), self.run_dir / "model.pt")

    def load_model_state(self, device, best=False):
        name = "model_best.pt" if best else "model.pt"
        path = self.run_dir / name
        if not path.is_file():
            raise ValueError(f"Stored model not found for run {self.run_id}: {name}")
        return torch.load(path, map_location=device, weights_only=True)

    def load_checkpoint(self, device):
        path = self.run_dir / "checkpoint.pt"
        if not path.is_file():
            raise ValueError(f"Checkpoint not found for run {self.run_id}")
        return torch.load(path, map_location=device, weights_only=False)

    def write_results(self, results):
        serialized = json.dumps(results, indent=2) + "\n"
        _atomic_text_write(self.run_dir / "results.json", serialized)
        _atomic_text_write(self.run_dir / "summary.json", serialized)

    def append_evaluation(self, evaluation):
        path = self.run_dir / "evaluations.json"
        evaluations = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        evaluations.append(evaluation)
        _atomic_text_write(path, json.dumps(evaluations, indent=2) + "\n")
        if self.catalog_root is not None:
            self.publish_summary()

    def publish_summary(self):
        if self.catalog_root is None:
            return None
        destination = self.catalog_root / self.run_id
        destination.mkdir(parents=True, exist_ok=True)
        included = []
        for name in (
            "config.yaml", "history.csv", "results.json", "summary.json",
            "run.log", "evaluations.json",
        ):
            source = self.run_dir / name
            if source.is_file():
                _atomic_copy(source, destination / name)
                included.append(name)

        dataset_path = self.run_dir / "dataset.json"
        if dataset_path.is_file():
            dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
            _atomic_text_write(
                destination / "dataset_summary.json",
                json.dumps(dataset.get("metadata", {}), indent=2) + "\n",
            )
            included.append("dataset_summary.json")

        analysis_root = self.run_dir / "analysis"
        if analysis_root.is_dir():
            for source in analysis_root.rglob("*"):
                if not source.is_file():
                    continue
                relative = source.relative_to(self.run_dir)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                _atomic_copy(source, target)
                included.append(str(relative))

        manifest = {
            "run_id": self.run_id,
            "published_at": datetime.now(timezone.utc).isoformat(),
            "included": sorted(included),
            "excluded": [
                "checkpoint.pt", "model.pt", "model_best.pt",
                "dataset sample indices", "MLflow database and artifact copies",
            ],
        }
        _atomic_text_write(
            destination / "manifest.json", json.dumps(manifest, indent=2) + "\n"
        )
        return destination


def _temporary_path(path):
    return path.with_name(f".{path.name}.{uuid4().hex}.tmp")


def _atomic_torch_save(value, path):
    temporary = _temporary_path(path)
    try:
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_text_write(path, value):
    temporary = _temporary_path(path)
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_copy(source, destination):
    temporary = _temporary_path(destination)
    try:
        with source.open("rb") as input_stream, temporary.open("wb") as output_stream:
            shutil.copyfileobj(input_stream, output_stream)
            output_stream.flush()
            os.fsync(output_stream.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)

