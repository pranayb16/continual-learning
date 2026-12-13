import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

from src.configuration import load_config
from src.datasets.mnist import _stratified_indices


ROOT = Path(__file__).resolve().parents[1]


def test_config(root, epochs=1):
    return {
        "experiment": {
            "id": "plugin_test",
            "environment": "test",
            "output_dir": str(root / "runs"),
            "tracking": {"enabled": False},
            "dataset": {"target": "tests.plugin_fixtures.make_loaders"},
            "model": {"target": "tests.plugin_fixtures.make_model"},
            "loss": {"target": "torch.nn.CrossEntropyLoss"},
            "optimizer": {
                "target": "torch.optim.SGD",
                "parameters": {"lr": 0.01},
            },
            "metrics": {
                "accuracy": "src.evaluation.metrics.classification_accuracy"
            },
            "training": {
                "epochs": epochs,
                "random_seed": 7,
                "deterministic": True,
                "checkpoint": {
                    "enabled": True,
                    "every_epochs": 1,
                    "monitor": "validation_accuracy",
                    "mode": "max",
                },
            },
            "compute": {"device": "cpu"},
        }
    }


class ConfigurationTest(unittest.TestCase):
    def test_environment_overrides(self):
        expected = {
            "development": (1000, 1000, 3, 32, 42),
            "exploration": (5000, 1000, 5, 32, 42),
            "research": (55000, 5000, 1, 32, 42),
        }
        for environment, values in expected.items():
            config = load_config(ROOT / "configs/environments" / f"{environment}.yaml")
            dataset = config["dataset"]["parameters"]
            actual = (
                dataset["train_size"], dataset["validation_size"],
                config["training"]["epochs"], dataset["batch_size"],
                config["training"]["random_seed"],
            )
            self.assertEqual(actual, values)
            self.assertEqual(config["environment"], environment)

    def test_invalid_device_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.yaml"
            config = test_config(Path(temporary))
            config["experiment"]["compute"]["device"] = "tpu"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "device"):
                load_config(path)


class SamplingTest(unittest.TestCase):
    def test_stratified_splits_are_balanced_reproducible_and_disjoint(self):
        labels = [label for label in range(10) for _ in range(100)]
        first = _stratified_indices(labels, (200, 100), 42)
        second = _stratified_indices(labels, (200, 100), 42)
        self.assertEqual(first, second)
        self.assertTrue(set(first[0]).isdisjoint(first[1]))
        for split, expected_per_class in zip(first, (20, 10)):
            counts = {label: 0 for label in range(10)}
            for index in split:
                counts[labels[index]] += 1
            self.assertEqual(set(counts.values()), {expected_per_class})


class RunnerTest(unittest.TestCase):
    def test_external_components_produce_complete_run_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(test_config(root)), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_experiment.py"),
                 "--config", str(config_path)],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            runs = list((root / "runs").iterdir())
            self.assertEqual(len(runs), 1)
            run = runs[0]
            expected = {
                "config.yaml", "run.log", "history.csv", "dataset.json",
                "results.json", "summary.json", "checkpoint.pt", "model.pt",
                "model_best.pt",
            }
            self.assertTrue(expected.issubset({path.name for path in run.iterdir()}))
            with (run / "history.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertIn("validation_accuracy", rows[0])
            self.assertIn("epoch_duration_seconds", rows[0])
            results = json.loads((run / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["status"], "COMPLETED")
            self.assertEqual(results["environment"], "test")
            self.assertGreater(results["model_parameter_count"], 0)
            self.assertIn("process_peak_memory_bytes", results["runtime"])

    def test_run_can_resume_from_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(test_config(root)), encoding="utf-8")
            command = [sys.executable, str(ROOT / "scripts/run_experiment.py"),
                       "--config", str(config_path)]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            run_id = next((root / "runs").iterdir()).name
            config_path.write_text(yaml.safe_dump(test_config(root, epochs=2)), encoding="utf-8")
            subprocess.run(
                [*command, "--resume", run_id], cwd=ROOT, check=True,
                capture_output=True, text=True,
            )
            with (root / "runs" / run_id / "history.csv").open(
                newline="", encoding="utf-8"
            ) as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([row["epoch"] for row in rows], ["1", "2"])


if __name__ == "__main__":
    unittest.main()
