import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
import torch

from src.architectures.cnn.resnet18 import ResNet18
from src.configuration import _merge, load_config
from src.datasets.mnist import _sample_indices


ROOT = Path(__file__).resolve().parents[1]


def test_config(root, epochs=1):
    return {
        "experiment": {
            "id": "plugin_test",
            "environment": "test",
            "storage": {
                "target": "src.storage.LocalRunStorage",
                "parameters": {"root": str(root / "runs")},
            },
            "tracking": {"target": "src.tracking.NullTracker"},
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

        baseline = load_config(ROOT / "configs/base.yaml")
        self.assertEqual(baseline["optimizer"]["target"], "torch.optim.AdamW")
        self.assertEqual(baseline["optimizer"]["parameters"]["weight_decay"], 0.0001)
        self.assertNotIn("scheduler", baseline)

    def test_component_target_replacement_discards_old_parameters(self):
        base = {
            "optimizer": {
                "target": "torch.optim.AdamW",
                "parameters": {"lr": 0.001, "weight_decay": 0.0001},
            }
        }
        override = {
            "optimizer": {
                "target": "torch.optim.SGD",
                "parameters": {"lr": 0.1},
            }
        }
        self.assertEqual(_merge(base, override)["optimizer"], override["optimizer"])

    def test_invalid_device_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.yaml"
            config = test_config(Path(temporary))
            config["experiment"]["compute"]["device"] = "tpu"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "device"):
                load_config(path)


class SamplingTest(unittest.TestCase):
    def test_balanced_splits_are_exact_reproducible_and_disjoint(self):
        labels = [label for label in range(10) for _ in range(1000)]
        sampling = {"strategy": "balanced", "seed": 42}
        first = _sample_indices(labels, (1000, 1000), sampling)
        second = _sample_indices(labels, (1000, 1000), sampling)
        self.assertEqual(first, second)
        self.assertTrue(set(first[0]).isdisjoint(first[1]))
        for split in first:
            counts = {label: 0 for label in range(10)}
            for index in split:
                counts[labels[index]] += 1
            self.assertEqual(set(counts.values()), {100})

        exploration = _sample_indices(
            labels, (5000, 1000), {"strategy": "balanced", "seed": 42}
        )
        for split, count in zip(exploration, (500, 100)):
            self.assertEqual(
                {labels[index] for index in split}, set(range(10))
            )
            self.assertTrue(all(
                sum(labels[index] == label for index in split) == count
                for label in range(10)
            ))

    def test_all_sampling_strategies_are_reproducible_and_disjoint(self):
        labels = [0] * 80 + [1] * 20
        for strategy in ("balanced", "stratified", "random"):
            splits = _sample_indices(
                labels, (20, 10), {"strategy": strategy, "seed": 7}
            )
            repeated = _sample_indices(
                labels, (20, 10), {"strategy": strategy, "seed": 7}
            )
            self.assertEqual(splits, repeated)
            self.assertTrue(set(splits[0]).isdisjoint(splits[1]))


class ModelTest(unittest.TestCase):
    def test_resnet_architecture_settings_are_configurable(self):
        model = ResNet18(
            num_classes=7,
            input_channels=2,
            stem_out_channels=32,
            stem_kernel_size=5,
            stem_stride=2,
            stem_padding=2,
            stem_bias=True,
            initial_pooling="none",
            global_pooling="max",
        )
        self.assertEqual(model.model.conv1.in_channels, 2)
        self.assertEqual(model.model.conv1.out_channels, 32)
        self.assertEqual(model.model.conv1.kernel_size, (5, 5))
        self.assertEqual(model.model.conv1.stride, (2, 2))
        self.assertIsInstance(model.model.maxpool, torch.nn.Identity)
        self.assertIsInstance(model.model.avgpool, torch.nn.AdaptiveMaxPool2d)
        self.assertEqual(model.model.fc.out_features, 7)
        self.assertEqual(model(torch.randn(2, 2, 28, 28)).shape, (2, 7))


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
            full_root = root / "full"
            resumed_root = root / "resumed"
            full_config = root / "full.yaml"
            split_config = root / "split.yaml"
            full_config.write_text(
                yaml.safe_dump(test_config(full_root, epochs=2)), encoding="utf-8"
            )
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_experiment.py"),
                 "--config", str(full_config)],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            split_config.write_text(
                yaml.safe_dump(test_config(resumed_root)), encoding="utf-8"
            )
            split_command = [
                sys.executable, str(ROOT / "scripts/run_experiment.py"),
                "--config", str(split_config),
            ]
            subprocess.run(
                split_command, cwd=ROOT, check=True, capture_output=True, text=True
            )
            resumed_run = next((resumed_root / "runs").iterdir())
            checkpoint = torch.load(
                resumed_run / "checkpoint.pt", map_location="cpu", weights_only=False
            )
            self.assertIn("reproducibility_state", checkpoint)
            self.assertIsNotNone(checkpoint["reproducibility_state"]["loader"])
            split_config.write_text(
                yaml.safe_dump(test_config(resumed_root, epochs=2)), encoding="utf-8"
            )
            subprocess.run(
                [*split_command, "--resume", resumed_run.name],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            full_run = next((full_root / "runs").iterdir())
            full_state = torch.load(full_run / "model.pt", weights_only=True)
            resumed_state = torch.load(resumed_run / "model.pt", weights_only=True)
            for name in full_state:
                self.assertTrue(torch.equal(full_state[name], resumed_state[name]), name)

    def test_incompatible_resume_does_not_overwrite_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config_path = root / "experiment.yaml"
            config = test_config(root)
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            command = [
                sys.executable, str(ROOT / "scripts/run_experiment.py"),
                "--config", str(config_path),
            ]
            subprocess.run(
                command, cwd=ROOT, check=True, capture_output=True, text=True
            )
            run = next((root / "runs").iterdir())
            stored_config = (run / "config.yaml").read_bytes()
            stored_dataset = (run / "dataset.json").read_bytes()
            config["experiment"]["optimizer"]["parameters"]["lr"] = 0.5
            config["experiment"]["training"]["epochs"] = 2
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            result = subprocess.run(
                [*command, "--resume", run.name],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("only training.epochs may increase", result.stderr)
            self.assertEqual((run / "config.yaml").read_bytes(), stored_config)
            self.assertEqual((run / "dataset.json").read_bytes(), stored_dataset)


if __name__ == "__main__":
    unittest.main()
