import csv
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from scripts import run_experiment


ROOT = Path(__file__).resolve().parents[1]


class RunnerTest(unittest.TestCase):
    def test_external_components_produce_run_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "experiment": {
                    "id": "plugin_test",
                    "output_dir": str(root / "runs"),
                    "dataset": {"target": "tests.plugin_fixtures.make_loaders"},
                    "model": {"target": "tests.plugin_fixtures.make_model"},
                    "loss": {"target": "torch.nn.CrossEntropyLoss"},
                    "optimizer": {"target": "torch.optim.SGD", "parameters": {"lr": 0.01}},
                    "metrics": {"accuracy": "src.evaluation.metrics.classification_accuracy"},
                    "training": {"epochs": 1, "random_seed": 7},
                    "compute": {"device": "cpu"},
                }
            }
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/run_experiment.py"), "--config", str(config_path)],
                cwd=ROOT, check=True, capture_output=True, text=True,
            )
            runs = list((root / "runs").iterdir())
            self.assertEqual(len(runs), 1)
            run = runs[0]
            for name in ("config.yaml", "run.log", "metrics.csv", "summary.json", "checkpoint.pt"):
                self.assertTrue((run / name).is_file(), name)
            with (run / "metrics.csv").open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertIn("test_accuracy", rows[0])
            summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["final_metrics"]["epoch"], 1)

    def test_mlflow_receives_metrics_params_and_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = {
                "experiment": {
                    "id": "tracked_test",
                    "output_dir": str(root / "runs"),
                    "tracking": {"enabled": True, "uri": "http://localhost:5000",
                                 "experiment_name": "test_experiment"},
                    "dataset": {"target": "tests.plugin_fixtures.make_loaders"},
                    "model": {"target": "tests.plugin_fixtures.make_model"},
                    "loss": {"target": "torch.nn.CrossEntropyLoss"},
                    "optimizer": {"target": "torch.optim.SGD", "parameters": {"lr": 0.01}},
                    "metrics": {"accuracy": "src.evaluation.metrics.classification_accuracy"},
                    "training": {"epochs": 2, "random_seed": 7},
                    "compute": {"device": "cpu"},
                }
            }
            config_path = root / "experiment.yaml"
            config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
            mlflow = Mock()
            mlflow.get_tracking_uri.return_value = "http://localhost:5000"
            output = io.StringIO()
            with patch.dict(sys.modules, {"mlflow": mlflow}), \
                 patch.object(sys, "argv", ["run_experiment.py", "--config", str(config_path)]), \
                 contextlib.redirect_stdout(output):
                run_experiment.main()

            mlflow.set_tracking_uri.assert_called_once_with("http://localhost:5000")
            mlflow.set_experiment.assert_called_once_with("test_experiment")
            params = mlflow.log_params.call_args.args[0]
            self.assertEqual(params["optimizer.lr"], "0.01")
            self.assertEqual(params["training.epochs"], "2")
            self.assertEqual(params["train_samples"], "4")
            self.assertEqual(mlflow.log_metrics.call_count, 2)
            for epoch, call in enumerate(mlflow.log_metrics.call_args_list, 1):
                self.assertEqual(call.kwargs["step"], epoch)
                self.assertIn("test_accuracy", call.args[0])
                self.assertIn("train_loss", call.args[0])
            self.assertTrue(Path(mlflow.log_artifacts.call_args.args[0], "checkpoint.pt").is_file())
            mlflow.end_run.assert_called_once_with(status="FINISHED")
            self.assertNotIn("train_loss=", output.getvalue())


if __name__ == "__main__":
    unittest.main()
