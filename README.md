# Continual learning experiments

Install dependencies with `pip install -r requirements.txt`, then run:

```bash
python scripts/run_experiment.py --config configs/experiment.yaml
```

The example config runs one small MNIST/ResNet-18 experiment. It downloads MNIST
to `data/raw/` if needed. Remove `train_limit` and `test_limit` and increase
`training.epochs` for a full dataset run. Each run creates a unique directory
under `outputs/runs/` containing `config.yaml`, `run.log`, `metrics.csv`,
`summary.json`, and `checkpoint.pt`.

## View results in MLflow

The example config enables MLflow tracking. Run the experiment, then start the
MLflow UI from the repository root in another terminal:

```bash
mlflow server --backend-store-uri sqlite:///outputs/mlflow.db --port 5000
```

Open `http://localhost:5000` and select the `mnist_resnet18` experiment. Each
run shows training and test metrics by epoch, run parameters, duration, and the
config, log, CSV, summary, and checkpoint as artifacts. The terminal shows run
progress and errors; epoch metric values appear in MLflow.

In GitHub Codespaces, use the forwarded URL for port 5000 instead of typing
`localhost:5000` in your browser. After starting the server, click **Open in
Browser** in the port notification, or open the **Ports** tab and select port
5000. Keep the port visibility **Private** unless you intend to share the UI.

To use an existing MLflow tracking server, set `experiment.tracking.uri` in the
YAML config to its URL. When `uri` is set, it takes precedence over
`experiment.tracking.database`. Set `experiment.tracking.enabled: false` to
skip MLflow and show metric values in the terminal instead.

## Add a model or dataset

The runner loads components from dotted Python paths in the YAML config. To use
a new model, set `model.target` to an importable class or function and pass
constructor arguments in `model.parameters`. The result must be a PyTorch
module with `forward(inputs)`.

To use a new dataset, set `dataset.target` to an importable function. Its
`parameters` are passed as keyword arguments. It must return
`(train_loader, test_loader)`; each loader must yield `(inputs, targets)`
tensor batches and expose `loader.dataset`. The runner moves both tensors to
the selected device.

`loss.target` must construct a callable accepting `(outputs, targets)` and
returning a scalar mean loss. `optimizer.target` must construct an optimizer
from model parameters and any configured keyword arguments. Each
`metrics.<name>` path must resolve to a function accepting `(outputs, targets)`
and returning a mean value for that batch. The runner weights batch means by
batch size when recording epoch metrics. Relative dataset paths resolve from
the repository root.

Run the component and artifact check with
`python -m unittest discover -s tests -v`.
