"""Run one fully configuration-driven supervised-learning experiment.

Usage: python scripts/run_experiment.py --config configs/environments/development.yaml
"""

import argparse
from copy import deepcopy
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.components import build, resolve_target
from src.configuration import load_config
from src.datasets.base import normalize_bundle
from src.runtime import (
    capture_random_state,
    choose_device,
    restore_random_state,
    runtime_information,
    seed_everything,
    source_control_information,
)
from src.training import train


def configure_logger(path):
    logger = logging.getLogger("experiment")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def validate_resume_config(previous, current, completed_epoch):
    previous_signature = deepcopy(previous)
    current_signature = deepcopy(current)
    previous_signature["training"].pop("epochs", None)
    current_signature["training"].pop("epochs", None)
    if previous_signature != current_signature:
        raise ValueError(
            "Cannot resume with a changed configuration; only training.epochs may increase"
        )
    if current["training"]["epochs"] <= completed_epoch:
        raise ValueError(
            "training.epochs must exceed the checkpoint epoch when resuming"
        )


def main():
    parser = argparse.ArgumentParser(description="Run a configured supervised-learning experiment")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", metavar="RUN_ID")
    args = parser.parse_args()
    config_path = args.config.resolve()
    try:
        config = load_config(config_path)
    except ValueError as exc:
        parser.error(str(exc))

    os.chdir(ROOT)
    storage = build(
        config["storage"],
        experiment_id=config["id"],
        resume_run_id=args.resume,
        repo_root=ROOT,
    )
    checkpoint = None
    if args.resume:
        checkpoint = storage.load_checkpoint("cpu")
        validate_resume_config(checkpoint["config"], config, checkpoint["epoch"])
    storage.write_config(config)
    logger = configure_logger(storage.run_dir / "run.log")
    tracker = None
    analyzer = None
    started = time.perf_counter()
    status = "FAILED"
    source_control = source_control_information(ROOT)
    final_results = {
        "run_id": storage.run_id,
        "environment": config["environment"],
        "status": status,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "seed": config["training"]["random_seed"],
        "source_control": source_control,
    }

    try:
        seed_everything(
            config["training"]["random_seed"], config["training"]["deterministic"]
        )
        device = choose_device(config["compute"]["device"])
        tracker = build(
            config["tracking"], run_name=storage.run_id, repo_root=ROOT
        )
        tracker.log_params(config)
        tracker.log_params({"source_control": source_control})
        data = normalize_bundle(build(config["dataset"]))
        storage.write_dataset(data.metadata, data.indices)
        model = build(config["model"]).to(device)
        criterion = build(config["loss"])
        optimizer = build(config["optimizer"], model.parameters())
        scheduler = build(config["scheduler"], optimizer) if config.get("scheduler") else None
        metrics = {
            name: resolve_target(target) for name, target in config["metrics"].items()
        }
        tracker.log_params({
            "resolved_model_parameter_count": _parameter_count(model),
            "resolved_dataset": data.metadata,
        })
        start_epoch = 1
        if args.resume:
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if scheduler is not None and checkpoint["scheduler_state_dict"] is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if "reproducibility_state" not in checkpoint:
                raise ValueError("Checkpoint does not contain reproducibility state")
            restore_random_state(
                checkpoint["reproducibility_state"], data.train_loader
            )
            start_epoch = checkpoint["epoch"] + 1
            logger.info("Resuming %s at epoch %s", storage.run_id, start_epoch)

        if config.get("analysis"):
            analyzer = build(config["analysis"], model=model, device=device)
            if args.resume:
                analysis_state = checkpoint.get("analysis_state")
                if analysis_state is None:
                    raise ValueError("Checkpoint does not contain analysis state")
                analyzer.load_state_dict(analysis_state)

        checkpoint_config = config["training"]["checkpoint"]
        monitor = checkpoint_config["monitor"]
        mode = checkpoint_config["mode"]
        best_value = float("-inf") if mode == "max" else float("inf")
        best_epoch = None
        previous_history = storage.read_history()
        if previous_history:
            if monitor not in previous_history[0]:
                raise ValueError(f"Checkpoint monitor is not a recorded metric: {monitor}")
            selector = max if mode == "max" else min
            best_row = selector(previous_history, key=lambda item: float(item[monitor]))
            best_value = float(best_row[monitor])
            best_epoch = int(best_row["epoch"])

        def on_epoch(row, analysis):
            nonlocal best_value, best_epoch
            storage.append_history(row)
            if analysis["artifacts"]:
                storage.write_analysis(row["epoch"], analysis["artifacts"])
            tracker.log_metrics(
                {key: value for key, value in row.items() if key != "epoch"},
                step=row["epoch"],
            )
            if monitor not in row:
                raise ValueError(f"Checkpoint monitor is not a recorded metric: {monitor}")
            value = row[monitor]
            improved = value > best_value if mode == "max" else value < best_value
            if improved:
                best_value, best_epoch = value, row["epoch"]
            if checkpoint_config["enabled"] and (
                improved or row["epoch"] % checkpoint_config["every_epochs"] == 0
            ):
                storage.save_checkpoint(
                    model,
                    optimizer,
                    scheduler,
                    row["epoch"],
                    config,
                    improved,
                    capture_random_state(data.train_loader),
                    analyzer.state_dict() if analyzer is not None else None,
                )
            logger.info(
                "Epoch %s/%s: train_loss=%.4f validation_loss=%.4f",
                row["epoch"], config["training"]["epochs"],
                row["train_loss"], row["validation_loss"],
            )

        logger.info(
            "Run %s; environment=%s; device=%s; samples=%s",
            storage.run_id, config["environment"], device, json.dumps(data.metadata),
        )
        history = train(
            model=model,
            train_loader=data.train_loader,
            validation_loader=data.validation_loader,
            criterion=criterion,
            metrics=metrics,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            epochs=config["training"]["epochs"],
            start_epoch=start_epoch,
            on_epoch=on_epoch,
            analyzer=analyzer,
        )
        if not history:
            raise ValueError("No epochs remain; increase training.epochs to resume this run")
        last = history[-1]
        storage.save_model(model)
        if checkpoint_config["enabled"]:
            storage.save_checkpoint(
                model,
                optimizer,
                scheduler,
                last["epoch"],
                config,
                False,
                capture_random_state(data.train_loader),
                analyzer.state_dict() if analyzer is not None else None,
            )
        if best_epoch is None:
            best_value = last[monitor]
            best_epoch = last["epoch"]
        final = last
        status = "COMPLETED"
        final_results.update({
            "status": status,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "total_duration_seconds": time.perf_counter() - started,
            "epochs_completed": final["epoch"],
            "model": config["model"]["target"],
            "model_parameter_count": _parameter_count(model),
            "dataset": data.metadata,
            "final_metrics": final,
            "best_checkpoint_metric": monitor,
            "best_checkpoint_value": best_value,
            "best_checkpoint_epoch": best_epoch,
            "mlflow_run_id": tracker.run_id,
            "runtime": runtime_information(device),
        })
        storage.write_results(final_results)
        catalog_dir = storage.publish_summary()
        if catalog_dir is not None:
            logger.info("Published Git-ready results to %s", catalog_dir)
        tracker.log_metrics(
            {"total_duration_seconds": final_results["total_duration_seconds"],
             f"best_{monitor}": best_value}
        )
        tracker.log_artifacts(storage.run_dir)
        logger.info("Completed; artifacts saved to %s", storage.run_dir)
    except Exception as exc:
        final_results.update({
            "status": status,
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "total_duration_seconds": time.perf_counter() - started,
            "error": f"{type(exc).__name__}: {exc}",
        })
        storage.write_results(final_results)
        logger.exception("Experiment failed; partial artifacts remain in %s", storage.run_dir)
        if tracker is not None:
            try:
                tracker.log_artifacts(storage.run_dir)
            except Exception:
                logger.exception("Could not log partial artifacts")
        raise
    finally:
        if analyzer is not None:
            analyzer.close()
        if tracker is not None:
            tracker.close("FINISHED" if status == "COMPLETED" else "FAILED")


if __name__ == "__main__":
    main()
