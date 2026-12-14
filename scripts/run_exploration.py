"""Sequential YAML-driven sweep for the existing single-experiment runner."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.configuration import _merge, load_config, validate_config


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def atomic_text(path, content):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def safe_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


def make_plan(path):
    sweep = read_yaml(path)["sweep"]
    sweep_id = safe_id(sweep["id"])
    base = load_config(path.parent / sweep["base_config"])
    common = _merge(base, sweep.get("common_overrides", {}))
    configs = {}
    for item in sweep["variants"]:
        name = safe_id(item["id"])
        if name in configs:
            raise ValueError(f"Duplicate variant: {name}")
        config = _merge(common, item["overrides"])
        config["id"] = f"{sweep_id}__{name}"
        config["sweep"] = {"id": sweep_id, "variant_id": name}
        validate_config(config)
        configs[name] = config
    if not configs:
        raise ValueError("Sweep must contain at least one variant")
    if type(sweep["continue_on_failure"]) is not bool:
        raise ValueError("continue_on_failure must be boolean")
    ranking = sweep["ranking"]
    if not ranking or any(rule["mode"] not in ("min", "max") for rule in ranking):
        raise ValueError("Provide ranking metrics with mode min or max")
    if len({rule['metric'] for rule in ranking}) != len(ranking):
        raise ValueError("Duplicate ranking metric")
    return sweep, configs


def completed_result(config, ranking):
    # The existing LocalRunStorage publishes results.json and config.yaml here.
    root = ROOT / config["storage"]["parameters"]["root"]
    candidates = []
    for directory in root.glob(config["id"] + "_*"):
        try:
            if read_yaml(directory / "config.yaml")["experiment"] != config:
                continue
            result = json.loads((directory / "results.json").read_text())
            if (result["status"] != "COMPLETED" or result["epochs_completed"] != config["training"]["epochs"]
                    or result["run_id"] != directory.name):
                continue
            if any(not math.isfinite(float(result["final_metrics"][r["metric"]])) for r in ranking):
                continue
            candidates.append((directory, result))
        except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError):
            continue
    if not candidates:
        return None
    # Prefer the earliest completed attempt; never choose a rerun by its score.
    return min(candidates, key=lambda pair: (pair[1].get("completed_at", ""), pair[0].name))


def write_report(state_dir, configs, ranking, failures):
    rows = []
    for name, config in configs.items():
        found = completed_result(config, ranking)
        if found:
            directory, result = found
            rows.append({"variant_id": name, "status": "COMPLETED", "run_id": result["run_id"],
                         "mlflow_run_id": result.get("mlflow_run_id"), "run_dir": str(directory),
                         "epochs": result["epochs_completed"],
                         "duration_seconds": result.get("total_duration_seconds"),
                         **{r["metric"]: float(result["final_metrics"][r["metric"]]) for r in ranking}})
        else:
            rows.append({"variant_id": name, "status": "FAILED" if name in failures else "PENDING",
                         "error": failures.get(name, "")})
    def key(row):
        if row["status"] != "COMPLETED":
            return (1, *([0] * len(ranking)), row["variant_id"])
        return (0, *(row[r["metric"]] * (-1 if r["mode"] == "max" else 1) for r in ranking), row["variant_id"])
    rows.sort(key=key)
    for index, row in enumerate(rows, 1):
        row["rank"] = index if row["status"] == "COMPLETED" else None
    atomic_text(state_dir / "summary.json", json.dumps(rows, indent=2) + "\n")
    columns = ["rank", "variant_id", "status", "run_id", "mlflow_run_id", "epochs", "duration_seconds",
               *(r["metric"] for r in ranking), "run_dir", "error"]
    temp = state_dir / "rankings.csv.tmp"
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(state_dir / "rankings.csv")
    return rows


def execute(path, dry_run):
    sweep, configs = make_plan(path)
    ranking = sweep["ranking"]
    runner = ROOT / sweep["runner"]
    if not runner.is_file():
        raise ValueError(f"Runner does not exist: {runner}")
    state_dir = ROOT / sweep["state_dir"] / sweep["id"]
    plan = {"sweep": sweep, "resolved_experiments": configs}
    state_dir.mkdir(parents=True, exist_ok=True)
    plan_path = state_dir / "plan.yaml"
    if plan_path.exists() and read_yaml(plan_path) != plan:
        raise ValueError("Sweep configuration changed. Use a new sweep.id to start a different sweep.")
    if not plan_path.exists():
        atomic_text(plan_path, yaml.safe_dump(plan, sort_keys=False))
    generated = state_dir / "configs"
    generated.mkdir(exist_ok=True)
    for name, config in configs.items():
        atomic_text(generated / (name + ".yaml"), yaml.safe_dump({"experiment": config}, sort_keys=False))
    if dry_run:
        print(f"Validated {len(configs)} configurations; saved to {generated}")
        return 0
    failure_path = state_dir / "failures.json"
    failures = json.loads(failure_path.read_text()) if failure_path.exists() else {}
    write_report(state_dir, configs, ranking, failures)
    for name, config in configs.items():
        if completed_result(config, ranking):
            print(f"SKIP {name}: already completed", flush=True)
            continue
        print(f"RUN {name}", flush=True)
        result = subprocess.run([sys.executable, str(runner), "--config", str(generated / (name + ".yaml"))], cwd=ROOT)
        if result.returncode != 0 or not completed_result(config, ranking):
            failures[name] = f"Runner exit={result.returncode}; valid completed result not confirmed"
        else:
            failures.pop(name, None)
        atomic_text(failure_path, json.dumps(failures, indent=2) + "\n")
        write_report(state_dir, configs, ranking, failures)
        if name in failures and not sweep["continue_on_failure"]:
            break
    rows = write_report(state_dir, configs, ranking, failures)
    completed = sum(row["status"] == "COMPLETED" for row in rows)
    print(f"Completed {completed}/{len(configs)}; rankings: {state_dir / 'rankings.csv'}")
    return 0 if completed == len(configs) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        return execute(args.config.resolve(), args.dry_run)
    except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
