"""Optional, configuration-driven model and classification instrumentation."""

from __future__ import annotations

import math
from collections import defaultdict

import torch


class ModelAnalyzer:
    def __init__(
        self,
        model,
        device,
        num_classes,
        histogram_bins,
        max_samples_per_tensor,
        activation_module_types,
        class_metrics,
        confusion_matrix,
        weight_distributions,
        gradient_distributions,
        gradient_norms,
        activation_distributions,
        weight_drift,
        residual_block_analysis,
        mps_memory,
    ):
        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("analysis.num_classes must be at least two")
        if type(histogram_bins) is not int or histogram_bins < 2:
            raise ValueError("analysis.histogram_bins must be at least two")
        if type(max_samples_per_tensor) is not int or max_samples_per_tensor < 1:
            raise ValueError("analysis.max_samples_per_tensor must be positive")
        self.model = model
        self.device = device
        self.num_classes = num_classes
        self.histogram_bins = histogram_bins
        self.max_samples = max_samples_per_tensor
        self.activation_module_types = set(activation_module_types)
        self.class_metrics_enabled = class_metrics
        self.confusion_matrix_enabled = confusion_matrix
        self.weight_distributions_enabled = weight_distributions
        self.gradient_distributions_enabled = gradient_distributions
        self.gradient_norms_enabled = gradient_norms
        self.activation_distributions_enabled = activation_distributions
        self.weight_drift_enabled = weight_drift
        self.residual_analysis_enabled = residual_block_analysis
        self.mps_memory_enabled = mps_memory
        self.initial_weights = (
            {name: parameter.detach().cpu().clone()
             for name, parameter in model.named_parameters()}
            if weight_drift else {}
        )
        self._handles = []
        self._current_split = None
        self._register_hooks()
        self.start_epoch(0)

    def _register_hooks(self):
        for name, module in self.model.named_modules():
            if not name:
                continue
            module_type = type(module).__name__
            if self.activation_distributions_enabled and module_type in self.activation_module_types:
                self._handles.append(
                    module.register_forward_hook(self._activation_hook(name))
                )
            if self.residual_analysis_enabled and module_type in {"BasicBlock", "Bottleneck"}:
                self._handles.append(
                    module.register_forward_hook(self._residual_hook(name))
                )

    def start_epoch(self, epoch):
        self.epoch = epoch
        self.confusions = {
            split: torch.zeros(
                (self.num_classes, self.num_classes), dtype=torch.int64
            )
            for split in ("train", "validation")
        }
        self.gradient_samples = defaultdict(list)
        self.gradient_sample_counts = defaultdict(int)
        self.gradient_norm_sums = defaultdict(float)
        self.gradient_norm_max = defaultdict(float)
        self.gradient_batches = 0
        self.global_gradient_norm_sum = 0.0
        self.global_gradient_norm_max = 0.0
        self.activation_samples = defaultdict(list)
        self.activation_sample_counts = defaultdict(int)
        self.residual_totals = defaultdict(lambda: defaultdict(float))
        self.residual_counts = defaultdict(int)
        self.mps_peak_current_bytes = 0
        self.mps_peak_driver_bytes = 0

    def before_batch(self, split):
        self._current_split = split

    def after_batch(self, split, inputs, targets, outputs, loss, model, training):
        if self.class_metrics_enabled or self.confusion_matrix_enabled:
            predictions = outputs.detach().argmax(dim=1).cpu().to(torch.int64)
            actual = targets.detach().cpu().to(torch.int64)
            encoded = actual * self.num_classes + predictions
            counts = torch.bincount(
                encoded, minlength=self.num_classes * self.num_classes
            )
            self.confusions[split] += counts.reshape(
                self.num_classes, self.num_classes
            )
        if training:
            self._capture_gradients(model)
        self._capture_mps_memory()

    def finish_epoch(self, model, device):
        metrics = {}
        artifacts = {"epoch": self.epoch}
        confusion_payload = {}
        for split, matrix in self.confusions.items():
            split_metrics, rows = self._classification_metrics(split, matrix)
            if self.class_metrics_enabled:
                metrics.update(split_metrics)
            if self.confusion_matrix_enabled:
                confusion_payload[split] = {
                    "labels": list(range(self.num_classes)),
                    "matrix": matrix.tolist(),
                    "per_class": rows,
                }
        if confusion_payload:
            artifacts["confusion_matrices"] = confusion_payload
        if self.weight_distributions_enabled:
            artifacts["weight_distributions"] = {
                name: self._distribution(parameter.detach())
                for name, parameter in model.named_parameters()
            }
        if self.gradient_distributions_enabled:
            artifacts["gradient_distributions"] = {
                name: self._distribution(torch.cat(samples))
                for name, samples in self.gradient_samples.items() if samples
            }
        if self.gradient_norms_enabled:
            divisor = max(self.gradient_batches, 1)
            layer_norms = {
                name: {
                    "mean": total / divisor,
                    "max": self.gradient_norm_max[name],
                }
                for name, total in self.gradient_norm_sums.items()
            }
            artifacts["gradient_norms"] = layer_norms
            metrics["gradient_global_norm_mean"] = self.global_gradient_norm_sum / divisor
            metrics["gradient_global_norm_max"] = self.global_gradient_norm_max
        if self.activation_distributions_enabled:
            artifacts["activation_distributions"] = {
                key: self._distribution(torch.cat(samples))
                for key, samples in self.activation_samples.items() if samples
            }
        if self.weight_drift_enabled:
            drift, global_l2, relative_mean = self._weight_drift(model)
            artifacts["weight_drift"] = drift
            metrics["weight_drift_global_l2"] = global_l2
            metrics["weight_drift_relative_mean"] = relative_mean
        if self.residual_analysis_enabled:
            residual = self._residual_results()
            artifacts["residual_block_analysis"] = residual
            ratios = [
                values["output_input_norm_ratio"]
                for values in residual.values()
                if values["output_input_norm_ratio"] is not None
            ]
            metrics["residual_output_input_norm_ratio_mean"] = (
                sum(ratios) / len(ratios) if ratios else 0.0
            )
        if self.mps_memory_enabled:
            supported = device.type == "mps" and torch.backends.mps.is_available()
            metrics.update({
                "mps_memory_supported": float(supported),
                "mps_peak_current_allocated_bytes": float(self.mps_peak_current_bytes),
                "mps_peak_driver_allocated_bytes": float(self.mps_peak_driver_bytes),
            })
            artifacts["mps_memory"] = {
                "supported": supported,
                "peak_current_allocated_bytes": self.mps_peak_current_bytes,
                "peak_driver_allocated_bytes": self.mps_peak_driver_bytes,
            }
        return {"metrics": metrics, "artifacts": artifacts}

    def state_dict(self):
        return {"initial_weights": self.initial_weights}

    def load_state_dict(self, state):
        if self.weight_drift_enabled:
            initial = state.get("initial_weights")
            if not initial:
                raise ValueError("Checkpoint does not contain weight-drift reference state")
            self.initial_weights = initial

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _capture_gradients(self, model):
        squared_global = 0.0
        captured = False
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                continue
            captured = True
            gradient = parameter.grad.detach()
            norm = float(torch.linalg.vector_norm(gradient).item())
            squared_global += norm * norm
            if self.gradient_norms_enabled:
                self.gradient_norm_sums[name] += norm
                self.gradient_norm_max[name] = max(self.gradient_norm_max[name], norm)
            if self.gradient_distributions_enabled:
                self._append_sample(
                    self.gradient_samples,
                    self.gradient_sample_counts,
                    name,
                    gradient,
                )
        if captured:
            global_norm = math.sqrt(squared_global)
            self.gradient_batches += 1
            self.global_gradient_norm_sum += global_norm
            self.global_gradient_norm_max = max(
                self.global_gradient_norm_max, global_norm
            )

    def _capture_mps_memory(self):
        if not self.mps_memory_enabled or self.device.type != "mps":
            return
        if not torch.backends.mps.is_available():
            return
        self.mps_peak_current_bytes = max(
            self.mps_peak_current_bytes, int(torch.mps.current_allocated_memory())
        )
        self.mps_peak_driver_bytes = max(
            self.mps_peak_driver_bytes, int(torch.mps.driver_allocated_memory())
        )

    def _activation_hook(self, name):
        def hook(module, inputs, output):
            if self._current_split is None or not torch.is_tensor(output):
                return
            key = f"{self._current_split}.{name}"
            self._append_sample(
                self.activation_samples,
                self.activation_sample_counts,
                key,
                output.detach(),
            )
        return hook

    def _residual_hook(self, name):
        def hook(module, inputs, output):
            if self._current_split is None or not inputs or not torch.is_tensor(output):
                return
            source = inputs[0].detach()
            result = output.detach()
            key = f"{self._current_split}.{name}"
            values = {
                "input_l2": float(torch.linalg.vector_norm(source).item()),
                "output_l2": float(torch.linalg.vector_norm(result).item()),
                "input_mean": float(source.float().mean().item()),
                "output_mean": float(result.float().mean().item()),
                "input_std": float(source.float().std(unbiased=False).item()),
                "output_std": float(result.float().std(unbiased=False).item()),
            }
            if source.shape == result.shape:
                values["delta_l2"] = float(
                    torch.linalg.vector_norm(result - source).item()
                )
            for metric, value in values.items():
                self.residual_totals[key][metric] += value
            self.residual_counts[key] += 1
        return hook

    def _append_sample(self, stores, counts, key, tensor):
        remaining = self.max_samples - counts[key]
        if remaining <= 0:
            return
        flat = tensor.reshape(-1)
        if flat.numel() > remaining:
            step = max(flat.numel() // remaining, 1)
            flat = flat[::step][:remaining]
        sample = flat.float().cpu()
        stores[key].append(sample)
        counts[key] += sample.numel()

    def _distribution(self, tensor):
        values = tensor.detach().reshape(-1).float().cpu()
        if values.numel() > self.max_samples:
            step = max(values.numel() // self.max_samples, 1)
            values = values[::step][:self.max_samples]
        values = values[torch.isfinite(values)]
        if values.numel() == 0:
            return {"count": 0}
        minimum = float(values.min().item())
        maximum = float(values.max().item())
        if minimum == maximum:
            counts = [int(values.numel())]
            edges = [minimum, maximum]
        else:
            histogram = torch.histogram(values, bins=self.histogram_bins)
            counts = [int(value) for value in histogram.hist.tolist()]
            edges = [float(value) for value in histogram.bin_edges.tolist()]
        return {
            "count": int(values.numel()),
            "mean": float(values.mean().item()),
            "std": float(values.std(unbiased=False).item()),
            "min": minimum,
            "max": maximum,
            "l2_norm": float(torch.linalg.vector_norm(values).item()),
            "histogram": {"counts": counts, "bin_edges": edges},
        }

    def _classification_metrics(self, split, matrix):
        matrix = matrix.to(torch.float64)
        true_totals = matrix.sum(dim=1)
        predicted_totals = matrix.sum(dim=0)
        correct = matrix.diag()
        precision = torch.where(predicted_totals > 0, correct / predicted_totals, 0)
        recall = torch.where(true_totals > 0, correct / true_totals, 0)
        f1 = torch.where(
            precision + recall > 0,
            2 * precision * recall / (precision + recall),
            0,
        )
        accuracy = recall
        metrics = {
            f"{split}_macro_precision": float(precision.mean().item()),
            f"{split}_macro_recall": float(recall.mean().item()),
            f"{split}_macro_f1": float(f1.mean().item()),
        }
        rows = []
        for label in range(self.num_classes):
            row = {
                "class": label,
                "support": int(true_totals[label].item()),
                "accuracy": float(accuracy[label].item()),
                "precision": float(precision[label].item()),
                "recall": float(recall[label].item()),
                "f1": float(f1[label].item()),
            }
            rows.append(row)
            for name in ("accuracy", "precision", "recall", "f1"):
                metrics[f"{split}_class_{label}_{name}"] = row[name]
        return metrics, rows

    def _weight_drift(self, model):
        results = {}
        squared_global = 0.0
        relative_values = []
        for name, parameter in model.named_parameters():
            initial = self.initial_weights[name]
            current = parameter.detach().cpu()
            difference = current - initial
            l2 = float(torch.linalg.vector_norm(difference).item())
            initial_l2 = float(torch.linalg.vector_norm(initial).item())
            relative = l2 / initial_l2 if initial_l2 else 0.0
            squared_global += l2 * l2
            relative_values.append(relative)
            results[name] = {
                "l2": l2,
                "relative_l2": relative,
                "initial_l2": initial_l2,
                "current_l2": float(torch.linalg.vector_norm(current).item()),
            }
        return (
            results,
            math.sqrt(squared_global),
            sum(relative_values) / len(relative_values) if relative_values else 0.0,
        )

    def _residual_results(self):
        results = {}
        for key, totals in self.residual_totals.items():
            count = self.residual_counts[key]
            averaged = {name: value / count for name, value in totals.items()}
            input_l2 = averaged.get("input_l2", 0.0)
            averaged["output_input_norm_ratio"] = (
                averaged.get("output_l2", 0.0) / input_l2 if input_l2 else None
            )
            results[key] = averaged
        return results
