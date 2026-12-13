"""Model-agnostic supervised training primitives."""

import time

import torch


def run_epoch(model, loader, criterion, metrics, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, **{name: 0.0 for name in metrics}}
    count = 0
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if training:
                loss.backward()
                optimizer.step()
            batch_size = targets.size(0)
            totals["loss"] += loss.detach().item() * batch_size
            for name, metric in metrics.items():
                totals[name] += float(metric(outputs.detach(), targets)) * batch_size
            count += batch_size
    if count == 0:
        raise ValueError("Dataset loader produced no samples")
    return {name: value / count for name, value in totals.items()}


def train(model, train_loader, validation_loader, criterion, metrics, device,
          optimizer, scheduler, epochs, start_epoch=1, on_epoch=None):
    history = []
    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        training = run_epoch(model, train_loader, criterion, metrics, device, optimizer)
        validation = run_epoch(model, validation_loader, criterion, metrics, device)
        row = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "epoch_duration_seconds": time.perf_counter() - started,
            **{f"train_{name}": value for name, value in training.items()},
            **{f"validation_{name}": value for name, value in validation.items()},
        }
        history.append(row)
        if scheduler is not None:
            scheduler.step()
        if on_epoch is not None:
            on_epoch(row)
    return history

