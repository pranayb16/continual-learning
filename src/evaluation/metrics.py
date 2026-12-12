def classification_accuracy(outputs, targets):
    """Mean correct predictions in a batch."""
    return (outputs.argmax(dim=1) == targets).float().mean().item()
