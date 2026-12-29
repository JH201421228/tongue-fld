"""Shared decisions for training and independent log verification."""

import numpy as np

SEEDS = {"first": 20260721, "second": 20260731, "third": 20260741}


def schedule(epoch):
    if not 1 <= epoch <= 100:
        raise ValueError("Invalid epoch")
    return epoch / 5 if epoch <= 5 else max(0.02, 0.5 * (1 + np.cos(np.pi * (epoch - 5) / 95)))


def stop(epoch, best_epoch):
    return epoch >= 100 or (epoch >= 50 and epoch - best_epoch >= 15)
