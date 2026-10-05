from __future__ import annotations

import numpy as np
import pytest
import torch

from model_cma import CMAPolicy


@pytest.fixture(scope="session")
def policy() -> CMAPolicy:
    torch.manual_seed(0)
    return CMAPolicy().eval()


@pytest.fixture(scope="session")
def rgb() -> np.ndarray:
    rows = np.linspace(0.0, 1.0, 224, dtype=np.float32)[:, None, None]
    cols = np.linspace(0.0, 1.0, 224, dtype=np.float32)[None, :, None]
    tint = np.array([0.9, 0.8, 0.6], dtype=np.float32)
    noise = np.random.default_rng(0).normal(0.0, 0.03, (224, 224, 3)).astype(np.float32)
    image = np.where(rows < 0.45, 0.85 * tint, 0.35 + 0.3 * cols * tint) + noise
    return (np.clip(image, 0.0, 1.0) * 255).astype(np.uint8)


@pytest.fixture(scope="session")
def depth_m() -> np.ndarray:
    rows = np.linspace(0.0, 1.0, 256, dtype=np.float32)[:, None]
    floor = 1.25 / np.maximum(rows - 0.5, 1e-3)
    depth = np.where(rows < 0.5, 6.0, floor) * np.ones((1, 256), dtype=np.float32)
    depth[100:140, 30:80] = 2.0
    return depth.astype(np.float32)
